"""
build_cohort.py
Build a survival-analysis cohort from Arctic Shift to study migration
from r/MensRights to r/AznIdentity.

Steps:
  1. Find every user whose first r/MensRights comment fell in the index
     window (April 2024). Their first comment in the window is time zero (t0).
  2. Drop users who commented in r/MensRights before the window
     (they are not first-time commenters).
  3. Drop users with ANY r/AznIdentity comment before t0, checked across all
     of Reddit history (prior exposure, so they were never "at risk").
  4. Download each remaining user's comment history (LOOKBACK_START to OBS_END).
  5. Re-check the downloaded history for r/AznIdentity comments before t0.
  6. Event = first r/AznIdentity comment AFTER t0.
     Users with no such comment are censored at OBS_END.
  7. Save the cohort table and each user's comment history.

Resumable: every decision is appended to OUT_DIR/progress.jsonl, and the
candidate list is cached in OUT_DIR/candidates.csv. If the run stops for any
reason, just call build_cohort() again and it picks up where it left off.
Users whose requests keep failing are logged as "failed" and retried on the
next run. Delete progress.jsonl / candidates.csv to start from scratch.
Cached histories are reused as-is, so delete histories/ too if you change
LOOKBACK_START or OBS_END.

Outputs (in OUT_DIR, which must match DATA_DIR in the analysis script):
  cohort.csv                   one row per user: author, t0, event, duration_days, ...
  histories/<author>.parquet   all comments per kept user (for topic modeling / VADER)
  progress.jsonl               one line per processed user (status log)
  candidates.csv               cached April candidate list
  candidate_days/<date>.json   per-day scan results (lets the candidate scan resume)

Requires: pip install requests pandas pyarrow
"""
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

#---- configuration ----#
BASE = "https://arctic-shift.photon-reddit.com/api"
HEADERS = {"User-Agent": "academic-research-script (contact: you@example.edu)"}

TARGET_SUB = "MensRights"        # the subreddit users start in
EVENT_SUBS = {"aznidentity"}     # lowercase; the migration destination(s)
WINDOW_START = "2024-04-01"      # index window: first-ever MensRights comment must fall here
WINDOW_END = "2024-05-01"
LOOKBACK_START = "2020-01-01"    # how far back histories go (prior-activity features use this)
OBS_END = "2025-04-01"           # end of follow-up; users without the event are censored here

OUT_DIR = Path("cohort_out_aznidentity")   # must match DATA_DIR in the analysis script
MAX_CANDIDATES = None            # random sample of this many candidates (None = all)
N_WORKERS = 8                    # users processed at once; lower to 2-3 if you see many timeouts
FIELDS = ["id", "author", "subreddit", "created_utc", "body", "link_id", "parent_id"]

MAX_CONSECUTIVE_FAILURES = 8     # stop early if the API seems to be down
PRIOR_CHECK_PAUSE = 0.05         # polite pause between the cheap "prior comment" checks

# Names that look like bots get dropped
BOT_PATTERN = re.compile(r"(bot|auto|transcriber)", re.I)

# Statuses that never need to be recomputed. "failed" is deliberately absent.
TERMINAL = {"kept", "prior_mr", "prior_event_sub", "no_history", "zero_duration"}


class ApiError(RuntimeError):
    '''Raised when a request still fails after all retries.'''


#---- helper functions ----#
def to_ts(date_str):
    '''
    Convert a date string like "2024-04-01" into a UTC unix timestamp (int).
    '''
    return int(datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc).timestamp())


def to_iso(ts):
    '''
    Convert a unix timestamp into the ISO string format the API expects.
    '''
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_valid_author(name):
    '''
    Return True if the author is a real, non-deleted, non-bot account.
    '''
    if not name or name == "[deleted]":
        return False
    return not BOT_PATTERN.search(name)


#---- API access ----#
def api_get(endpoint, params, retries=10):
    '''
    Send one GET request to Arctic Shift and return the list of records.
    Retries with a growing (capped) wait on errors or rate limiting.
    On final failure raises ApiError that includes the last real reason.
    '''
    last_error = "unknown"
    for attempt in range(retries):
        try:
            response = requests.get(f"{BASE}/{endpoint}", params=params,
                                    headers=HEADERS, timeout=60)
            if response.status_code == 429:
                last_error = "HTTP 429 (rate limited)"
                time.sleep(min(2 ** attempt * 2, 120))
                continue
            if response.status_code >= 400:
                last_error = f"HTTP {response.status_code}: {response.text[:200]!r}"
                # The API reports overload as 422 "Timeout"; wait longer for those
                if "timeout" in response.text.lower():
                    time.sleep(min(2 ** attempt * 5, 180))
                else:
                    time.sleep(min(2 ** attempt, 60))
                continue
            # "data" can be present but null, so use `or []` rather than a default
            return response.json().get("data") or []
        except (requests.RequestException, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2 ** attempt, 60))
    raise ApiError(f"{endpoint} {params} -> {last_error}")


def paginate(endpoint, params, sleep=0.25, fields=None):
    '''
    Yield every record matching params, oldest first, with no duplicates.
    The API returns at most 100 records per call, so we keep asking for
    records after the timestamp of the last one we received.
    '''
    params = {**params, "limit": 100, "sort": "asc", "fields": ",".join(fields or FIELDS)}
    seen_ids = set()
    cursor = None

    while True:
        if cursor is not None:
            params["after"] = to_iso(cursor)

        batch = api_get(endpoint, params)
        if not batch:
            return

        new_records = [r for r in batch if r["id"] not in seen_ids]
        for record in new_records:
            seen_ids.add(record["id"])
            yield record

        last_ts = int(batch[-1]["created_utc"])
        if len(batch) < 100:
            return

        # If 100+ records share one timestamp, step forward 1 second so we never loop forever
        cursor = last_ts + 1 if (not new_records and cursor == last_ts) else last_ts
        time.sleep(sleep)


#---- progress log ----#
def load_progress():
    '''
    Read progress.jsonl into a dict of author -> latest record.
    Later lines overwrite earlier ones, so a retried "failed" user is updated.
    '''
    progress = {}
    path = OUT_DIR / "progress.jsonl"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a half-written last line after a crash
                progress[rec["author"]] = rec
    return progress


def log_progress(rec):
    '''
    Append one record to progress.jsonl.
    '''
    with open(OUT_DIR / "progress.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


#---- cohort pieces ----#
def april_candidates():
    '''
    Return a dict of author -> timestamp of their first TARGET_SUB comment
    inside the index window.
    The window is scanned one day at a time with only the fields needed, and
    each finished day is saved to OUT_DIR/candidate_days/, so a timeout or crash
    resumes from the last finished day instead of starting over.
    '''
    day_dir = OUT_DIR / "candidate_days"
    day_dir.mkdir(parents=True, exist_ok=True)
    first_seen = {}

    day = datetime.fromisoformat(WINDOW_START).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(WINDOW_END).replace(tzinfo=timezone.utc)
    while day < end:
        nxt = min(day + timedelta(days=1), end)
        path = day_dir / f"{day:%Y-%m-%d}.json"
        if path.exists():
            day_first = json.loads(path.read_text(encoding="utf-8"))
        else:
            params = {"subreddit": TARGET_SUB, "after": to_iso(int(day.timestamp())),
                      "before": to_iso(int(nxt.timestamp()))}
            day_first = {}
            for comment in paginate("comments/search", params,
                                    fields=["id", "author", "created_utc"]):
                author = comment.get("author")
                if is_valid_author(author):
                    # Oldest first, so the first one stored is the earliest that day
                    day_first.setdefault(author, int(comment["created_utc"]))
            path.write_text(json.dumps(day_first), encoding="utf-8")
            print(f"  scanned {day:%Y-%m-%d}: {len(day_first)} commenters")
        # Days are visited in order, so the first day an author appears is their t0
        for author, ts in day_first.items():
            first_seen.setdefault(author, ts)
        day = nxt
    return first_seen


def get_candidates():
    '''
    Load the cached candidate list, or build it (and cache it) if missing.
    '''
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / "candidates.csv"
    if path.exists():
        # keep_default_na=False so a user literally named "null" or "None" survives
        df = pd.read_csv(path, keep_default_na=False)
        return {a: int(t) for a, t in zip(df["author"], df["t0"])}
    candidates = april_candidates()
    pd.DataFrame({"author": list(candidates), "t0": list(candidates.values())}) \
        .to_csv(path, index=False)
    return candidates


def has_prior_comment(author, subreddit, before):
    '''
    Return True if the author has any comment in the subreddit before the given
    time (a date string like "2024-04-01" or an ISO timestamp), at any point in
    Reddit history.
    '''
    data = api_get("comments/search", {"author": author, "subreddit": subreddit,
                                       "before": before, "limit": 1, "fields": "id"})
    time.sleep(PRIOR_CHECK_PAUSE)
    return len(data) > 0


def user_history(author):
    '''
    Download all of an author's comments between LOOKBACK_START and OBS_END.
    '''
    params = {"author": author, "after": LOOKBACK_START, "before": OBS_END}
    return pd.DataFrame(list(paginate("comments/search", params)))


def process_user(author, t0, obs_end_ts):
    '''
    Apply steps 2-7 to one user and return a record dict with a "status".
    May raise ApiError.
    '''
    # Step 2: not a first-time r/MensRights commenter
    if has_prior_comment(author, TARGET_SUB, WINDOW_START):
        return {"author": author, "status": "prior_mr"}

    # Step 3: prior event-subreddit comment anywhere in history (not just since
    # LOOKBACK_START), checked before downloading the history to save calls
    for sub in EVENT_SUBS:
        if has_prior_comment(author, sub, to_iso(t0)):
            return {"author": author, "status": "prior_event_sub"}

    # Step 4: use the saved history if it is readable, otherwise download it
    cache = OUT_DIR / "histories" / f"{author}.parquet"
    df = None
    if cache.exists():
        try:
            df = pd.read_parquet(cache)
        except Exception:
            df = None  # corrupt cache file, download again
    if df is None:
        df = user_history(author)
    if df.empty:
        return {"author": author, "status": "no_history"}
    df["created_utc"] = df["created_utc"].astype(int)
    df["is_event_sub"] = df["subreddit"].str.lower().isin(EVENT_SUBS)

    # Step 5: safety net on the downloaded history (matches the analysis script)
    if ((df["created_utc"] < t0) & df["is_event_sub"]).any():
        return {"author": author, "status": "prior_event_sub"}

    # Step 6
    post = df[(df["created_utc"] >= t0) & df["is_event_sub"]]
    event = int(len(post) > 0)
    t_end = int(post["created_utc"].min()) if event else obs_end_ts
    duration_days = (t_end - t0) / 86400
    if duration_days <= 0:
        return {"author": author, "status": "zero_duration"}

    # Step 7: save history atomically so a crash cannot leave a half-written file
    if not cache.exists():
        tmp = cache.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(cache)
    return {"author": author, "status": "kept", "t0": int(t0), "event": event,
            "duration_days": float(duration_days), "n_comments_total": int(len(df))}


def write_cohort(progress, candidate_authors):
    '''
    Build cohort.csv from the "kept" records in the progress log.
    '''
    cols = ["author", "t0", "event", "duration_days", "n_comments_total"]
    rows = [{c: progress[a][c] for c in cols}
            for a in candidate_authors
            if a in progress and progress[a]["status"] == "kept"]
    cohort = pd.DataFrame(rows, columns=cols)
    cohort.to_csv(OUT_DIR / "cohort.csv", index=False)
    return cohort


def build_cohort():
    '''
    Run the whole pipeline (steps 1-7 in the module docstring) and return
    the cohort as a DataFrame. Safe to call again after an interruption.
    '''
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "histories").mkdir(exist_ok=True)
    obs_end_ts = to_ts(OBS_END)

    # Step 1 (cached after the first run)
    candidates = get_candidates()
    print(f"{len(candidates)} distinct r/{TARGET_SUB} commenters in the window")
    if MAX_CANDIDATES and MAX_CANDIDATES < len(candidates):
        # Seeded random sample (not the first N, which would all be early-April users)
        keep = random.Random(42).sample(sorted(candidates), MAX_CANDIDATES)
        candidates = {a: candidates[a] for a in keep}

    progress = load_progress()
    todo = [(a, t0) for a, t0 in candidates.items()
            if progress.get(a, {}).get("status") not in TERMINAL]
    # Random order (seeded), so stopping early leaves a random sample, not just early-April users
    random.Random(42).shuffle(todo)
    # If find_migrators.py has been run, process known migrators first (stable sort)
    mig_path = OUT_DIR / "migrators.csv"
    if mig_path.exists():
        migrators = set(pd.read_csv(mig_path, keep_default_na=False)["author"])
        todo.sort(key=lambda x: x[0] not in migrators)
        print(f"{sum(a in migrators for a, _ in todo)} known migrators queued first")
    print(f"{len(candidates) - len(todo)} already done, {len(todo)} left to process")

    consecutive_failures = 0
    start = time.time()
    executor = ThreadPoolExecutor(max_workers=N_WORKERS)
    futures = {executor.submit(process_user, a, t0, obs_end_ts): a for a, t0 in todo}

    try:
        # Results are logged here in the main thread only, so progress.jsonl stays clean
        for i, future in enumerate(as_completed(futures), 1):
            author = futures[future]
            try:
                rec = future.result()
                consecutive_failures = 0
            except ApiError as exc:
                consecutive_failures += 1
                print(f"  FAILED {author}: {exc}")
                rec = {"author": author, "status": "failed", "error": str(exc)[:300]}
                log_progress(rec)
                progress[author] = rec
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print(f"Stopping: {consecutive_failures} failures in a row, the API is "
                          "probably down. Wait a bit and call build_cohort() again to resume.")
                    break
                continue

            log_progress(rec)
            progress[author] = rec

            if i % 25 == 0:
                counts = Counter(progress[a]["status"] for a in candidates if a in progress)
                mins = (time.time() - start) / 60
                print(f"  {i}/{len(todo)} this run ({mins:.0f} min)  {dict(counts)}")
                write_cohort(progress, candidates)
    except KeyboardInterrupt:
        print("Interrupted: finishing in-flight users, progress is saved.")
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    cohort = write_cohort(progress, candidates)
    counts = Counter(progress[a]["status"] for a in candidates if a in progress)
    n_events = int(cohort["event"].sum()) if len(cohort) else 0
    n_left = len(candidates) - sum(v for k, v in counts.items() if k in TERMINAL)
    print(f"Done for now. kept={len(cohort)}, events={n_events}, status counts={dict(counts)}")
    if n_left:
        print(f"{n_left} users not finished (failed or not reached): call build_cohort() again.")
    return cohort


#---- main ----#
if __name__ == "__main__":
    build_cohort()