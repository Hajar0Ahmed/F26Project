"""
Fit the survival models and make the paper's figures for migration from
r/MensRights to r/AznIdentity, using the cohort made by build_cohort.py.

Steps:
  1. Load the real cohort and comment histories, and recompute the event
  2. Apply the 14-day landmark and split users into train/test
  3. Build features (VADER sentiment, activity, LDA topics fit on train)
  4. Scale on train, choose each Cox penalizer by cross-validation on train
  5. Compare feature groups on test, report hazard ratios and the PH check
  6. Save figures and tables

Requires: pip install pandas pyarrow matplotlib scikit-learn lifelines vaderSentiment
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

#---- configuration ----#
DATA_DIR = Path("cohort_out_aznidentity")   # must match build_cohort's OUT_DIR
FIG_DIR = Path("figures")
EVENT_SUB = "aznidentity"
TARGET_SUB = "mensrights"
OBS_END = pd.Timestamp("2025-04-01", tz="UTC").timestamp()
LANDMARK_DAYS = 14
N_TOPICS = 6
PENALIZERS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
TARGET_COLS = ["duration_lm", "event"]


#---- helper functions ----#
def load_data():
    '''
    Load the cohort and histories. The event and duration are recomputed from
    the histories, so rows saved under an older event definition cannot slip in.
    '''
    if not (DATA_DIR / "cohort.csv").exists():
        raise FileNotFoundError(f"No cohort.csv in {DATA_DIR}. Run build_cohort.py first.")
    cohort = pd.read_csv(DATA_DIR / "cohort.csv", keep_default_na=False)
    comments = pd.concat(
        [pd.read_parquet(DATA_DIR / "histories" / f"{a}.parquet") for a in cohort["author"]],
        ignore_index=True,
    )
    comments = comments.merge(cohort[["author", "t0"]], on="author")
    comments["created_utc"] = comments["created_utc"].astype(int)
    comments["days_since_t0"] = (comments["created_utc"] - comments["t0"]) / 86400
    comments["is_event_sub"] = comments["subreddit"].str.lower() == EVENT_SUB

    # Drop anyone who used the event subreddit before t0
    exposed = comments.loc[comments["is_event_sub"] & (comments["days_since_t0"] < 0), "author"]
    new = cohort[~cohort["author"].isin(exposed)].copy()

    # Recompute the event and the follow-up time
    after = comments[comments["is_event_sub"] & (comments["days_since_t0"] >= 0)]
    first_event = new["author"].map(after.groupby("author")["created_utc"].min())
    new["event"] = first_event.notna().astype(int)
    new["duration_days"] = (first_event.fillna(OBS_END) - new["t0"]) / 86400
    new = new[new["duration_days"] > 0]

    changed = new["event"] != cohort.loc[new.index, "event"]
    print(f"Cohort: {len(new)} users, {new['event'].sum()} migrated")
    print(f"Dropped {len(cohort) - len(new)}; event flag changed for {changed.sum()}")
    return new, comments[comments["author"].isin(new["author"])]


def save_fig(fig, filename):
    '''
    Save a figure into FIG_DIR and close it.
    '''
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def cindex(model, data, cols):
    '''
    Harrell's C-index (a higher hazard should mean earlier migration).
    '''
    risk = model.predict_partial_hazard(data[cols].reset_index(drop=True))
    return concordance_index(data["duration_lm"].values, -risk.values, data["event"].values)


def fit_cox(data, cols, penalizer):
    '''
    Fit a ridge-penalized Cox model.
    '''
    return CoxPHFitter(penalizer=penalizer).fit(
        data[cols + TARGET_COLS], duration_col="duration_lm", event_col="event")


def choose_penalizer(train_df, cols):
    '''
    Return the penalizer with the best mean 5-fold C-index on train, and that score.
    '''
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for pen in PENALIZERS:
        fold_scores = []
        for tr_i, va_i in skf.split(train_df, train_df["event"]):
            model = fit_cox(train_df.iloc[tr_i], cols, pen)
            fold_scores.append(cindex(model, train_df.iloc[va_i], cols))
        scores[pen] = np.mean(fold_scores)
    best = max(scores, key=scores.get)
    return best, scores[best]


def bootstrap_ci(model, test_df, cols, n_boot=1000):
    '''
    95% bootstrap interval for the test C-index.
    '''
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(n_boot):
        sample = test_df.iloc[rng.integers(0, len(test_df), len(test_df))]
        if sample["event"].sum() > 0:
            boots.append(cindex(model, sample, cols))
    return np.percentile(boots, [2.5, 97.5])


#---- 1. load data ----#
FIG_DIR.mkdir(exist_ok=True)
cohort, comments = load_data()

#---- 2. landmark and train/test split ----#
lm = cohort[cohort["duration_days"] > LANDMARK_DAYS].copy()
lm["duration_lm"] = lm["duration_days"] - LANDMARK_DAYS
print(f"After landmark: {len(lm)} users, {lm['event'].sum()} events")

# Comments inside the feature window, without removed or deleted text
win = comments[
    comments["author"].isin(lm["author"])
    & (comments["days_since_t0"] >= 0)
    & (comments["days_since_t0"] < LANDMARK_DAYS)
    & (~comments["is_event_sub"])
    & comments["body"].notna()
    & (~comments["body"].isin(["[removed]", "[deleted]"]))
].copy()

# Only users with usable text can be modeled, so filter before splitting
n_before = len(lm)
lm = lm[lm["author"].isin(win["author"])].copy()
print(f"Dropped {n_before - len(lm)} users with no usable comments")

train_users, _ = train_test_split(
    lm["author"], test_size=0.25, stratify=lm["event"], random_state=42)
lm["split"] = np.where(lm["author"].isin(train_users), "train", "test")
win["split"] = np.where(win["author"].isin(train_users), "train", "test")

#---- 3a. sentiment features ----#
analyzer = SentimentIntensityAnalyzer()
win["compound"] = win["body"].map(lambda t: analyzer.polarity_scores(t)["compound"])
sent = win.groupby("author").agg(
    sent_mean=("compound", "mean"),
    sent_std=("compound", "std"),
    sent_neg_share=("compound", lambda s: (s <= -0.05).mean()),
    n_win=("compound", "size"),
)
sent["sent_std"] = sent["sent_std"].fillna(0)
sent["log_n_comments"] = np.log1p(sent["n_win"])

#---- 3b. activity features ----#
prior = comments[comments["days_since_t0"] < 0]
prior = prior.groupby("author").agg(n_prior=("id", "size"), n_subs=("subreddit", "nunique"))
win["is_mr"] = win["subreddit"].str.lower() == TARGET_SUB
activity = win.groupby("author")["is_mr"].mean().rename("mr_share_win").to_frame().join(prior)
activity = activity.fillna(0)
activity["log_n_prior_comments"] = np.log1p(activity["n_prior"])
activity["log_n_prior_subs"] = np.log1p(activity["n_subs"])
activity = activity.drop(columns=["n_prior", "n_subs"])

#---- 3c. topic features (LDA fit on train only) ----#
is_train = win["split"] == "train"
vec = CountVectorizer(max_features=500, stop_words="english")
X_train = vec.fit_transform(win.loc[is_train, "body"])
X_all = vec.transform(win["body"])
lda = LatentDirichletAllocation(n_components=N_TOPICS, max_iter=30, random_state=42).fit(X_train)

# Print the top words so the topics can be labeled in the paper
vocab = vec.get_feature_names_out()
topic_cols = [f"topic_{k}" for k in range(1, N_TOPICS + 1)]
for name, weights in zip(topic_cols, lda.components_):
    print(name, ", ".join(vocab[np.argsort(weights)[::-1][:10]]))
topics = pd.DataFrame(lda.transform(X_all), columns=topic_cols, index=win["author"])
topics = topics.groupby(level=0).mean()

#---- 4. assemble and scale ----#
df = (lm.set_index("author")[["duration_lm", "event", "split"]]
        .join(sent.drop(columns="n_win")).join(activity).join(topics))

# Topic shares sum to 1, so drop the least common one as the reference
reference = df.loc[df["split"] == "train", topic_cols].mean().idxmin()
topic_cols = [c for c in topic_cols if c != reference]
print("Reference topic (dropped):", reference)

language_cols = ["sent_mean", "sent_std", "sent_neg_share"]
activity_cols = ["log_n_comments", "mr_share_win", "log_n_prior_comments", "log_n_prior_subs"]
groups = {
    "Sentiment": language_cols,
    "Activity": activity_cols,
    "Topics": topic_cols,
    "All": language_cols + activity_cols + topic_cols,
}
scaler = StandardScaler().fit(df.loc[df["split"] == "train", groups["All"]])
df[groups["All"]] = scaler.transform(df[groups["All"]])
train_df = df[df["split"] == "train"]
test_df = df[df["split"] == "test"]
print(f"Train events: {train_df['event'].sum()}, test events: {test_df['event'].sum()}")

#---- 5. models ----#
rows, models = [], {}
for name, cols in groups.items():
    pen, cv_score = choose_penalizer(train_df, cols)
    models[name] = fit_cox(train_df, cols, pen)
    low, high = bootstrap_ci(models[name], test_df, cols)
    rows.append({"group": name, "penalizer": pen, "cv": cv_score,
                 "test": cindex(models[name], test_df, cols), "ci_low": low, "ci_high": high})
results = pd.DataFrame(rows)
print(results.round(3).to_string(index=False))
results.to_csv(FIG_DIR / "model_comparison.csv", index=False)

# Hazard ratios per 1 SD, with intervals and p-values
final = models["All"]
hr = final.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
print(hr.sort_values("exp(coef)", ascending=False).round(3))
hr.to_csv(FIG_DIR / "hazard_ratios.csv")

# Proportional hazards test
ph = proportional_hazard_test(final, train_df[groups["All"] + TARGET_COLS], time_transform="rank")
print(ph.summary.round(3))

#---- 6. figures (names match the LaTeX file) ----#
fig, ax = plt.subplots(figsize=(8, 4.5))
KaplanMeierFitter().fit(cohort["duration_days"], cohort["event"]).plot_survival_function(ax=ax)
ax.axvline(LANDMARK_DAYS, color="darkorange", linestyle="--")
ax.set_xlabel("Days since first r/MensRights comment in window")
ax.set_ylabel("P(not yet commented in r/AznIdentity)")
save_fig(fig, "km_curve.png")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(sent["n_win"], bins=40)
ax.set_yscale("log")
ax.set_xlabel("Comments in first 14 days")
ax.set_ylabel("Users (log scale)")
save_fig(fig, "comment_counts.png")

neg = lm.set_index("author")[["event"]].join(sent["sent_neg_share"])
print("Median negative share by event:\n", neg.groupby("event")["sent_neg_share"].median())
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.boxplot([neg.loc[neg["event"] == k, "sent_neg_share"] for k in (0, 1)])
ax.set_xticks([1, 2], ["Did not migrate", "Migrated"])
ax.set_ylabel("Share of negative comments")
save_fig(fig, "neg_share.png")

fig, ax = plt.subplots(figsize=(8, 7))
image = ax.imshow(train_df[groups["All"]].corr(), cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(groups["All"])), groups["All"], rotation=45, ha="right")
ax.set_yticks(range(len(groups["All"])), groups["All"])
fig.colorbar(image, ax=ax, label="Pearson r")
save_fig(fig, "corr_matrix.png")

fig, ax = plt.subplots(figsize=(8, 5))
final.plot(ax=ax, hazard_ratios=True)
ax.set_xlabel("Hazard ratio per 1 SD (95% CI)")
save_fig(fig, "hazard_ratios.png")

fig, ax = plt.subplots(figsize=(8, 4.5))
errors = [results["test"] - results["ci_low"], results["ci_high"] - results["test"]]
ax.bar(results["group"], results["test"], yerr=errors, capsize=5)
ax.axhline(0.5, color="darkorange", linestyle="--")
ax.set_ylabel("Test C-index (95% CI)")
save_fig(fig, "predictive_power.png")