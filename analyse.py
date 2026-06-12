"""
Steam Reviews — Data Analysis
Thendo Mbedzi 

This script does the full analysis:
  1. Data loading & cleaning
  2. Exploratory data analysis (EDA)
  3. Statistical tests
  4. NLP sentiment classification model (TF-IDF + Logistic Regression)
  5. Exports analysis_results.json for the dashboard to read
"""

import pandas as pd
import numpy as np
import json
import re
import warnings
from collections import Counter
from scipy import stats

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, accuracy_score
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

CSV_PATH = "steam_reviews.csv"
OUT_PATH = "analysis_results.json"

# ------------------------------------------------------------------------------
# 1. LOAD & CLEAN
# ------------------------------------------------------------------------------
print("=" * 60)
print("STEAM REVIEWS ANALYSIS — Thendo Mbedzi")
print("=" * 60)

df = pd.read_csv(CSV_PATH)
print(f"\n[1] Raw data shape: {df.shape}")
print(f"    Columns: {list(df.columns)}")

# Parse types
df["date_posted"]           = pd.to_datetime(df["date_posted"], errors="coerce")
df["hour_played"]           = pd.to_numeric(df["hour_played"], errors="coerce")
df["helpful"]               = pd.to_numeric(df["helpful"], errors="coerce").fillna(0).astype(int)
df["funny"]                 = pd.to_numeric(df["funny"], errors="coerce").fillna(0).astype(int)
df["is_early_access_review"] = df["is_early_access_review"].astype(str).str.strip()
df["recommendation"]        = df["recommendation"].str.strip()

# Binary label
df["label"] = (df["recommendation"] == "Recommended").astype(int)

# Drop rows with no review text or no recommendation
df = df.dropna(subset=["review", "recommendation"])
df["review"] = df["review"].astype(str)

print(f"    After cleaning: {df.shape[0]} rows")
print(f"    Date range: {df['date_posted'].min().date()} → {df['date_posted'].max().date()}")
print(f"    Games: {df['title'].nunique()}")
print(f"    Missing hours: {df['hour_played'].isna().sum()}")

# ------------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA) 
# ------------------------------------------------------------------------------
print("\n" + "=" * 60)
print("[2] EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Overall recommendation split
rec_counts = df["recommendation"].value_counts()
rec_pct    = df["recommendation"].value_counts(normalize=True) * 100
print(f"\n  Recommendation split:")
for k in rec_counts.index:
    print(f"    {k}: {rec_counts[k]:,}  ({rec_pct[k]:.1f}%)")

# Hours played summary
print(f"\n  Hours played summary:")
print(f"    Mean:   {df['hour_played'].mean():.1f}h")
print(f"    Median: {df['hour_played'].median():.1f}h")
print(f"    Std:    {df['hour_played'].std():.1f}h")
print(f"    90th pct: {df['hour_played'].quantile(0.9):.0f}h")

rec_hours  = df.loc[df["label"]==1, "hour_played"].dropna()
nrec_hours = df.loc[df["label"]==0, "hour_played"].dropna()
print(f"\n  Avg hours — Recommended: {rec_hours.mean():.1f}h  |  Not Recommended: {nrec_hours.mean():.1f}h")

# Mann-Whitney U test (hours don't follow normal dist)
stat, pval = stats.mannwhitneyu(rec_hours, nrec_hours, alternative="two-sided")
print(f"  Mann-Whitney U test (hours recommended vs non-recommended): U={stat:.0f}, p={pval:.4f}")
print(f"  → {'Significant difference' if pval < 0.05 else 'No significant difference'} at α=0.05")

# Per-game stats
game_stats = df.groupby("title").agg(
    total        = ("label", "count"),
    recommended  = ("label", "sum"),
    avg_hours    = ("hour_played", "mean"),
    median_hours = ("hour_played", "median"),
    avg_helpful  = ("helpful", "mean")
).reset_index()
game_stats["approval_pct"] = (game_stats["recommended"] / game_stats["total"] * 100).round(1)
game_stats["avg_hours"]    = game_stats["avg_hours"].round(1)
game_stats["median_hours"] = game_stats["median_hours"].round(1)
game_stats["avg_helpful"]  = game_stats["avg_helpful"].round(2)
game_stats = game_stats.sort_values("approval_pct", ascending=False)

print(f"\n  Per-game approval rates:")
for _, r in game_stats.iterrows():
    print(f"    {r['title'][:30]:<32} {r['approval_pct']:>6.1f}%  ({r['total']} reviews, {r['avg_hours']:.0f}h avg)")

# Review length
df["review_len"] = df["review"].apply(lambda x: len(x.split()))
print(f"\n  Review length (words):")
print(f"    Mean: {df['review_len'].mean():.1f}  |  Median: {df['review_len'].median():.0f}  |  Max: {df['review_len'].max()}")

# Helpful votes
rec_helpful  = df.loc[df["label"]==1, "helpful"].mean()
nrec_helpful = df.loc[df["label"]==0, "helpful"].mean()
print(f"\n  Avg helpful votes — Recommended: {rec_helpful:.2f}  |  Not Recommended: {nrec_helpful:.2f}")
print(f"  Ratio: {rec_helpful/nrec_helpful:.1f}× more helpful votes for positive reviews")

# Early access
ea    = df[df["is_early_access_review"] == "True"]
nonea = df[df["is_early_access_review"] == "False"]
ea_pct    = ea["label"].mean() * 100
nonea_pct = nonea["label"].mean() * 100
print(f"\n  Early access recommendation rate:  {ea_pct:.1f}%  (n={len(ea):,})")
print(f"  Standard release rate:  {nonea_pct:.1f}%  (n={len(nonea):,})")

# Chi-squared test: early access vs recommendation
ct = pd.crosstab(df["is_early_access_review"], df["recommendation"])
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
print(f"  Chi-squared test (early access vs recommendation): χ²={chi2:.2f}, p={p_chi:.4f}")
print(f"  → {'Significant association' if p_chi < 0.05 else 'No significant association'}")

# Monthly volume
df["year_month"] = df["date_posted"].dt.to_period("M").astype(str)
monthly = df[df["year_month"] >= "2015-01"].groupby("year_month").size().reset_index(name="count")
peak_row = monthly.loc[monthly["count"].idxmax()]
print(f"\n  Peak review month: {peak_row['year_month']}  ({peak_row['count']} reviews)")
print(f"  Monthly average (2015-2019): {monthly['count'].mean():.0f}")

# Hours buckets
buckets = [
    ("0–10h",     0,   10),
    ("10–50h",    10,  50),
    ("50–200h",   50,  200),
    ("200–500h",  200, 500),
    ("500h+",     500, 9999)
]
print(f"\n  Hours bucket analysis:")
hours_bucket_data = []
for label, lo, hi in buckets:
    sub = df[(df["hour_played"] >= lo) & (df["hour_played"] < hi)]
    rec_r = sub["label"].mean() * 100 if len(sub) else 0
    hours_bucket_data.append({
        "label":    label,
        "count":    len(sub),
        "rec_rate": round(rec_r, 1)
    })
    print(f"    {label:<12} {len(sub):>5} reviews  |  {rec_r:.1f}% recommended")

# ------------------------------------------------------------------------------
# 3. NLP MODEL — TF-IDF + Logistic Regression
# ------------------------------------------------------------------------------
print("\n" + "=" * 60)
print("[3] NLP RECOMMENDATION CLASSIFIER")
print("=" * 60)

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_review"] = df["review"].apply(clean_text)

X = df["clean_review"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"  Class balance (train) — recommended: {y_train.mean()*100:.1f}%  Not-recommended: {(1-y_train.mean())*100:.1f}%")

# Pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=3
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        C=1.0,
        class_weight="balanced",
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)
y_pred      = pipeline.predict(X_test)
y_prob      = pipeline.predict_proba(X_test)[:, 1]
roc_auc     = roc_auc_score(y_test, y_prob)
accuracy    = accuracy_score(y_test, y_pred)
report      = classification_report(y_test, y_pred, output_dict=True)
cm          = confusion_matrix(y_test, y_pred)

print(f"\n  ROC-AUC:  {roc_auc:.4f}")
print(f"  Accuracy: {accuracy:.4f}")
print(f"\n  Classification report:")
print(classification_report(y_test, y_pred, target_names=["Not Recommended","Recommended"]))

print(f"  Confusion matrix:")
print(f"    [[TN={cm[0][0]}  FP={cm[0][1]}]")
print(f"     [FN={cm[1][0]}  TP={cm[1][1]}]]")

# Cross-validation
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="roc_auc")
print(f"\n  5-fold cross-val ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Top feature weights
tfidf   = pipeline.named_steps["tfidf"]
clf     = pipeline.named_steps["clf"]
feature_names = tfidf.get_feature_names_out()
coefs         = clf.coef_[0]
top_pos_idx = np.argsort(coefs)[-20:][::-1]
top_neg_idx = np.argsort(coefs)[:20]

top_pos_words = [{"word": feature_names[i], "weight": round(float(coefs[i]), 4)} for i in top_pos_idx]
top_neg_words = [{"word": feature_names[i], "weight": round(float(coefs[i]), 4)} for i in top_neg_idx]

print(f"\n  Top 20 words → RECOMMEND:")
print("  " + ", ".join([w["word"] for w in top_pos_words]))
print(f"\n  Top 20 words → NOT RECOMMEND:")
print("  " + ", ".join([w["word"] for w in top_neg_words]))

# ------------------------------------------------------------------------------
# 4. EXPORT JSON FOR DASHBOARD
# ------------------------------------------------------------------------------
print("\n" + "=" * 60)
print("[4] EXPORTING analysis_results.json")
print("=" * 60)

# Monthly timeline
monthly_list = monthly.to_dict(orient="records")

# Per-game list
game_list = []
for _, r in game_stats.iterrows():
    game_list.append({
        "title":        r["title"],
        "total":        int(r["total"]),
        "recommended":  int(r["recommended"]),
        "approval_pct": float(r["approval_pct"]),
        "avg_hours":    float(r["avg_hours"]) if not np.isnan(r["avg_hours"]) else 0,
        "median_hours": float(r["median_hours"]) if not np.isnan(r["median_hours"]) else 0,
        "avg_helpful":  float(r["avg_helpful"])
    })

results = {
    "meta": {
        "total_reviews":   int(df.shape[0]),
        "total_games":     int(df["title"].nunique()),
        "date_min":        str(df["date_posted"].min().date()),
        "date_max":        str(df["date_posted"].max().date()),
    },
    "overall": {
        "recommended":     int(rec_counts.get("Recommended", 0)),
        "not_recommended": int(rec_counts.get("Not Recommended", 0)),
        "rec_pct":         round(float(rec_pct.get("Recommended", 0)), 1),
        "mean_hours":      round(float(df["hour_played"].mean()), 1),
        "median_hours":    round(float(df["hour_played"].median()), 1),
        "avg_helpful_rec": round(float(rec_helpful), 2),
        "avg_helpful_nrec":round(float(nrec_helpful), 2),
        "helpful_ratio":   round(float(rec_helpful / nrec_helpful), 1),
    },
    "stats_tests": {
        "mannwhitney_hours": {
            "U": round(float(stat), 0),
            "p": round(float(pval), 4),
            "significant": bool(pval < 0.05)
        },
        "chi2_early_access": {
            "chi2": round(float(chi2), 2),
            "p":    round(float(p_chi), 4),
            "significant": bool(p_chi < 0.05)
        }
    },
    "early_access": {
        "ea_count":    int(len(ea)),
        "ea_rec_pct":  round(float(ea_pct), 1),
        "nonea_count": int(len(nonea)),
        "nonea_rec_pct": round(float(nonea_pct), 1),
        "diff_pp":     round(float(ea_pct - nonea_pct), 1)
    },
    "hours_buckets": hours_bucket_data,
    "monthly_volume": monthly_list,
    "games": game_list,
    "model": {
        "roc_auc":   round(float(roc_auc), 4),
        "accuracy":  round(float(accuracy), 4),
        "precision_rec":  round(float(report["1"]["precision"]), 4),
        "recall_rec":     round(float(report["1"]["recall"]), 4),
        "f1_rec":         round(float(report["1"]["f1-score"]), 4),
        "precision_nrec": round(float(report["0"]["precision"]), 4),
        "recall_nrec":    round(float(report["0"]["recall"]), 4),
        "f1_nrec":        round(float(report["0"]["f1-score"]), 4),
        "cv_roc_mean":    round(float(cv_scores.mean()), 4),
        "cv_roc_std":     round(float(cv_scores.std()), 4),
        "train_size":     int(len(X_train)),
        "test_size":      int(len(X_test)),
        "confusion_matrix": cm.tolist(),
        "top_pos_words":  top_pos_words,
        "top_neg_words":  top_neg_words,
    },
    "review_length": {
        "mean":   round(float(df["review_len"].mean()), 1),
        "median": int(df["review_len"].median()),
        "max":    int(df["review_len"].max())
    }
}

with open(OUT_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n  Saved to {OUT_PATH}")
print(f"\n  Summary:")
print(f"    Total reviews:    {results['meta']['total_reviews']:,}")
print(f"    Recommendation:   {results['overall']['rec_pct']}%")
print(f"    Model ROC-AUC:    {results['model']['roc_auc']}")
print(f"    CV ROC-AUC:       {results['model']['cv_roc_mean']} ± {results['model']['cv_roc_std']}")
print(f"\nDone. Open the dashboard.")
print("=" * 60)