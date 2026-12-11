import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve
)

# Consistent publication styling
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9
})

# ---------------------------------------------------------
# 1. LOAD DATA & DOCUMENT DATASET AUDIT (Task 1)
# ---------------------------------------------------------
OUT_DIR = "paper_figures_phase1"
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_LOGS_PATH = "KuaiRand-1K/data/log_standard_4_08_to_4_21_1k.csv"
TEST_LOGS_PATH  = "KuaiRand-1K/data/log_standard_4_22_to_5_08_1k.csv"
USERS_PATH      = "KuaiRand-1K/data/user_features_1k.csv"
VIDEOS_PATH     = "KuaiRand-1K/data/video_features_basic_1k.csv"

print("1. Loading KuaiRand-1K datasets...")
train_raw = pd.read_csv(TRAIN_LOGS_PATH, nrows=100000)
test_raw  = pd.read_csv(TEST_LOGS_PATH, nrows=50000)
users_df  = pd.read_csv(USERS_PATH)
videos_df = pd.read_csv(VIDEOS_PATH)

train_raw["split"] = "train"
test_raw["split"]  = "test"
combined = pd.concat([train_raw, test_raw], ignore_index=True)

raw_total = len(combined)
time_col = "time_ms" if "time_ms" in combined.columns else "hourmin"

# Remove exact duplicate interaction events if present
dedup_keys = ["user_id", "video_id", time_col] if time_col == "time_ms" else ["user_id", "video_id", "date", "hourmin"]
combined = combined.drop_duplicates(subset=dedup_keys).reset_index(drop=True)
duplicates_removed = raw_total - len(combined)

# Sort chronologically per user across the continuous train -> test timeline
sort_cols = ["user_id", "time_ms"] if "time_ms" in combined.columns else ["user_id", "date", "hourmin"]
combined = combined.sort_values(by=sort_cols).reset_index(drop=True)

# Target: 1 = Engaged (candidate video watch time >= 3000 ms), 0 = Rapid Swipe (< 3000 ms)
combined["prefetch_eligibility"] = (combined["play_time_ms"] >= 3000).astype(int)

# Leak-free behavioral features computed strictly from PAST interactions via shift(1)
grp = combined.groupby("user_id")
combined["prev_play_time_ms"] = grp["play_time_ms"].shift(1)
combined["rolling_avg_dwell_3"] = grp["play_time_ms"].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean()
)
combined["rolling_avg_dwell_5"] = grp["play_time_ms"].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean()
)
combined["rolling_engage_rate_3"] = grp["prefetch_eligibility"].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean()
)

# Drop cold-start first interaction per user where no prior swipe history exists
before_cold_drop = len(combined)
combined = combined.dropna(subset=["prev_play_time_ms"]).reset_index(drop=True)
cold_start_dropped = before_cold_drop - len(combined)

# Merge static user and video metadata
combined = pd.merge(combined, users_df, on="user_id", how="left")
combined = pd.merge(combined, videos_df, on="video_id", how="left")

train_df = combined[combined["split"] == "train"].reset_index(drop=True)
test_df  = combined[combined["split"] == "test"].reset_index(drop=True)

print("\n=== DATASET & FEATURE ALIGNMENT AUDIT (Task 1) ===")
print(f"Raw rows loaded (Train + Test): {raw_total:,}")
print(f"Exact duplicate rows removed:   {duplicates_removed:,}")
print(f"Cold-start first rows dropped:  {cold_start_dropped:,}")
print(f"Final Train rows (Apr 8-21):    {len(train_df):,} | Engaged rate: {train_df['prefetch_eligibility'].mean():.2%}")
print(f"Final Test rows  (Apr 22-May 8):{len(test_df):,} | Engaged rate: {test_df['prefetch_eligibility'].mean():.2%}")
print(f"Unique Train users: {train_df['user_id'].nunique():,} | Unique Test users: {test_df['user_id'].nunique():,}")

# ---------------------------------------------------------
# 2. FEATURE SELECTION & MODEL BENCHMARKING
# ---------------------------------------------------------
candidate_num = [
    "prev_play_time_ms", "rolling_avg_dwell_3", "rolling_avg_dwell_5",
    "rolling_engage_rate_3", "duration_ms", "video_duration",
    "follow_user_num", "fans_user_num", "friend_user_num", "register_days", "hourmin"
]
candidate_cat = ["user_active_degree", "video_type", "upload_type"]

num_features = [c for c in candidate_num if c in train_df.columns]
cat_features = [c for c in candidate_cat if c in train_df.columns]
all_features = num_features + cat_features

missing_counts = train_df[all_features].isna().sum()
missing_summary = missing_counts[missing_counts > 0].to_dict()
print(f"Train missing values (handled by imputer): {missing_summary if missing_summary else 'None'}")

X_train, y_train = train_df[all_features], train_df["prefetch_eligibility"]
X_test,  y_test  = test_df[all_features],  test_df["prefetch_eligibility"]

transformers = [
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_features)
]
if cat_features:
    transformers.append((
        "cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_features
    ))

preprocessor = ColumnTransformer(transformers=transformers)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=20, n_jobs=-1, random_state=42
    )
}

print("\n2. Training and benchmarking models...")
results = []
probas = {}
fitted_pipes = {}

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])

    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_prob = pipe.predict_proba(X_test)[:, 1]
    infer_ms_per_req = ((time.perf_counter() - t1) / len(X_test)) * 1000.0
    y_pred = (y_prob >= 0.50).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
        "Train(s)": train_time,
        "Infer(ms/req)": infer_ms_per_req,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    })
    probas[name] = y_prob
    fitted_pipes[name] = pipe

results_df = pd.DataFrame(results)
results_df.to_csv(f"{OUT_DIR}/model_benchmark_phase1.csv", index=False)

print("\n=== MODEL BENCHMARK TABLE (Threshold = 0.50) ===")
print(results_df.to_string(index=False, float_format="%.4f"))

# ---------------------------------------------------------
# 3. REFINED TRACE-DRIVEN PREFETCH SIMULATION (Task 2)
# ---------------------------------------------------------
# Fix: Ensure deep prefetch covers at least the 3.0s dead-zone survival threshold
# (bounded by video length dur_s and 15.0s cap) so ultra-short videos (<3.75s) do not
# artificially trigger shortfalls under the Naive upper-bound policy.
BITRATE_MB_PER_S = 1.5 / 8.0  # 1.5 Mbps = 0.1875 MB/s
dur_col = "duration_ms" if "duration_ms" in test_df.columns else "video_duration"
dur_s = (test_df[dur_col].fillna(15000).values / 1000.0).clip(3.0, 60.0)
actual_watch_s = (test_df["play_time_ms"].values / 1000.0).clip(0.0, 60.0)

deep_prefetch_s = np.minimum(dur_s, np.maximum(3.0, np.minimum(0.8 * dur_s, 15.0)))
min_prefetch_s  = np.full_like(dur_s, 1.5)

def simulate_policy(policy_name, trigger_deep_mask):
    downloaded_s = np.where(trigger_deep_mask, deep_prefetch_s, min_prefetch_s)
    consumed_s   = np.minimum(downloaded_s, actual_watch_s)
    wasted_s     = np.maximum(0.0, downloaded_s - actual_watch_s)

    total_dl_mb  = downloaded_s.sum() * BITRATE_MB_PER_S
    consumed_mb  = consumed_s.sum() * BITRATE_MB_PER_S
    wasted_mb    = wasted_s.sum() * BITRATE_MB_PER_S
    waste_ratio  = (wasted_mb / total_dl_mb) * 100.0

    # Prefetch-Shortfall Proxy: fraction of engaged sessions (y=1) with < 3.0s buffered
    engaged_mask = (y_test.values == 1)
    shortfalls = ((downloaded_s < 3.0) & engaged_mask).sum()
    shortfall_pct = (shortfalls / engaged_mask.sum()) * 100.0

    return {
        "Policy": policy_name,
        "Deep Trigger (%)": trigger_deep_mask.mean() * 100.0,
        "Total Prefetched (MB)": total_dl_mb,
        "Consumed Data (MB)": consumed_mb,
        "Wasted Data (MB)": wasted_mb,
        "Waste Ratio (%)": waste_ratio,
        "Prefetch-Shortfall Proxy (%)": shortfall_pct
    }

rf_prob = probas["Random Forest"]
sim_rows = [
    simulate_policy("Naive (Always Deep)", np.ones(len(y_test), dtype=bool)),
    simulate_policy("Conservative (Header Only)", np.zeros(len(y_test), dtype=bool)),
]
for theta in [0.50, 0.60, 0.70, 0.80]:
    sim_rows.append(simulate_policy(f"RF Gatekeeper (theta={theta:.2f})", rf_prob >= theta))

sim_df = pd.DataFrame(sim_rows)
sim_df.to_csv(f"{OUT_DIR}/simulation_results_phase1.csv", index=False)

print("\n=== SIMULATION RESULTS (Corrected Edge Case & Accounting, 1.5 Mbps) ===")
print(sim_df.to_string(index=False, float_format="%.2f"))

# ---------------------------------------------------------
# 4. CLEAN 300-DPI PUBLICATION FIGURES (Task 3)
# ---------------------------------------------------------
print("\n3. Generating corrected 300-DPI figures...")

# Figure 1: Precision-Recall Curve with true PR-AUC (Average Precision)
fig, ax = plt.subplots(figsize=(7.2, 4.8))
for name, y_prob in probas.items():
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    ax.plot(rec, prec, lw=2, label=f"{name} (PR-AUC = {pr_auc:.3f})")
ax.set_xlabel("Recall (Fraction of Engaged Sessions Protected)")
ax.set_ylabel("Precision (Deep-Prefetch Hit Rate)")
ax.set_title("Precision-Recall Curve on Out-of-Time KuaiRand-1K Test Set")
ax.set_xlim(0.0, 1.02)
ax.set_ylim(0.35, 1.02)
ax.legend(loc="lower left", frameon=True)
ax.grid(alpha=0.3)
fig.savefig(f"{OUT_DIR}/fig1_pr_curve.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 2: Wasted Bandwidth vs. Prefetch-Shortfall Proxy (No Legend Overlap)
fig, ax1 = plt.subplots(figsize=(8.8, 5.2))
x = np.arange(len(sim_df))
width = 0.36

bars1 = ax1.bar(x - width / 2, sim_df["Wasted Data (MB)"], width, label="Wasted Data (MB)", color="#d95f02")
ax1.set_ylabel("Wasted Bandwidth (MB)", color="#d95f02")
ax1.tick_params(axis="y", labelcolor="#d95f02")
ax1.set_ylim(0, sim_df["Wasted Data (MB)"].max() * 1.18)
ax1.set_xticks(x)
ax1.set_xticklabels(sim_df["Policy"], rotation=20, ha="right")

ax2 = ax1.twinx()
bars2 = ax2.bar(x + width / 2, sim_df["Prefetch-Shortfall Proxy (%)"], width, label="Prefetch-Shortfall Proxy (%)", color="#1b9e77")
ax2.set_ylabel("Prefetch-Shortfall Proxy (%)", color="#1b9e77")
ax2.tick_params(axis="y", labelcolor="#1b9e77")
ax2.set_ylim(0, 118)

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
ax1.set_title("Wasted Bandwidth vs. Prefetch-Shortfall Proxy Across Policies", pad=28)
fig.savefig(f"{OUT_DIR}/fig2_waste_vs_stall.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 3: Top 10 Random Forest Feature Importances (No Title Clipping)
rf_pipe = fitted_pipes["Random Forest"]
feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
feat_names = [f.replace("num__", "").replace("cat__", "") for f in feat_names]
importances = rf_pipe.named_steps["clf"].feature_importances_
top_n = min(10, len(importances))
top_idx = np.argsort(importances)[-top_n:]

fig, ax = plt.subplots(figsize=(7.8, 4.8))
ax.barh([feat_names[i] for i in top_idx], importances[top_idx], color="#386cb0")
ax.set_xlabel("Gini Importance (Mean Decrease in Impurity)")
ax.set_title("Top 10 Predictive Features for Dwell-Intent Classification (Random Forest)")
ax.grid(axis="x", alpha=0.3)
fig.savefig(f"{OUT_DIR}/fig3_feature_importance.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\nPhase 1 complete! Saved outputs to ./{OUT_DIR}/")