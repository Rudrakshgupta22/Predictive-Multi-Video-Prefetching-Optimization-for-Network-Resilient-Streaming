import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless backend so saving plots never hangs VS Code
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
    roc_auc_score, confusion_matrix, precision_recall_curve
)

# ---------------------------------------------------------
# 1. PATHS & DATA LOADING (Out-of-Time Train / Test Split)
# ---------------------------------------------------------
OUT_DIR = "paper_figures"
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_LOGS_PATH = "KuaiRand-1K/data/log_standard_4_08_to_4_21_1k.csv"
TEST_LOGS_PATH  = "KuaiRand-1K/data/log_standard_4_22_to_5_08_1k.csv"
USERS_PATH      = "KuaiRand-1K/data/user_features_1k.csv"
VIDEOS_PATH     = "KuaiRand-1K/data/video_features_basic_1k.csv"

print("1. Loading KuaiRand-1K datasets...")
train_logs = pd.read_csv(TRAIN_LOGS_PATH, nrows=100000)
test_logs  = pd.read_csv(TEST_LOGS_PATH, nrows=50000)
users_df   = pd.read_csv(USERS_PATH)
videos_df  = pd.read_csv(VIDEOS_PATH)

# ---------------------------------------------------------
# 2. TARGET & LEAK-FREE SEQUENTIAL FEATURE ENGINEERING
# ---------------------------------------------------------
def prepare_dataset(logs, users, videos):
    df = logs.copy()

    # Sort chronologically per user
    if "time_ms" in df.columns:
        df = df.sort_values(by=["user_id", "time_ms"]).reset_index(drop=True)
    else:
        df = df.sort_values(by=["user_id", "date", "hourmin"]).reset_index(drop=True)

    # Binary Target: 1 = Engaged (play_time_ms >= 3000 ms), 0 = Rapid Swipe (< 3000 ms)
    df["prefetch_eligibility"] = (df["play_time_ms"] >= 3000).astype(int)

    # Leak-free temporal features using shift(1) (strictly PAST videos only)
    grp = df.groupby("user_id")
    df["prev_play_time_ms"] = grp["play_time_ms"].shift(1)
    df["rolling_avg_dwell_3"] = grp["play_time_ms"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )
    df["rolling_avg_dwell_5"] = grp["play_time_ms"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    )
    df["rolling_engage_rate_3"] = grp["prefetch_eligibility"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )

    # Drop first interaction per user where no prior swipe history exists
    df = df.dropna(subset=["prev_play_time_ms"]).reset_index(drop=True)

    # Merge user and video metadata
    df = pd.merge(df, users, on="user_id", how="left")
    df = pd.merge(df, videos, on="video_id", how="left")
    return df

print("2. Engineering leak-free rolling features & merging tables...")
train_df = prepare_dataset(train_logs, users_df, videos_df)
test_df  = prepare_dataset(test_logs, users_df, videos_df)

candidate_num = [
    "prev_play_time_ms", "rolling_avg_dwell_3", "rolling_avg_dwell_5",
    "rolling_engage_rate_3", "duration_ms", "video_duration",
    "follow_user_num", "fans_user_num", "friend_user_num", "register_days", "hourmin"
]
candidate_cat = ["user_active_degree", "video_type", "upload_type"]

num_features = [c for c in candidate_num if c in train_df.columns]
cat_features = [c for c in candidate_cat if c in train_df.columns]
all_features = num_features + cat_features

print(f"   Numeric features ({len(num_features)}): {num_features}")
print(f"   Categorical features ({len(cat_features)}): {cat_features}")

X_train, y_train = train_df[all_features], train_df["prefetch_eligibility"]
X_test,  y_test  = test_df[all_features],  test_df["prefetch_eligibility"]

print(f"\n   Train shape: {X_train.shape} | Positive rate (Dwell >= 3s): {y_train.mean():.2%}")
print(f"   Test  shape: {X_test.shape}  | Positive rate (Dwell >= 3s): {y_test.mean():.2%}")

# ---------------------------------------------------------
# 3. PREPROCESSING & MODEL BENCHMARKING
# ---------------------------------------------------------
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

print("\n3. Training and benchmarking models...")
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
    y_pred = (y_prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Train(s)": train_time,
        "Infer(ms/req)": infer_ms_per_req,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    })
    probas[name] = y_prob
    fitted_pipes[name] = pipe

results_df = pd.DataFrame(results)
results_df.to_csv(f"{OUT_DIR}/model_benchmark.csv", index=False)

print("\n=== MODEL BENCHMARK TABLE (Threshold = 0.50) ===")
print(results_df.to_string(index=False, float_format="%.4f"))

# ---------------------------------------------------------
# 4. TRACE-DRIVEN PREFETCH SIMULATION (Random Forest)
# ---------------------------------------------------------
# Modeling assumptions:
# - Bitrate: 1.5 Mbps (0.1875 MB/s)
# - Minimal Header (Class 0): prefetch 1.5s of next video
# - Deep Lookahead (Class 1): prefetch 80% of next video (capped at 15s)
# - Dead-Zone Event: sudden connectivity drop requires >= 3.0s buffered to avoid stall on engaged views
BITRATE_MB_PER_S = 1.5 / 8.0
dur_col = "duration_ms" if "duration_ms" in test_df.columns else "video_duration"
dur_s = (test_df[dur_col].fillna(15000).values / 1000.0).clip(3.0, 60.0)
actual_watch_s = (test_df["play_time_ms"].values / 1000.0).clip(0.0, 60.0)

deep_prefetch_s = np.minimum(0.8 * dur_s, 15.0)
min_prefetch_s = np.full_like(dur_s, 1.5)

def simulate_policy(policy_name, trigger_deep_mask):
    downloaded_s = np.where(trigger_deep_mask, deep_prefetch_s, min_prefetch_s)
    wasted_s = np.maximum(0.0, downloaded_s - actual_watch_s)

    total_dl_mb = downloaded_s.sum() * BITRATE_MB_PER_S
    wasted_mb = wasted_s.sum() * BITRATE_MB_PER_S
    waste_pct = (wasted_mb / total_dl_mb) * 100.0

    engaged_mask = (y_test.values == 1)
    stalls = ((downloaded_s < 3.0) & engaged_mask).sum()
    stall_rate_pct = (stalls / engaged_mask.sum()) * 100.0

    return {
        "Policy": policy_name,
        "Deep Prefetch (%)": trigger_deep_mask.mean() * 100.0,
        "Total Prefetched (MB)": total_dl_mb,
        "Wasted Data (MB)": wasted_mb,
        "Waste Ratio (%)": waste_pct,
        "Dead-Zone Stall Rate (%)": stall_rate_pct
    }

rf_prob = probas["Random Forest"]
sim_rows = [
    simulate_policy("Naive (Always Deep)", np.ones(len(y_test), dtype=bool)),
    simulate_policy("Conservative (Header Only)", np.zeros(len(y_test), dtype=bool)),
]
for theta in [0.50, 0.60, 0.70, 0.80]:
    sim_rows.append(simulate_policy(f"RF Gatekeeper (theta={theta:.2f})", rf_prob >= theta))

sim_df = pd.DataFrame(sim_rows)
sim_df.to_csv(f"{OUT_DIR}/simulation_results.csv", index=False)

print("\n=== TRACE-DRIVEN PREFETCH SIMULATION (Out-of-Time Test Set) ===")
print(sim_df.to_string(index=False, float_format="%.2f"))

# ---------------------------------------------------------
# 5. SAVE PUBLICATION-READY FIGURES (300 DPI)
# ---------------------------------------------------------
print("\n4. Generating 300 DPI figures...")

# Figure 1: Precision-Recall Curve
plt.figure(figsize=(7, 5))
for name, y_prob in probas.items():
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    plt.plot(rec, prec, lw=2, label=f"{name} (AUC={roc_auc_score(y_test, y_prob):.3f})")
plt.xlabel("Recall (Engaged Sessions Protected)")
plt.ylabel("Precision (Prefetch Efficiency)")
plt.title("Precision-Recall Curve on Out-of-Time KuaiRand-1K Test Set")
plt.legend(loc="lower left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig1_pr_curve.png", dpi=300)
plt.close()

# Figure 2: Wasted Data vs. Dead-Zone Stall Rate
fig, ax1 = plt.subplots(figsize=(8.5, 5))
x = np.arange(len(sim_df))
width = 0.38

ax1.bar(x - width / 2, sim_df["Wasted Data (MB)"], width, label="Wasted Data (MB)", color="#d95f02")
ax1.set_ylabel("Wasted Bandwidth (MB)", color="#d95f02")
ax1.set_xticks(x)
ax1.set_xticklabels(sim_df["Policy"], rotation=20, ha="right")

ax2 = ax1.twinx()
ax2.bar(x + width / 2, sim_df["Dead-Zone Stall Rate (%)"], width, label="Dead-Zone Stall Rate (%)", color="#1b9e77")
ax2.set_ylabel("Dead-Zone Stall Rate (%)", color="#1b9e77")
ax2.set_ylim(0, 110)

plt.title("Bandwidth Waste vs. Dead-Zone Stall Resilience Across Policies")
fig.legend(loc="upper right", bbox_to_anchor=(0.90, 0.88))
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig2_waste_vs_stall.png", dpi=300)
plt.close()

# Figure 3: Top 10 Random Forest Feature Importances
rf_pipe = fitted_pipes["Random Forest"]
feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
feat_names = [f.replace("num__", "").replace("cat__", "") for f in feat_names]
importances = rf_pipe.named_steps["clf"].feature_importances_
top_n = min(10, len(importances))
top_idx = np.argsort(importances)[-top_n:]

plt.figure(figsize=(7.5, 5))
plt.barh([feat_names[i] for i in top_idx], importances[top_idx], color="#386cb0")
plt.xlabel("Gini Feature Importance")
plt.title("Top 10 Predictive Features for Dwell-Intent Classification (Random Forest)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig3_feature_importance.png", dpi=300)
plt.close()

print(f"\nDone! Saved 3 figures and 2 CSV tables in ./{OUT_DIR}/")