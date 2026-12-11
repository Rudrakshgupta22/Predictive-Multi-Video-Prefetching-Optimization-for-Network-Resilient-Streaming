### 1. What We Did in Phase 1 & What It Changed

Phase 1 focused on **fixing foundations, edge cases, metric accuracy, and figure layout** before adding heavier models or realistic network traces:

* **Continuous Timeline & Data Audit (Task 1):** Previously, rolling features were computed separately inside each split, which could drop early test interactions or lose user history across the train-to-test boundary. Phase 1 stitches the chronological train and test logs per user before applying `.shift(1)` (still strictly looking backward in time so zero future labels leak), removes exact duplicate events, drops cold-start first rows lacking history, and prints an explicit row-count audit.
* **Short-Video Edge Case & Honest Metric Naming (Task 2):** Deep prefetching previously used `min(0.8 * dur_s, 15.0)`, which gave videos shorter than `3.75 s` less than `3.0 s` of buffer and made the Naive baseline show a `3.42%` stall rate instead of `0.00%`. Phase 1 enforces at least the `3.0 s` dead-zone buffer (capped by video length and `15.0 s`), separates **Consumed Data (MB)** from **Wasted Data (MB)**, and renames the stall metric to **Prefetch-Shortfall Proxy (%)** until full playback/network simulation in Phase 3.
* **Figure & Metric Labelling Fixes (Task 3):** Figure 1 now reports **PR-AUC** (`average_precision_score`) on the Precision-Recall curve rather than ROC-AUC (while ROC-AUC stays in the benchmark table), Figure 2 moves the legend above the bars so it does not overlap the `theta = 0.80` bar, and Figure 3 uses `bbox_inches="tight"` so the title is not clipped.

---

### 2. Do You Need to Keep the First File?

**No—you do not need to keep the old script (`traintestds.py` / `casestudyml.py`) once `phase1_validated.py` runs and matches your needs.**

* You can **delete** the old script and old `paper_figures/` folder (or keep them in a temporary backup folder until you verify `phase1_validated.py` runs cleanly).
* In Git, you only care about keeping your **current working code** and **cleanest generated outputs**—old prototype scripts just create clutter.
* Note that in your initial `README.md`, the script was named `traintestds.py` while earlier it was called `casestudyml.py` and in Phase 1 `phase1_validated.py`. Pick **one** canonical filename (for example, `casestudyml.py` or `phase1_validated.py`) and make sure your `README.md` and run command match it.

---

### 3. Updated `README.md`

Below is an updated `README.md` aligned with the Phase 1 changes and file layout (`phase1_validated.py` and `paper_figures_phase1/`). *(Once you run `phase1_validated.py`, replace the `[Run phase1_validated.py to populate]` placeholders in the tables with your printed Phase 1 terminal values.)*

```markdown
# Predictive Multi-Video Prefetching: Optimization for Network-Resilient Short-Form Streaming

A lightweight, behavior-driven machine learning gatekeeper that predicts user dwell intent on short-form video feeds to dynamically regulate lookahead prefetching—reducing cellular/CDN bandwidth waste while protecting playback against sudden connectivity dead zones.

---

## Overview & Motivation

Short-form video platforms (e.g., Reels, Shorts, Kuaishou) face a direct trade-off between **Quality of Experience (QoE)** and **bandwidth efficiency**:
* **Sudden Dead-Zone Stalls:** When mobile users enter elevators, tunnels, or basements, playback freezes unless upcoming videos in the feed have already been cached during strong network windows.
* **Exit Overhead / Data Waste:** Aggressively preloading upcoming videos causes severe mobile data and CDN egress waste whenever users swipe away within seconds.

Traditional prefetching frameworks either rely on network-centric buffer off-period heuristics (e.g., Krishnamoorthi et al., *ACM MM '15*) or heavy Reinforcement Learning / adaptive bitrate controllers evaluated on small synthetic retention curves (e.g., Zuo et al., *ACM MM '22*). Instead, this repository implements a **lightweight edge ML gatekeeper** trained on real-world sequential user interaction logs from **KuaiRand-1K**:
* **Engaged Viewing ($P(\text{stay}) \ge \theta$, `play_time_ms >= 3000` ms):** Triggers **Deep Lookahead Prefetching** (up to 80% of the next video, capped at 15 s and at least 3.0 s up to video duration) to build a buffer capable of surviving sudden network drops.
* **Rapid Swiping ($P(\text{stay}) < \theta$, `play_time_ms < 3000` ms):** Restricts downloads to a **Minimal Startup Header** (1.5 s chunk) to preserve instant video start while preventing wasted bytes.

---

## Repository Structure

```text
├── phase1_validated.py             # Phase 1 leak-free ML pipeline, corrected simulation & 300-DPI plots
├── paper_figures_phase1/
│   ├── model_benchmark_phase1.csv    # Out-of-time classification metrics, PR-AUC & inference latency
│   ├── simulation_results_phase1.csv # Trace-driven bandwidth accounting & prefetch-shortfall proxy
│   ├── fig1_pr_curve.png             # Precision-Recall curves with PR-AUC across LR, DT & RF
│   ├── fig2_waste_vs_stall.png       # Wasted bandwidth (MB) vs. prefetch-shortfall proxy (%)
│   └── fig3_feature_importance.png   # Top 10 Gini feature importances (Random Forest)
├── .gitignore                        # Excludes raw KuaiRand-1K CSVs and local artifacts
└── README.md

```

---

## Methodology (Phase 1 Validated)

1. **Continuous Timeline & Out-of-Time Split:**
* Loads sequential standard interactions from `log_standard_4_08_to_4_21_1k.csv` (train window, April 8–21) and `log_standard_4_22_to_5_08_1k.csv` (out-of-time test window, April 22–May 8), deduplicates exact interaction records, and logs row counts at each filtering stage.


2. **Leak-Free Sequential Feature Engineering:**
* Sorts interactions chronologically per `user_id` across the stitched timeline and applies `.shift(1)` before rolling aggregations so features strictly reflect **past** behavior without future leakage:
* `prev_play_time_ms`, `rolling_avg_dwell_3`, `rolling_avg_dwell_5`, `rolling_engage_rate_3`
* User metadata (`user_active_degree`, `follow_user_num`, `fans_user_num`, `friend_user_num`, `register_days`)
* Video metadata (`duration_ms`, `video_duration`, `video_type`, `upload_type`, `hourmin`)


* Drops cold-start first interactions per user where no prior swipe history exists.


3. **Preprocessing & Models:**
* Uses `sklearn.compose.ColumnTransformer` inside a `Pipeline` (median imputation + `StandardScaler` for numeric features; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categoricals).
* Benchmarks **Logistic Regression**, **Decision Tree** (`max_depth=10`, `min_samples_leaf=50`), and **Random Forest** (`n_estimators=100`, `max_depth=12`, `min_samples_leaf=20`).



---

## Experimental Results (Phase 1)

Run `python phase1_validated.py` to generate and populate the latest tables in `paper_figures_phase1/`:

### 1. Out-of-Time Classification Benchmark (`Threshold = 0.50`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Inference Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |
| Decision Tree | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |
| **Random Forest (Proposed)** | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |

### 2. Trace-Driven Prefetch Simulation (`1.5 Mbps` Baseline Replay)

| Policy | Deep Trigger (%) | Total Prefetched (MB) | Consumed Data (MB) | Wasted Data (MB) | Waste Ratio (%) | Prefetch-Shortfall Proxy (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Naive (Always Deep) | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |
| Conservative (Header Only) | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |
| RF Gatekeeper ($\theta = 0.50$) | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |
| RF Gatekeeper ($\theta = 0.60$) | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |
| RF Gatekeeper ($\theta = 0.70$) | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |
| RF Gatekeeper ($\theta = 0.80$) | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` | `[Run script]` |

*(Note: Prefetch-Shortfall Proxy measures the share of engaged sessions with `< 3.0 s` buffered under a constant `1.5 Mbps` replay prior to variable 4G/5G trace simulation in Phase 3.)*

---

## Quickstart & Reproduction

Raw KuaiRand-1K files are excluded from version control due to size. To reproduce the experiments locally:

1. **Install dependencies:**
```bash
pip install numpy pandas scikit-learn matplotlib

```


2. **Download KuaiRand-1K:**
Obtain the official [KuaiRand-1K dataset](https://kuairand.com/) and extract it so the directory layout matches:
```text
KuaiRand-1K/data/
├── log_standard_4_08_to_4_21_1k.csv
├── log_standard_4_22_to_5_08_1k.csv
├── user_features_1k.csv
└── video_features_basic_1k.csv

```


3. **Run the Phase 1 pipeline:**
```bash
python phase1_validated.py

```


All benchmark tables and 300-DPI figures are saved automatically to `paper_figures_phase1/`.

---

## References & Baselines

1. **Zuo et al.** (2022). *Bandwidth-efficient Multi-video Prefetching for Short Video Streaming*. Proceedings of the 30th ACM International Conference on Multimedia (ACM MM '22).
2. **Krishnamoorthi et al.** (2015). *Bandwidth-aware Prefetching for Proactive Multi-video Preloading and Improved HAS Performance*. Proceedings of the 23rd ACM International Conference on Multimedia (ACM MM '15).
3. **Gao et al.** (2022). *KuaiRand: An Unbiased Sequential Recommendation Dataset with Random Exposures*.

---

## Author

**Rudraksh Gupta**

B.Tech in Computer Science & Engineering (AI & ML), Universal AI University

[GitHub](https://www.google.com/search?q=https://github.com/Rudrakshgupta22) | [LinkedIn](https://www.google.com/search?q=https://linkedin.com/in/rudraksh-gupta-188890380) | [Portfolio](https://portfolio-os-gilt.vercel.app)

```

```