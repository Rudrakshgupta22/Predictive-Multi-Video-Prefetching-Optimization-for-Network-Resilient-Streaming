```markdown
# Predictive Multi-Video Prefetching: Optimization for Network-Resilient Short-Form Streaming

A lightweight, behavior-driven machine learning gatekeeper that predicts user dwell intent on short-form video feeds to dynamically regulate lookahead prefetching—reducing cellular/CDN bandwidth waste while protecting playback against sudden connectivity dead zones.

---

## Overview & Motivation

Short-form video platforms (e.g., Reels, Shorts, Kuaishou) face a direct trade-off between **Quality of Experience (QoE)** and **bandwidth efficiency**:
* **Sudden Dead-Zone Stalls:** When mobile users enter elevators, tunnels, or basements, playback freezes unless upcoming videos in the feed have already been cached during strong network windows.
* **Exit Overhead / Data Waste:** Aggressively preloading upcoming videos causes severe mobile data and CDN egress waste whenever users swipe away within seconds.

Traditional prefetching frameworks either rely on network-centric buffer off-period heuristics (e.g., Krishnamoorthi et al., *ACM MM '15*) or heavy Reinforcement Learning / adaptive bitrate controllers evaluated on small synthetic retention curves (e.g., Zuo et al., *ACM MM '22*). Instead, this repository implements a **lightweight edge ML gatekeeper** trained on real-world sequential user interaction logs from **KuaiRand-1K**:
* **Engaged Viewing ($P(\text{stay}) \ge \theta$, `play_time_ms >= 3000` ms):** Triggers **Deep Lookahead Prefetching** (up to 80% of the next video, capped at 15 s) to build a buffer capable of surviving sudden network drops.
* **Rapid Swiping ($P(\text{stay}) < \theta$, `play_time_ms < 3000` ms):** Restricts downloads to a **Minimal Startup Header** (1.5 s chunk) to preserve instant video start while preventing wasted bytes.

---

## Repository Structure

```text
├── traintestds.py                  # End-to-end leak-free ML pipeline, simulation & plot generator
├── paper_figures/
│   ├── model_benchmark.csv         # Out-of-time classification metrics & inference latency
│   ├── simulation_results.csv      # Trace-driven bandwidth waste vs. stall rate results
│   ├── fig1_pr_curve.png           # Precision-Recall curves across LR, Decision Tree & RF
│   ├── fig2_waste_vs_stall.png     # Wasted bandwidth (MB) vs. dead-zone stall rate (%)
│   └── fig3_feature_importance.png # Top 10 Gini feature importances (Random Forest)
├── .gitignore                      # Excludes raw KuaiRand-1K CSVs and local artifacts
└── README.md

```

---

## Methodology

1. **Out-of-Time Temporal Split:**
* **Train:** 100,000 sequential standard interactions from April 8–21 (`log_standard_4_08_to_4_21_1k.csv`).
* **Test:** 50,000 unseen future interactions from April 22–May 8 (`log_standard_4_22_to_5_08_1k.csv`), yielding `49,993` valid post-history test sessions (`43.08%` engaged, `56.92%` rapid swipes).


2. **Leak-Free Sequential Feature Engineering:**
* Interactions are sorted chronologically per `user_id` and shifted by one step (`.shift(1)`) before rolling aggregations so models strictly observe **past** viewing momentum:
* `prev_play_time_ms`, `rolling_avg_dwell_3`, `rolling_avg_dwell_5`, `rolling_engage_rate_3`
* User metadata (`user_active_degree`, `follow_user_num`, `fans_user_num`, `friend_user_num`, `register_days`)
* Video metadata (`duration_ms`, `video_duration`, `video_type`, `upload_type`, `hourmin`)




3. **Preprocessing & Models:**
* Implemented via `sklearn.compose.ColumnTransformer` (median imputation + `StandardScaler` for numeric features; most-frequent imputation + `OneHotEncoder` for categoricals).
* Benchmarked **Logistic Regression**, **Decision Tree**, and **Random Forest** (`n_estimators=100`, `max_depth=12`).



---

## Experimental Results

### 1. Out-of-Time Classification Benchmark (`Threshold = 0.50`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Inference Latency |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 72.41% | 67.54% | 69.23% | 0.6837 | 0.7848 | 0.0009 ms/req |
| Decision Tree | 71.95% | 65.62% | 73.27% | 0.6924 | 0.7979 | 0.0011 ms/req |
| **Random Forest (Proposed)** | **72.97%** | 65.09% | **80.38%** | **0.7193** | **0.8092** | **0.0018 ms/req** |

* **Edge Feasibility:** Random Forest runs in **~1.8 microseconds per request** on CPU, making on-device execution practical without the compute or battery overhead of neural/RL policies.
* **Key Drivers:** The top four predictors by Gini importance are all short-horizon swipe-velocity features (`prev_play_time_ms`, `rolling_avg_dwell_3`, `rolling_avg_dwell_5`, `rolling_engage_rate_3`), outperforming static user profile and video duration attributes.

### 2. Trace-Driven Prefetch Simulation (`1.5 Mbps` Stream)

| Policy | Deep Prefetch (%) | Total Prefetched (MB) | Wasted Data (MB) | Waste Ratio (%) | Dead-Zone Stall Rate (%) |
| --- | --- | --- | --- | --- | --- |
| Naive (Always Deep) | 100.00% | 115,491.95 | 71,999.25 | 62.34% | 3.42% |
| Conservative (Header Only) | 0.00% | 14,060.53 | 3,712.32 | 26.40% | 100.00% |
| **RF Gatekeeper ($\theta = 0.50$)** | **53.20%** | **68,012.89** | **30,611.76** | **45.01%** | **22.19%** |
| **RF Gatekeeper ($\theta = 0.60$)** | **38.71%** | **54,097.74** | **21,785.38** | **40.27%** | **38.65%** |
| **RF Gatekeeper ($\theta = 0.70$)** | **24.46%** | **40,078.01** | **13,950.52** | **34.81%** | **57.82%** |
| RF Gatekeeper ($\theta = 0.80$) | 7.00% | 21,700.29 | 5,799.35 | 26.72% | 86.41% |

* At $\theta = 0.50$, the **RF Gatekeeper** reduces wasted bandwidth by **57.48%** relative to Naive prefetching (`72.00 GB` $\to$ `30.61 GB`) while eliminating **77.81%** of dead-zone stalls relative to Conservative header-only loading.
* Raising $\theta$ to `0.60` or `0.70` cuts wasted data by **69.74%** and **80.62%**, providing a tunable control knob during cellular congestion or metered-data modes.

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


3. **Run the pipeline:**
```bash
python traintestds.py

```


All benchmark tables and 300-DPI figures are saved automatically to `paper_figures/`.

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