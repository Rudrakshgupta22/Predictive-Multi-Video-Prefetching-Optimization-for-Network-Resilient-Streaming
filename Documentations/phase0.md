# Phase 0 — Initial Research Foundation and Baseline Prototype

## Project

**Predictive Multi-Video Prefetching: Optimization for Network-Resilient Short-Form Streaming**

| Document field | Value |
|---|---|
| Phase | 0 — Initial research foundation and baseline prototype |
| Document version | 1.0 |
| Snapshot date | 11 December 2026 |
| Source | Initial project `README.md` |
| Status | Baseline documented; further experiments and validation remain open |

---

## 1. Purpose of this document

This document records the project as it stood in its initial documented phase. It captures the original problem statement, proposed system, dataset, feature-engineering approach, models, reported results, repository structure, and reproduction instructions.

It is intended to remain a historical record of Phase 0. As the project progresses, new experiments and design changes should be documented in later phase records rather than silently rewriting the results recorded here. The project README may continue to evolve as the current project summary.

## 2. Phase 0 summary

The project explores a lightweight, behaviour-driven machine-learning gatekeeper for short-form video feeds. The gatekeeper predicts whether a user is likely to continue watching and uses that prediction to regulate how much of an upcoming video is prefetched.

The intended system-level balance is between:

- **Quality of Experience (QoE):** having enough video content cached to protect playback when a mobile user enters a connectivity dead zone; and
- **Bandwidth efficiency:** avoiding the unnecessary transfer of video data when a user quickly swipes to the next item.

The initial prototype uses sequential interaction data from **KuaiRand-1K**, compares Logistic Regression, Decision Tree and Random Forest classifiers, and evaluates threshold-controlled prefetching policies through a simulation using an assumed 1.5 Mbps stream.

## 3. Problem statement and motivation

Short-form video platforms such as Reels, Shorts and Kuaishou face a trade-off between playback continuity and data consumption.

### 3.1 Sudden dead-zone stalls

A mobile user may move into an elevator, tunnel, basement or another area with poor connectivity. Playback can freeze when the network is unavailable unless upcoming video content has already been cached during a period of stronger connectivity.

### 3.2 Exit overhead and data waste

Aggressively preloading upcoming videos can consume mobile bandwidth and CDN egress unnecessarily when users swipe away within a short time.

### 3.3 Research direction

The project proposes using recent user-viewing behaviour to predict dwell intent and make prefetching decisions. The initial README contrasts this direction with:

- network-centric buffer off-period heuristics, referring to Krishnamoorthi et al. (ACM MM '15); and
- multi-video short-video streaming approaches involving adaptive or reinforcement-learning techniques, referring to Zuo et al. (ACM MM '22).

The intended distinction is a lightweight machine-learning gatekeeper trained on real-world sequential interaction logs from KuaiRand-1K.

## 4. Proposed system and decision policy

The initial system uses a classifier to estimate whether an interaction will be an engaged viewing session or a rapid swipe. The predicted probability is compared with a configurable threshold, \(\theta\).

### 4.1 Engagement definition

The initial target definition is based on `play_time_ms`:

\[
\text{Engaged viewing} \iff \texttt{play\_time\_ms} \geq 3000\text{ ms}
\]

\[
\text{Rapid swipe} \iff \texttt{play\_time\_ms} < 3000\text{ ms}
\]

### 4.2 Prefetch actions

| Predicted outcome | Gatekeeper condition | Prefetch action | Initial rule |
|---|---|---|---|
| Engaged viewing | \(P(\text{stay}) \geq \theta\) | Deep lookahead prefetch | Up to 80% of the next video's duration, capped at 15 seconds |
| Rapid swiping | \(P(\text{stay}) < \theta\) | Minimal startup header | 1.5-second chunk |

The threshold \(\theta\) controls how much confidence the classifier must have before the system chooses deep prefetching. Different threshold values are evaluated in the simulation.

## 5. Dataset and temporal evaluation design

### 5.1 Dataset

The initial prototype uses the KuaiRand-1K dataset and combines interaction logs with user and video metadata.

### 5.2 Out-of-time split

The README records the following chronological split:

| Split | Period | Source file | Size / outcome |
|---|---|---|---:|
| Training | 8–21 April | `log_standard_4_08_to_4_21_1k.csv` | 100,000 sequential standard interactions |
| Testing | 22 April–8 May | `log_standard_4_22_to_5_08_1k.csv` | 50,000 future interactions before filtering; 49,993 valid post-history test sessions |

The valid test sessions are reported as:

- **43.08% engaged viewing**
- **56.92% rapid swiping**

The test period is later than the training period, making this an out-of-time temporal evaluation rather than a random interaction-level split.

## 6. Feature engineering and preprocessing

### 6.1 Sequential behavioural features

Interactions are described as being sorted chronologically by `user_id`. The previous interaction is accessed using `.shift(1)` before rolling aggregations so that the model uses past viewing behaviour.

The engineered short-horizon features are:

| Feature | Description recorded by the project |
|---|---|
| `prev_play_time_ms` | Previous interaction's play time |
| `rolling_avg_dwell_3` | Rolling average dwell time over three interactions |
| `rolling_avg_dwell_5` | Rolling average dwell time over five interactions |
| `rolling_engage_rate_3` | Rolling engagement rate over three interactions |

### 6.2 User metadata

The following user-level fields are included:

- `user_active_degree`
- `follow_user_num`
- `fans_user_num`
- `friend_user_num`
- `register_days`

### 6.3 Video and time metadata

The following video/time fields are included:

- `duration_ms`
- `video_duration`
- `video_type`
- `upload_type`
- `hourmin`

### 6.4 Preprocessing

The initial pipeline uses `sklearn.compose.ColumnTransformer` with:

- median imputation and `StandardScaler` for numeric features; and
- most-frequent imputation and `OneHotEncoder` for categorical features.

## 7. Initial model benchmark

Three classifiers are benchmarked:

1. Logistic Regression
2. Decision Tree
3. Random Forest, configured with `n_estimators=100` and `max_depth=12`

The README reports the following results at a classification threshold of 0.50.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Inference latency |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 72.41% | 67.54% | 69.23% | 0.6837 | 0.7848 | 0.0009 ms/request |
| Decision Tree | 71.95% | 65.62% | 73.27% | 0.6924 | 0.7979 | 0.0011 ms/request |
| **Random Forest (proposed)** | **72.97%** | 65.09% | **80.38%** | **0.7193** | **0.8092** | **0.0018 ms/request** |

### 7.1 Initial interpretation recorded in the README

- Random Forest has the highest reported accuracy, recall, F1-score and ROC-AUC among the three evaluated models.
- The README reports Random Forest inference latency of approximately 1.8 microseconds per request on CPU and identifies this as an indication of potential edge feasibility.
- The four highest Gini-importance predictors are reported as the short-horizon behavioural features: `prev_play_time_ms`, `rolling_avg_dwell_3`, `rolling_avg_dwell_5` and `rolling_engage_rate_3`.
- The README reports these behavioural features as more important than the static user-profile and video-duration attributes in the fitted Random Forest.

## 8. Initial prefetch simulation

### 8.1 Simulation setting

The initial simulation is reported for a **1.5 Mbps stream**. The policies compare always-deep prefetching, header-only prefetching and RF Gatekeeper decisions at different probability thresholds.

### 8.2 Reported policy results

| Policy | Deep prefetch | Total prefetched (MB) | Wasted data (MB) | Waste ratio | Dead-zone stall rate |
|---|---:|---:|---:|---:|---:|
| Naive (always deep) | 100.00% | 115,491.95 | 71,999.25 | 62.34% | 3.42% |
| Conservative (header only) | 0.00% | 14,060.53 | 3,712.32 | 26.40% | 100.00% |
| **RF Gatekeeper (\(\theta=0.50\))** | **53.20%** | **68,012.89** | **30,611.76** | **45.01%** | **22.19%** |
| **RF Gatekeeper (\(\theta=0.60\))** | **38.71%** | **54,097.74** | **21,785.38** | **40.27%** | **38.65%** |
| **RF Gatekeeper (\(\theta=0.70\))** | **24.46%** | **40,078.01** | **13,950.52** | **34.81%** | **57.82%** |
| RF Gatekeeper (\(\theta=0.80\)) | 7.00% | 21,700.29 | 5,799.35 | 26.72% | 86.41% |

### 8.3 Initial findings reported

- At \(\theta=0.50\), the README reports a **57.48% reduction in wasted bandwidth** relative to Naive prefetching, from approximately 72.00 GB to 30.61 GB.
- At \(\theta=0.50\), the README reports a **77.81% reduction in dead-zone stall rate** relative to Conservative header-only loading.
- Increasing the threshold to 0.60 and 0.70 is reported to reduce wasted data by **69.74%** and **80.62%**, respectively, relative to Naive prefetching.
- Across the RF policies, a higher threshold results in a lower proportion of sessions receiving deep prefetch, lower absolute wasted data and a higher reported dead-zone stall rate.

These results illustrate the initial bandwidth-versus-prefetch-protection trade-off evaluated by the project.

## 9. Repository structure recorded in Phase 0

```text
├── traintestds.py                  # End-to-end ML pipeline, simulation and plot generator
├── paper_figures/
│   ├── model_benchmark.csv         # Out-of-time classification metrics and inference latency
│   ├── simulation_results.csv      # Prefetch bandwidth-waste and stall-rate results
│   ├── fig1_pr_curve.png           # Precision-recall curves across LR, Decision Tree and RF
│   ├── fig2_waste_vs_stall.png     # Wasted bandwidth (MB) vs. dead-zone stall rate (%)
│   └── fig3_feature_importance.png # Top 10 Gini feature importances (Random Forest)
├── .gitignore                      # Excludes raw KuaiRand-1K CSVs and local artifacts
└── README.md
```

## 10. Reproduction instructions recorded in Phase 0

The raw KuaiRand-1K CSV files are excluded from version control because of their size. The README gives the following reproduction steps.

### 10.1 Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib
```

### 10.2 Obtain the dataset

Download the official KuaiRand-1K dataset from [kuairand.com](https://kuairand.com/) and arrange the files as follows:

```text
KuaiRand-1K/data/
├── log_standard_4_08_to_4_21_1k.csv
├── log_standard_4_22_to_5_08_1k.csv
├── user_features_1k.csv
└── video_features_basic_1k.csv
```

### 10.3 Run the pipeline

```bash
python traintestds.py
```

The README states that benchmark tables and 300-DPI figures are saved automatically to `paper_figures/`.

## 11. References listed in the initial README

1. **Zuo et al. (2022).** *Bandwidth-efficient Multi-video Prefetching for Short Video Streaming*. Proceedings of the 30th ACM International Conference on Multimedia (ACM MM '22).
2. **Krishnamoorthi et al. (2015).** *Bandwidth-aware Prefetching for Proactive Multi-video Preloading and Improved HAS Performance*. Proceedings of the 23rd ACM International Conference on Multimedia (ACM MM '15).
3. **Gao et al. (2022).** *KuaiRand: An Unbiased Sequential Recommendation Dataset with Random Exposures*.

## 12. Phase 0 validation notes and items to carry forward

The following items should be checked as the project moves into subsequent phases. They are recorded as validation questions, not as claims that the initial results are invalid.

1. **Figure 1 metric labelling:** The asset is named `fig1_pr_curve.png` and described as a precision-recall curve, while the model benchmark table reports ROC-AUC values. Confirm that the figure's displayed area metric corresponds to the plotted curve. If it is a precision-recall curve, report an appropriate PR measure such as Average Precision; if ROC-AUC is intended, use a ROC curve.
2. **Naive baseline stall rate:** The reported Naive policy has a 3.42% dead-zone stall rate rather than zero. Inspect the implementation and test cases to document the cause and ensure the prefetch rule and stall criterion are consistent.
3. **Latency methodology:** Preserve the reported inference latency, but document the CPU/hardware, timing procedure, repetitions, batch size and whether feature preparation is included before making an on-device or end-to-end latency claim.
4. **Simulation assumptions:** The recorded results use a 1.5 Mbps stream. Later work should state clearly which network effects are and are not represented by this initial simulation.
5. **Temporal feature validation:** Re-check feature alignment, history availability at the train/test boundary, and the timing of user/video metadata to substantiate the leak-free sequential-feature claim.
6. **Scope of multi-video behaviour:** The initial policy description specifies prefetching the next video. More extensive queue scheduling across multiple upcoming videos should be documented when implemented and evaluated.

## 13. Phase 0 outcome

Phase 0 establishes the initial research problem, a KuaiRand-1K-based engagement-classification pipeline, a Random Forest Gatekeeper, baseline classifier results, and an initial threshold-controlled prefetch simulation.

The phase provides a baseline for later work. It does not, by itself, establish performance under variable real-world network traces, a full multi-video queue, or deployed on-device playback conditions. Those questions remain open for later phases.

## 14. Author

**Rudraksh Gupta**  
B.Tech in Computer Science & Engineering (AI & ML), Universal AI University

- GitHub: [Rudrakshgupta22](https://github.com/Rudrakshgupta22)
- LinkedIn: [Rudraksh Gupta](https://linkedin.com/in/rudraksh-gupta-188890380)
- Portfolio: [portfolio-os-gilt.vercel.app](https://portfolio-os-gilt.vercel.app/)

---

**End of Phase 0 record.** Subsequent phase documents should record new work, changed assumptions, additional experiments, and updated results without overwriting this baseline snapshot.
