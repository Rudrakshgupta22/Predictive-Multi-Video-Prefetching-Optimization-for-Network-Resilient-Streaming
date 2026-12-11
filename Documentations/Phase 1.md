# Phase 1 Documentation
## Foundation Validation, Data Integrity, Metric Corrections, and Reproducibility

**Project:** Predictive Multi-Video Prefetching: Optimization for Network-Resilient Short-Form Streaming  
**Researcher:** Rudraksh Gupta  
**Programme:** B.Tech Computer Science & Engineering (AI & ML), Universal AI University  
**Phase:** 1 — Foundation Validation  
**Pipeline referenced by this phase:** `phase1_validated.py`

---

## 1. Purpose of Phase 1

Phase 1 strengthens the initial prototype before introducing more complex machine-learning models or realistic network simulations.

The work focuses on three areas:

1. Correcting the way sequential user history is constructed across the training and testing periods.
2. Fixing a short-video prefetching edge case and making the simulation metrics more precise.
3. Improving the correctness and readability of the generated research figures.

Phase 1 is therefore a validation and refinement phase. It does not introduce a new prediction model or claim to solve real-world playback buffering. Its purpose is to make the existing experimental pipeline more reliable and its reported measurements more honest.

## 2. Summary of Changes

| Task | Phase 1 change | Why it matters |
|---|---|---|
| Continuous timeline and data audit | Stitch chronological train and test logs per user before constructing shifted historical features; remove exact duplicate events; exclude first interactions without history; report row counts. | Preserves available user history across the split boundary and makes data filtering auditable. |
| Short-video prefetch edge case | Enforce a three-second deep-prefetch target where video duration permits, subject to the video-length and 15-second caps. | Prevents short videos from being incorrectly treated as protected when the policy could have prefetched the full video. |
| Bandwidth accounting | Report Consumed Data separately from Wasted Data. | Distinguishes downloaded bytes that correspond to watched content from downloaded bytes that remain unused. |
| Metric naming | Rename the former stall metric to **Prefetch-Shortfall Proxy (%)**. | Avoids claiming that actual playback stalls were measured when the current simulation only checks a prefetch-duration threshold. |
| Figure labelling and layout | Use PR-AUC on the precision-recall curve; reposition Figure 2's legend; prevent Figure 3's title from clipping. | Makes the figures technically accurate and easier to read. |

## 3. Task 1 — Continuous Timeline and Data Audit

### 3.1 Issue in the initial pipeline

In the earlier implementation, rolling behavioural features were computed separately within the training and testing splits. This could cause two problems:

- Early test interactions might lose access to a user's recent history from the end of the training period.
- The feature-generation process might discard or misrepresent interactions around the train-to-test boundary.

For a sequential recommendation or engagement-prediction task, the model should be allowed to use legitimate past behaviour, including behaviour recorded before the test period. It must not use information from the future relative to the interaction being predicted.

### 3.2 Phase 1 approach

Phase 1 stitches the chronological training and testing interaction logs together per user before creating historical features.

The pipeline then:

1. Orders interactions chronologically for each `user_id`.
2. Removes exact duplicate interaction records.
3. Applies `.shift(1)` so the current interaction is not included in its own history.
4. Constructs rolling features from prior interactions.
5. Removes each user's first interaction when no prior swipe history is available.
6. Prints row counts at the relevant filtering stages so the data reduction can be inspected.

The train and test periods remain chronologically distinct for model evaluation. Combining the logs for feature construction is intended to preserve past context, not to mix future test labels into training features.

### 3.3 Sequential features

The historical behavioural features listed in the Phase 1 README are:

- `prev_play_time_ms`
- `rolling_avg_dwell_3`
- `rolling_avg_dwell_5`
- `rolling_engage_rate_3`

The pipeline also uses the following user metadata:

- `user_active_degree`
- `follow_user_num`
- `fans_user_num`
- `friend_user_num`
- `register_days`

And video/context metadata:

- `duration_ms`
- `video_duration`
- `video_type`
- `upload_type`
- `hourmin`

The first group represents recent user behaviour. The user and video metadata provide additional context about the user, the video, and the interaction time.

### 3.4 Leakage prevention principle

For an interaction at time \(t\), the behavioural features should be based only on interactions that occurred before \(t\).

Conceptually:

\[
Feature_t = f(Interaction_{t-1}, Interaction_{t-2}, \ldots)
\]

The current interaction's outcome and any later interaction outcomes must not be used to construct its predictors.

**Important validation point:** the README describes the use of `.shift(1)` and the continuous timeline. The implementation should still be inspected to confirm that sorting, grouping, rolling-window boundaries, and train/test feature assignment follow this rule in every case.

## 4. Task 2 — Short-Video Prefetch Edge Case and Metric Corrections

### 4.1 Original deep-prefetch rule

The initial deep-prefetch duration was:

\[
D_{\text{old}} = \min(0.8L, 15)
\]

where:

- \(L\) is the video's duration in seconds.
- \(0.8L\) represents 80% of the video.
- 15 seconds is the maximum prefetch duration.

The simulation used a three-second prefetch requirement as its protection threshold.

### 4.2 Why the edge case occurred

For videos shorter than 3.75 seconds:

\[
0.8L < 3
\]

For example, a three-second video would receive:

\[
0.8 \times 3 = 2.4 \text{ seconds}
\]

That is below the simulation's three-second requirement. Consequently, even the Naive (Always Deep) policy could be counted as falling short of the threshold. The initial README reports that this produced a 3.42% stall rate for the Naive baseline rather than the expected 0.00% under the original proxy definition.

### 4.3 Phase 1 correction

Phase 1 changes the deep-prefetch rule to target at least three seconds, where the video is long enough, while respecting the video's total duration and the 15-second maximum.

The corresponding bounded rule can be expressed as:

\[
D_{\text{deep}} = \min(L,\ 15,\ \max(0.8L,\ 3))
\]

This expression makes the constraints explicit:

- Aim for at least three seconds.
- Otherwise use 80% of the video when that is greater than three seconds.
- Never prefetch more than the full video.
- Never exceed 15 seconds.

For a video shorter than three seconds, the full video is the maximum possible prefetch amount. A three-second buffer cannot be created from a video that itself contains less than three seconds of content.

The minimal startup-header policy remains 1.5 seconds, as described in the README.

### 4.4 Consumed Data and Wasted Data

Phase 1 separates two quantities that should not be conflated.

**Consumed Data (MB):** downloaded data corresponding to content the user actually watches.

**Wasted Data (MB):** downloaded data that the user does not consume before leaving the video.

At a conceptual level:

\[
Consumed = \min(Downloaded,\ Watched)
\]

\[
Wasted = \max(0,\ Downloaded - Watched)
\]

These expressions describe the accounting distinction. The exact conversion from seconds to megabytes depends on the simulation's bitrate assumption and implementation.

Reporting both values helps distinguish useful prefetching from unnecessary transfer. Total downloaded data alone does not show how much was useful.

### 4.5 Renaming the stall metric

The earlier metric was called a stall rate. However, the current simulation does not model a complete playback timeline or an actual network outage.

Instead, it checks whether an engaged session has at least three seconds of prefetched content. Phase 1 therefore renames the metric:

**Prefetch-Shortfall Proxy (%)**

The metric represents the share of engaged sessions whose prefetched duration is below the three-second target under the current simulation assumptions.

It is a proxy for insufficient prefetch protection. It is not a direct measurement of:

- Actual playback freezes.
- Rebuffering duration.
- The time at which a playback buffer becomes empty.
- The effect of a specific outage duration or recovery pattern.

A full playback and network simulation is deferred to Phase 3.

## 5. Task 3 — Figure and Metric Labelling Corrections

### 5.1 Figure 1 — Precision-Recall Curve

The precision-recall curve now reports **PR-AUC**, calculated using `average_precision_score`.

This corrects the distinction between two different evaluation measures:

- **PR-AUC / Average Precision:** summarizes the precision-recall relationship.
- **ROC-AUC:** summarizes the true-positive-rate versus false-positive-rate relationship.

ROC-AUC remains in the model benchmark table. It should not be used as the area label for a precision-recall curve.

### 5.2 Figure 2 — Bandwidth and Prefetch-Shortfall Comparison

The legend is moved above the bars to avoid overlapping the bar associated with the `theta = 0.80` policy.

The figure is intended to compare wasted bandwidth against the Prefetch-Shortfall Proxy across the prefetch policies.

### 5.3 Figure 3 — Feature Importance

The figure is saved using `bbox_inches="tight"` so the title and plot boundaries are not clipped.

The figure continues to show the top ten Gini feature importances from the Random Forest model.

## 6. Phase 1 Methodology

### 6.1 Dataset and chronological periods

The README identifies the following KuaiRand-1K interaction files:

| Role | File | Period |
|---|---|---|
| Training period | `log_standard_4_08_to_4_21_1k.csv` | April 8–21 |
| Out-of-time test period | `log_standard_4_22_to_5_08_1k.csv` | April 22–May 8 |

The interaction logs are joined with user and video metadata. The README identifies these metadata files:

- `user_features_1k.csv`
- `video_features_basic_1k.csv`

The out-of-time split is intended to test the models on later interactions rather than randomly mixing earlier and later events.

### 6.2 Preprocessing

The Phase 1 README describes a scikit-learn preprocessing pipeline using `ColumnTransformer` inside a `Pipeline`.

For numeric features:

- Median imputation.
- `StandardScaler`.

For categorical features:

- Most-frequent imputation.
- `OneHotEncoder(handle_unknown="ignore")`.

This allows numeric and categorical columns to be processed appropriately within the model pipeline.

### 6.3 Classification models

The three classifiers retained from the initial benchmark are:

| Model | Configuration documented in README |
|---|---|
| Logistic Regression | Configuration not further specified in the README |
| Decision Tree | `max_depth=10`, `min_samples_leaf=50` |
| Random Forest | `n_estimators=100`, `max_depth=12`, `min_samples_leaf=20` |

Random Forest remains the proposed RF Gatekeeper model in the project description.

### 6.4 Prefetch decision

The README describes two actions:

- **Deep lookahead prefetch:** selected when the predicted probability of engagement meets or exceeds threshold \(\theta\). The deep-prefetch duration follows the corrected Phase 1 bounds.
- **Minimal startup header:** selected when the predicted probability is below \(\theta\). The described header duration is 1.5 seconds.

The threshold is varied in the simulation to examine the trade-off between deep-prefetch frequency, bandwidth use, and the Prefetch-Shortfall Proxy.

## 7. Phase 1 Experimental Outputs

The README specifies the following output structure:

```text
├── phase1_validated.py
├── paper_figures_phase1/
│   ├── model_benchmark_phase1.csv
│   ├── simulation_results_phase1.csv
│   ├── fig1_pr_curve.png
│   ├── fig2_waste_vs_stall.png
│   └── fig3_feature_importance.png
├── .gitignore
└── README.md
```

The intended benchmark table includes:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Inference latency

The intended simulation table includes:

- Deep Trigger (%)
- Total Prefetched (MB)
- Consumed Data (MB)
- Wasted Data (MB)
- Waste Ratio (%)
- Prefetch-Shortfall Proxy (%)

**Results status:** The README supplied for this documentation contains `[Run script]` placeholders for all Phase 1 benchmark and simulation values. Therefore, this document does not reproduce the earlier Phase 0 numerical results as if they were Phase 1 results. The Phase 1 CSV outputs and terminal logs must be used to populate the final tables after the Phase 1 script has been run.

## 8. Reproduction Instructions

### 8.1 Dependencies

The README specifies:

```bash
pip install numpy pandas scikit-learn matplotlib
```

### 8.2 Dataset layout

Download the official KuaiRand-1K dataset and arrange the relevant files as follows:

```text
KuaiRand-1K/data/
├── log_standard_4_08_to_4_21_1k.csv
├── log_standard_4_22_to_5_08_1k.csv
├── user_features_1k.csv
└── video_features_basic_1k.csv
```

Raw dataset files are excluded from version control due to their size.

### 8.3 Run the Phase 1 pipeline

```bash
python phase1_validated.py
```

According to the README, benchmark tables and 300-DPI figures are saved to `paper_figures_phase1/`.

## 9. Repository and Versioning Notes

The Phase 1 README identifies `phase1_validated.py` as the canonical pipeline script and `paper_figures_phase1/` as the output directory.

Earlier project scripts were referred to by different names, including `traintestds.py` and `casestudyml.py`. The README recommends retaining one canonical script name and ensuring that the README, repository structure, and execution command all use that same name.

Older scripts and output folders may be archived or removed after the Phase 1 pipeline has been verified. Keeping a temporary backup until successful reproduction is recommended.

## 10. Scope Boundaries and Remaining Limitations

Phase 1 improves data handling, metric definitions, and figure presentation. The README explicitly leaves more advanced work for later phases.

The following are not established by the Phase 1 README:

- Performance improvements from LightGBM or XGBoost.
- Results from scaling the dataset to 500,000–1 million or more interactions.
- Feature-ablation results.
- Variable 4G/5G throughput traces or realistic outage modelling.
- Full playback-buffer simulation and actual rebuffering measurements.
- Multi-video queue scheduling.
- A unified QoE utility evaluation.

These should be treated as future work, not as completed Phase 1 achievements.

## 11. Phase 1 Completion Record

Phase 1 is defined by the following changes:

- [x] Continuous per-user chronological feature construction across the train/test boundary is specified.
- [x] Exact duplicate removal and cold-start row handling are specified.
- [x] An explicit row-count audit is included in the pipeline description.
- [x] The short-video deep-prefetch edge case is addressed in the policy definition.
- [x] Consumed Data and Wasted Data are reported separately.
- [x] The former stall metric is renamed Prefetch-Shortfall Proxy.
- [x] PR-AUC is used for the precision-recall curve.
- [x] Figure 2 legend placement and Figure 3 bounding-box layout are corrected in the described pipeline.

**Reproduction and numerical verification still require the Phase 1 script outputs.** The supplied README leaves the Phase 1 metric tables as placeholders, so numerical completion cannot be confirmed from that README alone.

## 12. References Listed in the Project README

1. Zuo et al. (2022). *Bandwidth-efficient Multi-video Prefetching for Short Video Streaming*. Proceedings of the 30th ACM International Conference on Multimedia (ACM MM '22).
2. Krishnamoorthi et al. (2015). *Bandwidth-aware Prefetching for Proactive Multi-video Preloading and Improved HAS Performance*. Proceedings of the 23rd ACM International Conference on Multimedia (ACM MM '15).
3. Gao et al. (2022). *KuaiRand: An Unbiased Sequential Recommendation Dataset with Random Exposures*.

---

**End of Phase 1 Documentation**

This document records the Phase 1 methodology and changes described in the supplied README. Later experimental improvements should be documented as subsequent phases rather than retroactively inserted into this record.
