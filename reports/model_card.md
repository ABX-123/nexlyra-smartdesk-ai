# Model Card: SLA Breach Prediction

**Model:** Logistic Regression (scikit-learn, default parameters)

**Version:** v1.0

**Date:** 9-Dec-2026

**Author:** Ali Barada

**Target:** `sla_breached` (1 = breached, 0 = met)

**Dataset:** 100,000 support tickets

**Breach rate in data:** 36.3%

---

## Intended Use

Predicts whether a support ticket will breach its SLA target, using only
information available at ticket creation. The goal is to flag at-risk
tickets early so a manager or routing system can intervene before the
deadline passes.

This is a baseline model. It has not been tuned and is not suitable
for production in its current state.

---

## Features

**Numeric (8):**
sentiment_score, attachment_count, previous_tickets_30d,
client_tenure_months, active_projects, business_hours_received,
sla_target_hours, sentiment_score_missing

**Categorical (12):**
client_segment, client_industry, service_line, request_channel,
requester_role, subscription_tier, region, issue_category,
issue_subcategory, priority_reported, sentiment_label,
business_impact

**created_at:**
converted to a datetime format.

**Excluded:**
subject, description (free-text; requires NLP preprocessing, deferred
to a future version)

---

## Preprocessing

| Type | Imputer | Transformer |
|---|---|---|
| Numeric | MedianImputer | StandardScaler |
| Categorical | MostFrequentImputer | OneHotEncoder |

No class weighting. No resampling. No feature selection.

---

## Performance

| Metric | Value |
|---|---|
| Accuracy | 0.657 |
| Precision | 0.561 |
| Recall | 0.253 |
| F1-Score | 0.349 |
| ROC-AUC | 0.665 |

A model that always predicts "no breach" would score 63.7% accuracy.
This model scores 65.7%. The gain over the trivial baseline is 2
percentage points.

---

## Known Limitations

1. **Barely above baseline.** Accuracy of 0.657 vs. a 63.7% trivial
   baseline means the model adds very little signal. ROC-AUC of 0.665
   confirms only modest discriminative power.

2. **Very low recall (0.253).** The model catches roughly 25 out of
   every 100 actual breaches and misses 75. For an early-warning
   system, this miss rate is unacceptable.

3. **No hyperparameter tuning.** Default C=1.0 and L2 penalty used
   as-is (for the sake of comparing to other models). A grid search 
   over C and penalty is the lowest-effort improvement available.

4. **No class imbalance handling.** With a 36.3% positive rate,
   `class_weight='balanced'` is a one-line change that could improve
   recall meaningfully.

5. **No feature selection.** All 23 creation-time features are fed in
   as-is. Some may be redundant or noisy.

6. **subject and description excluded.** These fields likely contain
   strong predictive signal. A future version with a text pipeline
   could close much of the performance gap.
