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

No class weighting (for input features). No resampling. No feature selection.

---

## Hyperparameters

-C which is (1/regularization factor) is `10`

-Max Iterations are `3000`

-Target Class Weight is `balanced`

---

## Performance

For a threshold of 0.4, here are the metrics:

| Metric | Value |
|---|---|
| Accuracy | 0.53 |
| Precision | 0.43 |
| Recall | 0.85 |
| F1-Score | 0.57 |
| ROC-AUC | 0.66 |
| AUC-PR | 0.50 |

A model that always predicts "no breach" would score around 63.7% accuracy.
This model scores 53%. It is below the trivial baseline.

---

## Known Limitations

1. **Low important metrics.** Accuracy of 0.53 vs. a 63.7% trivial,
   and a precision of 0.43 require a high priority fix. ROC-AUC of 0.665
   confirms only modest discriminative power.

2. **No feature selection.** All 23 creation-time features are fed in
   as-is. Some may be redundant or noisy.

3. **subject and description excluded.** These fields likely contain
   strong predictive signal. A future version with a text pipeline
   could close much of the performance gap.

4. **synthesized data.** The model is only trained and tested
   on synthesized data, that do not reflect any real-world data.
