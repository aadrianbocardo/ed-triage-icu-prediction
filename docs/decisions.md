# Decisions

## Question
At ED triage, can we predict which adults will enter the ICU within 24 hours of
arriving at the ED?

## Definition
| Topic | Decision | Reason |
|---|---|---|
| Unit | One row per ED visit, age 18+ | Each triage is a new prediction |
| Prediction time | `edstays.intime` | The triage table has no timestamp (limitation) |
| Outcome | ICU stay starting 0-24 h after `edstays.intime`, matched on patient and time | `hadm_id` is empty for visits without a linked admission |
| ICU units | Only stays starting in one of 8 ICUs listed in the config | Step-down, recovery (PACU) and ward units also appear in `icustays` |
| Age | `anchor_age` + (visit year - `anchor_year`); above 89 recorded as 91 | MIMIC groups the oldest patients |
| Death within 24 h, no ICU | Negative; sensitivity analysis with "ICU or death" | The question is ICU entry, but death is not a good outcome |
| ED transfer to another hospital | Excluded; sensitivity analysis as negatives | ICU care elsewhere is not visible |
| Discharged, left early or against advice | Negative | Part of the triage population; ICU care elsewhere would be missed |
| Repeat visits | All kept, split by patient | Prevents a patient appearing in two splits |
| Two visits within 24 h of one ICU stay | Both positive | Follows the definition; frequency will be reported |
| ICU bed wait past 24 h | Negative | The label measures ICU entry, not need (limitation) |

## Features
- Age, sex, arrival transport, triage vital signs, pain, acuity.
- Chief complaint as TF-IDF, keeping terms in at least 50 training patients.
- History: number of earlier ED visits, admissions and ICU stays, and days since
  the last one. Only events that ended before arrival count. Care at other
  hospitals, or before the dataset starts, is not visible (limitation).
- Missing acuity is its own category. Other missing values are filled in during
  modeling, using the training set only.

## Comparison and validation
- Acuity alone, model without acuity, full model.
- Main split by patient: 70% training, 15% validation, 15% test, chosen at
  random with a fixed seed. The test set is used once, at the end.
- Temporal check using `anchor_year_group`: train on 2008-2013, validate on
  2014-2016, test on 2017-2019. The groups cover 3 years and are set per patient,
  so this only approximates a split by time.

## Models
- Acuity alone (logistic regression on the acuity categories) is the baseline.
- Logistic regression and CatBoost, each with and without acuity.
- Logistic regression: missing numbers get the training median plus a "was
  missing" flag; counts and days are log-scaled. CatBoost handles missing
  numbers itself.
- Both use the same words: those from at least 50 different training patients.
- Classes are not rebalanced, because that would distort the predicted risks.
- Settings are chosen by validation log loss, which rewards accurate risks.
- Visits with missing acuity have the highest ICU rate (46% in training), so
  results will also be reported for visits with a recorded acuity. The model may
  partly learn how the hospital records data (limitation).

## Evaluation
- The test set is loaded only by the evaluation step, after the models are final.
- 95% confidence intervals resample whole patients, because visits of the same
  patient are related. Models are compared on the same resamples.
- Results are also given by age, sex and recorded or missing acuity, for "ICU or
  death", with transfers included, and for the temporal test.
- Models are compared at the same share of flagged visits (5%, 10%, 20%).
- Feature importance is measured on the validation set, by shuffling one group of
  features at a time. It shows what the model relies on, not what causes ICU care.

## Data
- MIMIC-IV 3.1 and MIMIC-IV-ED 2.2. The releases differ, so the percentage of
  records that link will be reported.
- The `transfers` table is not used: `icustays` gives the outcome.
- Logs show exact aggregate counts of visits and patients.

## Tools
- `uv` manages the virtual environment and locks package versions.
- Python 3.12 for package compatibility.
- pandas for cleaning: the five tables are small enough to fit in memory when
  only the needed columns are loaded. DuckDB would suit much larger tables.
