# Data dictionary

Rules for every table: rows without their key fields are removed, exact
duplicates are removed, and rows that share a key but disagree are all removed.
Unreadable or implausible values become missing. Nothing is imputed here:
imputation is fitted later, on the training set only.

## edstays (one row per ED visit)
| Column | Type | Rule |
|---|---|---|
| subject_id, stay_id | integer | Required |
| hadm_id | integer | Missing when no admission is linked |
| intime | timestamp | Required; prediction time |
| outtime | timestamp | Missing if before intime. Not a feature |
| gender | text | M or F |
| arrival_transport | text | Upper case |
| disposition | text | Cohort rules only. Not a feature |

## triage (one row per ED visit)
| Column | Type | Unit | Plausible range |
|---|---|---|---|
| temperature | number | Fahrenheit | 86-113; values 30-45 are treated as Celsius and converted |
| heartrate | number | beats/min | 20-300 |
| resprate | number | breaths/min | 4-80 |
| o2sat | number | % | 50-100 |
| sbp | number | mmHg | 40-300; both pressures missing if dbp >= sbp |
| dbp | number | mmHg | 20-200 |
| pain_score | number | 0-10 | 0-10 |
| pain_not_scored | true/false | | True if pain was recorded but is not a 0-10 score |
| acuity | number | level | 1 (most urgent) to 5 |
| chiefcomplaint | text | | Lower case, privacy marks (`___`) removed. Never logged |

## patients (one row per patient)
| Column | Type | Rule |
|---|---|---|
| gender | text | M or F |
| anchor_age | integer | 0-91; MIMIC records ages above 89 as 91 |
| anchor_year | integer | Shifted year, used to compute age at each visit |
| anchor_year_group | text | Format `2011 - 2013`; used for temporal validation |

## admissions (one row per hospital stay)
| Column | Type | Rule |
|---|---|---|
| admittime | timestamp | Required |
| dischtime | timestamp | Missing if before admittime |
| deathtime | timestamp | Sensitivity analysis only. Not a feature |

## icustays (one row per ICU stay)
| Column | Type | Rule |
|---|---|---|
| first_careunit, last_careunit | text | Used to identify step-down units |
| intime | timestamp | Required; defines the outcome |
| outtime | timestamp | Missing if before intime |

## cohort (one row per included ED visit)
`cohort.parquet` is the main cohort. `cohort_with_transfers.parquet` also keeps
visits that ended in a transfer to another hospital, for the sensitivity analysis.

| Column | Type | Rule |
|---|---|---|
| subject_id, stay_id | integer | Patient (used for splitting) and ED visit |
| intime | timestamp | ED arrival; time origin |
| age | integer | Age at the visit; above 89 recorded as 91 |
| gender, arrival_transport | text | From edstays |
| anchor_year_group | text | Temporal validation only. Not a feature |
| ed_transfer | true/false | Transferred to another hospital. Not a feature |
| icu_24h | true/false | **Main outcome:** ICU stay starting 0-24 h after arrival |
| icu_or_death_24h | true/false | Outcome for the sensitivity analysis |

## splits (one row per patient)
| Column | Values |
|---|---|
| main_split | train, validation, test (random) |
| temporal_split | train, validation, test (by `anchor_year_group`) |

## features (one row per visit, transfers included)
Contains no outcome. Triage columns keep the units listed above.

| Column | Type | Rule |
|---|---|---|
| acuity | category | 1-5 or `missing` |
| chiefcomplaint | text | Empty when missing |
| previous_ed_visits, previous_admissions, previous_icu_stays | integer | Events that ended before arrival |
| days_since_ed_visits, days_since_admissions, days_since_icu_stays | number | Days since the last one ended; missing if none |
