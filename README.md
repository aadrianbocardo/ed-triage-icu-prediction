# Predicting ICU admission at emergency department triage

When a patient arrives at the emergency department (ED), a nurse assigns an
acuity score from 1 (most urgent) to 5. This project asks: **using only what is
known at triage, can a model predict who will enter the ICU within 24 hours,
better than the acuity score alone?**

**Yes.** On 62,919 test visits, flagging the 10% of visits with the highest
predicted risk finds **68.5%** of future ICU patients with the model, against
**47.7%** with acuity alone.

![Share of ICU patients found for each share of visits flagged](docs/figures/icu_cases_found.png)

> Personal portfolio project. Not validated for clinical use.

## Data and cohort

The data come from [MIMIC-IV](https://physionet.org/content/mimiciv/) 3.1 and
[MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/) 2.2: de-identified
records from one hospital in Boston. This repository contains no patient data.

| Step | Visits removed | Visits left |
|---|---:|---:|
| All ED visits | | 425,087 |
| Patient not found in MIMIC-IV (age unknown) | 76 | 425,011 |
| Younger than 18 | 0 | 425,011 |
| Transferred to another hospital (outcome not visible) | 7,023 | **417,988** |

The final cohort has 203,109 patients. **24,863 visits (5.9%)** led to an ICU
stay within 24 hours of arrival.

## Method

- **Features (19):** age, sex, arrival transport, vital signs, pain, acuity,
  chief complaint, and earlier ED visits, admissions and ICU stays.
- **No future information:** diagnosis codes, discharge information and anything
  recorded after triage are excluded.
- **Models:** acuity alone, logistic regression and CatBoost. The last two are
  trained with and without acuity.
- **Split by patient:** 70% training, 15% validation, 15% test. Settings were
  chosen on the validation set. After the test results were seen, no model was
  changed.
- **Confidence intervals:** 1,000 bootstrap samples of whole patients.

All decisions and their reasons are in [docs/decisions.md](docs/decisions.md).

## Results

Test set: 62,919 visits, 3,649 ICU cases. 95% confidence intervals in brackets.

| Model | AUROC | AUPRC | Brier score |
|---|---|---|---|
| Acuity alone | 0.827 (0.820–0.834) | 0.234 (0.222–0.245) | 0.047 |
| Logistic regression, without acuity | 0.902 (0.897–0.908) | 0.472 (0.452–0.491) | 0.040 |
| Logistic regression, all features | 0.914 (0.909–0.919) | 0.498 (0.479–0.518) | 0.039 |
| CatBoost, without acuity | 0.914 (0.909–0.919) | 0.516 (0.498–0.534) | 0.038 |
| **CatBoost, all features** | **0.921 (0.916–0.926)** | **0.529 (0.511–0.547)** | **0.037** |

A random model would have an AUPRC of about 0.058. CatBoost is better than
logistic regression, but only slightly: logistic regression is a good choice when
a simpler model is preferred.

| ROC curve | Precision and recall |
|---|---|
| ![ROC curves of three models](docs/figures/roc_curve.png) | ![Precision-recall curves of three models](docs/figures/precision_recall.png) |

**Predicted risks match reality on the test set.** In the 10% of visits with the
highest predicted risk, CatBoost predicted 39.6% on average and 39.8% went to the ICU.

| Calibration | Feature importance |
|---|---|
| ![Predicted risk against observed ICU rate](docs/figures/calibration.png) | ![Feature importance of CatBoost](docs/figures/feature_importance.png) |

### Chosen settings

Each value was tried, and the one with the lowest validation log loss was kept.

| Model | Values tried | Main split | Temporal split |
|---|---|---:|---:|
| Logistic regression, without acuity | alpha: 0.01, 0.1, 1, 10, 100 | 1 | 0.1 |
| Logistic regression, all features | same | 1 | 0.01 |
| CatBoost, without acuity | depth: 4, 6, 8 | 8 (1,380 trees) | 8 (1,261 trees) |
| CatBoost, all features | same | 6 (2,469 trees) | 8 (957 trees) |

CatBoost used a learning rate of 0.05 and stopped adding trees when the
validation loss stopped improving. All four chosen models stopped before the
maximum of 3,000 trees. The choice of depth mattered
little: for CatBoost with all features, validation log loss was 0.1352, 0.1344 and
0.1349 for depths 4, 6 and 8.

### Does it work for everyone?

CatBoost with all features. One cutoff is used for everyone, flagging the 10% of
all visits with the highest predicted risk.

| Group | ICU rate | AUROC | ICU patients found |
|---|---:|---:|---:|
| Women | 4.8% | 0.926 | 66.6% |
| Men | 7.0% | 0.913 | 70.1% |
| Age 18–39 | 1.9% | 0.939 | 60.2% |
| Age 40–64 | 5.6% | 0.920 | 67.8% |
| Age 65–79 | 9.1% | 0.891 | 70.9% |
| Age 80+ | 11.3% | 0.867 | 70.3% |

The model finds fewer ICU patients among the youngest adults, and ranks risk least
well in the oldest.

### Do the conclusions hold?

| Check (CatBoost, all features) | AUROC | Acuity alone |
|---|---:|---:|
| Only visits with a recorded acuity | 0.915 | 0.809 |
| Outcome "ICU or death" within 24 hours | 0.922 | 0.829 |
| Transfers to other hospitals included | 0.921 | 0.826 |
| Trained on earlier patients, tested on later ones | 0.920 | 0.821 |

In the last check, the model still ranked patients well, but its risks were too
high: it predicted about 25% more ICU cases than occurred. It would need regular
recalibration in practice.

## Limitations

- **One hospital.** Results may not carry over to other hospitals.
- **Missing data carries information.** Visits without an acuity score had a 46%
  ICU rate, probably because very sick patients skip normal triage. The model may
  partly learn how this hospital records data.
- **Triage has no timestamp.** Arrival time is used instead.
- **ICU entry is not the same as ICU need.** It also depends on beds and hospital
  policy. Patients who waited over 24 hours for a bed count as negative.
- **Care elsewhere is invisible,** both earlier visits and later ICU stays.
- **The temporal check is approximate.** MIMIC gives only a 3-year period per
  patient, not real dates.
- **Feature importance is not cause.** It shows what the model uses, not what
  leads to ICU care.

## Run it

You need [uv](https://docs.astral.sh/uv/) and credentialed access to both datasets
on PhysioNet. These settings keep Python and all packages inside the project:

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_PYTHON_INSTALL_BIN=0
uv sync
```

Copy `config/config.example.yaml` to `config/config.yaml` and set your paths. Then:

```bash
.venv/bin/python -m pytest              # tests, on invented data only
.venv/bin/python run.py check_files     # are the source files in place?
.venv/bin/python run.py                 # everything (about 30 minutes)
.venv/bin/python run.py --list          # or run single steps by name
```

Logs contain only column names, category names and aggregate numbers.

## Project structure

```
run.py             runs the steps in order
config/            settings (your own config.yaml is never committed)
src/cleaning/      one script per source table
src/cohort/        who is included, and the outcome
src/features/      features and patient splits
src/models/        model definitions and training
src/evaluation/    metrics, confidence intervals and figures
tests/             tests on invented data
docs/              decisions, data dictionary and figures
```

## References

- Johnson, A., Bulgarelli, L., Pollard, T., Gow, B., Moody, B., Horng, S.,
  Celi, L. A., & Mark, R. (2024). MIMIC-IV (version 3.1). PhysioNet.
  RRID:SCR_007345. https://doi.org/10.13026/kpb9-mt58
- Johnson, A., Bulgarelli, L., Pollard, T., Celi, L. A., Mark, R., & Horng, S.
  (2023). MIMIC-IV-ED (version 2.2). PhysioNet. RRID:SCR_007345.
  https://doi.org/10.13026/5ntk-km72

## License

The code is available under the [MIT License](LICENSE). The license does not cover
the MIMIC data, which has its own terms on PhysioNet.
