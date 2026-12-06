# Is Screen Time Necessary? A Rashomon-Set Analysis of Screen Time, Sleep and Depressive Symptoms in Adolescents

**Course:** CINF 528 – Data Analysis and Visualization (Fall 2026), University at Albany, SUNY
**Author:** Rubyat Tasnuva Hasan
**Paper:** [`paper/Rubyat_paper.docx`](paper/Rubyat_paper.docx)

Studies disagree about whether screen time harms adolescent mental health, partly because they read the
importance of screen time from a single fitted model. This project asks one question:

> **Across all near-optimal models, is screen time ever necessary for predicting adolescent depressive symptoms
> once sleep is known, and does the answer differ between girls and boys?**

It answers it with a Rashomon-set analysis (many equally good models instead of one), a benchmark of the twelve
classifiers of the course report template, and supporting statistical analyses, on 4,810 Swedish adolescents.

---

## Key findings

* **Twelve classifiers perform almost identically.** With class weighting and the five predictors chosen by
  random-forest feature selection, test AUC ranges from **0.72 to 0.76** for SVM, random forest, AdaBoost, KNN,
  XGBoost, bagging, ANN, LSTM, Bi-LSTM, 1D-CNN, logistic regression and decision tree.
* **Screen time is not necessary.** Across 1,800 fitted models, screen time is negligible (< 0.005 AUC) in **96%**
  of the near-optimal ones, and a near-optimal model *without* screen time exists in **every** bootstrap sample.
* **Sleep is essential.** No model without the sleep measures ever comes close to the best (median importance
  0.091 AUC). Difficulty falling asleep, early awakening and sleep duration matter most, together with sex.
* **Screen time is a proxy for sleep.** About **98%** of screen time's predictive signal is shared with sleep:
  **99% in girls** and **92% in boys**, where a small direct role remains. This matches a longitudinal analysis
  of the same cohort.
* **Single-model analyses mislead.** Permutation importance read from one model would call screen time important
  in **30%** of samples, because screen time is correlated with sleep.

## Repository structure

```
screen-sleep-depression/
├── README.md
├── requirements.txt                 # pinned package versions
├── main.py                          # runs every analysis stage in src/ (python main.py)
├── all_models.py                    # the 12 models + report table, one readable script
├── all_models.ipynb                 # the same as a Google Colab notebook (saved with outputs)
├── decision_tree_demo.py            # beginner-friendly single-model example (decision tree)
│
├── data/raw/
│   ├── screen_time_mental_health.csv   # composite scores, one row per adolescent (n = 4,810)
│   └── bdi_and_screen_items.csv        # item-level screen, sleep-quality and BDI responses
│
├── src/                             # analysis modules (each can also run on its own)
│   ├── config.py                    # paths, random seed, feature groups, colour palette
│   ├── utils.py                     # plot style, metrics, bootstrap intervals, helpers
│   ├── data_loader.py               # merge, integrity checks, Cronbach's alpha, feature engineering
│   ├── rashomon.py                  # ★ proposed method: Rashomon importance analysis (paper Sec. 3.4, 4.2.2–4.2.7)
│   ├── benchmark.py                 # 12 tuned models on all 11 predictors; saves the tuned settings
│   ├── eda.py                       # descriptive statistics (paper Table 1)
│   ├── statistical_analysis.py      # regression and bootstrap mediation (paper Table 8 comparison)
│   ├── clustering.py                # lifestyle phenotypes and symptom subtypes (earlier course work)
│   ├── classification.py            # earlier course work: 8 classical models on 16 features
│   ├── deep_learning.py             # earlier course work: ANN, LSTM, Bi-LSTM, 1D-CNN, multi-task ANN
│   ├── interpretability.py          # SHAP, permutation importance, partial dependence
│   ├── model_comparison.py          # DeLong tests, decision curves, Excel report
│   └── pipeline_diagram.py          # pipeline overview figure
│
├── results/
│   ├── rashomon/                    # raw bootstrap results of the Rashomon analysis (redraw in seconds)
│   ├── notebook/                    # outputs of all_models.py used in paper Tables 3–4
│   ├── tables/                      # result tables (CSV / JSON); r_table_* belong to the paper
│   ├── figures/                     # figures (300 dpi PNG); r0*_*.png are the paper's Figures 1–7
│   └── predictions/                 # test-set predictions of the earlier course models
│
└── paper/
    ├── Rubyat_paper.docx            # ★ final research paper (course template v3, IEEE references)
    ├── build_rashomon_paper.py      # generates the paper's text, tables and figures from results/
    ├── references.py                # the 49 references (one source of truth)
    ├── verify_references.py         # checks every reference against Crossref and arXiv
    ├── references_verification.csv  # result of the last verification (49 / 49 OK)
    ├── references.bib               # BibTeX export for Zotero (File > Import…)
    ├── export_bibtex.py             # regenerates references.bib
    ├── equations/                   # Word equations added by hand, kept on rebuild
    ├── compare_docx.py              # lists hand edits between two versions of a paper
    ├── Screen_Sleep_Depression_Research_Paper.docx   # earlier course paper
    └── build_paper.py               # generator of the earlier course paper
```

## Running the code

### Google Colab (quickest)
Open `all_models.ipynb` in Colab (*File → Upload notebook*, or the Colab link in the paper's
*Python Notebook Links* section), click *Runtime → Run all*, and upload the two CSV files from `data/raw/` when
asked. It trains the 12 models and prints the report table in about 5–10 minutes. No GPU is needed.

### Full reproduction on your computer
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Then run, in this order (times on a 10-core laptop):

| Step | Command | Produces | Time |
|---|---|---|---|
| 1 | `python main.py --stages eda stats` | sample description and mediation (paper Tables 1, 8) | ~1 min |
| 2 | `python src/benchmark.py` | 12 tuned models on 11 predictors + tuned settings | ~7 min |
| 3 | `python src/rashomon.py` | Rashomon analysis (paper Tables 5–9, Figures 1–7) | ~20 min |
| 4 | `RESULTS_FOLDER=results/notebook python all_models.py` | feature selection + 12 models (paper Tables 3–4) | ~2 min |
| 5 | `python paper/build_rashomon_paper.py --repo-url https://github.com/<user>/screen-sleep-depression` | the paper | seconds |

`python src/rashomon.py --analyse-only` redraws the Rashomon tables and figures from `results/rashomon/` without
re-fitting. `python main.py` (no arguments) also runs the earlier course analyses (clustering, the 16-feature
models, SHAP, the Excel report).

> **Before step 5:** rebuilding replaces `paper/Rubyat_paper.docx`, including any edits made by hand in Word.
> Run `python paper/compare_docx.py <old copy>.docx paper/Rubyat_paper.docx` first to see them, and keep a copy.

> **macOS note:** XGBoost needs the OpenMP runtime (`brew install libomp`). If it is missing, the code loads the
> copy bundled with PyTorch (`utils.load_xgboost`).

## Methodological safeguards

* **No target leakage.** The 21 BDI items sum exactly to the outcome, so they are never used as predictors.
* **One untouched test set** (stratified 20%, n = 962) for every model; feature selection, tuning and decision
  thresholds use the training data only.
* **Class imbalance** (16% depressed) is handled by cost-sensitive class weighting; thresholds maximise Youden's J
  on out-of-fold training predictions. Recall, precision, F1, kappa and AUC are reported, not only accuracy.
* **Refit-based importance.** Leave-one-group-out refitting avoids the bias of permutation importance for
  correlated predictors such as screen time and sleep.
* **Robustness.** Results are checked across Rashomon tolerances, negligibility thresholds, model-family
  weighting, a moderate-depression outcome and an outcome without the questionnaire's sleep and fatigue items.
* **Reproducibility.** Fixed random seed (42), pinned package versions, and every number in the paper read
  from the result files.

## Data

One survey wave of a Swedish school-based cohort of adolescents aged 12–16 (N = 4,810; 2,446 boys, 2,364 girls),
described in:

> S. Hökby, J. Alvarsson, J. Westerlund, V. Carli and G. Hadlaczky, "Adolescents' screen time displaces multiple
> sleep pathways and elevates depressive symptoms over twelve months," *PLOS Global Public Health*, vol. 5,
> no. 4, e0004262, 2025. https://doi.org/10.1371/journal.pgph.0004262

Access and reuse of the data are subject to the original data provider's terms.

| Variable | Description |
|----------|-------------|
| `screen_*_1to6` | Leisure screen time on a normal day / weekday / weekend (1–6) |
| `sqi_*_1to6` | Sleep problems: difficulty falling asleep, repeated awakenings, disturbed sleep, early awakening (1–6) |
| `avg_sleep_hours` | Average sleep duration |
| `midsleep_weekend_hours` | Weekend mid-sleep time (chronotype; higher = later) |
| `social_jetlag_hours` | Weekend − weekday mid-sleep difference |
| `sex` | Girl or boy |
| `bdi_item_01..21`, `bdi_total` | Beck Depression Inventory items and total (0–63) |
| `depressed` | 1 if BDI ≥ 14 (mild or worse) |

## Limitations

The data are cross-sectional and self-reported, screen time is measured as frequency without content or device
type, the Rashomon set is built from a finite pool of 36 model configurations, and the models are validated
within one cohort only.
