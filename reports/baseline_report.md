# CommentScope — Baseline Models: Validation Results (Phase 4)

| | |
|---|---|
| Models | Majority class · VADER · TF-IDF + Logistic Regression · TF-IDF + Linear SVM |
| Fitted on | Processed **train** (45,579 rows, Phase 3 output) |
| Selected on | Processed **val** (2,000 rows) |
| Official test split | **Not read** in this phase. The training code refuses to load it; a test checks this. |
| Code | `src/commentscope/models/` (`baselines.py`, `vader.py`, `train.py`, `evaluation.py`, `predict.py`), `src/commentscope/features/text.py` |
| Run | `commentscope-train-baselines` (or `python -m commentscope.models.train`), about 3.5 min on CPU |
| Numbers | `reports/metrics/baselines/validation_results.json`, `grid_search.csv`, `model_comparison.csv`, `classification_report_*.txt` — every number below is copied from these files |
| Figures | `reports/figures/fig08`–`fig11` |
| Generated | 2026-12-04 |

The report separates **Observed** (computed) from **Interpretation**.

---

## 1. Protocol

All grids, the selection rule and the seed are fixed in `configs/default.yaml` (section
`baselines`, seed 42) before any model was trained.

1. **Data:**
   * Processed train and val come from Phase 3. Each file is verified against the Phase 3
     manifest when loaded.
   * Their SHA-256 hashes, the processed-manifest hash, the raw-file hashes and the cleaning
     version (1.0.0) are recorded in `validation_results.json` and in every model card.
2. **One pipeline per model.** Every model is a scikit-learn `Pipeline` that takes **raw**
   text. Its first step, `TextCleaner`, applies Phase 3's `clean_text`, so training and
   inference (YouTube comments) clean text identically.
3. **No leakage:**
   * Tuning fits the TF-IDF vocabulary and IDF weights on train only.
   * Each chosen setting is then refitted from scratch as one end-to-end Pipeline on train.
     Its val predictions must equal the tuning run's, or the run stops; for all four models
     they did.
   * Integration tests confirm that the fitted vocabulary and IDF weights equal those of a
     vectoriser fitted on train alone, and that words occurring only in val or test are
     absent.
4. **Selection rule:**
   * Highest val macro-F1; ties broken by macro-recall, then accuracy, then grid order (the
     simpler or more regularised setting first).
   * The same rule picks each model's setting and then ranks the four models.
5. **Class weights:** `class_weight="balanced"` is a tuned option. It weights by *train*
   class counts. No class proportions from test, or from val, enter any model.
6. **Uncertainty:**
   * 95% percentile bootstrap intervals over 2,000 resamples of the 2,000 val rows (seeded).
   * Paired bootstrap differences between the selected model and each other model use
     identical resamples.

## 2. Model configurations

| Model | Pipeline | Grid searched | Settings tried | Selected setting |
|---|---|---|---:|---|
| Majority class | `TextCleaner → DummyClassifier(most_frequent)` | — | 1 | always predicts *neutral*, the train majority (45.31%) |
| VADER | `TextCleaner → VaderClassifier` | neutral band *t* ∈ {0.05, 0.10, …, 0.50} | 10 | *t* = 0.30 |
| TF-IDF + LogReg | `TextCleaner → TfidfVectorizer → LogisticRegression` | n-grams {(1,1), (1,2)} × C {0.25, 0.5, 1, 2, 4, 8} × class_weight {None, balanced} | 24 | uni+bigrams, C = 4, balanced (97,189 features) |
| TF-IDF + Linear SVM | `TextCleaner → TfidfVectorizer → LinearSVC` | n-grams {(1,1), (1,2)} × C {0.01, 0.03, 0.1, 0.3, 1} × class_weight {None, balanced} | 20 | unigrams, C = 0.3, balanced (20,125 features) |

**Settings shared by both TF-IDF models**
* Lowercase, with no stop-word removal (negations are kept).
* `min_df = 2`, `max_df = 1.0`, sublinear TF.
* Token pattern `(?u)[#@]?\w+(?:'\w+)*`: keeps `don't` whole and keeps the `#` and `@`
  prefixes; punctuation and emoji are not tokens.

**Classifier settings**
* LogReg: lbfgs, `max_iter = 3000`.
* LinearSVC: `max_iter = 20000`.
* Both use `random_state = 42`.
* No convergence warnings occurred in any of the 44 TF-IDF fits.

**VADER mapping:** compound ≥ *t* gives positive, compound ≤ −*t* gives negative, anything
else is neutral. VADER learns nothing from train; *t* is chosen on val.

**Grid edges:** every selected value lies inside its grid, not at an edge, so the grids were
wide enough.

## 3. Validation results

### 3.1 Comparison

**Observed** — val, n = 2,000 (312 negative, 869 neutral, 819 positive). Intervals are 95%
bootstrap.

| Rank | Model | Macro-F1 | Macro-recall | Accuracy | Weighted-F1 | Macro-precision |
|---:|---|---|---|---:|---:|---:|
| 1 | **TF-IDF + Linear SVM** | **0.6488** [0.626, 0.671] | **0.6572** [0.634, 0.680] | 0.6715 | 0.6738 | 0.6434 |
| 2 | TF-IDF + LogReg | 0.6477 [0.624, 0.671] | 0.6571 [0.634, 0.682] | 0.6710 | 0.6735 | 0.6417 |
| 3 | VADER | 0.5807 [0.557, 0.603] | 0.5830 [0.560, 0.607] | 0.5970 | 0.5965 | 0.5790 |
| 4 | Majority class | 0.2019 [0.195, 0.209] | 0.3333 (constant) | 0.4345 | 0.2632 | 0.1448 |

**Paired bootstrap: selected SVM minus each other model**

| Compared with | Macro-F1 difference [95% interval] | Resamples where SVM is better | Macro-recall difference [95% interval] |
|---|---|---:|---|
| TF-IDF + LogReg | +0.0011 [−0.017, +0.020] | 54.1% | +0.0001 [−0.019, +0.020] |
| VADER | +0.0681 [+0.041, +0.096] | 100% | +0.0743 [+0.045, +0.103] |
| Majority class | +0.4466 [+0.423, +0.470] | 100% | +0.3239 [+0.301, +0.347] |

Figure 8 (`fig08_baseline_comparison_val.png`) shows these numbers.

**Interpretation**
* **TF-IDF models versus the rest:** both clearly beat VADER and the majority baseline; the
  intervals of the differences exclude zero.
* **SVM versus LogReg:** they are statistically indistinguishable. The difference is 0.001
  macro-F1, its interval spans about ±0.02, and the SVM wins in only 54% of resamples.
* **What the majority baseline shows:** it scores 43.45% accuracy while recognising no
  negative or positive tweet at all. This is why accuracy is not a primary metric.

### 3.2 Training versus validation

| Model | Train macro-F1 | Val macro-F1 | Gap | Train accuracy | Val accuracy |
|---|---:|---:|---:|---:|---:|
| Majority class | 0.2079 | 0.2019 | 0.006 | 0.4531 | 0.4345 |
| VADER | 0.5579 | 0.5807 | −0.023 | 0.5810 | 0.5970 |
| TF-IDF + LogReg | 0.9548 | 0.6477 | **0.307** | 0.9552 | 0.6710 |
| TF-IDF + Linear SVM | 0.8014 | 0.6488 | **0.153** | 0.8069 | 0.6715 |

**Interpretation**
* **Train scores are resubstitution scores** on data the models were fitted to, so they are
  optimistic by construction.
* **LogReg memorises far more:** its uni+bigram model with weak regularisation (C = 4) fits
  train almost perfectly, yet scores the same on val as the much more constrained unigram
  SVM.
* **VADER does no fitting,** so its train and val scores are two independent measurements;
  val happens to be slightly easier for it.

## 4. Per-class performance (val)

| Model | Class | Precision | Recall | F1 | Support | Predicted |
|---|---|---:|---:|---:|---:|---:|
| Linear SVM | negative | 0.5109 | 0.6026 | 0.5529 | 312 | 368 |
| | neutral | 0.6775 | 0.6743 | 0.6759 | 869 | 865 |
| | positive | 0.7419 | 0.6947 | 0.7175 | 819 | 767 |
| LogReg | negative | 0.5027 | 0.6026 | 0.5481 | 312 | 374 |
| | neutral | 0.6761 | 0.6605 | 0.6682 | 869 | 849 |
| | positive | 0.7465 | 0.7082 | 0.7268 | 819 | 777 |
| VADER | negative | 0.5109 | 0.5256 | 0.5182 | 312 | 321 |
| | neutral | 0.5917 | 0.5604 | 0.5757 | 869 | 823 |
| | positive | 0.6343 | 0.6630 | 0.6484 | 819 | 856 |
| Majority | negative | 0.0000 | 0.0000 | 0.0000 | 312 | 0 |
| | neutral | 0.4345 | 1.0000 | 0.6058 | 869 | 2,000 |
| | positive | 0.0000 | 0.0000 | 0.0000 | 819 | 0 |

**Confusion matrices** (rows are the true class, columns the predicted class, in the order
negative / neutral / positive). Figure 9 (`fig09_confusion_matrices_val.png`) shows them
row-normalised; Figure 10 (`fig10_per_class_val.png`) shows the per-class bars.

| Model | True negative | True neutral | True positive |
|---|---|---|---|
| Linear SVM | 188 / 87 / 37 | 122 / 586 / 161 | 58 / 192 / 569 |
| LogReg | 188 / 92 / 32 | 130 / 574 / 165 | 56 / 183 / 580 |
| VADER | 164 / 109 / 39 | 108 / 487 / 274 | 49 / 227 / 543 |

**Observed**
* **Negative is the hardest class for every model** (F1 0.55 for the SVM).
* **Both TF-IDF models catch 60.3% of negatives** (188 of 312), but over-predict the class:
  368–374 predictions for 312 true negatives.
* **Their largest error is neutral predicted as negative:** 122 (SVM) and 130 (LogReg) rows.
* **Positive and neutral are mostly confused with each other** (161–192 rows each way).
* **Negative and positive are rarely confused** with each other (32–58 rows).
* **VADER's main weakness is neutral tweets:** it calls 274 of 869 (31.5%) positive.

**Interpretation**
* **The main difficulty is deciding whether a tweet carries sentiment at all,** not which
  way it points.
* **The negative class needs most attention in Phase 5.** It is the smallest class in train
  (15.6%) and has the weakest precision.

## 5. Hyperparameter search

Figure 11 (`fig11_tuning_val.png`) and `grid_search.csv` cover all 55 settings.

**Observed**
* **The top of both TF-IDF grids is flat:**
  * the five best LogReg settings lie within 0.011 macro-F1 of each other;
  * the five best SVM settings within 0.010.
* **Balanced class weights move the metrics in opposite directions.** The best unweighted
  settings reach:
  * LogReg: macro-F1 0.6447, macro-recall 0.6306, accuracy 0.6865;
  * SVM: macro-F1 0.6434, macro-recall 0.6287, accuracy 0.6840.

  So `balanced` adds about 0.03 macro-recall and costs about 0.015 accuracy.
* **VADER's tuned threshold matters:**
  * At the authors' default *t* = 0.05, VADER reaches macro-F1 0.5607, but its accuracy is
    only 0.5720, because it labels many neutral tweets as sentiment-bearing.
  * At the selected *t* = 0.30: macro-F1 0.5807, accuracy 0.5970.
  * Macro-F1 falls again beyond *t* = 0.40.

**Interpretation**
* **The exact setting chosen inside each flat region is close to noise,** given about
  ±0.02 bootstrap uncertainty.
* **The choice that matters is class weighting.** Weighting by the *train* class counts
  trades a little accuracy for recall on the minority negative class. That is the trade the
  primary metrics ask for.

## 6. Model selection

**Selected: TF-IDF + Linear SVM** (unigrams, C = 0.3, class_weight = balanced, seed 42).
Saved as `models/baselines/tfidf_linear_svm.joblib`, which is git-ignored and hash-recorded in
its model card.

**Approval:** the project owner approved this selection on 2026-12-04, before the test set was
used.

> **Basis of the selection.**
> * **It is not significantly better than LogReg.** On validation the two are statistically
>   tied: +0.0011 macro-F1, 95% interval [−0.017, +0.020]; +0.0001 macro-recall.
> * **The choice rests on two things:**
>   1. The selection rule declared before training, under which it ranks first. That rule
>      was applied as written.
>   2. Practical simplicity: fewer features, stronger regularisation, a smaller
>      train/validation gap, and faster fitting.
> * **No other reading of the evidence is implied.** This is not a claim that the SVM
>   classifies better.

**Why this model**
1. **The rule picks it.** It has the highest val macro-F1 and macro-recall. The rule was
   fixed before training.
2. **It ties with LogReg; at a tie, the simpler model wins:**
   * the SVM uses unigrams only (20,125 features against 97,189);
   * it is more strongly regularised;
   * its train/val gap is half LogReg's (0.15 against 0.31 macro-F1);
   * it fits 4–6× faster (1.4–1.9 s against 8.4–8.6 s per fit, over two runs).

   With equal val performance, the model that memorises less is the safer choice when the
   evaluation data differ from the training data.
3. **Its errors are the most balanced across classes:**
   * neutral recall 0.674, against 0.661 for LogReg;
   * the same negative recall (0.603);
   * slightly lower positive recall (0.695 against 0.708).

   Macro-recall weighs the three classes equally, and the two models are level on it.

**Relation to the distribution shift found in Phase 2.** This reasoning was not used to
tune anything.

* **Val does not represent the test set.**
  * Phase 2 found val distributed like train: label total variation 0.019, out-of-vocabulary
    rate 3.0%.
  * Test differs in class balance, topic (out-of-vocabulary rate 10.0%), length and encoding
    (emoji, curly punctuation).
  * Val results are therefore very likely an **optimistic** estimate of test performance.
    Val cannot rank the models on robustness to that shift.
* **Prior shift alone would not change recall.** If test differed from val *only* in class
  proportions, each class's recall, and so macro-recall, would stay the same in expectation.
  Precision, F1 and accuracy would move with the class mix. This is why macro-recall and
  macro-F1, not accuracy, guide the choice.
* **Balanced weighting helps negatives** without looking at test. It raises recall on the
  class that is smallest in train, and was chosen by val macro-F1.
* **Topic and vocabulary shift will lower recall,** and val cannot measure by how much.
  * Expectation, not measured: a model with fewer, more general features (unigrams, strong
    regularisation) should depend less on train-specific phrases than a large bigram model.
  * This is a reason to prefer the SVM in a tie, not evidence that it is more robust.
* **Emoji:** neither TF-IDF model can use them (train has none, and the token pattern skips
  them). VADER can.

**What argues for LogReg instead:**
* It outputs class probabilities, useful for showing confidence in the Streamlit app.
* An SVM can provide probabilities after calibration fitted on train/val, for example
  `CalibratedClassifierCV`. That is a Phase 5 question.

If you prefer LogReg for this reason, the validation evidence does not argue against it.

## 7. What these results cannot show

* **Selection makes the reported val scores optimistic.** Each model's setting was chosen
  as the best of up to 24 on these same 2,000 rows. An unbiased estimate needs held-out
  data, which is the role of the single final test evaluation.
* **Val is drawn from the same distribution as train** (see §6), so it cannot show how the
  models behave on the shifted test data or on YouTube comments.
* **The uncertainty is real.** About ±0.02 at n = 2,000 is larger than the gap between the two
  best models and than most differences within the grids.
* **Cross-validation was not used:** with the official train/val split, val serves as the
  single development set, as in TweetEval. Cross-validation on train could stabilise tuning
  if needed in Phase 5.
* **These are baselines:** no character n-grams, no embeddings, no handling of emoji or
  negation scope. They set the reference that later models must beat.

## 8. Reproduce

```
commentscope-preprocess          # Phase 3 output (verified against data/MANIFEST.json)
commentscope-train-baselines     # trains, tunes, compares; writes models/, reports/metrics/baselines/, figures 8-11
```

**Reproducibility:**
* Seed 42 is set for numpy and passed to every seeded estimator.
* Rerunning gives identical metrics, selected settings and grid results. Only fit times,
  timestamps and model-file hashes may differ.
* Package versions are recorded under `environment` in `validation_results.json`.
* Model binaries (`models/baselines/*.joblib`) and val predictions are git-ignored. Model
  cards (`*.json`) next to them record parameters, seed, data fingerprints and each binary's
  SHA-256. `predict.load_model` refuses a binary that does not match its card.

## References

* Hutto, C. J., Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment
  Analysis of Social Media Text. ICWSM.
* Barbieri, F. et al. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for
  Tweet Classification. Findings of EMNLP.
* Rosenthal, S., Farra, N., Nakov, P. (2017). SemEval-2017 Task 4: Sentiment Analysis in
  Twitter.
