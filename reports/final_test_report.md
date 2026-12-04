# CommentScope — FINAL HOLDOUT RESULTS: Official Test Split

> **Final holdout results.** These are the only results on the official TweetEval test split.
> The test split was evaluated **once**, on 2026-12-04, with the model approved on validation
> in Phase 4. Nothing was retrained, tuned, switched or changed after the test results were
> seen. All diagnostic analyses in §5 are explanations only.

> **Scope: Twitter, not YouTube.** These are results on TweetEval, a benchmark of English
> **tweets** (SemEval-2017 Task 4A). They do **not** establish validated performance on
> YouTube comments, the project's eventual target. YouTube comments differ in length, style,
> topic and platform conventions, and no labelled YouTube data has been evaluated. Any
> YouTube performance would have to be measured separately.

| | |
|---|---|
| Model | TF-IDF + Linear SVM — unigrams, C = 0.3, `class_weight = balanced`, seed 42 (approved 2026-12-04) |
| Basis of selection | The predeclared validation rule and practical simplicity. It was statistically tied with TF-IDF + LogReg on validation (paired difference +0.0011 macro-F1, 95% CI [−0.017, 0.020]). This is **not** a significant advantage. |
| Trained on | Processed train (45,579 rows), Phase 4; loaded unchanged from `models/baselines/tfidf_linear_svm.joblib` |
| Evaluated on | Official test split, processed (12,284 rows; every row kept, none filtered) |
| Code | `src/commentscope/models/final_eval.py`, `models/evaluation.py`, `analysis/final_test_figures.py` |
| Run | `commentscope-evaluate-test` (single-use; it refuses to run if final results already exist) |
| Numbers | `reports/metrics/final_test/final_test_results.json`, `classification_report_test.txt` — every number below is copied from these files |
| Figures | `reports/figures/fig12`–`fig15` (redrawn from the saved results after the run; see §6) |
| Post-run provenance | `reports/metrics/final_test/provenance_addendum.json` (captured after the run; see §6) |

The report separates **Observed** (computed) from **Interpretation**.

---

## 1. Protocol

Everything in the run was fixed in `configs/default.yaml` → `final_evaluation` before the
test split was read: the model, the approved parameters, the seed, the bootstrap settings
and the diagnostic slices. The run then did the following, in order:

1. **Raw data check.** All seven raw files were checked against `data/MANIFEST.json`. The
   SHA-256 hashes of the two raw test files were recorded.
2. **Model check, before any test access.**
   * The model binary must match the SHA-256 in its model card.
   * The card and the fitted pipeline must both show unigrams, C = 0.3, balanced and seed 42.
   * The train/val fingerprints in the card must match the current processed manifest.
   * Any mismatch stops the run, and tests confirm that the test split is then never loaded.
3. **Validation reproduction.** The loaded model re-predicted validation. Its confusion
   matrix had to equal the Phase 4 record exactly, and it did. This proves the evaluated
   model is the one that was selected.
4. **Single test pass.**
   * The processed test file was loaded with its SHA-256 verified.
   * The model predicted it once, and the metrics, 2,000-resample bootstrap intervals and
     slices were computed from those predictions.
5. **Raw data re-check.** The raw test files were hashed again; they were unchanged. The full
   manifest check passed.
6. **Single-use lock.** `final_test_results.json` now exists, so the run refuses to execute
   again.

Row-level test predictions (ids and labels only) are saved to
`models/final_test/test_predictions.parquet`, which is git-ignored.

## 2. Headline results (Observed)

**Table 1. Test (final holdout) versus validation, same fixed model.** 95% percentile
bootstrap intervals, 2,000 resamples per split.

| Metric | Validation (n = 2,000) | **Test (n = 12,284)** | Test − validation: direct difference [95% CI] |
|---|---|---|---|
| **Macro-F1** (primary) | 0.6488 [0.6259, 0.6719] | **0.5902 [0.5810, 0.5992]** | −0.0585 [−0.0826, −0.0344] |
| **Macro-recall** (primary; TweetEval's official metric) | 0.6572 [0.6335, 0.6809] | **0.5957 [0.5864, 0.6050]** | −0.0616 [−0.0871, −0.0367] |
| Accuracy | 0.6715 [0.6500, 0.6930] | **0.5966 [0.5879, 0.6053]** | −0.0749 [−0.0975, −0.0531] |
| Weighted-F1 | 0.6738 [0.6528, 0.6949] | **0.5972 [0.5884, 0.6059]** | −0.0766 [−0.0992, −0.0549] |
| Macro-precision | 0.6434 [0.6212, 0.6662] | 0.5863 [0.5773, 0.5955] | — |

* **The difference column** is the direct difference between the two point estimates
  (test minus validation), computed from unrounded values in the results file.
* **The bracketed interval** is the 2.5th–97.5th percentile of (test resample − validation
  resample) from the independent bootstraps of the two splits
  (`test_minus_validation` in the results file).
* **Bootstrap means.** The results file also stores the mean of those bootstrap differences.
  It differs slightly from the direct difference: −0.0582 for macro-F1 and −0.0613 for
  macro-recall; equal to 4 decimals for accuracy and weighted-F1.
* **Not a formal test.** These intervals are Monte Carlo summaries. For reference, always
  predicting "neutral" on test
gives accuracy 0.4833, macro-recall 0.3333 and macro-F1 0.2172 (Phase 2 EDA).

**Table 2. Test per-class results** with 95% bootstrap intervals; validation in brackets.

| Class | Support | Predicted | Precision | Recall | F1 |
|---|---|---|---|---|---|
| negative | 3,972 | 4,289 | 0.5698 [0.555, 0.584] (val 0.5109) | 0.6153 [0.601, 0.630] (val 0.6026) | 0.5917 [0.579, 0.604] (val 0.5529) |
| neutral | 5,937 | 5,486 | 0.6387 [0.626, 0.651] (val 0.6775) | 0.5902 [0.577, 0.603] (val 0.6743) | 0.6135 [0.603, 0.624] (val 0.6759) |
| positive | 2,375 | 2,509 | 0.5504 [0.531, 0.570] (val 0.7419) | 0.5815 [0.562, 0.602] (val 0.6947) | 0.5655 [0.549, 0.582] (val 0.7175) |

**Table 3. Test confusion matrix** (rows = true class, columns = predicted class). See Figure 12.

| true \ predicted | negative | neutral | positive |
|---|---|---|---|
| negative | **2,444** | 1,252 | 276 |
| neutral | 1,581 | **3,504** | 852 |
| positive | 264 | 730 | **1,381** |

![Figure 12](figures/fig12_confusion_val_test.png)

![Figure 13](figures/fig13_metrics_val_vs_test.png)

## 3. Class distribution: test versus validation (Observed)

**Table 4. Class mix (share of rows).** Train is after Phase 3 deduplication. See Figure 14.

| Split | negative | neutral | positive | n |
|---|---|---|---|---|
| Train (true) | 15.6% (7,091) | 45.3% (20,650) | 39.1% (17,838) | 45,579 |
| Validation (true) | 15.6% (312) | 43.5% (869) | 41.0% (819) | 2,000 |
| **Test (true)** | **32.3%** (3,972) | **48.3%** (5,937) | **19.3%** (2,375) | 12,284 |
| Test (predicted) | 34.9% (4,289) | 44.7% (5,486) | 20.4% (2,509) | 12,284 |

![Figure 14](figures/fig14_class_distribution_test.png)

The test split has about twice the negative share of validation and half the positive share.
The Phase 2 EDA had already shown this (val vs test χ² = 528.6, Cramér's V = 0.19). It was not
used for any decision: class weights are "balanced" from **train** counts only.

**Table 5. How much of the accuracy drop is class mix?** Accuracy is Σ (class share × class
recall), so the change splits exactly into two parts.

| Component | Value |
|---|---|
| Validation accuracy | 0.6715 |
| Test accuracy | 0.5966 |
| Total change | −0.0749 |
| Class-mix effect: Σ (π_test − π_val) · recall_val | −0.0164 (22%) |
| Per-class-recall effect: Σ π_test · (recall_test − recall_val) | −0.0584 (78%) |
| Test accuracy re-weighted to the validation class mix | 0.5905 |

**Interpretation:**
* **In this accounting, the class shift is only a small part of the drop.** Macro-recall does
  not depend on class proportions, yet it also fell: the direct difference is −0.0616, 95% CI
  [−0.0871, −0.0367]. Re-weighting test
  accuracy to the validation mix gives 0.5905, still well below 0.6715. Most of the drop is
  lower **per-class recall** on test, for neutral (0.674 → 0.590) and positive
  (0.695 → 0.582). Negative recall did not fall (0.603 → 0.615).
* **The class mix does move precision.** Positive precision fell from 0.742 to 0.550 and
  negative precision rose from 0.511 to 0.570. When positive tweets are rarer, the same
  error rates produce a larger share of false positives among positive predictions, and the
  reverse holds for negative. The confusion matrix shows this: 852 of the 2,509 positive
  predictions are true neutral tweets.
* **The predicted mix follows the true test mix closely** (34.9 / 44.7 / 20.4 vs
  32.3 / 48.3 / 19.3), even though the model was trained on a 15.6 / 45.3 / 39.1 mix. The
  model does not simply impose the train prior. That is consistent with its balanced class
  weights, though this run does not isolate their effect.

## 4. Text differences from the EDA

The Phase 2 EDA found that test texts differ from train/val, not just the labels.

**Table 6. EDA text differences** (raw text; from `eda_summary.json`).

| Property | Train | Validation | Test |
|---|---|---|---|
| Token OOV rate vs train vocabulary | — | 3.0% | **10.0%** |
| Top-15 terms shared with train | — | 14 | **5** |
| Median words per tweet | 20 | 20 | **15** |
| Contains emoji | 0% | 0% | **6.6%** |
| Contains a non-ASCII character | 0% | 0% | **21.2%** |
| Ends with "..." / "…" | 10.1% / 0% | 9.2% / 0% | 3.2% / **10.5%** |
| Literal `\u2019` / `\u002c` escapes | yes | yes | none |

Phase 3 cleaning was designed to absorb the encoding differences: it decodes the literal
escapes, standardises apostrophes and converts "…" to "...". The vocabulary, length and emoji
differences remain. §5 shows how errors are distributed across them; it does not isolate
their effects.

## 5. Diagnostic slices (Observed; explanation only)

The slices were declared in the config before the test split was read, based on the EDA. They
are computed on cleaned text, the same text the model sees. That is why the non-ASCII and "..."
shares differ from the raw-text EDA in Table 6.

* **OOV share** is the fraction of a tweet's tokens that are outside the model's own fitted
  vocabulary (20,125 unigrams, min_df = 2). Every test tweet had at least one token.
* **Slices overlap**, and their class mixes differ, which affects macro-F1 within a slice.
  They describe where errors concentrate; they do not establish causes.

**Table 7. Test macro-F1 by slice**, with validation where the slice is non-empty. See Figure 15.

| Slice | Test n (share) | Test macro-F1 | Test recall neg / neu / pos | Val n | Val macro-F1 |
|---|---|---|---|---|---|
| All rows | 12,284 (100%) | 0.5902 | 0.615 / 0.590 / 0.581 | 2,000 | 0.6488 |
| OOV share 0–10% | 5,629 (45.8%) | **0.6013** | 0.654 / 0.538 / 0.640 | 1,742 (87.1%) | 0.6526 |
| OOV share >10–25% | 4,588 (37.4%) | 0.5873 | 0.607 / 0.606 / 0.560 | 235 (11.8%) | 0.6089 |
| OOV share >25–50% | 1,812 (14.8%) | 0.5340 | 0.467 / 0.654 / 0.479 | 22 (1.1%) | 0.6893 |
| OOV share >50–100% | 255 (2.1%) | **0.4965** | 0.436 / 0.743 / 0.324 | 1 | (n = 1) |
| Contains emoji: yes | 809 (6.6%) | 0.5877 | 0.658 / 0.521 / 0.611 | 0 | — |
| Contains emoji: no | 11,475 (93.4%) | 0.5867 | 0.613 / 0.593 / 0.576 | 2,000 | 0.6488 |
| Non-ASCII (cleaned): yes | 1,199 (9.8%) | 0.5973 | 0.639 / 0.579 / 0.594 | 0 | — |
| Non-ASCII (cleaned): no | 11,085 (90.2%) | 0.5872 | 0.614 / 0.591 / 0.579 | 2,000 | 0.6488 |
| Ends with "...": yes | 1,681 (13.7%) | 0.5749 | 0.615 / 0.575 / 0.574 | 184 | 0.5658 |
| Ends with "...": no | 10,603 (86.3%) | 0.5924 | 0.615 / 0.593 / 0.583 | 1,816 | 0.6489 |
| 1–10 words | 2,973 (24.2%) | 0.5805 | 0.569 / 0.653 / 0.557 | 102 | 0.7047 |
| 11–20 words | 7,147 (58.2%) | 0.5855 | 0.593 / 0.597 / 0.583 | 1,004 | 0.6449 |
| 21+ words | 2,164 (17.6%) | 0.5628 | 0.689 / 0.417 / 0.628 | 894 | 0.6414 |

![Figure 15](figures/fig15_test_slices.png)

**Interpretation:**
* **Lower scores are associated with a higher share of unseen words.** This is the
  strongest association among the slices, but it is an observed association, not a measured
  cause.
  * 87% of validation tweets have at most 10% unseen tokens, against 46% of test tweets.
    16.8% of test tweets are more than 25% unseen, against 1.2% of validation.
  * Test macro-F1 is lower in slices with a higher OOV share: 0.601 → 0.587 → 0.534 → 0.497.
  * In the high-OOV slices, predictions lean towards neutral: neutral recall reaches 0.743
    while positive recall falls to 0.324.
  * This matches the EDA's 10% OOV rate and the low overlap in top terms (5 of 15), and is
    consistent with test tweets covering different topics than train.
* **Vocabulary unfamiliarity cannot be isolated here.** High-OOV slices also differ in class
  mix (the >50% slice is 70% neutral), and are likely to differ in topic, length and
  annotation as well. A slice analysis cannot separate these.
  * Even the best-covered test tweets (0–10% OOV) score 0.601, below the 0.653 of the
    matching validation slice. So the drop is not confined to tweets with unfamiliar words.
  * Other differences between the splits, such as topic, harder examples or labelling, may
    contribute. This analysis cannot tell them apart.
* **Emoji and non-ASCII text do not hurt measurably** (0.588 vs 0.587; 0.597 vs 0.587).
  * The token pattern (`\w`-based) does not produce emoji tokens, so the model ignores emoji.
    They do no harm, but their sentiment signal is unused.
  * Emoji tweets are 43.9% positive, against 17.6% of the others. That signal is available
    to a later model that tokenises emoji.
* **Truncated tweets (ending "...") are harder in both splits:** test 0.575 vs 0.592, val
  0.566 vs 0.649. Cleaning keeps the truncation marker (Phase 3), but the missing text is gone.
* **Short tweets are not the main problem.** Test tweets are shorter (median 15 vs 20 words),
  but 1–10-word test tweets score close to the overall figure (0.581). Long test tweets
  (21+ words) score lowest of the length slices (0.563). They are 49% negative, and their
  neutral recall is 0.417.
* **Conflicting test labels:**
  * Phase 3 found 3 groups of identical cleaned test texts with different gold labels
    (7 rows). The model must give identical texts the same prediction, so at most 4 of the
    7 can be correct. It got 3 right.
  * The effect on the metrics is negligible (7 of 12,284 rows). As instructed, the rows were
    kept and not used for any decision.

## 6. Reproducibility record

| Item | Value |
|---|---|
| Evaluated at | 2026-12-04T17:09:09+00:00 |
| Model file SHA-256 | `ab0765aa533fd51d1d771b14ef0e575355e36d669cab7ae6fe17698efc381c99` (matches its model card) |
| Model parameters | ngram_range (1, 1), C = 0.3, class_weight balanced, LinearSVC random_state 42, TF-IDF vocabulary 20,125 |
| Seed | 42. Test bootstrap seed 42; validation bootstrap seed 43, so the two splits draw independently. |
| Processed manifest SHA-256 | `7c684b62f8c8e436444ae0d5fa441a1824eaac150eace616b646b713278f771a` (the same manifest the model was trained against) |
| Processed test.parquet SHA-256 | `aac579f8992470ed77af3e458cfdb0c734bff4509d86ae5357af0bb965dc6efe` (12,284 rows) |
| Processed val.parquet SHA-256 | `841acfe27646805c0d00acb560ea4de494339dee0b0b7a538b9f5a14acafe043` (2,000 rows) |
| Raw test_text.txt SHA-256 | `09a93a55c63fd93f97485ef7302889d7edb4091cd49733aa37da094f0bfa0675` (unchanged before and after; matches `data/MANIFEST.json`) |
| Raw test_labels.txt SHA-256 | `6afb4afe9374d1f983bcf9a7c79b108d0f37fdf020a83f30488309bed215db9d` (unchanged before and after) |
| Cleaning version | 1.0.0 |
| Evaluation config | `final_evaluation` section of `configs/default.yaml`, copied into the results JSON |
| Environment | Python 3.14.7; scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, emoji 2.16.0, vaderSentiment 3.3.2 (recorded in the JSON at run time). joblib 1.6.0 and pyarrow 26.0.1 were **not** captured by the run; they were read from the same `.venv` afterwards and are recorded only in the post-run addendum. |
| Code state at the run | Commit `88c752d` (Phase 4), with the final-evaluation code not yet committed (`dirty: true` in the JSON). The addendum lists those files with their current hashes and modification times. |

**Post-run changes, disclosed.**
* After the evaluation finished, `src/commentscope/analysis/final_test_figures.py` was
  modified. The change was presentation only: Figure 15's value labels moved into one column
  clear of the reference line, and the "21-1000" word-count label is displayed as "21+".
* All four figures (12–15) were then redrawn from the saved `final_test_results.json`. The
  evaluation was **not** re-run, and neither the test split nor any model was read.
* The results JSON and the classification report are unchanged since the run.
* `reports/metrics/final_test/provenance_addendum.json` was written later still. It holds the
  results file's SHA-256, the joblib and pyarrow versions, and the hashes and modification
  times of the evaluation files that were uncommitted at run time. Modification times
  indicate, but do not prove, which files were unchanged since before the run.
* The bootstrap seeds (test 42, validation 43) are confirmed from the evaluation code
  (`final_eval.py`, lines 217–218), not from the run-time metadata.

**Reproducing.** `commentscope-evaluate-test` refuses to run while
`reports/metrics/final_test/final_test_results.json` exists. Repeating the evaluation means
deliberately deleting that file, or calling `run_final_evaluation(config, allow_rerun=True)`.
Either is a conscious decision to touch the holdout again. Figures can be redrawn from the
saved JSON without any data access, using `make_final_figures`.

## 7. Conclusion

* **Final result.** On the official TweetEval test split, the approved TF-IDF + Linear SVM
  baseline scores:

  | Metric | Test result [95% CI] |
  |---|---|
  | Macro-F1 | 0.590 [0.581, 0.599] |
  | Macro-recall | 0.596 [0.586, 0.605] |
  | Accuracy | 0.597 [0.588, 0.605] |

  This is about 0.06 below validation on both primary metrics (direct differences −0.0585
  and −0.0616). For both, the 95% interval for the test − validation difference excludes zero.
* **What is associated with the drop.** The test split differs from train and validation in
  class mix, vocabulary, length and topic.
  * By exact accounting, the class-mix change is about a fifth of the accuracy drop; the
    rest is lower per-class recall.
  * Lower test scores go with a higher share of words the model has not seen. This analysis
    cannot separate that from the other distribution differences, and even well-covered
    test tweets score below validation.
* **Scope.** These are TweetEval (Twitter) results. They do **not** establish validated
  performance on YouTube comments, which must be measured separately before any claim about
  them is made.
* **What it means for later phases.** These observations suggest trying models that rely
  less on the training vocabulary, such as subword or pretrained representations and emoji
  tokens. They are observations for the next phase, not changes to this result. This number
  is the baseline's final holdout score and will not be revised.
