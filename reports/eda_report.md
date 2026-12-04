# CommentScope — Exploratory Data Analysis of TweetEval Sentiment (Phase 2)

| | |
|---|---|
| Dataset | TweetEval sentiment (SemEval-2017 Task 4A), English tweets, 3 classes |
| Source | `cardiffnlp/tweeteval` @ `4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66`; files verified against SHA-256 in `data/MANIFEST.json` |
| Produced by | `notebooks/01_eda.ipynb` (executed end-to-end in the project `.venv`, Python 3.14.7) |
| Numbers | `reports/metrics/eda_summary.json` — every figure quoted below is copied from that file |
| Figures | `reports/figures/fig01`–`fig07` |
| Generated | 2026-12-04 |

**Reproduce:** `python -m commentscope.data.download` then
`jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output-dir <scratch dir>`.
The notebook is committed **without outputs** (figures are saved to `reports/figures/`, numbers
to `reports/metrics/eda_summary.json`). Re-running reproduces every figure byte-for-byte and the
summary identically apart from `generated_at`. If you execute it in place, clear it before
committing: `jupyter nbconvert --clear-output --inplace notebooks/01_eda.ipynb`.

**Conventions.** Sections separate **Observed** (computed directly from the data) from
**Interpretation** (our reading of the observations; may be wrong, stated with its basis).
Nothing in this phase modifies data: duplicates are counted, not removed, and no model
preprocessing is applied. Raw tweet text is not reproduced here because the data licence is
unresolved (see `data/MANIFEST.json`); examples are referred to by row id.

---

## 1. Structure and split sizes

**Observed.** Each split has the columns `id, split, text, label, label_name`, produced by
`commentscope.data.load` from the paired `*_text.txt` / `*_labels.txt` files.

| Split | Rows | Share of total |
|---|---:|---:|
| train | 45,615 | 76.2% |
| val | 2,000 | 3.3% |
| test | 12,284 | 20.5% |
| **total** | **59,899** | |

These match the split sizes published on the Hugging Face dataset card (Phase 1 check).

![Figure 1](figures/fig01_split_sizes.png)

## 2. Missing and empty values

**Observed.** In all three splits: 0 missing texts, 0 missing labels, 0 empty texts and
0 whitespace-only texts. Every line in every split (45,615 / 2,000 / 12,284) ends with
whitespace. Distinct raw texts: train 45,587 of 45,615; val and test have no exact repeats.

**Interpretation.** The trailing space is a formatting artefact of the source files, not
content. All length measures below therefore ignore leading and trailing whitespace.

## 3. Sentiment distribution by split

**Observed.**

| Split | negative | neutral | positive |
|---|---:|---:|---:|
| train | 7,093 (15.55%) | 20,673 (45.32%) | 17,849 (39.13%) |
| val | 312 (15.60%) | 869 (43.45%) | 819 (40.95%) |
| test | 3,972 (32.33%) | 5,937 (48.33%) | 2,375 (19.33%) |

Neutral is the largest class in every split. Validation proportions are close to training;
test has about twice the negative share and half the positive share of training.

![Figure 2](figures/fig02_label_distribution.png)

Comparison of label distributions (χ² test of homogeneity, 2 d.f.; effect sizes):

| Pair | χ² | p-value | Cramér's V | Total variation | Jensen–Shannon distance |
|---|---:|---:|---:|---:|---:|
| train vs val | 3.10 | 0.212 | 0.008 | 0.019 | 0.017 |
| train vs test | 2,531.5 | < 10⁻³⁰⁰ (underflows to 0) | 0.209 | 0.198 | 0.216 |
| val vs test | 528.6 | 1.6 × 10⁻¹¹⁵ | 0.192 | 0.216 | 0.226 |

**Interpretation.** The label distributions of train and val are statistically
indistinguishable at this sample size; test differs substantially (about 20% of
probability mass would have to move to match train). This is a property of the official
benchmark splits, not of our processing. Section 9 discusses what it means for evaluation.

## 4. Comment lengths

**Observed — characters as stored** (leading/trailing whitespace removed):

| Split | mean | sd | min | p05 | median | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 106.9 | 26.3 | 10 | 57 | 113 | 141 | 200 |
| val | 107.5 | 26.2 | 28 | 57 | 113 | 141 | 170 |
| test | 91.3 | 30.0 | 6 | 38 | 95 | 135 | 141 |

**Observed — words** (whitespace-separated):

| Split | mean | sd | min | p05 | median | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 19.2 | 4.9 | 1 | 11 | 20 | 27 | 35 |
| val | 19.4 | 5.0 | 4 | 10 | 20 | 27 | 31 |
| test | 14.9 | 5.6 | 1 | 6 | 15 | 24 | 32 |

Two-sample Kolmogorov–Smirnov statistic D (0 = identical distributions, 1 = disjoint):
train vs val D = 0.029 (characters, p = 0.085) and 0.025 (words, p = 0.193);
train vs test D = 0.204 (characters) and 0.312 (words); val vs test D = 0.225 and 0.331
(all test comparisons p < 10⁻⁷⁶).

![Figure 3](figures/fig03_length_ecdf.png)

**Observed — lengths above 140 characters.** 5.66% of train and 5.65% of val tweets exceed
140 stored characters, versus 0.02% of test. When each literal `\uXXXX` escape and each HTML
entity is counted as one character (§5), the train/val shares fall to 2.57% / 2.45%, the train
maximum falls from 200 to 168 and the val maximum from 170 to 149; test is unchanged (max 141).

**Observed — a length spike near 113–116 characters** (visible as the steep step in Figure 3):

| Split | Most common lengths (count) | At the peak length: ends with `...` | ends with `…` |
|---|---|---:|---:|
| train | 113 (1,458), 115 (1,230), 116 (1,162), 114 (1,135), 140 (1,044) | 51.6% | 0.0% |
| val | 113 (62), 115 (54), 117 (53), 114 (46), 137 (43) | 51.6% | 0.0% |
| test | 116 (561), 115 (324), 114 (231), 112 (208), 113 (207) | 3.7% | 67.7% |

Across whole splits, 10.14% of train and 9.20% of val tweets end with three ASCII dots and
none with the single ellipsis character `…`; in test 3.20% end with `...` and 10.47% with `…`.

**Interpretation.** (a) Test tweets are markedly shorter. (b) The clustering of lengths with
a trailing ellipsis is consistent with text that was truncated before annotation (for example
shortened shares or retweets), so roughly one tweet in ten may be incomplete. We have not
verified the cause. (c) The same truncation marker is written as `...` in train/val but as `…`
in test, a second encoding difference alongside those in §5.

**Observed — length by sentiment** (median words; mean in parentheses):

| Split | negative | neutral | positive |
|---|---:|---:|---:|
| train | 21 (20.2) | 19 (19.0) | 19 (19.1) |
| val | 21 (20.3) | 20 (19.2) | 20 (19.4) |
| test | 17 (16.8) | 14 (14.0) | 13 (13.8) |

![Figure 4](figures/fig04_words_by_sentiment.png)

**Interpretation.** Negative tweets are slightly longer than the other classes in every split.
The difference is small relative to the spread, so length alone is a weak signal; it is not a
reason to add length features.

## 5. Surface features and encoding differences

**Observed.** Percentage of tweets containing each feature:

| Feature | train | val | test |
|---|---:|---:|---:|
| literal `\uXXXX` escape written as text | 11.21 | 10.30 | 0.00 |
| non-ASCII character | 0.00 | 0.00 | 21.19 |
| emoji | 0.00 | 0.00 | 6.59 |
| HTML entity (`&amp;`, `&lt;`, …) | 4.22 | 4.40 | 0.08 |
| wrapped in double quotes | 13.92 | 13.00 | 0.15 |
| ends with `...` | 10.14 | 9.20 | 3.20 |
| ends with `…` | 0.00 | 0.00 | 10.47 |
| `@user` placeholder | 28.84 | 30.50 | 39.47 |
| other `@mention` | 0.79 | 0.90 | 2.21 |
| URL | 0.19 | 0.15 | 3.06 |
| hashtag | 18.69 | 17.60 | 39.28 |
| exclamation mark | 20.60 | 21.80 | 12.66 |
| question mark | 12.19 | 12.05 | 11.25 |
| all-caps word (3+ letters) | 22.15 | 21.65 | 20.22 |

The literal escapes are six ASCII characters (backslash, `u`, four hex digits), not encoded
characters. Only two codes occur:

| Code | Decodes to | train | val | test |
|---|---|---:|---:|---:|
| `,` | `,` (comma) | 4,664 | 179 | 0 |
| `’` | `’` (right single quotation mark) | 4,408 | 181 | 0 |

![Figure 5](figures/fig05_surface_features.png)

**Interpretation.** Train and validation contain no non-ASCII characters at all, while test
contains them in 21% of tweets. Combined with the escapes and HTML entities found only in
train/val, this indicates the splits went through different text pipelines upstream. We cannot
tell from the files whether other non-ASCII content (such as emoji) was removed from train/val.
Practical consequences:

* A word such as `don’t` is tokenised as `don` + `u2019t`, so negations with a curly
  apostrophe are fragmented in train/val but intact in test. `u2019t` is the second most
  distinctive negative term in train (§6), and `u002c` is the second most frequent term in train.
* A model trained on train/val has never seen an emoji or a non-ASCII character, yet 6.6% of
  test tweets contain an emoji.

## 6. Vocabulary and frequent terms

Tokens come from `eda_tokens` (lower-cased words; hashtags and mentions keep their prefix).
This tokeniser is descriptive only.

**Observed.**

| Split | tokens | types | hapax types | types unseen in train | share of tokens unseen in train |
|---|---:|---:|---:|---:|---:|
| train | 889,002 | 46,853 | 26,490 | — | — |
| val | 39,368 | 7,463 | 4,567 | 1,150 | 2.98% |
| test | 184,725 | 22,550 | 13,215 | 10,338 | 9.99% |

Type–token ratios (train 0.053, val 0.190, test 0.122) depend strongly on corpus size and are
not comparable across splits; they are reported for completeness only.

Top terms (after removing scikit-learn's English stop words, tokens shorter than 2
characters, pure numbers, `@user` and HTML-entity residue): 14 of the top 15 val terms are
also in the train top 15, against 5 of the top 15 test terms. Train/val rankings are led by
*tomorrow*, *u002c*, *just*, *day*, *going* and weekday names; test by *trump*, *just*,
*like*, *people*, *it's*, with *obama*, *vote* and *kim* also in its top 15.

![Figure 6](figures/fig06_top_terms_by_split.png)

Terms most associated with each class in **train** (weighted log-odds with informative
Dirichlet prior, Monroe et al. 2008; terms with ≥ 20 occurrences in the class; validation
and test not used):

* negative — *fuck* (z 9.5), *u2019t* (9.0), *shit* (8.4), *worst* (8.1), *muslims* (7.2), *hate* (7.1), *sad* (6.9)
* neutral — *sox* (6.4), *gucci* (6.0), *madrid* (5.7), *white* (5.5), *kasich* (4.4), *john* (4.2)
* positive — *happy* (17.6), *love* (17.1), *good* (16.3), *great* (14.6), *best* (14.5), *excited* (13.0)

![Figure 7](figures/fig07_distinctive_terms_train.png)

**Interpretation.**

* Positive vocabulary is strongly and generically marked (high z-scores for common sentiment
  words). Neutral is characterised by named entities and topics rather than sentiment words.
  Negative mixes profanity and sentiment words with topic terms (*muslims*, *ira*, *haram*).
  Those topic terms may be associated with negativity in this sample's topic mix rather than
  being sentiment words, which is a risk of spurious correlation for bag-of-words models.
* The topical vocabulary of test differs from train/val (5/15 overlap, 10% of test tokens
  unseen in train). Models that rely on topic words are likely to transfer less well to test
  than validation scores suggest. The same concern applies, more strongly, to YouTube comments.

## 7. Duplicate texts and conflicting labels

Groups are formed after `normalise_for_dedup` (Unicode NFKC, case-folding, whitespace
collapsed). Nothing is removed in this phase.

**Observed.**

| | train | val | test |
|---|---:|---:|---:|
| rows | 45,615 | 2,000 | 12,284 |
| exact duplicate rows (extra copies) | 28 | 0 | 0 |
| distinct normalised texts | 45,585 | 2,000 | 12,280 |
| normalised duplicate rows (extra copies) | 30 | 0 | 4 |
| duplicate groups | 26 | 0 | 3 |
| groups with one label | 23 | 0 | 0 |
| groups with conflicting labels | 3 | 0 | 3 |
| rows in conflicting groups | 6 | 0 | 7 |

Conflicting groups (row ids): train `16929/18334` (neutral, positive), `16293/43865`
(neutral, positive), `28331/45079` (negative, neutral); test `01601/05188/07777`,
`00425/05202`, `05378/09762` (all negative, neutral). No text occurs in more than one split
(Phase 1 cross-split check, also after normalisation).

**Projected effect of the approved Phase 3 policy (train only).** Keeping one row per
normalised text and dropping every row of a conflicting group would leave **45,582** of
45,615 training rows (−33: 27 surplus copies from the 23 consistent groups, plus all 6 rows of
the 3 conflicting groups). Validation and test remain unchanged at 2,000 and 12,284.

**Interpretation.** Duplication is negligible in volume (< 0.1% of train). The conflicting
groups are a small, direct sign of annotation noise: identical texts received different
labels. The test conflicts (7 rows) are left in place under the policy. They cap attainable
test accuracy only trivially, but show the official labels are not noise-free.

## 8. Summary of train / validation / test differences

| Aspect | train vs val | train vs test |
|---|---|---|
| Class priors | ~equal (TV 0.019) | shifted: negative 15.6% → 32.3%, positive 39.1% → 19.3% (TV 0.198) |
| Length | ~equal (KS D ≤ 0.029) | test shorter: median 20 → 15 words (KS D 0.312) |
| Text encoding | same (escapes, entities, ASCII only) | different (real Unicode, emoji, `…`; no escapes/entities) |
| Vocabulary | 3.0% of val tokens unseen in train | 10.0% of test tokens unseen in train |
| Topics (top-15 terms) | 14/15 shared | 5/15 shared |

**Interpretation.** Validation is a near-replica of training in every measured respect; test
is not. Validation scores will therefore estimate in-distribution performance and are likely
to **overestimate** test performance. Validation is still the right set for model selection,
because test must not be used for tuning, but the gap should be expected and reported, not
treated as a bug.

## 9. The test-set prior shift and the choice of metrics

For a classifier with per-class recalls *r*꜀ evaluated on a set with class priors π꜀:

* **accuracy** = Σ꜀ π꜀ · r꜀, so it changes when the priors change even if the classifier does not;
* **macro-recall** = (1/K) Σ꜀ r꜀, which does not depend on the priors. It is the official
  TweetEval sentiment metric;
* **macro-F1** averages per-class F1. Per-class recall is prior-free but per-class precision
  is not, so macro-F1 still changes with the priors, through precision.

**Observed — label-only reference** ("always predict *neutral*", the train majority class; no
model and no text involved):

| Split | accuracy | macro-recall | macro-F1 |
|---|---:|---:|---:|
| train | 0.4532 | 0.3333 | 0.2079 |
| val | 0.4345 | 0.3333 | 0.2019 |
| test | 0.4833 | 0.3333 | 0.2172 |

**Interpretation and implications.**

1. A predictor with no information about the text reaches **48.3% test accuracy**, higher
   than its train or val accuracy, simply because neutral is more common in test. Accuracy
   therefore cannot be the headline metric: on test, the no-information reference already
   scores 0.483, not 0.333.
2. Macro-recall is exactly 1/3 for any constant predictor on every split, which makes it a
   prior-independent floor. We use **macro-F1 and macro-recall as joint primary metrics**:
   macro-recall for comparability with TweetEval, macro-F1 because it also penalises poor
   precision. Accuracy, per-class precision/recall/F1 and confusion matrices are reported
   alongside them.
3. Because test has twice the share of negatives, recall on the **negative** class (the
   minority class in train at 15.6%) carries more weight in test accuracy than in train or val
   accuracy. Models that under-predict negatives will lose more on test than validation suggests.
4. **Leakage guard.** This analysis has looked at the test label distribution descriptively.
   That knowledge must **not** be used to set class weights, decision thresholds or priors.
   Any such choice (e.g. `class_weight="balanced"`) must be justified and selected on
   validation only, and the test set evaluated once at the end.

## 10. Implications for later phases (proposals for approval — not applied)

**Phase 3, preprocessing.** All of these are stateless rules applied identically to every split,
so they introduce no leakage:

* Decode the two literal escapes (`,` → `,` and `’` → `’`) and HTML entities
  (`html.unescape`), then normalise apostrophes so `don’t` and `don't` match.
* Map both ellipsis forms (`...` and `…`) to one form.
* Decide explicitly how to treat emoji (e.g. convert to text names). Train contains none, so
  emoji signal at inference can only help if they map to words seen in training.
* Keep negations, and keep stop-word removal off by default, as already planned. Strip the
  trailing whitespace.
* Apply the approved duplicate policy to train only (projected 45,615 → 45,582 rows).

**Phase 4/5, modelling and evaluation.**

* Select models on validation macro-F1 and macro-recall.
* Report test results once, with bootstrap confidence intervals and the constant-prediction
  reference from §9 as a floor.
* Report the gap between validation and test results as expected, given §8.

## 11. Limitations

* **Tokeniser.** The EDA tokeniser is a simple regular expression. Term statistics would differ
  under the model tokeniser. The scikit-learn stop-word list used for rankings removes
  negations; that only affects the rankings, not any model.
* **Duplicates.** Only duplicates that are identical after normalisation are detected.
  Near-duplicates (e.g. the same text with a different link or a single word changed) are not
  measured.
* **Truncation.** The truncation reading in §4 is an inference from lengths and trailing
  ellipses. We have not verified it against the original tweets.
* **Statistical tests.** With tens of thousands of rows, almost any difference is "significant".
  Effect sizes (Cramér's V, total variation, KS D) are the meaningful quantities, and the
  p-values are reported for completeness.
* **Annotation quality.** Annotation quality is unknown beyond the 6 conflicting groups.
  Inter-annotator agreement is not available in the distributed files.
* **Domain.** Every observation is about tweets. YouTube comments, the deployment domain, are
  not analysed here (no labelled YouTube data exists in the project). Section 8's evidence
  that test is already out of distribution suggests YouTube performance should not be
  inferred from test scores.
* **Content.** Term charts contain profanity and identity terms because they reflect the
  data. Their presence among "negative" terms describes the corpus, not a judgement.

## References

* Barbieri, F., Camacho-Collados, J., Espinosa-Anke, L., Neves, L. (2020). TweetEval: Unified
  Benchmark and Comparative Evaluation for Tweet Classification. *Findings of EMNLP 2020*.
* Rosenthal, S., Farra, N., Nakov, P. (2017). SemEval-2017 Task 4: Sentiment Analysis in Twitter.
  *Proceedings of SemEval-2017*, 502–518.
* Monroe, B. L., Colaresi, M. P., Quinn, K. M. (2008). Fightin' Words: Lexical Feature Selection
  and Evaluation for Identifying the Content of Political Conflict. *Political Analysis* 16(4), 372–403.
