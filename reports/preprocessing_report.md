# CommentScope — Preprocessing of TweetEval Sentiment (Phase 3)

| | |
|---|---|
| Code | `src/commentscope/preprocessing/` — `clean.py` (text cleaning), `dedup.py` (training duplicate policy), `evidence.py` (measurements behind the quotation-mark decisions), `build.py` (pipeline and provenance) |
| Run | `commentscope-preprocess` (or `python -m commentscope.preprocessing.build`) |
| Inputs | Raw files under `data/raw/tweeteval_sentiment/`, verified against `data/MANIFEST.json` before **and** after the build |
| Outputs | `data/processed/tweeteval_sentiment/{train,val,test}.parquet`, `train_removed.parquet`, `manifest.json` (git-ignored: they contain tweet text) |
| Numbers | `reports/metrics/preprocessing_summary.json` — every count below is copied from that file |
| Cleaning version | `1.0.0` |
| Generated | 2026-12-04 |

The summary file contains counts, row ids, labels, hashes and group hashes only, never tweet
text, because the data licence is still unresolved (see `data/MANIFEST.json`). This report
also describes text patterns without quoting tweets.

---

## 1. What the processed data looks like

Each processed split has the columns `id, split, raw_text, cleaned_text, label, label_name`.

* `raw_text` is the source line **exactly as stored**, trailing space included.
* `cleaned_text` is `clean_text(raw_text)`.
* `id` is the original row index (`train-00042` is line 43 of `train_text.txt`), so every
  processed row can be traced back to the raw file.

| Split | Raw rows | Processed rows | Rows removed |
|---|---:|---:|---:|
| train | 45,615 | **45,579** | 36 |
| val | 2,000 | 2,000 | 0 |
| test | 12,284 | 12,284 | 0 |

The raw files and `data/MANIFEST.json` are never written to. The build re-hashes all seven raw
files after writing its outputs and stops with an error if any hash has changed.

## 2. Text cleaning

The same seven steps run in the same order on train, val and test, and later on YouTube
comments in the app. Every step is a pure `str -> str` function with nothing fitted to data,
so no information can pass between splits.

### 2.1 Rows changed by each step

Steps run in sequence, so each count is measured on the output of the previous step.

| # | Step | train | val | test |
|---|---|---:|---:|---:|
| 1 | `decode_literal_escapes` | 5,111 | 206 | 0 |
| 2 | `decode_escaped_quotes` | 709 | 27 | 0 |
| 3 | `decode_html_entities` | 1,924 | 88 | 10 |
| 4 | `normalise_unicode_nfc` | 0 | 0 | 0 |
| 5 | `standardise_apostrophes` | 3,245 | 129 | 309 |
| 6 | `standardise_ellipses` | 0 | 0 | 1,331 |
| 7 | `strip_outer_whitespace` | 45,615 | 2,000 | 12,284 |
| | **Rows changed by any step** | 45,615 | 2,000 | 12,284 |

Every row changes because every raw line ends with a space (step 7). In train and val, step 5
changes rows only because step 1 has just produced U+2019 from `’`; the raw train and val
text contains no curly apostrophes.

### 2.2 Decisions

**Step 1 — Decode confirmed literal Unicode escapes**
* **Evidence:** EDA §5. 11.21% of train and 10.30% of val texts contain six-character
  sequences such as `’`; test contains none. Only two codes occur: `’` and `,`.
* **Rule:** decode exactly these two codes, with case-insensitive hex. `’` becomes `’`,
  which step 5 turns into `'`; `,` becomes `,`.
* **Not done:** other `\uXXXX` sequences are not decoded. A general decoder would also rewrite
  text a commenter typed on purpose. Afterwards, 0 rows in any split contain a literal
  `\uXXXX`.

**Step 2 — Decode serialised quotation marks**
* **What the raw files contain:** never a bare `\"`. There is a backslash followed by a *run*
  of double quotes (summary: `quote_evidence_raw.*.escaped_quotes`).

  | Quotes after the backslash | 1 | 2 | 3 | 4 | 5 |
  |---|---:|---:|---:|---:|---:|
  | train occurrences | 1 | 386 | 35 | 1,047 | 67 |
  | val occurrences | 0 | 15 | 2 | 34 | 2 |
  | test occurrences | 0 | 0 | 0 | 0 | 0 |

* **Why this is serialisation, not intentional backslashes:**
  * **Even run lengths.** A quote escaped for JSON (`\"`) whose quote character is then doubled
    by CSV export becomes a backslash and 2 quotes; doubled twice, 4 quotes. 1,433 of 1,536 train
    occurrences are exactly 2 or 4.
  * **Odd runs are explained.** All 102 runs of 3 or 5 sit at the very end of the text: an
    escaped quote immediately followed by the closing quote of a wrapped tweet (see §2.3).
  * **They usually come in pairs around a word or phrase.** 565 of the 710 train rows have
    exactly two, which is what a quoted word or phrase looks like.
  * **They occur alongside the other serialisation artefact.** 53.1% of these rows also contain
    a literal `\uXXXX` escape, against an 11.2% base rate in train.
  * **No escaped backslashes.** No backslash ever precedes the escaping backslash, and test,
    which went through a different export, has none.
* **The single exception:** the one run of length 1 is a backslash emoticon (`/o\`) followed
  by the tweet's closing quote. That is a genuine backslash.
* **Rule:** a backslash followed by exactly 4 or 2 quotes (4 is tried first) becomes one `"`.
  A backslash followed by one quote is left unchanged, so the emoticon survives.
* **Result:** 0 rows still contain a serialised quote. In train, 1 row still contains a
  backslash before a quote: the emoticon.

**Step 3 — Decode HTML entities**
* **Evidence:** EDA §5. Entities appear in 4.22% of train texts and 0.08% of test texts.
  33 train rows are double-encoded (`&amp;lt;`).
* **Rules:**
  * Decode only well-formed, semicolon-terminated entities (named, decimal or hex).
  * Decode a named entity only if the whole name is a real HTML5 entity.
  * Repeat until the text stops changing, at most 3 passes, so double-encoded text decodes
    fully and cleaning is idempotent.
* **Not done:** the standard library's `html.unescape` is not applied to the whole text. It
  also decodes legacy forms without a semicolon, so `&notice` would become `¬ice`, and
  `&copyright;` would become `©right;`.
* **Remaining:** 1 train row still contains an unknown entity-like token (`&Blue;`). It is
  left unchanged on purpose.

**Step 4 — Unicode NFC**
* **Rule:** canonical composition, so visually identical strings compare equal. This step
  changes **0 rows** of TweetEval.
* **Why keep it:** it makes YouTube input, which may use decomposed accents, consistent with
  the training data.
* **Not done:** NFKC is not used, because it would rewrite compatibility characters such as
  fullwidth letters.

**Step 5 — Standardise apostrophes, keeping contractions**
* **Evidence:** test has curly apostrophes in 308 rows (U+2019 or U+2018). Train stores the
  same character as the literal `’`.
* **Rule:** map U+2019, U+2018, U+201B, U+02BC and U+FF07 to ASCII `'`. `don’t` becomes
  `don't`; the apostrophe is never removed.
* **Not done:** the grave accent `` ` `` (24 train, 2 val, 3 test rows) and the acute accent
  `´` are not mapped, because they also occur as markup and diacritics.

**Step 6 — Replace the Unicode ellipsis character**
* **Evidence:** EDA §4–5.
  * Train never uses `…`; test uses it in 1,331 rows.
  * At the length spike (113–116 characters), most tweets end with `...` in train but with
    `…` in test.
* **Rule:** each `…` (U+2026) becomes exactly three dots.
* **ASCII dots are never changed.** Runs of four or more dots keep their exact length
  (approved decision). A `.` next to a `…` therefore becomes four dots.
* **Truncation information is kept:** the number of texts ending in an ellipsis marker is the
  same before and after cleaning in every split (train 4,627, val 184, test 1,681).
* **Exact preservation is tested:** on the real data, in every row without a `…`, the runs of
  four or more dots are identical before and after cleaning.

**Step 7 — Strip leading and trailing whitespace**
* **Evidence:** every raw line in every split ends with whitespace; 28 rows also start with
  whitespace.
* **Not done:** inner whitespace is not collapsed (not approved). Tokenisers in Phase 4 treat
  runs of whitespace as one separator anyway.

### 2.3 Whole-tweet double quotes — kept, not removed

**Observed** (summary: `quote_evidence_raw.*.outer_quotes`):

| | train | val | test |
|---|---:|---:|---:|
| Texts wrapped in `"…"` | 6,350 (13.92%) | 260 (13.00%) | 19 (0.15%) |
| …whose inner quotes are all doubled, CSV style | 6,271 | 259 | 15 |
| …of those, containing a comma or a doubled inner quote | 6,241 | 259 | 4 |
| Wrapped texts containing a doubled inner quote `""` | 1,331 | 57 | 0 |
| Share wrapped, among texts with a comma | 43.45% | 42.02% | 0.16% |
| Share wrapped, among texts without a comma | 3.08% | 2.65% | 0.15% |

**Interpretation**
* **Train and val: mostly a CSV export wrapper.**
  * A CSV writer adds quotes to a field exactly when it contains the delimiter (a comma) or a
    quote, and it doubles any inner quotes.
  * 99.5% of the CSV-shaped wrapped train texts contain one of those triggers.
  * 1,331 of them contain the doubled inner quote that only CSV escaping produces.
  * In train, wrapping is 14 times more likely when the text contains a comma.
  * Wrapping is spread evenly across the file: in each block of 2,500 rows, 13–15% are
    wrapped. The CSV-exported subset is therefore interleaved with other sources, not stored
    in one contiguous section.
* **Test: mostly genuine quotations.** Wrapping is unrelated to commas (0.16% vs 0.15%), and
  none of the wrapped texts contains a doubled quote. The 19 wrapped test texts are quoted
  headlines, quoted statements and song lyrics.

**Decision: do not remove outer quotes.**
* The wrapper is well established for train and val *as a population*, but it cannot be
  established *for an individual row*.
  * A genuine quotation that contains a comma has exactly the same form as a CSV-wrapped
    field.
  * A deterministic rule applied to every split would remove genuine quotation marks from at
    least the 4 test rows that meet it, and from future YouTube comments.
* So all quotes are kept. Doubled inner quotes (`""`) are also kept, because undoing CSV
  escaping only makes sense once the wrapper is confirmed.

**Consequence for Phase 4:** train and val have a surface feature, the quote characters, that
test lacks.
* Word-level TF-IDF with scikit-learn's default token pattern ignores `"` entirely, and VADER
  does not score quotation marks.
* A character n-gram model *would* see the difference. If one is added, it must be evaluated
  with this in mind.

### 2.4 What cleaning deliberately leaves alone

* **Emoji:** preserved unchanged. Test has emoji in 6.59% of texts; train and val have none,
  so Phase 4 models will meet emoji they have never seen in training.
* **Case, hashtags, `@user` placeholders, other mentions and URLs:** unchanged.
* **Stop-words and negations:** untouched. Any such choice belongs inside a Phase 4
  model pipeline.
* **Whole-tweet quotes, doubled inner quotes, ASCII dot runs and inner whitespace:** unchanged.

### 2.5 Properties verified on the real data

All of these are tests in `tests/test_real_data.py`.

* 0 rows still contain a confirmed literal escape, a serialised quote, a `…`, a curly
  apostrophe or outer whitespace, in any split.
* 0 rows are empty after cleaning.
* Cleaning is idempotent: cleaning the cleaned text again changes 0 of the 59,863 processed
  rows.
* Runs of four or more dots are preserved exactly.

## 3. Training duplicate policy

**Normalisation used for grouping:** `dedup_key(cleaned_text)`. This takes the cleaned text,
applies NFKC, collapses whitespace runs, strips, and case-folds. It is the same normalisation
the Phase 1 validator and the Phase 2 EDA used.

**Rules, applied to train only:**
1. If the rows in a group carry **more than one label**, every row in the group is removed.
2. If a group has **one label and several rows**, the first row in file order is kept and
   the rest are removed.
3. Rows whose text occurs only once are kept.

| Training count | Value |
|---|---:|
| Original rows | 45,615 |
| Duplicate groups with one label | 26 |
| Duplicate groups with conflicting labels | 3 |
| Removed: extra copies in single-label groups | 30 |
| Removed: rows in conflicting-label groups | 6 |
| **Removed in total** | **36** |
| **Final rows** | **45,579** |

**Why 45,579 and not the 45,582 projected in Phase 2:** the projection grouped *raw* text,
while the policy groups *cleaned* text. Decoding the escapes made three more pairs identical,
for example a `don’t` row and a `don't` row.

Surplus duplicate rows at each level of normalisation:

| Split | Identical raw text | Identical cleaned text | Identical after dedup normalisation |
|---|---:|---:|---:|
| train | 28 | 32 | 33 |
| val | 0 | 0 | 0 |
| test | 0 | 0 | 4 |

**Removal log:** `train_removed.parquet` holds one row per removed example: id, label, reason
(`duplicate` or `conflicting_labels`), a 12-character group hash, and, for duplicates, the
`kept_id` of the surviving row. The same ids, reasons and hashes, without labels, are listed
in the summary JSON.

**Effect on the class balance is negligible:**

| | negative | neutral | positive |
|---|---:|---:|---:|
| train before (45,615) | 15.55% | 45.32% | 39.13% |
| train after (45,579) | 15.56% | 45.31% | 39.14% |

**Validation and test** are left as published. Val has no duplicates.
**Cross-split overlap after cleaning:** 0 shared normalised texts between train and val,
train and test, or val and test.

### 3.1 Conflicting labels in the official test set (documented, not changed)

Three groups of test rows have the same normalised text but different gold labels. All 7 rows
stay in the test set (summary: `test_conflicting_label_groups`).

| Group hash | Rows | Gold labels | What differs between the rows |
|---|---|---|---|
| `21dd948de994` | test-00425, test-05202 | negative, neutral | Letter case only. The text is a short nickname-style phrase about a public figure, wrapped in quotes. |
| `cf94cb261f92` | test-01601, test-05188, test-07777 | negative, neutral, negative | Letter case only. The same phrase as the group above, without quotes. |
| `30ae9484feba` | test-05378, test-09762 | negative, neutral | One extra space. The text is a news headline. |

**Implications**
* **Label noise in the benchmark.** The gold labels are not fully consistent. All three
  disagreements are *negative versus neutral*, the class boundary that also carries the
  largest shift between train and test (EDA §3, §9).
* **Some errors are unavoidable.** A model that gives the same label to texts differing only
  in case, spacing or (for word-level features) the quote characters must get at least 3 of
  these 7 rows wrong:
  * at least 2 of the 5 rows of the first two groups (3 negative, 2 neutral);
  * at least 1 of the 2 rows of the third group.
* **Accuracy cannot reach 100%:** the ceiling is 12,281 / 12,284 = 99.976%. This affects
  macro-F1 and macro-recall by a similarly negligible amount. It is not a meaningful
  constraint on realistic models, but results are reported against the gold labels as
  published, without correction.
* **Use restriction:** this list is documentation only. It is not used to filter, re-label,
  weight or tune anything, and no model decision may refer to it.

## 4. Research safeguards

| Safeguard | How it is enforced | Test |
|---|---|---|
| Same deterministic cleaning on all splits | One function, `clean_text`, with no parameters fitted to data | `test_raw_text_is_preserved_and_cleaned_text_is_derived` |
| Val/test labels never influence training data | The duplicate policy reads training rows only. Changing test labels and val/test text leaves `train.parquet` and the removal log byte-identical | `test_val_test_labels_and_text_do_not_affect_train` |
| Val/test are never filtered | Row counts must equal the published sizes; the conflicting test groups are present | `test_real_preprocessing_keeps_val_and_test_rows`, `test_real_test_conflicts_are_documented_not_removed` |
| Raw fingerprints preserved | Integrity check before and after; the build stops on a mismatch | `test_raw_files_and_manifest_are_unchanged`, `test_tampered_raw_file_stops_the_build` |
| Processed outputs traceable | `manifest.json` records the input and output SHA-256 hashes, the cleaning version and git state. `load_processed` refuses a modified file | `test_processed_manifest_matches_files`, `test_load_processed_detects_modified_output` |
| Reproducible and idempotent | Two builds give byte-identical parquet files; cleaning twice equals cleaning once | `test_build_is_deterministic`, `test_real_cleaning_is_idempotent` |
| No tweet text in committed outputs | The summary holds counts, ids, labels and hashes only | `test_summary_contains_no_tweet_text` |

**A note on how the rules were chosen.**
* The cleaning rules respond to differences in text format between splits. Phase 2 and
  Phase 3 found them by looking at the surface form of the test *text*, for example `…` versus
  `...`, or whether wrapping is related to commas.
* No rule was chosen or tuned using test *labels* or model performance. The test label
  conflicts in §3.1 were counted in the Phase 2 EDA, but they play no part in any rule and
  are documentation only.
* No class weights or thresholds exist yet. When Phase 4 introduces them, they will be chosen
  on train and val only.

## 5. Decisions resolved in this phase

| Question | Decision | Basis |
|---|---|---|
| Serialised escaped quotes | **Decoded**: a backslash followed by 4 or 2 quotes becomes one `"`, in all splits | §2.2, Step 2: run-length evidence; the single emoticon backslash is kept |
| Whole-tweet double quotes | **Kept** | §2.3: wrapper established for train/val as a population, not row by row |
| Runs of four or more dots | **Kept exactly**; only `…` is replaced | Your decision; tested on synthetic and real data |
| Conflicting test labels | **Kept and documented** | §3.1 |

## 6. Limitations

* **Exact duplicates only:** duplicates are found after normalisation. Near-duplicates such as
  retweets with an added word are not detected.
* **Unconfirmed escapes:** the escape decoders handle only the forms seen in this data. Other
  escapes in new data would stay literal, and the summary's `any_literal_u_escape` and
  `backslash_quote_any` counts would show them.
* **The train/test format gap remains:**
  * test has emoji and non-ASCII characters that train lacks;
  * train and val have CSV-style outer quotes and doubled inner quotes that test lacks;
  * the two splits differ in label distribution and topics.
* **Cleaning cannot fix these differences;** Phase 4/5 evaluation must report them.
* **The CSV-wrapper inference is statistical.** The upstream export process is not documented
  by the dataset authors, so the serialisation explanation in §2.2–2.3 is an inference from
  the data, not a documented fact.
