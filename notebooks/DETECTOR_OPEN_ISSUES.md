# Detection layer: status and open issues

This file goes with `notebooks/detector_conventions.ipynb`. That notebook scores Presidio, GLiNER and Presidio + GLiNER hybrids under `EVALUATION_CONVENTIONS.md` (branch `evaluation-conventions`). It covers what the notebook does, the dev results so far, and the questions the group still needs to settle.

## Running the notebook

- **Setup:** use the same environment as `presidio_pii_eval.ipynb`. The data must be built under `data/` first (`src/ingest`). On Windows, set `PYTHONUTF8=1`, because the ingest code opens files with the platform's default encoding.
- **Sample size:** `QUICK_TEST = True` scores 10% of dev as a smoke test; `False` scores all of dev. With `QUICK_TEST = False`, `INCLUDE_TRAIN = True` also scores all of train (Section 11). Thresholds are always tuned on dev. Test is not used.
- **LLM comparison (optional):** set `LLM_SAMPLE_IDS` to the `llm_p5` train sample ids and `LLM_RESULTS` to its `qwen_standalone_train.jsonl` to score the LLM layer's 400-document sample (Section 11.3). Both files stay outside git.
- **Inference floors:** urchade runs at `GLINER_MIN_SCORE = 0.1` and nvidia at `NV_MIN_SCORE = 0.05`. Each is part of that model's cache key, so changing one re-runs only that model.
- **Model runs:** detector predictions are cached in `notebooks/presidio_eval_outputs/cache/`. The first run computes them, and GLiNER is much faster on a GPU. After that, a run only re-scores.
- **Outputs:** tables and exports go to `notebooks/presidio_eval_outputs/detector_conv/{quick,full}/`, which is gitignored.

## Decisions the notebook follows

| Topic | Current handling |
|---|---|
| Titles | "Mr", "Judge", "Dr" and similar titles are part of the name. The `+T` rule extends a predicted name over a capitalised title directly in front of it. Every candidate is scored with and without the rule. CRAPII spans that leave the title out are tolerated as they are. |
| Views | Two views are reported: `scoped` drops predicted labels a source never annotates (for example DEMOGRAPHIC on CRAPII); `full` scores every prediction with a redact label. Models are compared in `scoped`. |
| Sources | Every metric is reported per source. Thresholds are chosen and models ranked by macro F2, the unweighted mean over sources, so CRAPII (closest to our domain) is not swamped by TAB. Combined numbers for reporting are pooled: span counts are summed over both sources before precision, recall and F2 are computed, as the team notebook's `summarize` does. TAB holds about 81% of the gold spans, so pooled numbers lean towards TAB. |
| Thresholds | One confidence threshold per candidate, shared by both sources, because a deployed detector does not know the source (team decision, 2026-11-13). Swept from 0.00 to 0.95 on dev for the best macro span F2, ties to the higher threshold. Candidates may use different thresholds. |
| Leakage | Character leakage and document leakage are both reported, broken down by gold label. |
| DOB | A predicted date with a birth cue ("born", "birth", "birthday", "DOB") in the 40 characters before it is labelled DOB; any other date is DATE_OTHER. |
| Street addresses | GLiNER's address prompts map to STREET_ADDRESS. All other locations are LOCATION_OTHER, a keep label. |
| Ignored spans | TAB MISC and QUANTITY spans are excluded from scoring (`EXCLUDE_IGNORED_SPANS = True`). |
| Train split | Scored at the global thresholds tuned on dev, never re-tuned. A global threshold swept on train is reported next to it as a check. |
| Test split | Not touched. It is scored once, after the final choice. |
| Verifier export | The top three title-rule candidates are written to `conv_export_*.jsonl` (dev only). |

**Verifier export format:** one line per document, with:
- `key`, `source`, and the `threshold` applied;
- every predicted span, with `start`, `end`, `text`, the unified `label`, a `redact` flag, the `score`, and the contributing detectors.

Spans with keep labels are included, so the verifier can see what was left visible.

## Candidates

| Candidate | What it is |
|---|---|
| `presidio` | Vanilla Presidio. |
| `gliner` | `urchade/gliner_multi_pii-v1`. |
| `gliner_rules` | `urchade/gliner_multi_pii-v1` with a surface-form post-filter. |
| `nv_base_rules` | `nvidia/gliner-PII` with the same prompts and post-filter. |
| `u_presidio_gliner_rules` | Presidio ∪ `gliner_rules`. Each part is pre-filtered at its default threshold (Presidio 0.35, GLiNER 0.5), overlapping spans are merged, and the swept threshold then applies to the merged score. |
| `u_presidio_nv_rules` | Presidio ∪ `nv_base_rules`, built the same way. |
| `u_pn_own` | Presidio ∪ `nv_base_rules` with each part at its own dev-tuned global threshold (Presidio 0.60, nvidia 0.05) and no further threshold. |
| `u_pn_joint` | The same union with the two part thresholds searched together on dev (picked: Presidio 0.60, nvidia 0.50). |
| `nv_union_lowleak+R4b` | Presidio ∪ nvidia GLiNER with fixed thresholds per entity type and per part, plus a rule that spreads name parts to their other mentions in the same document. The thresholds were set to reduce leakage under an earlier, looser match rule. |
| `nv_agree_lowleak+R4b` | Like `nv_union_lowleak+R4b`, but with one threshold for spans both models found and a separate one for spans only one model found. |

Each candidate also has a `+T` (title rule) version.

**How a union merges:** any span either part flags is kept. Overlapping spans merge into one span covering both, and the label and score come from the higher-scoring span. The two models' scores are not calibrated against each other (Presidio's are mostly fixed per recognizer), so this is an OR, not a weighted vote.

## Dev results (scoped view, one threshold per candidate)

Macro is the mean over CRAPII and TAB; pooled sums span counts over both sources first.

| Candidate | Threshold | Macro F2 | Macro P / R | Pooled P / R / F2 | Char leakage | Doc leakage |
|---|---|---|---|---|---|---|
| `nv_base_rules+T` | 0.05 | 0.633 | 0.37 / 0.80 | 0.40 / 0.77 / 0.649 | 23.5% | 38.9% |
| `u_presidio_nv_rules+T` | 0.55 | 0.606 | 0.38 / 0.82 | 0.41 / 0.75 / 0.645 | 15.3% | 34.6% |
| `u_pn_joint+T` | 0.60 / 0.50 | 0.606 | 0.38 / 0.83 | 0.41 / 0.75 / 0.645 | 15.2% | 34.2% |
| `gliner_rules+T` | 0.40 | 0.597 | 0.33 / 0.84 | 0.35 / 0.83 / 0.651 | 20.6% | 38.4% |
| `u_pn_own+T` | 0.60 / 0.05 | 0.596 | 0.34 / 0.85 | 0.37 / 0.79 / 0.644 | 13.1% | 31.1% |
| `presidio+T` | 0.60 | 0.527 | 0.52 / 0.67 | 0.47 / 0.59 / 0.564 | 29.7% | 61.6% |
| `presidio` | 0.60 | 0.390 | 0.52 / 0.53 | 0.47 / 0.37 / 0.386 | 32.7% | 61.6% |
| `gliner` | 0.40 | 0.332 | 0.16 / 0.85 | 0.05 / 0.83 / 0.186 | 20.1% | 37.1% |

Leakage columns are macro. For the two `u_pn` unions the threshold column gives the Presidio / nvidia part thresholds.

### Takeaways

- **nvidia alone leads on macro F2; the unions leak less.** Adding Presidio costs about 0.03 macro F2 on dev but cuts character leakage from 23.5% to 13–15%.
- **A shared threshold costs urchade the most.** Its per-source optima were far apart (0.95 on CRAPII, 0.35 on TAB); at one threshold (0.40) CRAPII is flooded with false positives. nvidia's optima were close (0.20 and 0.05), so it barely moves.
- **The old union's 0.5 pre-filter was not the problem.** Searching the two part thresholds jointly on dev picks Presidio 0.60 and nvidia 0.50, which scores the same as `u_presidio_nv_rules+T`. Letting nvidia's low-scoring spans in (`u_pn_own`) raises recall but costs more CRAPII precision than it gains.
- **The title rule is the biggest single gain** for Presidio and the nvidia-based candidates (Presidio dev macro F2 0.390 → 0.527). It changes nothing for `gliner_rules`, because urchade's GLiNER already includes titles in its name spans.
- **DEMOGRAPHIC still decides some rankings.** The two `lowleak` hybrids suppress DEMOGRAPHIC, so nearly every TAB document leaks; in the `full` view they rank higher.
- **What still leaks** (from the earlier per-source run): TAB age phrases ("aged", "years of age"), post-name titles such as "QC", and the separators inside lists of IDs; on CRAPII, mostly student names.
- **These numbers are optimistic,** because thresholds are tuned and scored on the same dev documents. Train (below) is the out-of-sample check.

## Train results (scoped view, dev-tuned global thresholds)

All of train: 18,151 CRAPII and 1,014 TAB documents. Thresholds are those tuned on dev, applied unchanged.

| Candidate | Pooled P / R / F2 | Macro F2 | Macro F2, train-swept | CRAPII F2 | TAB F2 | Char leakage | Doc leakage |
|---|---|---|---|---|---|---|---|
| `u_pn_joint+T` | 0.37 / 0.83 / 0.669 | 0.618 | 0.618 | 0.527 | 0.710 | 16.0% | 22.5% |
| `u_presidio_nv_rules+T` | 0.38 / 0.83 / 0.668 | 0.618 | 0.618 | 0.526 | 0.710 | 16.3% | 22.9% |
| `nv_base_rules+T` | 0.37 / 0.83 / 0.661 | 0.639 | 0.639 | 0.591 | 0.687 | 18.9% | 30.9% |
| `u_pn_own+T` | 0.33 / 0.86 / 0.654 | 0.600 | 0.600 | 0.499 | 0.701 | 13.4% | 19.8% |
| `gliner_rules+T` | 0.32 / 0.81 / 0.614 | 0.575 | 0.586 | 0.482 | 0.669 | 20.6% | 25.6% |
| `presidio+T` | 0.45 / 0.66 / 0.601 | 0.547 | 0.547 | 0.448 | 0.645 | 30.3% | 47.2% |
| `presidio` | 0.45 / 0.45 / 0.448 | 0.430 | 0.430 | 0.449 | 0.411 | 35.0% | 47.2% |
| `gliner` | 0.04 / 0.81 / 0.176 | 0.288 | 0.305 | 0.054 | 0.522 | 20.2% | 25.3% |

Leakage columns are pooled. `presidio` (no title rule) is the team baseline.

**Paired bootstrap on train (span F2 difference, 95% interval, 1,000 document resamples):**

| Comparison | CRAPII | TAB | Macro |
|---|---|---|---|
| `nv_base_rules+T` − `gliner_rules+T` | +0.110 [+0.102, +0.118] | +0.018 [+0.008, +0.027] | +0.064 [+0.057, +0.070] |
| `u_pn_joint+T` − `nv_base_rules+T` | −0.065 [−0.075, −0.055] | +0.024 [+0.017, +0.031] | −0.021 [−0.027, −0.014] |
| `u_pn_own+T` − `nv_base_rules+T` | −0.093 [−0.103, −0.084] | +0.014 [+0.010, +0.019] | −0.039 [−0.045, −0.034] |
| `u_presidio_gliner_rules+T` − `gliner_rules+T` | −0.061 [−0.069, −0.053] | +0.036 [+0.030, +0.042] | −0.013 [−0.017, −0.008] |

- **Every built layer beats the Presidio baseline** (pooled F2 0.448) by 0.17–0.22.
- **Macro and pooled rank the top three differently.** Macro F2 favours nvidia alone (0.639), while pooled F2 favours the jointly tuned union (0.669 vs 0.661), because pooling weights TAB, where Presidio adds precision. The unions leak less on both measures.
- **The dev thresholds hold up on train:** a global threshold swept on train gives the same macro F2 for the nvidia-based candidates and Presidio, and at most +0.017 for the urchade-based ones.
- **The two `lowleak` fusion candidates** had their per-type thresholds searched on a 10% train sample under an earlier scoring, so they are left out of this table.

## The LLM layer's train sample (Section 11.3)

The 400 train documents the local LLM was evaluated on (300 CRAPII, 100 TAB), pooled, all scored with this notebook's scorer. The LLM row counts a span as flagged when the LLM decided REDACT (`llm_p5`, Qwen3 8B, prompt v0.1, run of 2026-11-06).

| System | Recall | Precision | F2 | Char leakage |
|---|---|---|---|---|
| `u_pn_own+T` | 0.87 | 0.37 | 0.683 | 12.3% |
| `u_pn_joint+T` | 0.85 | 0.42 | 0.706 | 14.6% |
| `nv_base_rules+T` | 0.85 | 0.39 | 0.684 | 15.2% |
| `presidio` | 0.43 | 0.57 | 0.453 | 36.3% |
| Local LLM | 0.56 | 0.12 | 0.324 | 41.5% |

On CRAPII this scorer reproduces the `llm_p5` notebook's numbers exactly (recall 0.591, precision 0.060, F2 0.214). TAB differs because the two notebooks define TAB gold differently (open issue 14). The draft presentation uses the `llm_p5` scorer's numbers with TAB scope "direct" for the LLM (pooled recall 0.72, precision 0.07, F2 0.24), to be trued up.

## Open issues for the group

Each item lists the question, why it matters, and how the notebook handles it now.

- [ ] **1. LOCATION_OTHER and residences.**
  - **Question:** do all non-address locations stay visible, including where a student or applicant lives ("lives in Istanbul")? If residences count as PII, which label do they get?
  - **Why it matters:** CRAPII annotates no towns or cities, only street addresses, so the benchmarks cannot measure this risk. A small hand-labelled sample of student text would be the honest test.
  - **Now:** every non-address location is LOCATION_OTHER (keep).
- [ ] **2. TAB street addresses labelled as locations.**
  - **Question:** should ingest relabel them as STREET_ADDRESS?
  - **Why it matters:** about 11 TAB dev spans labelled LOCATION_OTHER are street addresses.
  - **Now:** they are scored as keep.
- [ ] **3. DEMOGRAPHIC.**
  - **Question:** is every demographic mention PII, including the roughly 65% of TAB demographic spans that TAB's annotators marked as not needing masking?
  - **Why it matters:** this decision changes which candidate wins (see the takeaways).
  - **Now:** all are redact, as the conventions state.
- [x] **4. Global, source-agnostic threshold.** Settled 2026-11-13: one threshold per candidate, shared by both sources, tuned on dev by macro F2. Candidates may differ. Reporting pools the two sources.
- [ ] **5. Tuning and scoring on the same split.**
  - **Question:** should thresholds be tuned on a separate split (for example a train sample)?
  - **Why it matters:** tuning and scoring on dev makes the dev numbers optimistic.
  - **Now:** both happen on dev. On train, the dev thresholds score the same macro F2 as a global threshold swept on train for the nvidia-based candidates (urchade: within 0.017), so the optimism is small.
- [ ] **6. DOB in the current gold.**
  - **Question:** should ingest relabel TAB birth dates as DOB, or do we wait for the new data? When does DOB-labelled data arrive, and in what formats ("born 1965", "12/03/1965", "date of birth: …")?
  - **Why it matters:** TAB birth dates ("born in 1965") are gold DATE_OTHER, so the DOB rule shows up as about 150 false positives on TAB dev.
- [ ] **7. Titles after names.**
  - **Question:** do post-name titles count as part of the name, like "Mr" does?
  - **Why it matters:** "QC" and similar titles are inside TAB's gold name spans, and they are the main remaining miss on names.
  - **Now:** only titles before a name are added.
- [ ] **8. ID lists.**
  - **Question:** should ingest split these lists, or should detectors merge adjacent IDs?
  - **Why it matters:** TAB annotates lists like "73653/01, 73978/01" as one span. Under full coverage the ", " between items must be covered too, so detecting each ID on its own still misses the span.
- [ ] **9. Ignored spans.**
  - **Question:** confirm that TAB MISC and QUANTITY spans stay excluded from scoring.
- [ ] **10. Verifier hand-off.**
  - **Question:** does the export format above work for the verifier? Does the verifier need the document text inline, or will it read it by `key`?
- [ ] **11. Encoding bug.**
  - **Question:** who fixes this in ingest?
  - **Why it matters:** some TAB ID spans contain a `�` replacement character introduced at ingest.
- [ ] **12. CRAPII names other than students.**
  - **Question:** do we report CRAPII precision as is, add a hand-labelled correction, or relabel a sample?
  - **Why it matters:** CRAPII's only name label is `NAME_STUDENT`. Teammates, colleagues, interviewees and friends are real private people under our schema (PERSON_PRIVATE), but a detector that finds them is charged with a false positive. In a hand-coded sample of 70 nvidia person false positives on train, about 26% were private people. Another 26% were course instructors (unclear), 34% cited authors or public figures (true false positives) and 14% not names. Counting the private share as correct would move nvidia's CRAPII span precision from about 0.30 to about 0.45.
  - **Now:** reported as is; the notebook writes the false positives with context for review (Section 11.2).
- [ ] **13. Presidio in the combination.**
  - **Question:** do we drop Presidio, or route only some entity types to it?
  - **Why it matters:** on train, adding Presidio to nvidia raises TAB F2 by 0.02 but lowers CRAPII F2 by 0.065, so macro F2 drops 0.02 while pooled F2 rises 0.008. It also cuts leaked PII characters from 18.9% to 16.0% (or 13.4% with each part at its own threshold). A per-source choice is not deployable.
  - **Now:** both single-model and union candidates are reported; the draft presentation shows nvidia alone and both `u_pn` unions.
- [ ] **14. TAB gold differs between the detector and LLM scorers.**
  - **Question:** which TAB gold do we use when comparing the NER layer with the LLM layer: the unified keep/redact labels (this notebook, the team Presidio notebook) or TAB's own identifier types (the `llm_p5` notebook: DIRECT, or DIRECT + QUASI)?
  - **Why it matters:** on the 100 TAB documents of the LLM sample, the gold has 1,050 redact spans here, against 281 (direct) or 4,344 (direct + quasi) in `llm_p5`. CRAPII gold is identical. The LLM's TAB recall is 0.56 here and 0.84 (direct) or 0.20 (direct + quasi) there.
  - **Now:** the draft presentation mixes them (NER: unified labels; LLM: direct). To be trued up with one scorer for the final presentation and paper.
