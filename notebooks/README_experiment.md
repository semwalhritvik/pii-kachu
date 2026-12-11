# exp_llm_input_design: instructions for running the 2x2 (redesigned)

**This file supersedes `README_for_teammate.md` inside `experiment_sample.zip`.** That file is out of date on the role of Presidio: it says Presidio only
adds a score to GLiNER candidates. **Presidio now supplies candidates too.** The sample itself (`sample_ids.json`, `sample_train.jsonl`, `sample_manifest.json`) is unchanged
and its hashes are checked by the notebook.

## What the experiment is
Layer 2 is a local LLM that may only **remove** redactions from the Layer 1 candidates. **The ORIGINAL document is shown to the LLM in every scenario** (the old design hid it
in two of four scenarios). Factors (these are swapped relative to the old notebook):

| | B1 `max` (one number) | B2 `both` (gliner + presidio) |
|---|---|---|
| **A1 `orig`**: original text + candidate table | A1B1 = `orig_max` | A1B2 = `orig_both` |
| **A2 `origred`**: original text + redacted text with `<P3: LABEL \| conf=0.87>` placeholders | A2B1 = `origred_max` | A2B2 = `origred_both` |

Optional third level of B: `NO_SCORE_ARM = True` adds `orig_none` and `origred_none` (no confidence anywhere).
Candidates = union of GLiNER(+rules) and Presidio spans, clustered by any character overlap; cluster rules are in the notebook's top cell.
**No score threshold is applied in the notebook.**

## Files you produce (private, never in git; `inputs/` is gitignored)
Texts must be the exact `text` of `inputs/experiment_sample/sample_train.jsonl` (no stripping or normalization). Offsets: 0-based, end-exclusive.
Docs with no spans simply have no rows. Every `doc_id` must be in `sample_ids.json`.

| file | one JSON object per line |
|---|---|
| `inputs/gliner_sample.jsonl` (GLiNER with the rules merged in) | `doc_id` (string), `start`, `end`, `text` (= `doc_text[start:end]`), `label` (a project label: `PERSON_PRIVATE`, `EMAIL`, `DATE_OTHER`, ...), `score` (float, `null` for rule spans); optional `source` = `gliner` or `rule` |
| `inputs/presidio_sample.jsonl` | `doc_id`, `start`, `end`, `text`, `entity_type` (Presidio's own type, e.g. `PERSON`, `DATE_TIME`), `score` |

The Presidio `entity_type` is converted with the repo's own mapping (`src/ner_layer.py`); a type it does not know stops validation with a list.
Export with **no score threshold** beyond the detectors' own inference floors, and tell us which floors you used.

## Order to run (`notebooks/exp_llm_input_design.ipynb`)
1. Edit only the INPUTS cell. Start `ollama serve`; `ollama pull qwen3:8b`.
2. Run the cells down to **Headroom report**. Validation must pass (sample hashes, offsets, labels, doc_ids). The headroom report shows how many union clusters are false positives and what a perfect verifier could gain.
   **Gate:** if the oracle improves precision by less than 0.02 under the primary scoring (`scoped_conventions`), the notebook stops there. Do not just override it: send us the headroom printout first. (`OVERRIDE_HEADROOM = True` continues.)
3. **Smoke test** (15 docs x every scenario): read the printed prompts (document text is masked), the context-fit check, the time per doc and the projected full runtime.
4. If it looks right, set `CONFIRM_FULL_RUN = True` in the settings cell and run the **Full run** cell. It resumes after any interruption. To split the scenarios across two machines set `RUN_SCENARIOS` to two of them on each,
   then copy the other machine's `cache/llm_*.jsonl` into `cache/incoming/` (both machines need identical input files and this notebook version: the prompt is part of the cache key).
5. Run the evaluation cells.

## Scoring
The scorers are **imported** from `src/pipeline_eval.py` and `src/ner_layer.py` (the code behind the four earlier F2 tables). Variants: `plain` (llm_p5 scorer), `scoped` (llm_p5 + scope),
`conventions`, `scoped_conventions` (primary). F2 2x2 tables for all four are written as `f2_2x2.csv`, `f2_2x2_scoped.csv`, `f2_2x2_conventions.csv`, `f2_2x2_scoped_conventions.csv`.

## What to send back (privately, not through git)
* `results/exp_input_design/` (CSVs, figures, `findings.md`: derived from document text, so private)
* `cache/llm_*.jsonl` and `cache/runlog_*.jsonl`
* the printed validation output and the headroom report (copy from the notebook)

## Troubleshooting
* `3 failed calls in a row`: Ollama is down or timing out; fix it and re-run, finished calls are cached.
* `% of rows do not match doc_text[start:end]`: the predictions were made on a different text normalization than `sample_train.jsonl`.
* Any change to a prompt string bumps `PROMPT_VERSION`; caches from another version are ignored automatically.
