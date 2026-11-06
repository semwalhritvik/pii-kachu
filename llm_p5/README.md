# llm_p5: Qwen on the P5 (text) purpose

One notebook, `qwen_p5_eval.ipynb`, runs `qwen3:8b` locally through Ollama as a span detector on the shared **dev** and **train**
samples and checks your machine. P5 policy: **keep** public/historical figures, organizations, cities/regions/venues,
non-identifying dates; **redact** private persons, emails, phones, IDs, street addresses, personal URLs, usernames, dates of birth, demographics.
**Test is locked** (the notebook refuses to run it).

## Setup (from the repo root)
1. Install [Ollama](https://ollama.com), start it, then `ollama pull qwen3:8b`. Check the digest later: the system check prints it and
   stores it in its JSON; it must match the one the team uses (a mismatch makes machine comparisons invalid).
2. `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r llm_p5/requirements.txt`
3. Unzip the shared data into `data/processed/` so that `dev.jsonl`, `train.jsonl` and `test.jsonl` exist there. Never commit it.
4. `jupyter lab llm_p5/qwen_p5_eval.ipynb`. Optional helper check (no model needed): `pip install pytest && python -m pytest llm_p5/tests`.

## Windows
- Start Jupyter in UTF-8 mode: PowerShell `$env:PYTHONUTF8 = "1"; jupyter lab llm_p5/qwen_p5_eval.ipynb` (cmd: `set PYTHONUTF8=1`). The notebook
  reads and writes every file as explicit UTF-8, so results do not depend on it, but it warns loudly when the mode is off.
- Power: plug in, set the Windows power mode to "Best performance" and the plan to never sleep (screen off is fine); close other heavy apps.
  A sleeping laptop stops the run (finished docs are kept, re-run resumes). Check that Ollama uses the GPU (`ollama ps` shows the split).
- Hardware is detected with PowerShell `Get-CimInstance` and `nvidia-smi` (GPU name, VRAM, driver); no hostname or username is recorded.
- `MACHINE_LABEL` (Section 0, default `None`) names the output files, e.g. `"win_rtx4070"` gives `system_check_win_rtx4070.json`;
  otherwise the tag is `<chip>_<ram>gb`. `HARDWARE_OVERRIDE` (cpu, ram_gb, gpu, vram_gb, os) replaces detected values that are wrong.

## Order of runs
Run the notebook top to bottom. Sections: Setup, Helpers, Data check, System check, DEV run, Dev metrics, Compare machines on dev,
TRAIN run, Train benchmark, Export.
1. **Setup**: set `MAX_HOURS_TRAIN` (e.g. `8`) if you want a wall-clock cap for the train run. Leave `ALLOW_PROMPT_CHANGE = False`.
2. **System check first**, then send `llm_p5/results/system_check_<chip>_<ram>gb.json` to the team before the long runs.
3. **DEV run**, then Dev metrics (this is the machine-comparison run). Then **TRAIN run** and Train benchmark.
4. Compare machines on dev: put the other machine's `qwen_standalone_dev.jsonl` in `llm_p5/results/incoming/` and set `OTHER_DEV_FILE`.

**Stop and resume:** interrupt the running cell (Kernel > Interrupt) at any time and run it again: finished docs are skipped. A time
budget (`MAX_HOURS_*`) only stops starting new docs; finished docs form a stratified random subset. To enlarge a sample, only increase its
size in `SAMPLE_SIZES` (a larger sample extends the smaller one). Delete `llm_p5/results/qwen_*.jsonl` to start over.
Runtimes printed before each run are estimates (windows x median s/window from the system check); real windows are longer.

## What to send back
From `llm_p5/results/`: `system_check_<chip>_<ram>gb.json` (first), `qwen_standalone_dev.jsonl`, `qwen_standalone_train.jsonl`,
`summary_<chip>_<ram>gb_thr<MATCH_THRESHOLD>.md` and `.csv`, and `machine_comparison_dev.png` if you made it.
**Warning: the `qwen_*.jsonl` rows contain document text** (and `train_worst30_errors.csv` has snippets). Send them privately like the
data zip, never via git or any public channel. `llm_p5/results/` is gitignored; keep it that way.

## Definitions
- **Sampling** (seed 42, document level): dev = CRAPII 150 + TAB 20, train = CRAPII 300 + TAB 25. CRAPII uses two seeded permutations
  (docs with at least one gold span, docs with none) interleaved 1:1; TAB uses one seeded permutation. Sources are interleaved in
  proportion to their sizes. `SAMPLE_IDS_FILE` (JSON list of doc_ids) overrides this.
- **CRAPII gold**: every span is redact.
- **TAB gold, scope `direct+quasi`**: DIRECT and QUASI = redact; NO_MASK (incl. PERSON_PUBLIC) = keep.
- **TAB gold, scope `direct`**: DIRECT = redact; QUASI = ignore (predictions fully inside ignored regions are excluded from
  precision and over-redaction); NO_MASK = keep. MISC/QUANTITY spans are ignored in both scopes.
- **TAB annotator**: `first` = the primary annotator (the `spans` field); `union` = primary plus `other_annotations`.
- Metrics are per source and split (never pooled), whitespace excluded, 95% bootstrap CIs over documents (1000 resamples, seed 42).
- **Metrics** (whitespace excluded; `n` = gold spans or docs in the row):
  - `span_recall`: gold redact spans whose share covered by REDACT predictions is >= `MATCH_THRESHOLD`, over all gold redact spans (strict at 1.0: fully covered).
  - `span_precision`: REDACT predictions whose share (non-whitespace, non-ignored chars) inside gold redact spans is >= `MATCH_THRESHOLD`, over all kept REDACT predictions (strict at 1.0: fully inside).
  - `f2`: 5PR/(4P+R) from the two above (recall weighted higher).
  - `char_over_redaction_pct`: non-PII chars flagged / all chars flagged (always strict, threshold-free).
  - `non_pii_flag_rate`: non-PII chars flagged / all non-PII chars (always strict).
  - `char_leakage_pct`: gold chars not covered by REDACT predictions / all gold chars (always strict).
  - `doc_leakage`: docs with a gold redact span not counted as covered (follows `MATCH_THRESHOLD`) / docs with gold PII.
  - `doc_false_alarm`: docs without gold PII that got a REDACT flag / docs without gold PII.
  - `keep_false_redaction_rate`: gold keep spans with **any overlap** with a REDACT prediction / gold keep spans (threshold-free).
  - `keep_false_redaction_rate_thr`: gold keep spans whose share covered by REDACT predictions is >= `MATCH_THRESHOLD` / gold keep spans (per label: `keep_false_thr`).
  - Per-label `recall` follows `MATCH_THRESHOLD`. Taxonomy and the worst-error lists stay strict.
- **`MATCH_THRESHOLD`** (section 0, float in (0, 1], default 1.0): how much of a span must match to count in span recall, precision, `doc_leakage`,
  per-label recall and `keep_false_redaction_rate_thr` (comparison with 1e-9 tolerance). At 1.0 these are exactly the strict full-coverage /
  fully-inside metrics; at 0.5 a span counts when at least half of it matches. Character metrics, the taxonomy and `keep_false_redaction_rate` do not change.
  The "Threshold sensitivity" cell prints recall, precision and F2 at 1.0, 0.75 and 0.5 from the existing rows (no model run). The exported
  summary carries `match_threshold` (header and csv column) and the file name: `summary_<chip>_<ram>gb_thr<value>.md/.csv`, so runs at
  different thresholds never overwrite each other.
- **Taxonomy `position`**: a gold span starting before char 300 of the document is `header`, else `body`. CRAPII `PERSON_PRIVATE` is reported by
  position and split (n, covered share, `predicted_keep` / `partial_redact` / `never_returned` shares); `position` is also in the examples csv.
- **Prompt freeze**: every row records `prompt_version`, `prompt_hash`, model digest, machine (chip, RAM, OS, Ollama version) and
  `sample_fingerprint`. Editing the prompt stops the run unless `ALLOW_PROMPT_CHANGE = True` (rows are then stamped `prompt_modified`).
- Train is for error mining and choosing few-shot examples; docs used as few-shot examples must later be excluded from train scoring.
  Train numbers are the pre-tuning reference, not report numbers.

## Robustness counters (pipeline `p1`)
Every row carries `pipeline_version="p1"`, part of the resume key: rows from other versions are never reused (old `qwen_*.jsonl` rows are re-run).
- **Repetition guard**: while streaming, completed `{text,label,decision}` objects are parsed. An object identical to an earlier one is a
  repeat; 3 repeats in a row or 5 in total abort the stream (**cause `loop`**). Unique objects parsed so far are kept (salvage).
  A window that hits the 900-token cap with only unique objects is **cause `dense`** (a cap hit with a few repeats is `loop`).
- **Recovery**: a truncated or loop-aborted window is salvaged (complete objects only, deduped), then split at the sentence boundary nearest its
  middle and both halves run once with the same prompt and cap (depth 1, never split again). All spans are unioned (REDACT wins).
  A half that truncates or loops again is salvaged and the window is flagged `failed_after_split`.
- **Per-window fields** (`windows[]`, halves are extra entries with `half` 1/2): `cause`, `n_spans_salvaged`, `split`, `failed_after_split`,
  `eval_count`, `unmatched` (strings no call matched, 80 chars each; on the main entry only), `n_returned`, and `raw_partial` (first 2000 chars of
  a truncated/loop-aborted reply). **These contain document text**: they stay in `llm_p5/results/`, never in git.
- **Report columns** (printed after each run): *windows*; *loop-aborted*; *dense-truncated*; *salvaged* (objects kept from partial replies);
  *split-recovered* (bad windows whose halves both finished); *still-failed* (a half failed too); *unmatched* (returned strings with no
  word-bounded match, count and per returned string, plus 10 samples) and the 5 documents with the most unmatched strings.
- **Matching** ignores whitespace runs/newlines and curly vs straight quotes (offset-preserving); still word-boundary only.

