# exp_llm_input_design: changes for the Layer 1 union (Max, 2026-12-07)

Local branch `exp-input-design-ner-union`, made from your `exp-input-design` (eefb5fc). Not pushed yet. Changes: `notebooks/exp_llm_input_design.ipynb` (edited), plus two new files, `src/ner_layer.py` and `notebooks/ner_layer_run.ipynb`. Run without `LAYER1_UNION_PATH`, your notebook behaves as before.

## Why
The Layer 1 we presented (Presentation 2, slides 12–13) is the **union** of nvidia GLiNER + rules and Presidio. Your notebook as written treats only GLiNER spans as candidates, and Presidio only adds a score where it overlaps. So any span that only Presidio found would never be redacted, and the experiment would be testing nvidia + rules alone, not our layer. The 2x2 should start from the layer we're actually proposing.

## What changed in the notebook
1. **Candidate set = the Layer 1 union.** A new INPUTS entry, `LAYER1_UNION_PATH`, points to one row per final Layer 1 redaction. Overlapping spans from the two detectors are already merged, exactly as in the NER layer. Each row carries:
   - the label and score of the higher-scoring detector;
   - each detector's own best label and score inside the merged span, or null where that detector found nothing.
2. **A1 (`single`) shows the current Layer 1 output.** Each candidate shows the label and score of the higher-scoring detector, so a Presidio-only span shows Presidio's label rather than GLiNER's.
3. **A2 (`both`) shows each detector's own label and score.** Columns: `gliner_label | gliner_score | presidio_label | presidio_score`, with "not detected" where one detector found nothing.
   - In both conditions, placeholders are named after the higher-scoring detector's label, so the redacted text is identical across A1 and A2. Only the candidate table differs, which keeps factor A isolated.
4. **Reference rows.** `Layer1_only` is the union. `GLiNER_only` and `Presidio_only` are each detector's own redactions (redact-label spans only). There are no `Rules_only` rows: our rules filter, relabel or extend GLiNER spans and never create spans of their own, so every GLiNER row is `source: "gliner"` with a real score.
5. **Second scorer, under the team conventions (new section 9b).** Gold is decided by unified label (as in `EVALUATION_CONVENTIONS.md` and the NER-layer tables), TAB ignored spans are excluded, and matching is strict.
   - It re-scores the same final redaction sets and reports the 2x2 on that basis too. Your scorer is unchanged and still reported.
   - CRAPII gold is identical under both scorers; TAB differs (issue 14 in `DETECTOR_OPEN_ISSUES.md`).
   - Outputs: `summary_metrics_conventions.csv`, `f2_2x2_conventions.csv` and `f2_effects_conventions.csv`. Findings get one extra line.
6. Small plumbing changes: the input reader keeps two optional columns (`redact`, plus `label` in the Presidio file), units carry both detectors' labels, and `summary_table` / `reps_for` take an optional counts table.

## Inputs (made with `notebooks/ner_layer_run.ipynb`, shared privately, not in git)
- **Code and configuration.** `src/ner_layer.py` is the NER layer as selected, with nothing re-tuned:
  - nvidia/gliner-PII at a pinned revision, base prompts, 1,200-char windows;
  - rules, then a part threshold of 0.05;
  - Presidio with a part threshold of 0.60;
  - union, then the title rule, then unified labels, keeping redact labels only.
  
  Both thresholds were tuned on dev only.
- **Checks.**
  - Replaying the saved raw predictions for all 19,165 train docs reproduces the conventions notebook's per-document counts exactly.
  - The live run on your 400 docs gave identical spans and scores to our saved predictions.
- **Files:** `inputs/gliner_sample.jsonl` (7,890 rows), `inputs/presidio_sample.jsonl` (4,847 rows) and `inputs/layer1_union.jsonl` (3,507 rows). The schemas are as in your README, plus the union file. Every row's `text` equals `doc_text[start:end]`.

## Validation
- The sample, hash and fingerprint checks pass, and there are 0 offset mismatches in all three files.
- The plan has 3,507 candidates in 3,493 units and 997 LLM calls per scenario. No prompt exceeds the context budget: the largest is about 2,040 estimated tokens, against a budget of 6,992.
- Smoke test (15 docs × 4 scenarios, 156 calls, qwen3:8b on Max's PC): no errors, 2 parse failures (fail-safe keeps the chunk's redactions). The notebook projected 1:05:04 for all four scenarios; at the steady rate of about 0.7 s per call (the first A1B1 call included a 46 s model load) the real figure is about 45–50 minutes.
- Full run done on Max's PC (2026-12-07): 997 calls per scenario, about 50 minutes in total, 0 truncations. Parse failures were 0.0–0.3% per scenario. `results/exp_input_design/` (CSVs, `findings.md`, figures) is sent separately, and the LLM caches can be shared if you want to re-run the evaluation cells without Ollama.
- If you split scenarios across two machines, both need these same input files and this notebook version, because prompts are part of the LLM cache key.
