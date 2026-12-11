# Pipeline v2: how the LLM step plugs in

Branch `e2e-pipeline-v2`. The notebook is `notebooks/pipeline_end_to_end_v2.ipynb`, the front end is `src/llm_inputs.py`, and the
LLM step is `src/llm_a1b1.py`. v1 (`pipeline_end_to_end.ipynb` and `src/llm_layer.py`) is unchanged.

## Final configuration: A1B1
The corrected 2x2 (`notebooks/exp_llm_input_design.ipynb`, branch `exp-input-design`, commit 64e617e) was run on the 400-doc train
sample with the Layer 1 candidates (redact labels only, title rule applied). The four conditions differed little; A1B1 (the
experiment's `orig_max`) did the least harm, so it is the pipeline's LLM step. `src/llm_a1b1.py` carries that scenario's chunker,
prompt, output schema, qwen3:8b settings, retries and parsing unchanged. Run the notebook with `CONDITIONS = ["A1B1"]` and
`MAX_CHUNK_CHARS = None`: every document is one package, and the step cuts it into the experiment's chunks (1,500 characters on
sentence boundaries, at most 25 spans each).

Each occurrence is decided on its own, as in the experiment. v2 gives repeated mentions of an entity one placeholder id, so an id
is un-redacted only if every occurrence was un-redacted; if any occurrence is kept, all are. An id with an unanswered occurrence
keeps its redaction and is counted as missing.

## The corrected 2x2
The LLM **always** gets the original text plus the Layer 1 redaction spans.

| | B1: original + spans | B2: original + spans + full redacted text |
|---|---|---|
| **A1**: per span, label and score of the higher-scoring detector | A1B1 | A1B2 |
| **A2**: per span, GLiNER's and Presidio's own label and score | A2B1 | A2B2 |

## What the LLM step receives: one package per document
With `MAX_CHUNK_CHARS = None` (the A1B1 setting) each document is one package. A number cuts longer documents on sentence
boundaries into several packages (the other three conditions; A1B1 refuses split packages).

```
package_id, doc_id, chunk_id, n_chunks, chunk_start, chunk_end
condition       "A1B1" | "A1B2" | "A2B1" | "A2B2"
show_scores     "single" (A1) | "both" (A2)
show_redacted   False (B1) | True (B2)
original_text   the document (or chunk), unchanged
spans           in text order, one row per redacted occurrence:
                  id          "<PERSON_PRIVATE_1>": the same label + surface text shares an id across the document
                  start, end  offsets into original_text (doc_start, doc_end: into the whole document)
                  text        original_text[start:end]
                  A1: label, score
                  A2: gliner_label, gliner_score, presidio_label, presidio_score  (null = that detector found nothing)
redacted_text   B2 only: original_text with every span replaced by its id
```

Span edges are trimmed of whitespace. Ids are named after the higher-scoring detector's label in all four conditions, so
the B2 redacted text is identical under A1 and A2.

## What an LLM step must return
The **LLM PORTION** cell sets `decide = A1.make_decide()`. Any replacement follows the same contract:
```python
LLM_NAME    = "qwen3_8b_v2"      # free text
LLM_VERSION = "<prompt hash>"    # part of the cache key: change it whenever the prompt, model or settings change

def decide(package):
    ...
    return {"<PERSON_PRIVATE_1>": {"keep_redacted": True, "reason": "PRIVATE_PERSON"},
            "<DEMOGRAPHIC_1>":    {"keep_redacted": False, "reason": "GENERIC_TERM"},
            "_meta": {"latency_s": 2.1, "prompt_tokens": 1830, "parse_failure": False}}   # optional
```
- Give one answer per distinct `id`. An id with no answer keeps its redaction, and ids that aren't in the package are ignored.
  Only an explicit `False` un-redacts.
- On unreadable model output, return every id as keep, and set `parse_failure` in `_meta` so it gets counted.
- On a transport error (server down, timeout), raise an exception. That package is not cached, and the run stops so you can
  fix it and re-run; finished packages are kept.
- `decide` handles one package. Answers are cached per package and run, so an interrupted run resumes where it stopped.

## Package sizes on the 400-doc 2x2 sample (MAX_CHUNK_CHARS = 6,000; for the other conditions)
Estimated tokens of the package content only (text plus spans as JSON), before any prompt wording:

| condition | packages | mean | max |
|---|---|---|---|
| A1B1 | 431 | ~1,550 | ~4,560 |
| A1B2 | 431 | ~2,700 | ~6,570 |
| A2B1 | 431 | ~1,710 | ~5,710 |
| A2B2 | 431 | ~2,870 | ~7,720 |

There are 2,714 decisions in total (distinct ids per package), and 56 of the 400 docs were split into more than one package.

The largest A2B2 packages don't fit the first 2x2's settings (`num_ctx` 8,192 with 1,200 tokens reserved for the answer).
Either raise `num_ctx` (for example to 16,384) or lower `MAX_CHUNK_CHARS` (for example to 4,000).

## Working offline
With `EXPORT_LLM_INPUTS = True`, the notebook writes `results/pipeline_v2/<run>/llm_inputs_<condition>.jsonl`, exactly what
`decide` receives. You can build and test the prompt on those files without running Layer 1. They contain document text,
so share them privately only.

## Checks done
- A stub that keeps every redaction gives output identical to Layer 1 in all four conditions.
- A stub that un-redacts DEMOGRAPHIC un-redacts exactly the spans grouped under DEMOGRAPHIC ids.
- Every package passes the structural check: each span's text equals the original text at its offsets, and in B2 every id
  appears in the redacted text.
- A1B1 against the experiment, 400-doc train sample:
  - Prompts: 971 of 998 chunk prompts are byte-identical to the experiment's `orig_max` prompts. The other 27 hold a span whose
    edge whitespace v2 trims.
  - Decisions: 368 of v2's 370 un-redacted spans were also un-redacted by the experiment. The experiment un-redacted 478
    clusters; the difference is the id rule above (74 ids kept because another occurrence was kept).
  - Metrics (conventions scorer, scoped view), recall / precision / F2 / over-redaction / character leakage / document leakage:
    v2 A1B1 .896 / .357 / .688 / 57.4% / 8.6% / 13.1%. Experiment `orig_max` .886 / .363 / .688 / 56.9% / 9.2% / 14.6%.
    Layer 1 alone .911 / .340 / .681 / 59.7% / 7.3% / 9.9%. The LLM can only remove redactions, so recall can only fall:
    the experiment's `orig_max` loses .024 [.011, .041] against Layer 1 (paired doc bootstrap); v2 loses .015 because of the
    id rule above.
  - Run: 998 chunk calls, 0 parse failures, 0 truncated answers, 7.8% of occurrences unanswered (kept), about 2.1 s per document
    on an RTX 5070 Ti (14 min for 400 docs).
- `tests/test_llm_a1b1.py` (fake model, no Ollama) checks the occurrence-to-id rule, missing answers, parse failures and retries,
  transport errors, ignored unknown ids, and the chunk cap.
