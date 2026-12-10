# Pipeline v2: how the LLM step plugs in

Branch `e2e-pipeline-v2`. The notebook is `notebooks/pipeline_end_to_end_v2.ipynb`, and the front end is `src/llm_inputs.py`.
v1 (`pipeline_end_to_end.ipynb` and `src/llm_layer.py`, the A1B1 run from the first 2x2) is unchanged, so we can go back to it at any time.

## The corrected 2x2
The LLM **always** gets the original text plus the Layer 1 redaction spans.

| | B1: original + spans | B2: original + spans + full redacted text |
|---|---|---|
| **A1**: per span, label and score of the higher-scoring detector | A1B1 | A1B2 |
| **A2**: per span, GLiNER's and Presidio's own label and score | A2B1 | A2B2 |

## What the LLM step receives: one package per document
A document longer than `MAX_CHUNK_CHARS` (default 6,000 characters) is cut on sentence boundaries into several packages.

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

## What the LLM step must return
Paste the LLM step into the **LLM PORTION** cell:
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

## Package sizes on the 400-doc 2x2 sample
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
- No LLM has been run through v2 yet.
