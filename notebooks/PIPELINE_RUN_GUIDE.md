# Running the end-to-end pipeline (`notebooks/pipeline_end_to_end.ipynb`)

The notebook runs the final build: Layer 1 (nvidia GLiNER + rules, unioned with Presidio), then Layer 2 (a local LLM that can
only remove redactions). It writes the redactions, and the metrics when the input has gold spans. Layer 2 uses
configuration A1B1 from the 2x2 experiment: one label and score per candidate, and the LLM sees the redacted text only.

## Setup (once)
1. Get the code: `git fetch` and `git switch e2e-pipeline`.
2. Install the dependencies:
   - `pip install -r requirements.txt` (Python 3.11 or newer)
   - `python -m spacy download en_core_web_lg`
3. Install Ollama, then:
   - `ollama pull qwen3:8b`
   - `ollama serve` (if it isn't already running)
4. Put the data in `data/processed/` (`test.jsonl` etc.). It is gitignored.

The first run downloads the GLiNER model (`nvidia/gliner-PII`, pinned revision) from Hugging Face.

## Run
1. Open the notebook and edit only the **SETTINGS** cell:
   - `DATA_PATH = "data/processed/test.jsonl"`.
   - `ALLOW_TEST = True`. The test split is locked by default, so the notebook stops unless you set this.
   - Optional: `LIMIT_DOCS = 10` for a quick end-to-end check first. Set it back to `None` for the real run.
2. Run all cells. If anything stops it, re-run: both layers cache their work in `cache/pipeline/` and resume.

## Expected runtime
The test set needs roughly 6,000 LLM calls: about 2.5 per document. Each call has about 800 prompt tokens and 80 output tokens.

- **Max's PC (NVIDIA RTX 5070 Ti):**
  - Layer 1: about 0.2 s per document, so about 8 minutes.
  - Layer 2: about 0.74 s per call, so roughly 75 minutes.
- **Apple silicon MacBook with 16 GB (estimate, untested):**
  - Layer 1 runs on the Mac's GPU (`mps`, picked automatically). Expect well under an hour; on CPU it would take several hours.
  - Layer 2: Ollama uses the Mac's GPU. Expect about 6–15 s per call, so **roughly 10–25 hours**.
  - Run `LIMIT_DOCS = 10` first and look at `run_stats.json` (`llm.seconds_per_doc`) to project the full run.
- **Intel Mac:** Ollama runs CPU-only, and the run would take days. Not practical.

**16 GB of memory.** The Layer 1 models are released before the LLM step, which needs about 6.5 GB. Close other heavy apps
during the run.

**Moving a run to another machine.** Each machine saves its LLM answers in `cache/pipeline/llm_A1B1_<machine>.jsonl`. If you
copy those files into another machine's `cache/pipeline/incoming/` folder and re-run there, the second machine skips every call
already answered. Both machines must use the same code, data and settings, because the prompts are part of the cache key.
There is no setting yet that gives each machine a different share of the documents.

## Outputs (`results/pipeline/test/`, gitignored)
These files contain document text, so share them privately only. `spans.csv` and `metrics.csv` have no text.
- `redactions.jsonl`: the redacted text of each document, plus every Layer 1 span with its LLM verdict and `final_redact`.
- `spans.csv`, `metrics.csv`, `run_stats.json`, `unredactions_by_reason.csv`, `config.json`.

`metrics.csv` reports Layer 1 alone, NER + LLM (final), and each detector on its own, under:
- both scorers: `conventions` (primary) and `llm_p5`;
- both views: `full` and `scoped`;
- every grouping of documents: all, CRAPII and TAB.

## Check that was done
On the 400-doc 2x2 experiment sample, the notebook reproduced the experiment's A1B1 results exactly:
- the same 263 un-redactions;
- conventions scorer F2: 0.378 for Layer 1 and 0.394 for NER + LLM in the full view, 0.681 and 0.684 scoped;
- llm_p5 scorer F2 for NER + LLM: 0.264.

The LLM answers came from the experiment's cache, so there were no new LLM calls.
