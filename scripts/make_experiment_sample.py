"""Build the experiment sample: 400 train docs disjoint from the old llm_p5 train sample, plus a zip bundle for the teammate.
Reads ONLY train.jsonl (never dev/test). Sampling functions are copied verbatim from llm_p5/qwen_p5_eval.ipynb."""
import argparse, hashlib, json, random, sys, zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# ===== config (also CLI args) =====
DATA_DIR = "data/processed"
SEED = 42                                   # same as the old notebook
OLD_SIZES = {"crapii": 300, "tab": 25}      # old train sample = SAMPLE_SIZES["train"] in qwen_p5_eval.ipynb (excluded)
NEW_SIZES = {"crapii": 375, "tab": 25}      # total 400
OUT_DIR = "inputs/experiment_sample"
# ==================================

# ---- copied verbatim from llm_p5/qwen_p5_eval.ipynb ----
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_order(docs, stratified=False, seed=42):
    """Deterministic order whose first n docs are the sample of size n (prefix property).
    stratified (CRAPII): two seeded permutations (docs with >= 1 gold span, docs with none), interleaved 1:1."""
    pool = sorted(docs, key=lambda d: d["doc_id"])

    def perm(xs, tag):
        xs = list(xs)
        random.Random(f"{seed}:{tag}").shuffle(xs)
        return xs
    if not stratified:
        return perm(pool, "all")
    pos, neg = perm([d for d in pool if d["spans"]], "pos"), perm([d for d in pool if not d["spans"]], "neg")
    out = []
    for i in range(max(len(pos), len(neg))):
        out += pos[i:i + 1] + neg[i:i + 1]
    return out


def sample_docs(docs, n, stratified=False, seed=42):
    return sample_order(docs, stratified, seed)[:n]


def interleave_sources(by_source):
    """Merge per-source lists proportionally to their lengths (deterministic), so an early stop keeps every source."""
    keyed = [((k + 0.5) / len(lst), si, k, d) for si, lst in enumerate(by_source.values()) for k, d in enumerate(lst)]
    keyed.sort(key=lambda t: t[:3])
    return [t[3] for t in keyed]


def sample_fingerprint(docs):
    return hashlib.sha1("\n".join(sorted(d["doc_id"] for d in docs)).encode()).hexdigest()[:12]


# ---- end of copied code ----

README = """# Experiment sample: instructions

1. Run GLiNER (the Layer 1 model with the rules merged in, as used for the Presentation 2 Layer 1 baseline) and Presidio on EVERY doc in
   `sample_train.jsonl`, using each doc's `text` field exactly as given (no stripping or normalization). Offsets are 0-based, end-exclusive,
   into that string. `sample_ids.json` lists the {n} doc_ids; all of them must be processed. Docs with no spans simply have no rows.
2. Write two files with these schemas (one JSON object per line):
   - `inputs/gliner_sample.jsonl`: `doc_id`, `start`, `end`, `text`, `label`, `score` (null allowed for rule spans), optional `source` ("gliner" or "rule")
   - `inputs/presidio_sample.jsonl`: `doc_id`, `start`, `end`, `text`, `entity_type`, `score`
   `text` must equal `doc_text[start:end]`.
3. Put the folder from this zip in `inputs/experiment_sample/` of the repo (files: sample_ids.json, sample_train.jsonl, sample_manifest.json), then open
   `notebooks/exp_llm_input_design.ipynb`: edit only the INPUTS cell, run the validation cells, run the smoke test, then set `CONFIRM_FULL_RUN = True`.
4. Do not commit anything from `inputs/`. These files contain document text: share them privately only.
"""


def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--old", default=json.dumps(OLD_SIZES), help="JSON, e.g. '{\"crapii\": 300, \"tab\": 25}'")
    ap.add_argument("--new", default=json.dumps(NEW_SIZES))
    ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()
    old, new = json.loads(a.old), json.loads(a.new)
    base = Path(a.data_dir) if Path(a.data_dir).is_absolute() else ROOT / a.data_dir
    out = Path(a.out_dir) if Path(a.out_dir).is_absolute() else ROOT / a.out_dir
    train_path = base / "train.jsonl"                      # the only data file this script opens
    raw = train_path.read_bytes()
    docs = load_jsonl(train_path)
    assert all(d["split"] == "train" for d in docs), "train.jsonl contains non-train docs"
    assert len({d["doc_id"] for d in docs}) == len(docs), "duplicate doc_ids in train.jsonl"

    by_new, by_old = {}, {}
    for src in new:
        pool = [d for d in docs if d["source"] == src]
        order = sample_order(pool, src == "crapii", a.seed)             # same order as the old run (select_split -> sample_docs)
        lo, hi = old.get(src, 0), old.get(src, 0) + new[src]
        if hi > len(order):
            sys.exit(f"pool too small for {src}: {len(order)} docs in train, need {hi} (old {lo} + new {new[src]}). "
                     f"Lower NEW_SIZES[{src!r}] to at most {len(order) - lo} or change OLD_SIZES.")
        by_new[src], by_old[src] = order[lo:hi], order[:lo]
    new_docs = interleave_sources(by_new)
    old_docs = interleave_sources({k: v for k, v in by_old.items() if v})
    overlap = {d["doc_id"] for d in new_docs} & {d["doc_id"] for d in old_docs}
    assert not overlap, f"{len(overlap)} doc_ids overlap with the old sample"
    ids = [d["doc_id"] for d in new_docs]
    assert len(set(ids)) == len(ids), "duplicate doc_ids in the new sample"
    assert all(d["split"] == "train" for d in new_docs)
    assert len(new_docs) == sum(new.values())
    for src in new:
        assert sum(d["source"] == src for d in new_docs) == new[src], f"{src} count mismatch"

    out.mkdir(parents=True, exist_ok=True)
    files = {"sample_ids.json": json.dumps(ids) + "\n",
             "sample_train.jsonl": "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in new_docs),
             "sample_manifest.json": json.dumps({
                 "seed": a.seed, "old_sizes": old, "new_sizes": new, "n_docs": len(new_docs), "fingerprint": sample_fingerprint(new_docs),
                 "old_fingerprint": sample_fingerprint(old_docs), "train_jsonl_sha1": hashlib.sha1(raw).hexdigest(),
                 "counts_per_source": dict(Counter(d["source"] for d in new_docs)),
                 "counts_per_source_with_gold": dict(Counter(d["source"] for d in new_docs if d["spans"])),
                 "text_sha1": {d["doc_id"]: sha1(d["text"]) for d in new_docs}}, indent=1) + "\n",
             "README_for_teammate.md": README.format(n=len(new_docs))}
    for name, content in files.items():
        (out / name).write_text(content, encoding="utf-8", newline="\n")
    zpath = out.parent / "experiment_sample.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(out / name, name)
    zb = zpath.read_bytes()
    man = json.loads(files["sample_manifest.json"])
    print("docs per source:", man["counts_per_source"], "| with gold spans:", man["counts_per_source_with_gold"])
    print("fingerprint:", man["fingerprint"], "| overlap with old sample: 0")
    print(f"zip: {zpath} ({len(zb) / 1e6:.2f} MB, sha1 {hashlib.sha1(zb).hexdigest()})")


if __name__ == "__main__":
    main()
