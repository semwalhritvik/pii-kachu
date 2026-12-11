"""Pipeline v2 front end: build what the LLM sees under the corrected 2x2, and apply its verdicts.

The LLM always gets the ORIGINAL text plus the Layer 1 redaction spans. The two factors:
  A (detector information)  A1 "single": each span shows the label and score of the higher-scoring detector.
                            A2 "both":   each span shows GLiNER's and Presidio's own label and score (null = not detected).
  B (documents)             B1: original text + spans.
                            B2: original text + spans + the full redacted text (each span replaced by its placeholder).

The prompt, the model call and output parsing (the "LLM portion") are NOT here: they plug in as a function
`decide(package) -> {span_id: {"keep_redacted": bool, "reason": str}, "_meta": {...}}` (see run_llm). The pipeline v1 files
(src/llm_layer.py, notebooks/pipeline_end_to_end.ipynb) are untouched; this module only reuses v1's span grouping and
sentence-boundary chunker.

Package (one per document, or per chunk when a document is longer than max_chunk_chars):
  package_id, doc_id, chunk_id, n_chunks, chunk_start, chunk_end, condition, show_scores ("single"|"both"), show_redacted (bool),
  original_text   the document (or chunk) text, unchanged
  spans           one row per redacted occurrence, in text order:
                    id            placeholder such as "<PERSON_PRIVATE_1>", one per redacted occurrence (numbered per label in
                                  text order), so every occurrence gets its own LLM decision, as in the 2x2 experiment
                    start, end    offsets into original_text (doc_start / doc_end: offsets into the whole document)
                    text          original_text[start:end]
                    A1: label, score                      A2: gliner_label, gliner_score, presidio_label, presidio_score
  redacted_text   (B2 only) original_text with every span replaced by its id

Safety rules applied here, whatever the LLM portion does: the LLM can only remove redactions; an id it does not answer keeps
its redaction; ids it invents are ignored.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from src import llm_layer as V1     # reused: candidates_from_union, cluster_units, make_chunks, render_redacted

CONDITIONS = {"A1B1": ("single", False), "A1B2": ("single", True), "A2B1": ("both", False), "A2B2": ("both", True)}
MAX_CHUNK_CHARS = 6000          # documents up to this length go to the LLM whole; longer ones are cut on sentence boundaries


# ---------------------------------------------------------------- plans and packages
def build_plan(doc_id, text, union, max_chunk_chars=MAX_CHUNK_CHARS):
    """Units (grouped Layer 1 spans with stable placeholder ids) and chunks for one document. Identical for all four conditions."""
    cands = V1.candidates_from_union(union)
    units = V1.cluster_units(text, cands) if cands else []
    for u in units:      # trim whitespace at span edges, so placeholders do not swallow the space next to them
        s, e = u["start"], u["end"]
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            u["start"], u["end"] = s, e
    counters = {}        # one placeholder id per occurrence, numbered per label in text order (the experiment decides each occurrence)
    for u in sorted(units, key=lambda u: u["start"]):
        counters[u["label"]] = counters.get(u["label"], 0) + 1
        u["ph"] = f"<{u['label']}_{counters[u['label']]}>"
    chunks = []
    for ci, (cs, ce) in enumerate(V1.make_chunks(text, units, max_chunk_chars or len(text) or 1)):
        chunks.append({"chunk_id": ci, "start": cs, "end": ce, "units": [u for u in units if cs <= u["start"] < ce]})
    return {"doc_id": doc_id, "cands": cands, "units": units, "chunks": chunks}


def _top_member(u, by_cid):
    """A1 label and score of a unit: its highest-scoring member (ties: longest span, then earliest start), as in the 2x2 experiment,
    whose prompt describes conf as the highest confidence among the detectors. Differs from the representative only when
    overlapping Layer 1 spans were merged into one unit."""
    return max((by_cid[c] for c in u["members"]), key=lambda c: (c["top_score"], c["end"] - c["start"], -c["start"]))


def _span_row(text, cs, u, cand, show_scores, top=None):
    row = {"id": u["ph"], "start": u["start"] - cs, "end": u["end"] - cs, "doc_start": u["start"], "doc_end": u["end"],
           "text": text[u["start"]:u["end"]]}
    if show_scores == "single":
        top = top or cand
        row.update(label=top["label"], score=round(top["top_score"], 4))
    else:
        row.update(gliner_label=cand["gliner_label"] or None,
                   gliner_score=round(cand["gliner_score"], 4) if cand["gliner_detected"] else None,
                   presidio_label=cand["presidio_label"] or None,
                   presidio_score=round(cand["presidio_score"], 4) if cand["presidio_detected"] else None)
    return row


def packages_for(plan, text, condition):
    """LLM packages for one document under one condition (only chunks that contain spans)."""
    show_scores, show_redacted = CONDITIONS[condition]
    by_cid = {c["cid"]: c for c in plan["cands"]}
    out = []
    for ch in plan["chunks"]:
        if not ch["units"]:
            continue
        cs, ce = ch["start"], ch["end"]
        pkg = {"package_id": f"{plan['doc_id']}|{ch['chunk_id']}", "doc_id": plan["doc_id"], "chunk_id": ch["chunk_id"],
               "n_chunks": len(plan["chunks"]), "chunk_start": cs, "chunk_end": ce, "condition": condition,
               "show_scores": show_scores, "show_redacted": show_redacted, "original_text": text[cs:ce],
               "spans": [_span_row(text, cs, u, by_cid[u["rep_cid"]], show_scores, _top_member(u, by_cid))
                         for u in sorted(ch["units"], key=lambda u: u["start"])]}
        if show_redacted:
            pkg["redacted_text"] = V1.render_redacted(text, cs, ce, ch["units"])
        out.append(pkg)
    return out


def package_ids(pkg):
    """Distinct span ids of a package, in first-occurrence order (one LLM decision each)."""
    seen = []
    for s in pkg["spans"]:
        if s["id"] not in seen:
            seen.append(s["id"])
    return seen


def check_package(pkg):
    """Structural checks: span text matches the original text, spans are in order and non-overlapping, ids appear in the redacted text."""
    t = pkg["original_text"]
    prev = 0
    for s in pkg["spans"]:
        assert t[s["start"]:s["end"]] == s["text"], f"{pkg['package_id']}: span text mismatch at {s['start']}"
        assert s["start"] >= prev, f"{pkg['package_id']}: overlapping or unordered spans"
        prev = s["end"]
    if pkg["show_redacted"]:
        assert all(i in pkg["redacted_text"] for i in package_ids(pkg)), f"{pkg['package_id']}: id missing from redacted text"


def est_tokens(pkg, chars_per_token=3.2):
    """Rough size of the package content (text + spans as JSON), before any prompt wording."""
    n = len(pkg["original_text"]) + len(pkg.get("redacted_text", "")) + len(json.dumps(pkg["spans"]))
    return int(n / chars_per_token) + 1


# ---------------------------------------------------------------- the LLM portion's contract
def normalize_decisions(raw, ids):
    """Normalise an LLM portion's answer to {id: (keep_redacted, reason)} for exactly `ids`. Accepted values per id: bool,
    (bool, reason), or {"keep_redacted": bool, "reason": str}. Missing ids keep their redaction (reason MISSING); unknown ids
    are ignored. Returns (decisions, meta, n_missing, n_unknown)."""
    raw = dict(raw or {})
    meta = raw.pop("_meta", {}) or {}
    dec, unknown = {}, 0
    for k, v in raw.items():
        if k not in ids:
            unknown += 1
            continue
        if isinstance(v, dict):
            keep, reason = v.get("keep_redacted", True), v.get("reason", "")
        elif isinstance(v, (tuple, list)):
            keep, reason = v[0], (v[1] if len(v) > 1 else "")
        else:
            keep, reason = v, ""
        dec[k] = (keep is not False, str(reason))         # anything but an explicit False keeps the redaction
    missing = [i for i in ids if i not in dec]
    for i in missing:
        dec[i] = (True, "MISSING")
    return dec, meta, len(missing), unknown


def keep_all(pkg):
    """Stub LLM portion: un-redacts nothing (final output = Layer 1). For plumbing tests."""
    return {i: {"keep_redacted": True, "reason": "STUB_KEEP"} for i in package_ids(pkg)}


def unredact_labels(labels):
    """Stub factory: un-redact every span whose placeholder label is in `labels` (e.g. {"DEMOGRAPHIC"}). For plumbing tests."""
    labels = set(labels)
    def decide(pkg):
        return {i: {"keep_redacted": re.sub(r"^<(.*)_\d+>$", r"\1", i) not in labels, "reason": "STUB"} for i in package_ids(pkg)}
    return decide


def package_hash(pkg):
    return hashlib.sha1(json.dumps(pkg, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


class DecisionCache:
    """Append-only JSONL cache of LLM-portion answers, keyed by (package hash, llm_name, llm_version). Every
    cache_dir/llm_v2_*.jsonl and cache_dir/incoming/*.jsonl is read, so answers can move between machines."""

    def __init__(self, cache_dir, llm_name, llm_version, machine=None):
        self.dir = Path(cache_dir)
        (self.dir / "incoming").mkdir(parents=True, exist_ok=True)
        self.name, self.version = llm_name, str(llm_version)
        self.machine = re.sub(r"[^A-Za-z0-9_-]+", "_", machine or f"{platform.system().lower()}_{platform.machine()}")
        self.file = self.dir / f"llm_v2_{re.sub(r'[^A-Za-z0-9_-]+', '_', llm_name)}_{self.machine}.jsonl"
        self.rows = {}
        for f in sorted(self.dir.glob("llm_v2_*.jsonl")) + sorted((self.dir / "incoming").glob("*.jsonl")):
            for line in open(f, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("llm_name") == self.name and r.get("llm_version") == self.version:
                    self.rows[r["key"]] = r

    def get(self, pkg):
        return self.rows.get(package_hash(pkg))

    def put(self, pkg, decisions, meta, n_missing, n_unknown, seconds):
        rec = {"key": package_hash(pkg), "package_id": pkg["package_id"], "condition": pkg["condition"], "llm_name": self.name,
               "llm_version": self.version, "machine": self.machine, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "decisions": {k: list(v) for k, v in decisions.items()}, "n_missing": n_missing, "n_unknown": n_unknown,
               "seconds": seconds, "meta": meta}
        with open(self.file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        self.rows[rec["key"]] = rec


def run_llm(packages, decide, cache, progress_every=2.0):
    """Run the LLM portion on every package not yet cached. Exceptions from `decide` stop the run (nothing is cached for
    that package), so a broken LLM can never silently produce output. Returns {n_packages, n_cached, n_called, wall_s}."""
    pending = [p for p in packages if cache.get(p) is None]
    n, t0, last = len(pending), time.perf_counter(), 0.0
    print(f"[LLM {cache.name}] {len(packages)} packages, {len(packages) - n} cached, {n} to run")
    for i, p in enumerate(pending, 1):
        t1 = time.perf_counter()
        raw = decide(p)
        dec, meta, n_missing, n_unknown = normalize_decisions(raw, package_ids(p))
        cache.put(p, dec, meta, n_missing, n_unknown, round(time.perf_counter() - t1, 3))
        el = time.perf_counter() - t0
        if time.time() - last > progress_every or i == n:
            last = time.time()
            print(f"\r[LLM {cache.name}] {i}/{n} | elapsed {V1._fmt(el)} | ETA {V1._fmt(el / i * (n - i))}   ", end="", flush=True)
    if n:
        print()
    return {"n_packages": len(packages), "n_cached": len(packages) - n, "n_called": n, "wall_s": time.perf_counter() - t0}


def verdicts(plan, packages, cache):
    """{cid: {keep_redacted, reason, placeholder, chunk_id}} for every Layer 1 candidate of one document under one condition."""
    out = {}
    for p in packages:
        rec = cache.get(p)
        if rec is None:
            raise KeyError(f"no LLM answer for package {p['package_id']} ({p['condition']}): run run_llm first")
        ch = plan["chunks"][p["chunk_id"]]
        for u in ch["units"]:
            keep, reason = rec["decisions"].get(u["ph"], [True, "MISSING"])
            for cid in u["members"]:
                out[cid] = {"keep_redacted": bool(keep), "reason": reason, "placeholder": u["ph"], "chunk_id": ch["chunk_id"]}
    return out
