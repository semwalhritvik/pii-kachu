"""Layer 2 (LLM verification) in the configuration chosen after the 2x2 input-design experiment: A1B1.

A1 = each candidate shows one label and score (those of the higher-scoring Layer 1 detector).
B1 = the LLM sees only the redacted chunk (never the original text).

Ported verbatim from notebooks/exp_llm_input_design.ipynb (branch exp-input-design-ner-union, union mode,
scenario A1B1): candidate clustering, stable placeholders, sentence-boundary chunks, the prompt, the Ollama call,
output parsing with retries, and the append-only cache. Prompts and cache keys are byte-identical to the
experiment's, so the experiment's A1B1 cache is a valid cache here.

The LLM can only REMOVE redactions. Fail-safe rules: a chunk whose answer cannot be parsed after the retries keeps
every redaction; a placeholder the LLM does not answer keeps its redaction.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

# ---------------------------------------------------------------- configuration (as in the experiment; do not tune here)
SCENARIO = "A1B1"                 # part of the cache key (kept so the experiment's cache is reusable)
OLLAMA_MODEL = "qwen3:8b"
OLLAMA_URL = "http://127.0.0.1:11434"
NUM_CTX = 8192
NUM_PREDICT = 1200
SEED = 42
DEADLINE = 300                    # seconds per request
MAX_RETRIES = 2                   # extra attempts after a parse failure (seed = SEED + attempt)
CHUNK_CHARS = 1500
CHARS_PER_TOKEN = 3.2             # conservative estimate for the context-fit check

# ---------------------------------------------------------------- prompt (A1 single score, B1 redacted text only)
SYSTEM_CORE = """You are a privacy-redaction reviewer (purpose P5: text that will be shared as ordinary text).
A detector already marked spans of a document for redaction. Your only job is to find marks that are WRONG, i.e. that should NOT be redacted.
You can only REMOVE redactions. You can never add new ones. When you are unsure, keep the redaction.

Policy:
- Keep redacted (keep_redacted = true): names of private individuals, email addresses, phone numbers, identification numbers, home or street addresses, personal URLs, usernames, dates of birth, demographic details of an individual, and anything that could identify a private person.
- Un-redact (keep_redacted = false): well-known public or historical figures named in their public role, famous or generic places (countries, cities, regions, landmarks, venues), organizations, dates that do not identify a person (events, deadlines, publication dates), and generic words that are not personal information.

Use the context around each placeholder to decide. The document is split into chunks: you only see one chunk.

Answer with JSON only: {"decisions": [{"id": "<PERSON_1>", "keep_redacted": true, "reason": "PRIVATE_PERSON"}]}
- Give exactly one decision for every placeholder in the candidate list, using the placeholder as id. Do not invent ids.
- reason is one code: PRIVATE_PERSON, PERSONAL_DETAIL, UNSURE (use these when keep_redacted is true) or PUBLIC_FIGURE, PUBLIC_PLACE, NON_PII_DATE, ORGANIZATION, GENERIC_TERM, OTHER_NOT_PII (use these when keep_redacted is false)."""

FORMAT_A1 = ("Candidate list columns: placeholder | label | confidence (two detectors, GLiNER and Presidio, each scored the span "
             "from 0 to 1; the label and confidence shown are those of the detector with the higher score).")
FORMAT_B1 = "You are given the REDACTED TEXT of the chunk, where each flagged span is replaced by its placeholder, then the candidate list."
SYSTEM_PROMPT = f"{SYSTEM_CORE}\n\nInput format:\n{FORMAT_A1}\n{FORMAT_B1}"

Reason = Literal["PRIVATE_PERSON", "PERSONAL_DETAIL", "UNSURE", "PUBLIC_FIGURE", "PUBLIC_PLACE", "NON_PII_DATE", "ORGANIZATION", "GENERIC_TERM", "OTHER_NOT_PII"]


class DecisionItem(BaseModel):
    """One verdict: keep the redaction (true) or un-redact (false), with a reason code."""
    id: str
    keep_redacted: bool
    reason: Reason


class Decisions(BaseModel):
    """Strict output schema (also sent to Ollama as the structured-output format)."""
    decisions: list[DecisionItem]


DECISION_SCHEMA = Decisions.model_json_schema()


def config(model=OLLAMA_MODEL):
    """Settings that change LLM output; their hash is stored with every cache record."""
    return {"model": model, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "seed": SEED, "temperature": 0, "think": False,
            "schema": hashlib.sha1(json.dumps(DECISION_SCHEMA, sort_keys=True).encode()).hexdigest()[:10]}


def config_hash(model=OLLAMA_MODEL):
    return hashlib.sha1(json.dumps(config(model), sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- per-document plan: units, placeholders, chunks
_SENT_END = re.compile(r"[.!?][\"')\]]*\s|\n")


def candidates_from_union(union):
    """Layer 1 union rows (src/ner_layer.layer_from_raw(...)["union"]) -> candidate dicts in the experiment's format.
    cid follows (start, end) order, as in the experiment's candidate table."""
    out = []
    for i, u in enumerate(sorted(union, key=lambda u: (u["start"], u["end"]))):
        out.append({"cid": i, "start": int(u["start"]), "end": int(u["end"]), "label": u["label"], "top_score": float(u["score"]),
                    "top_source": u["top_source"],
                    "gliner_detected": u["gliner_score"] is not None, "presidio_detected": u["presidio_score"] is not None,
                    "gliner_score": 0.0 if u["gliner_score"] is None else float(u["gliner_score"]),
                    "presidio_score": 0.0 if u["presidio_score"] is None else float(u["presidio_score"]),
                    "gliner_label": u.get("gliner_label") or "", "presidio_label": u.get("presidio_label") or "",
                    "score_is_rule": False})
    return out


def norm_surface(s):
    """Case-folded, whitespace-collapsed surface form used to give identical entities the same placeholder."""
    return re.sub(r"\s+", " ", s).strip().casefold()


def cluster_units(text, cands):
    """Cluster overlapping candidates into units. Representative = longest span (ties: higher score, then lower cid).
    Returns units sorted by start, each with the union range, its member cids and a placeholder <LABEL_n>."""
    rows = sorted(cands, key=lambda r: (r["start"], r["end"], r["cid"]))
    groups, cur, cur_end = [], [], -1
    for r in rows:
        if cur and r["start"] < cur_end:
            cur.append(r)
            cur_end = max(cur_end, r["end"])
        else:
            if cur:
                groups.append(cur)
            cur, cur_end = [r], r["end"]
    if cur:
        groups.append(cur)
    units = []
    for k, g in enumerate(groups):
        rep = max(g, key=lambda r: (r["end"] - r["start"], r.get("top_score", r["gliner_score"]), r["gliner_score"], -r["cid"]))
        units.append({"uid": k, "start": min(r["start"] for r in g), "end": max(r["end"] for r in g), "rep_cid": rep["cid"],
                      "members": [r["cid"] for r in g], "label": rep["label"], "surface": norm_surface(text[rep["start"]:rep["end"]]),
                      "g": float(rep["gliner_score"]), "g_is_rule": bool(rep["score_is_rule"]),
                      "p": float(rep["presidio_score"]), "p_det": bool(rep["presidio_detected"]),
                      "s": float(rep.get("top_score", max(rep["gliner_score"], rep["presidio_score"]))),
                      "g_det": bool(rep.get("gliner_detected", True)),
                      "g_label": rep.get("gliner_label") or "", "p_label": rep.get("presidio_label") or ""})
    counters, ids = defaultdict(int), {}
    for u in units:
        key = (u["label"], u["surface"])
        if key not in ids:
            counters[u["label"]] += 1
            ids[key] = counters[u["label"]]
        u["ph"] = f"<{u['label']}_{ids[key]}>"
    return units


def make_chunks(text, units, size=CHUNK_CHARS):
    """Non-overlapping chunks on sentence boundaries; a boundary that would cut through a unit moves to the unit's end."""
    n, out, start = len(text), [], 0
    spans = [(u["start"], u["end"]) for u in units]
    while start < n:
        end = min(start + size, n)
        if end < n:
            lo, cut = start + size // 2, None
            for m in _SENT_END.finditer(text, lo, end):
                cut = m.end()
            if cut is None:
                ws = max(text.rfind(c, lo, end) for c in (" ", "\n", "\t"))
                cut = ws + 1 if ws >= 0 else end
            end, moved = cut, True
            while moved:
                moved = False
                for s, e in spans:
                    if s < end < e:
                        end, moved = e, True
        out.append((start, end))
        start = end
    return out


def render_redacted(text, cs, ce, units):
    """Text [cs, ce) with every unit replaced by its placeholder."""
    parts, pos = [], cs
    for u in sorted(units, key=lambda u: u["start"]):
        parts.append(text[pos:u["start"]])
        parts.append(u["ph"])
        pos = u["end"]
    parts.append(text[pos:ce])
    return "".join(parts)


def build_plan(doc_id, text, cands, chunk_chars=CHUNK_CHARS):
    """Units + chunks for one document; each chunk carries its redacted text and its per-placeholder table rows."""
    units = cluster_units(text, cands) if cands else []
    chunks = []
    for ci, (cs, ce) in enumerate(make_chunks(text, units, chunk_chars)):
        us = [u for u in units if cs <= u["start"] < ce]
        table, order = {}, []
        for u in us:
            t = table.get(u["ph"])
            if t is None:
                order.append(u["ph"])
                table[u["ph"]] = {"ph": u["ph"], "label": u["label"], "g": u["g"], "g_is_rule": u["g_is_rule"], "p": u["p"], "p_det": u["p_det"],
                                  "s": u["s"], "g_det": u["g_det"], "g_label": u["g_label"], "p_label": u["p_label"]}
            else:   # same placeholder twice in a chunk: show the strongest evidence
                t["g"], t["p"] = max(t["g"], u["g"]), max(t["p"], u["p"])
                t["g_is_rule"], t["p_det"] = t["g_is_rule"] and u["g_is_rule"], t["p_det"] or u["p_det"]
                t["s"], t["g_det"] = max(t["s"], u["s"]), t["g_det"] or u["g_det"]
                t["g_label"], t["p_label"] = t["g_label"] or u["g_label"], t["p_label"] or u["p_label"]
        chunks.append({"chunk_id": ci, "start": cs, "end": ce, "units": us, "rows": [table[p] for p in order],
                       "redacted": render_redacted(text, cs, ce, us)})
    return {"doc_id": doc_id, "cands": cands, "units": units, "chunks": chunks}


# ---------------------------------------------------------------- prompt rendering
def table_single(rows):
    """A1 candidate table: placeholder | label | confidence (score of the higher-scoring detector)."""
    return "\n".join(["placeholder | label | confidence"] + [f"{r['ph']} | {r['label']} | {r['s']:.2f}" for r in rows])


def messages(ch):
    """Chat messages for one chunk (A1B1)."""
    user = f"REDACTED TEXT:\n{ch['redacted']}\n\nCANDIDATES:\n{table_single(ch['rows'])}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def prompt_hash(msgs):
    return hashlib.sha1(json.dumps(msgs, sort_keys=True).encode()).hexdigest()[:12]


def est_tokens(msgs):
    return math.ceil(sum(len(m["content"]) for m in msgs) / CHARS_PER_TOKEN)


# ---------------------------------------------------------------- output parsing
def strip_think(s):
    s = re.sub(r"<think>.*?</think>", "", s or "", flags=re.S)
    return re.sub(r"^\s*<think>.*", "", s, flags=re.S).strip()


def parse_decisions(raw, expected):
    """(decisions {ph: (keep, reason)}, n_missing, n_unknown) or None on parse failure. Unknown ids are ignored;
    duplicate ids: keep_redacted=True wins; an answer covering none of the expected ids is a parse failure."""
    txt = strip_think(raw)
    if "{" in txt and "}" in txt:
        txt = txt[txt.index("{"):txt.rindex("}") + 1]
    try:
        obj = Decisions.model_validate_json(txt)
    except ValidationError:
        return None
    exp, dec, unknown = set(expected), {}, 0
    for it in obj.decisions:
        if it.id not in exp:
            unknown += 1
        elif it.id not in dec or (it.keep_redacted and not dec[it.id][0]):
            dec[it.id] = (it.keep_redacted, it.reason)
    if exp and not dec:
        return None
    return dec, len(exp - set(dec)), unknown


class ConsecutiveCallErrors(RuntimeError):
    """Raised when the Ollama server keeps failing, so a run cannot silently produce fail-safe-only results."""


# ---------------------------------------------------------------- verifier: Ollama client + cache + runner
class LLMVerifier:
    """Runs A1B1 over document plans. Append-only JSONL cache in `cache_dir` (llm_A1B1_<machine>.jsonl), keyed by
    (doc_id, chunk_id, "A1B1", prompt_hash, model); every cache_dir/llm_*.jsonl and cache_dir/incoming/*.jsonl is read,
    rows made with other settings are ignored. Transport errors are never cached; a re-run resumes where it stopped."""

    def __init__(self, cache_dir, model=OLLAMA_MODEL, url=OLLAMA_URL, machine=None):
        self.model, self.url = model, url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        (self.cache_dir / "incoming").mkdir(parents=True, exist_ok=True)
        self.cfg_hash = config_hash(model)
        self.machine = re.sub(r"[^A-Za-z0-9_-]+", "_", machine or f"{platform.system().lower()}_{platform.machine()}")
        self.rows, self.skipped_cfg = {}, 0
        files = sorted(self.cache_dir.glob("llm_*.jsonl")) + sorted((self.cache_dir / "incoming").glob("*.jsonl"))
        for f in files:
            for line in open(f, encoding="utf-8"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue            # half-written last line after a crash
                if r.get("cfg_hash") != self.cfg_hash:
                    self.skipped_cfg += 1
                    continue
                k = tuple(r["key"])
                if k not in self.rows or (self.rows[k]["parse_failure"] and not r["parse_failure"]):
                    self.rows[k] = r

    # ----- cache
    def key(self, doc_id, ch, msgs):
        return (doc_id, ch["chunk_id"], SCENARIO, prompt_hash(msgs), self.model)

    def get(self, key):
        return self.rows.get(tuple(key))

    def put(self, key, body):
        rec = {"key": list(key), "doc_id": key[0], "chunk_id": key[1], "scenario": SCENARIO, "prompt_hash": key[3], "model": key[4],
               "cfg_hash": self.cfg_hash, "machine": self.machine, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **body}
        with open(self.cache_dir / f"llm_{SCENARIO}_{self.machine}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        self.rows[tuple(key)] = rec

    # ----- Ollama
    def check_server(self):
        """Fail fast with a readable message if Ollama is not reachable or the model is not pulled."""
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=10) as r:
                tags = [m["name"] for m in json.loads(r.read())["models"]]
        except (OSError, ValueError, KeyError) as e:
            raise RuntimeError(f"Ollama not reachable at {self.url} ({e}). Start it with `ollama serve`.") from None
        if not any(t == self.model or t.split(":")[0] == self.model for t in tags):
            raise RuntimeError(f"model {self.model!r} not installed (have: {tags}). Run `ollama pull {self.model}`.")

    def chat(self, msgs, seed):
        body = {"model": self.model, "messages": msgs, "format": DECISION_SCHEMA, "stream": False, "think": False, "keep_alive": "30m",
                "options": {"temperature": 0, "num_ctx": NUM_CTX, "seed": seed, "num_predict": NUM_PREDICT}}
        req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        out = {"content": None, "prompt_tokens": None, "eval_tokens": None, "done_reason": None, "error": None}
        try:
            with urllib.request.urlopen(req, timeout=DEADLINE) as r:
                d = json.loads(r.read().decode("utf-8"))
            out.update(content=d.get("message", {}).get("content", ""), prompt_tokens=d.get("prompt_eval_count"),
                       eval_tokens=d.get("eval_count"), done_reason=d.get("done_reason"))
        except urllib.error.HTTPError as e:
            out["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
        except (OSError, ValueError) as e:
            out["error"] = f"{type(e).__name__}: {e}"
        out["latency_s"] = time.perf_counter() - t0
        return out

    def call_chunk(self, msgs, expected):
        """Call with retry on parse failure. Parse failure after retries -> keep everything (fail safe).
        Transport errors are returned with transport_error and are not cached."""
        lat, first, r = 0.0, None, None
        for attempt in range(MAX_RETRIES + 1):
            r = self.chat(msgs, SEED + attempt)
            lat += r["latency_s"]
            first = first or r
            if r["error"]:
                if attempt == MAX_RETRIES:
                    return {"transport_error": r["error"], "latency_s": lat}
                continue
            parsed = parse_decisions(r["content"], expected)
            if parsed:
                dec, n_missing, n_unknown = parsed
                return {"decisions": {k: list(v) for k, v in dec.items()}, "parse_failure": False, "attempts": attempt + 1, "n_missing": n_missing,
                        "n_unknown": n_unknown, "latency_s": lat, "prompt_tokens": first["prompt_tokens"], "eval_tokens": r["eval_tokens"],
                        "output_truncated": r["done_reason"] == "length"}
        return {"decisions": {k: [True, "PARSE_FAILURE"] for k in expected}, "parse_failure": True, "attempts": MAX_RETRIES + 1,
                "n_missing": len(expected), "n_unknown": 0, "latency_s": lat, "prompt_tokens": first["prompt_tokens"],
                "eval_tokens": r["eval_tokens"], "output_truncated": r["done_reason"] == "length"}

    # ----- runner
    def tasks(self, plans):
        """One task per chunk that has candidates."""
        out = []
        for d, p in plans.items():
            for ch in p["chunks"]:
                if ch["rows"]:
                    m = messages(ch)
                    out.append({"doc_id": d, "chunk": ch, "messages": m, "key": self.key(d, ch, m), "expected": [r["ph"] for r in ch["rows"]]})
        return out

    def run(self, plans, progress_every=2.0):
        """Call the LLM for every task not in the cache. Returns {n_tasks, n_cached, n_called, wall_s}."""
        tasks = self.tasks(plans)
        pending = [t for t in tasks if self.get(t["key"]) is None]
        n, t0, last, errs = len(pending), time.perf_counter(), 0.0, 0
        print(f"[LLM] {len(tasks)} chunk calls, {len(tasks) - n} cached, {n} to run")
        if n:
            self.check_server()
        for i, t in enumerate(pending, 1):
            body = self.call_chunk(t["messages"], t["expected"])
            if "transport_error" in body:
                errs += 1
                print(f"\n[LLM] call failed after retries (not cached): {body['transport_error']}")
                if errs >= 3:
                    raise ConsecutiveCallErrors("3 failed calls in a row; fix Ollama and re-run (finished calls are cached)")
                continue
            errs = 0
            body["est_prompt_tokens"] = est_tokens(t["messages"])
            self.put(t["key"], body)
            el = time.perf_counter() - t0
            if time.time() - last > progress_every or i == n:
                last = time.time()
                eta = el / i * (n - i)
                print(f"\r[LLM] {i}/{n} calls | elapsed {_fmt(el)} | ETA {_fmt(eta)}   ", end="", flush=True)
        if n:
            print()
        return {"n_tasks": len(tasks), "n_cached": len(tasks) - n, "n_called": n, "wall_s": time.perf_counter() - t0}

    def verdicts(self, doc_id, plan):
        """Per-candidate verdicts from the cache: {cid: {keep_redacted, reason, placeholder, chunk_id, parse_failure}}.
        Candidates of a placeholder the LLM did not answer keep their redaction (reason MISSING)."""
        out = {}
        for ch in plan["chunks"]:
            if not ch["rows"]:
                continue
            rec = self.get(self.key(doc_id, ch, messages(ch)))
            if rec is None:
                raise KeyError(f"no LLM result for doc {doc_id} chunk {ch['chunk_id']}: run LLMVerifier.run first")
            for u in ch["units"]:
                keep, reason = rec["decisions"].get(u["ph"], [True, "MISSING"])
                for cid in u["members"]:
                    out[cid] = {"keep_redacted": bool(keep), "reason": reason, "placeholder": u["ph"], "chunk_id": ch["chunk_id"],
                                "parse_failure": bool(rec["parse_failure"])}
        return out

    def records(self, plans):
        """Cache records of every task in `plans` (for run statistics)."""
        return [r for t in self.tasks(plans) if (r := self.get(t["key"])) is not None]


def _fmt(s):
    s = int(max(s, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
