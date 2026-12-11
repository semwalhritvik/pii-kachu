"""Pipeline v2 LLM portion: the A1B1 condition selected by the 2x2 input-design experiment.

A1B1 = Hritvik's scenario `orig_max` (notebooks/exp_llm_input_design.ipynb, branch exp-input-design, commit 64e617e, prompt
version exp_input_design_v2_orig_always_2026-12-10): the ORIGINAL text of a chunk plus a CANDIDATES table (id | label | text |
chars | context | conf), where conf is the higher of the two detector scores. The chunker, prompt text, output schema, model
settings, retries and parsing are copied from that notebook unchanged. Two plumbing changes only: a transport error raises
TransportError (v2 then stops and caches nothing) instead of being skipped, and the chat function can be swapped for tests.
On the 400-doc 2x2 sample, v2 renders the experiment's prompt byte for byte for every chunk except those holding a span that
v2 trims of edge whitespace (see llm_inputs.build_plan).

How it plugs into v2: `decide(package)` receives one WHOLE document (run the v2 notebook with MAX_CHUNK_CHARS = None) and does
the experiment's own chunking (1,500 characters on sentence boundaries, at most 25 candidates per chunk). Every redacted
occurrence becomes one candidate P1, P2, ... in text order, exactly as in the experiment.
v2 gives the same placeholder id to repeated mentions of an entity (so the output text is consistent); the experiment decides
each occurrence on its own. Mapping back to v2 ids:
  - any occurrence explicitly kept                 -> the id is kept
  - every occurrence explicitly un-redacted         -> the id is un-redacted
  - otherwise (some occurrence got no decision)     -> the id is left out, so v2 keeps it and counts it as MISSING
The LLM can only remove redactions; a parse failure after retries keeps everything in that chunk (counted in _meta).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Literal

from pydantic import BaseModel, ValidationError

# ---------------------------------------------------------------- settings (as in the experiment; do not tune here)
PROMPT_VERSION = "exp_input_design_v2_orig_always_2026-12-10"
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:8b"
NUM_CTX = 8192
NUM_PREDICT = 1200
SEED = 42
DEADLINE = 300            # seconds per request
MAX_RETRIES = 2           # extra attempts after a parse failure (seed = SEED + attempt)
CHUNK_CHARS = 1500
MAX_CAND_PER_CHUNK = 25
CONTEXT_CHARS = 30
CHARS_PER_TOKEN = 3.2
SCENARIO = ("orig", "max")   # A1B1 in v2 naming (A = detector info: max score only; B = original + spans)

# ---------------------------------------------------------------- chunker (verbatim)
_SENT_END = re.compile(r"[.!?][\"')\]]*\s|\n")


def make_chunks(text, cands, size=None, max_cands=None):
    """Non-overlapping chunks [(start, end)] on sentence boundaries; a boundary never cuts through a candidate (it moves to the candidate's end)
    and a chunk holds at most max_cands candidates. Depends only on text + candidate extents."""
    size, max_cands = size or CHUNK_CHARS, max_cands or MAX_CAND_PER_CHUNK
    n, out, start = len(text), [], 0
    spans = [(c["start"], c["end"]) for c in cands]
    while start < n:
        end = min(start + size, n)
        if end < n:
            lo, cut = start + size // 2, None
            for m in _SENT_END.finditer(text, lo, end):
                cut = m.end()
            if cut is None:
                ws = max(text.rfind(c, lo, end) for c in (" ", "\n", "\t"))
                cut = ws + 1 if ws >= 0 else end
            end = cut
        inside = [e for s, e in spans if start <= s < end]
        if len(inside) > max_cands:
            end = inside[max_cands - 1]
        moved = True
        while moved:
            moved = False
            for s, e in spans:
                if s < end < e:
                    end, moved = e, True
        out.append((start, end))
        start = end
    return out


def build_chunks(text, clusters):
    """Chunks of one document, each with its candidates (those that START inside the chunk; none is split)."""
    chunks = [{"chunk_id": i, "start": cs, "end": ce, "cands": [c for c in clusters if cs <= c["start"] < ce]}
              for i, (cs, ce) in enumerate(make_chunks(text, clusters))]
    assert sum(len(c["cands"]) for c in chunks) == len(clusters), "candidate lost or duplicated by chunking"
    return chunks


# ---------------------------------------------------------------- prompt (verbatim; only the orig/max parts are used)
SYSTEM_CORE = """You are a privacy-redaction reviewer (purpose P5: text that will be shared as ordinary text).
Automatic detectors marked spans of a document for redaction; each marked span is a CANDIDATE with an id like P3. Your only job is to find candidates that are WRONG, i.e. that should NOT be redacted.
You can only REMOVE redactions. You can never add new ones. When you are unsure, keep the redaction.

You are always given the ORIGINAL TEXT of the chunk, so you can see exactly what each candidate is and what surrounds it.

Policy:
- Keep redacted (keep_redacted = true): names of private individuals, email addresses, phone numbers, identification numbers, home or street addresses, personal URLs, usernames, dates of birth, demographic details of an individual, and anything that could identify a private person.
- Un-redact (keep_redacted = false): well-known public or historical figures named in their public role, famous or generic places (countries, cities, regions, landmarks, venues), organizations, dates that do not identify a person (events, deadlines, publication dates), and generic words that are not personal information.

Use the context around each candidate to decide. The document is split into chunks: you only see one chunk.

Answer with JSON only: {"decisions": [{"id": "P3", "keep_redacted": true, "reason": "PRIVATE_PERSON"}]}
- Give exactly one decision for every candidate id, using the id exactly as written. Do not invent ids.
- reason is one code: PRIVATE_PERSON, PERSONAL_DETAIL, UNSURE (use these when keep_redacted is true) or PUBLIC_FIGURE, PUBLIC_PLACE, NON_PII_DATE, ORGANIZATION, GENERIC_TERM, OTHER_NOT_PII (use these when keep_redacted is false)."""

FORMAT_A = {
    "orig": ("After the ORIGINAL TEXT you get a CANDIDATES table, one row per candidate: id | label (detector label) | text (the flagged text) | chars (start-end offsets "
             "inside the ORIGINAL TEXT shown, 0-based) | context (30 characters on each side, the candidate marked [[like this]])"),
}
FORMAT_B = {
    "max": "Each candidate carries one confidence value, conf (0 to 1): the highest confidence among the detectors that flagged it.",
}
_TABLE_EXTRA = {"max": ["conf"]}


def system_prompt(a, b):
    """Shared instructions + the two scenario-specific format sentences."""
    return f"{SYSTEM_CORE}\n\nInput format:\n{FORMAT_A[a]}\n{FORMAT_B[b]}"


def mask_text(s):
    """Mask real text for display: letters and digits -> 'x' (same length, so offsets still line up)."""
    return re.sub(r"[A-Za-z0-9]", "x", s)


def score_fields(c, b):
    """The confidence fields shown for a candidate (max -> one number)."""
    if b == "max":
        return [f"conf={c['max']:.2f}"]
    raise ValueError(f"only the max score format is part of A1B1, got {b!r}")


def _snip(s, width=120):
    s = re.sub(r"\s+", " ", s)
    return s if len(s) <= width else s[:width - 1] + "…"


def candidate_table(text, ch, b, mask=False):
    """One row per candidate in the chunk: id | label | text | chars (chunk-relative) | context (+-CONTEXT_CHARS) | score columns."""
    m = mask_text if mask else (lambda x: x)
    lines = [" | ".join(["id", "label", "text", "chars", "context"] + _TABLE_EXTRA[b])]
    for c in ch["cands"]:
        s, e = c["start"], c["end"]
        ctx = m(text[max(0, s - CONTEXT_CHARS):s]) + "[[" + m(text[s:e]) + "]]" + m(text[e:e + CONTEXT_CHARS])
        cells = [c["id"], c["label"], json.dumps(_snip(m(text[s:e])), ensure_ascii=False), f"{s - ch['start']}-{e - ch['start']}",
                 json.dumps(_snip(ctx, 2 * CONTEXT_CHARS + 130), ensure_ascii=False)]
        lines.append(" | ".join(cells + [f.split("=")[1] for f in score_fields(c, b)]))
    return "\n".join(lines)


def render_messages(text, ch, mask=False):
    """Chat messages of one chunk (orig_max). Only the document text, the chunk and the detector fields enter the prompt."""
    a, b = SCENARIO
    m = mask_text if mask else (lambda x: x)
    user = f"ORIGINAL TEXT:\n{m(text[ch['start']:ch['end']])}\n\n" + f"CANDIDATES:\n{candidate_table(text, ch, b, mask)}"
    return [{"role": "system", "content": system_prompt(a, b)}, {"role": "user", "content": user}]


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
CFG = {"prompt_version": PROMPT_VERSION, "model": OLLAMA_MODEL, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "seed": SEED, "temperature": 0, "think": False,
       "schema": hashlib.sha1(json.dumps(DECISION_SCHEMA, sort_keys=True).encode()).hexdigest()[:10],
       "chunk_chars": CHUNK_CHARS, "max_cand_per_chunk": MAX_CAND_PER_CHUNK, "context_chars": CONTEXT_CHARS, "max_retries": MAX_RETRIES}
CFG_HASH = hashlib.sha1(json.dumps(CFG, sort_keys=True).encode()).hexdigest()[:12]
LLM_NAME = "qwen3_8b_orig_max"
LLM_VERSION = f"{PROMPT_VERSION}|{CFG_HASH}"     # part of the v2 decision-cache key


def prompt_hash(messages):
    """Hash of the full rendered prompt (system + user)."""
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:12]


def est_tokens(messages):
    """Conservative token estimate of a prompt (characters / CHARS_PER_TOKEN)."""
    return math.ceil(sum(len(m["content"]) for m in messages) / CHARS_PER_TOKEN)


# ---------------------------------------------------------------- model call and parsing (verbatim, settings passed in)
def strip_think(s):
    """Remove <think>...</think> blocks (and an unterminated leading one) before JSON parsing."""
    s = re.sub(r"<think>.*?</think>", "", s or "", flags=re.S)
    return re.sub(r"^\s*<think>.*", "", s, flags=re.S).strip()


def ollama_chat(messages, seed, url=None, model=None):
    """One non-streaming /api/chat call. Returns {content, prompt_tokens, eval_tokens, done_reason, latency_s, error}."""
    body = {"model": model or OLLAMA_MODEL, "messages": messages, "format": DECISION_SCHEMA, "stream": False, "think": False, "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": NUM_CTX, "seed": seed, "num_predict": NUM_PREDICT}}
    req = urllib.request.Request((url or OLLAMA_URL).rstrip("/") + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    out = {"content": None, "prompt_tokens": None, "eval_tokens": None, "done_reason": None, "error": None}
    try:
        with urllib.request.urlopen(req, timeout=DEADLINE) as r:
            d = json.loads(r.read().decode("utf-8"))
        out.update(content=d.get("message", {}).get("content", ""), prompt_tokens=d.get("prompt_eval_count"),
                   eval_tokens=d.get("eval_count"), done_reason=d.get("done_reason"))
    except urllib.error.HTTPError as e:
        out["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
    except (OSError, ValueError) as e:     # URLError, timeouts, resets, bad JSON from the server
        out["error"] = f"{type(e).__name__}: {e}"
    out["latency_s"] = time.perf_counter() - t0
    return out


def check_ollama(url=None, model=None):
    """Fail fast with a readable message if Ollama is not reachable or the model is not pulled."""
    url, model = url or OLLAMA_URL, model or OLLAMA_MODEL
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=10) as r:
            tags = [m["name"] for m in json.loads(r.read())["models"]]
    except (OSError, ValueError, KeyError) as e:
        raise RuntimeError(f"Ollama not reachable at {url} ({e}). Start it with `ollama serve`.") from None
    if model not in tags and not any(t.split(":")[0] == model for t in tags):
        raise RuntimeError(f"model {model!r} not installed (have: {tags}). Run `ollama pull {model}`.")


def parse_decisions(raw, expected):
    """Validate the model output against the pydantic schema. Returns (decisions {id: (keep, reason)}, n_missing, n_unknown) or None on parse failure.
    Ids that are not candidates are IGNORED (the LLM cannot add redactions); duplicate ids: keep_redacted=True wins; missing ids default to keep.
    An answer that covers none of the expected ids counts as a parse failure."""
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


class TransportError(RuntimeError):
    """Ollama could not be reached or kept failing: v2 caches nothing for the package and stops the run."""


def call_chunk(messages, expected, chat=ollama_chat):
    """Call the LLM with retry on parse failure (seed + attempt). Parse failure after retries -> keep everything (counted).
    A transport error after retries raises TransportError (nothing is cached)."""
    lat, first, r = 0.0, None, None
    for attempt in range(MAX_RETRIES + 1):
        r = chat(messages, SEED + attempt)
        lat += r["latency_s"]
        first = first or r
        if r["error"]:
            if attempt == MAX_RETRIES:
                raise TransportError(r["error"])
            continue
        parsed = parse_decisions(r["content"], expected)
        if parsed:
            dec, n_missing, n_unknown = parsed
            return {"decisions": dec, "parse_failure": False, "attempts": attempt + 1, "n_missing": n_missing, "n_unknown": n_unknown,
                    "latency_s": lat, "prompt_tokens": first["prompt_tokens"], "eval_tokens": r["eval_tokens"],
                    "output_truncated": r["done_reason"] == "length"}
    return {"decisions": {k: (True, "PARSE_FAILURE") for k in expected}, "parse_failure": True, "attempts": MAX_RETRIES + 1,
            "n_missing": len(expected), "n_unknown": 0, "latency_s": lat, "prompt_tokens": first["prompt_tokens"],
            "eval_tokens": r["eval_tokens"], "output_truncated": r["done_reason"] == "length"}


# ---------------------------------------------------------------- v2 adapter
def clusters_from_package(pkg):
    """One experiment candidate per redacted occurrence of a v2 A1 package: id P1, P2, ... in text order, label and conf from the
    higher-scoring detector. Returns (clusters, v2 id of each P id)."""
    if pkg.get("show_scores") != "single":
        raise ValueError(f"A1B1 needs an A1 package (show_scores='single'), got {pkg.get('show_scores')!r} ({pkg.get('condition')})")
    rows = sorted(pkg["spans"], key=lambda s: (s["start"], s["end"]))
    clusters, owner = [], {}
    for k, s in enumerate(rows, 1):
        pid = f"P{k}"
        clusters.append({"id": pid, "start": int(s["start"]), "end": int(s["end"]), "label": s["label"], "max": float(s["score"])})
        owner[pid] = s["id"]
    return clusters, owner


def plan_package(pkg):
    """The experiment's chunks for one v2 package, with rendered messages. Used by decide() and by the prompt check."""
    if pkg.get("n_chunks", 1) != 1 or pkg.get("chunk_start", 0) != 0:
        raise ValueError(f"{pkg['package_id']}: A1B1 needs whole-document packages; run the v2 notebook with MAX_CHUNK_CHARS = None")
    text = pkg["original_text"]
    clusters, owner = clusters_from_package(pkg)
    chunks = [ch for ch in build_chunks(text, clusters) if ch["cands"]]
    for ch in chunks:
        ch["messages"] = render_messages(text, ch)
    return chunks, owner


def make_decide(chat=None):
    """The v2 LLM portion for A1B1. `chat(messages, seed)` defaults to the Ollama call (tests pass a fake)."""
    chat = chat or ollama_chat

    def decide(pkg):
        chunks, owner = plan_package(pkg)
        occ = {}                                    # v2 id -> list of per-occurrence (keep, reason) or None when missing
        meta = {"chunks": len(chunks), "occurrences": len(owner), "parse_failures": 0, "attempts": 0, "occ_missing": 0, "unknown_ids": 0,
                "latency_s": 0.0, "prompt_tokens": 0, "eval_tokens": 0, "output_truncated": 0, "est_prompt_tokens": 0, "id_conflicts": 0,
                "prompt_hashes": []}
        for ch in chunks:
            expected = [c["id"] for c in ch["cands"]]
            body = call_chunk(ch["messages"], expected, chat)
            meta["parse_failures"] += int(body["parse_failure"])
            meta["attempts"] += body["attempts"]
            meta["occ_missing"] += body["n_missing"]
            meta["unknown_ids"] += body["n_unknown"]
            meta["latency_s"] += body["latency_s"]
            meta["prompt_tokens"] += body["prompt_tokens"] or 0
            meta["eval_tokens"] += body["eval_tokens"] or 0
            meta["output_truncated"] += int(bool(body["output_truncated"]))
            meta["est_prompt_tokens"] += est_tokens(ch["messages"])
            meta["prompt_hashes"].append(prompt_hash(ch["messages"]))
            for pid in expected:
                occ.setdefault(owner[pid], []).append(body["decisions"].get(pid))
        out = {}
        for vid, vs in occ.items():
            kept = [v for v in vs if v is not None and v[0]]
            if kept:
                out[vid] = {"keep_redacted": True, "reason": kept[0][1]}
                meta["id_conflicts"] += int(any(v is not None and not v[0] for v in vs))
            elif all(v is not None for v in vs):
                out[vid] = {"keep_redacted": False, "reason": vs[0][1]}
            # else: some occurrence got no decision -> left out, v2 keeps it (MISSING)
        meta["latency_s"] = round(meta["latency_s"], 3)
        out["_meta"] = meta
        return out

    return decide
