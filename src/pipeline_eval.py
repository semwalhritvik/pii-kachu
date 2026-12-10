"""Scoring for the end-to-end pipeline: both scorers used in the 2x2 write-up, the scoped view, and bootstrap CIs.

1. Team conventions (primary): src/ner_layer.conventions_counts. Gold = spans whose unified label is a redact label;
   TAB ignored spans excluded; strict matching. This is the scorer of the NER-layer tables and the paper.
2. llm_p5 scorer (comparability with the earlier LLM results): gold_for + doc_counts, copied verbatim from
   llm_p5/qwen_p5_eval.ipynb via notebooks/exp_llm_input_design.ipynb. TAB gold = every DIRECT or QUASI span with a
   unified label (dates, organisations, locations included), first annotator.

Views: `full` scores every redaction. `scoped` first drops predicted spans whose label the document's source never
annotates (SOURCE_SCOPE), because the gold cannot say whether those are right. Scoped uses knowledge of the source,
so it is a reporting view, never part of the pipeline's output.
"""
from __future__ import annotations

import numpy as np

from src import ner_layer as L

SOURCE_SCOPE = {"crapii": {"EMAIL", "ID_NUM", "OTHER_PII", "PERSON_PRIVATE", "PHONE", "STREET_ADDRESS", "URL_PERSONAL"},
                "tab": {"DEMOGRAPHIC", "ID_NUM", "PERSON_PRIVATE"}}


def scope_spans(spans, source):
    """Scoped view: keep only spans whose label the source annotates (unknown source: keep everything)."""
    keep = SOURCE_SCOPE.get(source)
    return list(spans) if keep is None else [s for s in spans if s["label"] in keep]


# ---------------------------------------------------------------- llm_p5 scorer (verbatim)
UNIFIED_LABELS = ["PERSON_PRIVATE", "PERSON_PUBLIC", "EMAIL", "PHONE", "ID_NUM", "STREET_ADDRESS", "DOB",
                  "DATE_OTHER", "LOCATION_OTHER", "URL_PERSONAL", "OTHER_PII", "DEMOGRAPHIC", "ORG"]
MATCH_EPS = 1e-9


def _span(s, decision, label=None):
    return {"start": s["start"], "end": s["end"], "label": label or s.get("label"), "decision": decision}


def gold_crapii(doc):
    return [_span(s, "redact") for s in doc["spans"]]


def gold_tab(doc, scope="direct+quasi", annotator="first"):
    spans = list(doc["spans"])
    if annotator == "union":
        for lst in (doc.get("other_annotations") or {}).values():
            spans += lst
    out = []
    for s in spans:
        it = (s.get("attrs") or {}).get("identifier_type")
        if s.get("label") not in UNIFIED_LABELS:
            out.append(_span(s, "ignore", s.get("label")))
        elif it == "NO_MASK":
            out.append(_span(s, "keep"))
        elif it == "QUASI" and scope == "direct":
            out.append(_span(s, "ignore"))
        else:
            out.append(_span(s, "redact"))
    out += [_span(s, "ignore", s.get("label")) for s in doc.get("ignored_spans") or []]
    return out


def gold_for(doc, scope="direct+quasi", annotator="first"):
    return gold_tab(doc, scope, annotator) if doc.get("source") == "tab" else gold_crapii(doc)


def _mask(n, spans, nz):
    m = np.zeros(n, bool)
    for s, e in spans:
        m[max(s, 0):min(e, n)] = True
    return m & nz


def _dedupe(gold):
    seen, out = set(), []
    for g in gold:
        k = (g["start"], g["end"], g["label"], g["decision"])
        if k not in seen:
            seen.add(k)
            out.append(g)
    return out


def doc_counts(text, gold, preds, thr=1.0):
    """llm_p5 per-document counts (whitespace excluded; gold priority redact > keep > ignore; char-coverage matching)."""
    lim = thr - MATCH_EPS
    n = len(text)
    nz = np.fromiter((not c.isspace() for c in text), bool, n)
    gold = _dedupe(gold)
    red = [g for g in gold if g["decision"] == "redact"]
    keep = [g for g in gold if g["decision"] == "keep"]
    R = _mask(n, [(g["start"], g["end"]) for g in red], nz)
    K = _mask(n, [(g["start"], g["end"]) for g in keep], nz) & ~R
    I = _mask(n, [(g["start"], g["end"]) for g in gold if g["decision"] == "ignore"], nz) & ~R & ~K
    redp = [p for p in preds if p.get("decision", "REDACT") == "REDACT" and p["end"] > p["start"]]
    C = _mask(n, [(p["start"], p["end"]) for p in redp], nz)
    kept = []
    for p in redp:
        s, e = max(p["start"], 0), min(p["end"], n)
        seg = nz[s:e] & ~I[s:e]
        if seg.any():
            kept.append((s, e, (seg & R[s:e]).sum() / seg.sum() >= lim))
    F = _mask(n, [(s, e) for s, e, _ in kept], nz) & ~I
    c = {"pred_n": len(kept), "pred_tp": sum(t for _, _, t in kept), "flag_chars": int(F.sum()), "flag_nonpii": int((F & ~R).sum()),
         "gold_chars": int(R.sum()), "gold_uncov": int((R & ~C).sum())}
    rec_n = rec_c = 0
    for g in red:
        gm = _mask(n, [(g["start"], g["end"])], nz)
        if not gm.any():
            continue
        rec_n += 1
        rec_c += (gm & C).sum() / gm.sum() >= lim
    has_gold = rec_n > 0
    c.update({"rec_n": rec_n, "rec_c": int(rec_c), "docs_gold": int(has_gold), "docs_leaked": int(has_gold and rec_c < rec_n)})
    return c


# ---------------------------------------------------------------- one interface for both scorers
SCORERS = ("conventions", "llm_p5")


def counts(scorer, doc, spans):
    """Per-document counts in a common schema: pred_n, pred_tp, rec_n, rec_c, flag_chars, flag_nonpii, gold_chars,
    gold_uncov, docs_gold, docs_leaked. `spans` are the redacted spans ({start, end})."""
    if scorer == "conventions":
        c = L.conventions_counts(doc, spans)
        return {"pred_n": c["evaluated_predicted_span_count"], "pred_tp": c["pii_only_predicted_span_count"],
                "rec_n": c["evaluated_pii_span_count"], "rec_c": c["fully_covered_pii_span_count"],
                "flag_chars": c["flagged_character_count"], "flag_nonpii": c["flagged_character_count"] - c["flagged_pii_character_count"],
                "gold_chars": c["annotated_pii_character_count"], "gold_uncov": c["uncovered_pii_character_count"],
                "docs_gold": int(c["evaluated_pii_span_count"] > 0),
                "docs_leaked": int(c["fully_covered_pii_span_count"] < c["evaluated_pii_span_count"])}
    if scorer == "llm_p5":
        return doc_counts(doc["text"], gold_for(doc), spans)
    raise ValueError(scorer)


COLS = ["pred_n", "pred_tp", "rec_n", "rec_c", "flag_chars", "flag_nonpii", "gold_chars", "gold_uncov", "docs_gold", "docs_leaked"]


def metrics(sums):
    """Pooled metrics from summed counts (array in COLS order or dict)."""
    s = dict(zip(COLS, sums)) if not isinstance(sums, dict) else sums
    div = lambda a, b: float(a) / b if b else float("nan")
    p, r = div(s["pred_tp"], s["pred_n"]), div(s["rec_c"], s["rec_n"])
    pp, rr = (0.0 if p != p else p), (0.0 if r != r else r)
    # The six EVALUATION_CONVENTIONS metrics: span precision / recall / F2 (fractions); character over-redaction,
    # character leakage and document leakage (percentages). doc_leakage (fraction) is kept for older notebooks.
    return {"precision": p, "recall": r, "f2": div(5 * pp * rr, 4 * pp + rr),
            "doc_leakage": div(s["docs_leaked"], s["docs_gold"]),
            "doc_leakage_pct": 100 * div(s["docs_leaked"], s["docs_gold"]),
            "char_leakage_pct": 100 * div(s["gold_uncov"], s["gold_chars"]),
            "over_redaction_pct": 100 * div(s["flag_nonpii"], s["flag_chars"])}


def exposes_pii(doc, span, kept_spans):
    """True if un-redacting `span` leaves gold PII visible (conventions gold: redact labels, non-whitespace characters):
    some character of the span is gold PII and no kept redaction still covers it."""
    text = doc["text"]
    s, e = int(span["start"]), int(span["end"])
    for i in range(s, e):
        if text[i].isspace() or not any(g["start"] <= i < g["end"] and g["label"] in L.REDACT_LABELS for g in doc.get("spans", [])):
            continue
        if not any(k["start"] <= i < k["end"] for k in kept_spans):
            return True
    return False


CI_METRICS = ("precision", "recall", "f2", "doc_leakage", "doc_leakage_pct", "char_leakage_pct", "over_redaction_pct")


def summarize(count_rows, n_boot=1000, seed=42):
    """Point metrics + 95% doc-bootstrap CIs (pooled) from a list of per-document count dicts."""
    X = np.array([[r[c] for c in COLS] for r in count_rows], float)
    point = metrics(X.sum(0))
    out = {"docs": len(count_rows), "gold_spans": int(X[:, 2].sum()), "pred_spans": int(X[:, 0].sum()), **point}
    if n_boot and len(count_rows) > 1:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(X), size=(n_boot, len(X)))
        boots = [metrics(X[i].sum(0)) for i in idx]
        for k in CI_METRICS:
            v = np.array([b[k] for b in boots], float)
            v = v[~np.isnan(v)]
            out[f"{k}_ci"] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (float("nan"), float("nan"))
    return out
