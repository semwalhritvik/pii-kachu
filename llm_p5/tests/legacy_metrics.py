"""Frozen copy of doc_counts / metrics_from_sums as committed before MATCH_THRESHOLD (f9e0f1a). Regression reference only."""
import numpy as np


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


def legacy_doc_counts(text, gold, preds):
    """Raw counts for one doc (whitespace excluded everywhere). Priority of gold regions: redact > keep > ignore.
    Only REDACT predictions count (missing decision = REDACT); predictions fully inside ignore regions are dropped."""
    n = len(text)
    nz = np.fromiter((not c.isspace() for c in text), bool, n)
    gold = _dedupe(gold)
    red = [g for g in gold if g["decision"] == "redact"]
    keep = [g for g in gold if g["decision"] == "keep"]
    R = _mask(n, [(g["start"], g["end"]) for g in red], nz)
    K = _mask(n, [(g["start"], g["end"]) for g in keep], nz) & ~R
    I = _mask(n, [(g["start"], g["end"]) for g in gold if g["decision"] == "ignore"], nz) & ~R & ~K
    redp = [p for p in preds if p.get("decision", "REDACT") == "REDACT" and p["end"] > p["start"]]
    C = _mask(n, [(p["start"], p["end"]) for p in redp], nz)          # all REDACT chars: used for coverage
    kept = []
    for p in redp:
        s, e = max(p["start"], 0), min(p["end"], n)
        seg = nz[s:e] & ~I[s:e]
        if seg.any():                                                   # not whitespace-only, not fully ignored
            kept.append((s, e, not (seg & ~R[s:e]).any()))
    F = _mask(n, [(s, e) for s, e, _ in kept], nz) & ~I
    c = {"n_docs": 1, "pred_n": len(kept), "pred_tp": sum(t for _, _, t in kept),
         "flag_chars": int(F.sum()), "flag_nonpii": int((F & ~R).sum()),
         "nonpii_chars": int((nz & ~R & ~I).sum()), "gold_chars": int(R.sum()), "gold_uncov": int((R & ~C).sum())}
    rec_n = rec_c = 0
    for g in red:
        gm = _mask(n, [(g["start"], g["end"])], nz)
        if not gm.any():
            continue
        cov = not (gm & ~C).any()
        rec_n += 1
        rec_c += cov
        c[f"rec_n|{g['label']}"] = c.get(f"rec_n|{g['label']}", 0) + 1
        c[f"rec_c|{g['label']}"] = c.get(f"rec_c|{g['label']}", 0) + cov
    keep_n = keep_hit = 0
    for g in keep:
        gm = _mask(n, [(g["start"], g["end"])], nz) & ~R
        if not gm.any():
            continue
        hit = bool((gm & C).any())
        keep_n += 1
        keep_hit += hit
        c[f"keep_n|{g['label']}"] = c.get(f"keep_n|{g['label']}", 0) + 1
        c[f"keep_hit|{g['label']}"] = c.get(f"keep_hit|{g['label']}", 0) + hit
    has_gold = rec_n > 0
    c.update({"rec_n": rec_n, "rec_c": rec_c, "keep_n": keep_n, "keep_hit": keep_hit,
              "docs_gold": int(has_gold), "docs_leaked": int(has_gold and rec_c < rec_n),
              "docs_nogold": int(not has_gold), "docs_false_alarm": int((not has_gold) and len(kept) > 0)})
    return c


def _div(a, b):
    return float(a) / b if b else float("nan")


def legacy_metrics_from_sums(s):
    """Aggregate metrics from summed doc_counts (a dict; absent keys = 0)."""
    g = lambda k: float(s.get(k, 0))
    P, R = _div(g("pred_tp"), g("pred_n")), _div(g("rec_c"), g("rec_n"))
    p, r = (0.0 if P != P else P), (0.0 if R != R else R)
    m = {"span_recall": R, "span_precision": P,
         "f2": _div(5 * p * r, 4 * p + r),
         "char_over_redaction_pct": 100 * _div(g("flag_nonpii"), g("flag_chars")),
         "non_pii_flag_rate": _div(g("flag_nonpii"), g("nonpii_chars")),
         "char_leakage_pct": 100 * _div(g("gold_uncov"), g("gold_chars")),
         "doc_leakage": _div(g("docs_leaked"), g("docs_gold")),
         "doc_false_alarm": _div(g("docs_false_alarm"), g("docs_nogold")),
         "keep_false_redaction_rate": _div(g("keep_hit"), g("keep_n"))}
    for k in s:
        if k.startswith("rec_n|"):
            lab = k.split("|", 1)[1]
            m[f"recall|{lab}"] = _div(g(f"rec_c|{lab}"), g(k))
        elif k.startswith("keep_n|"):
            lab = k.split("|", 1)[1]
            m[f"keep_false|{lab}"] = _div(g(f"keep_hit|{lab}"), g(k))
    return m
