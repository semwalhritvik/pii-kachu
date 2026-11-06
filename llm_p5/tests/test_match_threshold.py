"""MATCH_THRESHOLD tests: at 1.0 every metric equals the pre-threshold implementation (frozen in legacy_metrics.py);
at 0.5 and 0.75 the hand-computed values below hold. No model, no data/."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from legacy_metrics import legacy_doc_counts, legacy_metrics_from_sums  # noqa: E402
from test_notebook_helpers import ns, nb  # noqa: E402,F401  (fixtures)


def G(text, sub, decision="redact", label="PERSON_PRIVATE", nth=0):
    i = -1
    for _ in range(nth + 1):
        i = text.index(sub, i + 1)
    return {"start": i, "end": i + len(sub), "label": label, "decision": decision}


def P(text, sub, decision="REDACT", nth=0):
    g = G(text, sub, nth=nth)
    return {"start": g["start"], "end": g["end"], "text": sub, "label": "X", "decision": decision}


def span(s, e, decision="REDACT"):
    return {"start": s, "end": e, "text": "", "label": "X", "decision": decision}


T1 = "John  Smith went home"            # whitespace (two spaces) inside the gold span
T2 = "John Smith went home"
T3 = "Mr John Smith spoke"
T4 = "Paris is nice"

# name -> (text, gold, {thr: preds})  preds are shared by all thresholds
CASES = {
    "whitespace_inside_both_parts": (T1, [G(T1, "John  Smith")], [P(T1, "John"), P(T1, "Smith")]),
    "whitespace_inside_one_part": (T1, [G(T1, "John  Smith")], [P(T1, "Smith")]),
    "whitespace_spanning_pred": (T1, [G(T1, "John  Smith")], [P(T1, "John  Smith")]),
    "nested_gold_inner_only": (T2, [G(T2, "John Smith", label="PERSON_PRIVATE"), G(T2, "Smith", label="NAME")], [P(T2, "Smith")]),
    "nested_gold_outer_first_name": (T2, [G(T2, "John Smith"), G(T2, "Smith", label="NAME")], [P(T2, "John")]),
    "title_in_prediction": (T3, [G(T3, "John Smith")], [P(T3, "Mr John Smith")]),
    "title_outside_prediction": (T3, [G(T3, "Mr John Smith")], [P(T3, "John Smith")]),
    "two_preds_one_gold_full": (T2, [G(T2, "John Smith")], [P(T2, "John"), P(T2, "Smith")]),
    "two_preds_one_gold_gap": (T2, [G(T2, "John Smith")], [span(0, 3), P(T2, "Smith")]),
    "ignore_region": (T2, [G(T2, "John"), {"start": 5, "end": 10, "label": "Q", "decision": "ignore"}], [P(T2, "John Smith")]),
    "ignore_region_partial_pred": (T2, [G(T2, "John"), {"start": 5, "end": 10, "label": "Q", "decision": "ignore"}], [span(2, 8)]),
    "pred_only_in_ignore": (T2, [G(T2, "John"), {"start": 5, "end": 10, "label": "Q", "decision": "ignore"}], [P(T2, "Smith")]),
    "keep_partial": (T4, [G(T4, "Paris", "keep", "LOC")], [span(0, 3)]),
    "keep_full_and_redact_gold": (T4, [G(T4, "Paris", "keep", "LOC"), G(T4, "nice")], [P(T4, "Paris"), P(T4, "nice")]),
    "keep_pred_decision_keep": (T4, [G(T4, "Paris", "keep", "LOC")], [P(T4, "Paris", "KEEP")]),
    "keep_overlapping_redact_gold": (T4, [G(T4, "Paris", "keep", "LOC"), G(T4, "Pa")], [P(T4, "Paris")]),
    "empty_doc": ("", [], []),
    "empty_doc_with_pred": ("", [], [span(0, 3)]),
    "no_gold_with_pred": (T4, [], [P(T4, "Paris")]),
    "gold_no_preds": (T4, [G(T4, "Paris")], []),
    "ws_only_gold": ("a   b", [{"start": 1, "end": 4, "label": "X", "decision": "redact"}], [span(1, 4)]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_threshold_one_equals_legacy(ns, name):
    text, gold, preds = CASES[name]
    new, old = ns["doc_counts"](text, gold, preds, 1.0), legacy_doc_counts(text, gold, preds)
    assert new["n_docs"] == 1
    for k, v in old.items():
        assert new[k] == v, (name, k, new[k], v)
    # default argument is the strict threshold
    assert ns["doc_counts"](text, gold, preds) == new
    mn, mo = ns["metrics_from_sums"](new), legacy_metrics_from_sums(old)
    for k, v in mo.items():
        assert (math.isnan(mn[k]) and math.isnan(v)) or mn[k] == v, (name, k)
    # strict keep_hit_thr == gold keep spans fully covered (<= any-overlap keep_hit)
    assert new["keep_hit_thr"] <= new["keep_hit"]


def _c(ns, name, thr):
    text, gold, preds = CASES[name]
    return ns["doc_counts"](text, gold, preds, thr)


# expected (rec_c, rec_n, pred_tp, pred_n) at thresholds 1.0, 0.75, 0.5
EXPECT = {
    "whitespace_inside_both_parts": {1.0: (1, 1, 2, 2), 0.75: (1, 1, 2, 2), 0.5: (1, 1, 2, 2)},
    "whitespace_inside_one_part": {1.0: (0, 1, 1, 1), 0.75: (0, 1, 1, 1), 0.5: (1, 1, 1, 1)},     # Smith = 5 of 9 chars
    "whitespace_spanning_pred": {1.0: (1, 1, 1, 1), 0.75: (1, 1, 1, 1), 0.5: (1, 1, 1, 1)},
    "nested_gold_inner_only": {1.0: (1, 2, 1, 1), 0.75: (1, 2, 1, 1), 0.5: (2, 2, 1, 1)},        # outer 5/9, inner 5/5
    "nested_gold_outer_first_name": {1.0: (0, 2, 1, 1), 0.75: (0, 2, 1, 1), 0.5: (0, 2, 1, 1)},   # outer 4/9, inner 0
    "title_in_prediction": {1.0: (1, 1, 0, 1), 0.75: (1, 1, 1, 1), 0.5: (1, 1, 1, 1)},           # pred: 9 of 11 chars inside gold
    "title_outside_prediction": {1.0: (0, 1, 1, 1), 0.75: (1, 1, 1, 1), 0.5: (1, 1, 1, 1)},      # gold: 9 of 11 chars covered
    "two_preds_one_gold_full": {1.0: (1, 1, 2, 2), 0.75: (1, 1, 2, 2), 0.5: (1, 1, 2, 2)},
    "two_preds_one_gold_gap": {1.0: (0, 1, 2, 2), 0.75: (1, 1, 2, 2), 0.5: (1, 1, 2, 2)},         # 8 of 9 chars covered
    "ignore_region": {1.0: (1, 1, 1, 1), 0.75: (1, 1, 1, 1), 0.5: (1, 1, 1, 1)},
    "ignore_region_partial_pred": {1.0: (0, 1, 1, 1), 0.75: (0, 1, 1, 1), 0.5: (1, 1, 1, 1)},      # gold 2 of 4 covered; pred "hn" inside gold
    "pred_only_in_ignore": {1.0: (0, 1, 0, 0), 0.75: (0, 1, 0, 0), 0.5: (0, 1, 0, 0)},
    "keep_partial": {1.0: (0, 0, 0, 1), 0.75: (0, 0, 0, 1), 0.5: (0, 0, 0, 1)},
    "keep_full_and_redact_gold": {1.0: (1, 1, 1, 2), 0.75: (1, 1, 1, 2), 0.5: (1, 1, 1, 2)},
    "keep_pred_decision_keep": {1.0: (0, 0, 0, 0), 0.75: (0, 0, 0, 0), 0.5: (0, 0, 0, 0)},
    "keep_overlapping_redact_gold": {1.0: (1, 1, 0, 1), 0.75: (1, 1, 0, 1), 0.5: (1, 1, 0, 1)},   # pred "Paris": 2 of 5 chars in gold "Pa"
    "empty_doc": {1.0: (0, 0, 0, 0), 0.75: (0, 0, 0, 0), 0.5: (0, 0, 0, 0)},
    "empty_doc_with_pred": {1.0: (0, 0, 0, 0), 0.75: (0, 0, 0, 0), 0.5: (0, 0, 0, 0)},
    "no_gold_with_pred": {1.0: (0, 0, 0, 1), 0.75: (0, 0, 0, 1), 0.5: (0, 0, 0, 1)},
    "gold_no_preds": {1.0: (0, 1, 0, 0), 0.75: (0, 1, 0, 0), 0.5: (0, 1, 0, 0)},
    "ws_only_gold": {1.0: (0, 0, 0, 0), 0.75: (0, 0, 0, 0), 0.5: (0, 0, 0, 0)},
}


@pytest.mark.parametrize("name", list(EXPECT))
@pytest.mark.parametrize("thr", [1.0, 0.75, 0.5])
def test_counts_at_thresholds(ns, name, thr):
    c = _c(ns, name, thr)
    assert (c["rec_c"], c["rec_n"], c["pred_tp"], c["pred_n"]) == EXPECT[name][thr], (name, thr)
    assert c["docs_leaked"] == int(c["rec_n"] > 0 and c["rec_c"] < c["rec_n"])
    # character metrics never depend on the threshold
    base = _c(ns, name, 1.0)
    for k in ("flag_chars", "flag_nonpii", "nonpii_chars", "gold_chars", "gold_uncov", "keep_hit", "keep_n", "pred_n"):
        assert c[k] == base[k], (name, thr, k)


def test_per_label_recall_follows_threshold(ns):
    c = _c(ns, "nested_gold_inner_only", 0.5)
    assert (c["rec_c|PERSON_PRIVATE"], c["rec_n|PERSON_PRIVATE"], c["rec_c|NAME"], c["rec_n|NAME"]) == (1, 1, 1, 1)
    c = _c(ns, "nested_gold_inner_only", 1.0)
    assert (c["rec_c|PERSON_PRIVATE"], c["rec_c|NAME"]) == (0, 1)
    m = ns["metrics_from_sums"](c)
    assert m["recall|PERSON_PRIVATE"] == 0.0 and m["recall|NAME"] == 1.0


def test_keep_false_redaction_thr_overall_and_per_label(ns):
    # "Paris" keep span, prediction covers 3 of 5 chars
    for thr, hit in ((1.0, 0), (0.75, 0), (0.6, 1), (0.5, 1)):
        c = _c(ns, "keep_partial", thr)
        assert c["keep_hit"] == 1 and c["keep_hit_thr"] == hit and c["keep_hit_thr|LOC"] == hit
        m = ns["metrics_from_sums"](c)
        assert m["keep_false_redaction_rate"] == 1.0           # any overlap, threshold-free
        assert m["keep_false_redaction_rate_thr"] == float(hit) and m["keep_false_thr|LOC"] == float(hit)
        assert m["keep_false|LOC"] == 1.0
    c = _c(ns, "keep_full_and_redact_gold", 1.0)
    assert c["keep_hit_thr"] == 1
    # a REDACT-gold char inside a keep span does not count toward the keep share (redact > keep)
    c = _c(ns, "keep_overlapping_redact_gold", 1.0)
    assert c["keep_n"] == 1 and c["keep_hit"] == 1 and c["keep_hit_thr"] == 1


def test_tolerance_and_validation(ns):
    text, gold = "abcdefghij", [G("abcdefghij", "abcdefghij")]
    preds = [span(0, 3)]
    assert ns["doc_counts"](text, gold, preds, 0.1 + 0.2)["rec_c"] == 1        # 0.3 vs 0.30000000000000004
    assert ns["doc_counts"](text, gold, preds, 0.31)["rec_c"] == 0
    v = ns["validate_match_threshold"]
    assert v(1) == 1.0 and v(0.5) == 0.5 and isinstance(v(1), float)
    for bad in (0, 0.0, -0.1, 1.01, float("nan"), None, "1.0", True, [1.0]):
        with pytest.raises(ValueError):
            v(bad)
    with pytest.raises(ValueError):
        ns["doc_counts"]("a", [], [], 0)
    assert ns["thr_str"](1.0) == "1.0" and ns["thr_str"](0.75) == "0.75" and ns["thr_str"](1) == "1.0"


def _docs_rows():
    docs, rows = {}, []
    for i, (name, (text, gold, preds)) in enumerate(CASES.items()):
        if not text:
            continue
        sp = [{"start": g["start"], "end": g["end"], "label": g["label"], "attrs": {}} for g in gold if g["decision"] == "redact"]
        docs[name] = {"doc_id": name, "source": "crapii", "split": "dev", "text": text, "spans": sp}
        rows.append({"doc_id": name, "preds": preds})
    return docs, rows


def test_score_table_threshold_column_and_one_equals_legacy(ns):
    docs, rows = _docs_rows()
    s1, _ = ns["score_table"](rows, docs, n_boot=10)
    assert set(s1.match_threshold) == {1.0}
    s5, l5 = ns["score_table"](rows, docs, n_boot=10, thr=0.5)
    assert set(s5.match_threshold) == {0.5} and "keep_false_redaction_rate_thr" in s5 and "keep_false_redaction_rate_thr_lo" in s5
    assert s5.span_recall.iloc[0] >= s1.span_recall.iloc[0]
    # legacy aggregate recall/precision on the same crapii-only docs
    tot = {}
    for name, (text, gold, preds) in CASES.items():
        if not text:
            continue
        gold = [g for g in gold if g["decision"] == "redact"]
        for k, v in legacy_doc_counts(text, gold, preds).items():
            tot[k] = tot.get(k, 0) + v
    m = legacy_metrics_from_sums(tot)
    for k in ("span_recall", "span_precision", "f2", "char_over_redaction_pct", "char_leakage_pct", "doc_leakage"):
        assert s1[k].iloc[0] == pytest.approx(m[k]), k


def test_threshold_sweep_shape_and_monotone(ns):
    docs, rows = _docs_rows()
    tab = {"doc_id": "tab1", "source": "tab", "split": "dev", "text": T2, "spans": [
        {"start": 0, "end": 10, "label": "PERSON", "attrs": {"decision": "redact"}}]}
    sw = ns["threshold_sweep"](rows, docs, [1.0, 0.75, 0.5])
    assert list(sw.columns)[:4] == ["source", "split", "scope", "match_threshold"]
    assert len(sw) == 3 and set(sw.scope) == {"n/a"} and list(sw.match_threshold) == [1.0, 0.75, 0.5]
    r = sw.span_recall.tolist()
    assert r[0] <= r[1] <= r[2]
    s1, _ = ns["score_table"](rows, docs, n_boot=5)
    assert sw.span_recall.iloc[0] == pytest.approx(s1.span_recall.iloc[0]) and sw.span_precision.iloc[0] == pytest.approx(s1.span_precision.iloc[0])
    assert sw.f2.iloc[0] == pytest.approx(s1.f2.iloc[0])


# ---------------- taxonomy: position ----------------
def _pos_doc(start):
    text = "x" * start + "Ann" + " tail"
    return text, {"doc_id": "d", "source": "crapii", "split": "dev", "text": text,
                  "spans": [{"start": start, "end": start + 3, "label": "PERSON_PRIVATE", "attrs": {}}]}


def test_taxonomy_position_header_boundary(ns):
    out = {}
    for start in (0, 299, 300, 450):
        text, doc = _pos_doc(start)
        recs = ns["classify_gold_redact"]([{"doc_id": "d", "preds": []}], {"d": doc})
        out[start] = recs[0]["position"]
    assert out == {0: "header", 299: "header", 300: "body", 450: "body"}


def test_position_table_shares_and_n(ns):
    def rec(cat, pos, split="dev", label="PERSON_PRIVATE", source="crapii"):
        return {"source": source, "split": split, "label": label, "category": cat, "position": pos}
    recs = ([rec("covered", "header")] * 2 + [rec("predicted_keep", "header")] + [rec("never_returned", "header")]
            + [rec("covered", "body")] * 3 + [rec("partial_redact", "body")]
            + [rec("covered", "body", label="ORG"), rec("covered", "body", source="tab"), rec("covered", "body", split="train")])
    t = ns["position_table"](recs).set_index(["split", "position"])
    h = t.loc[("dev", "header")]
    assert (h.n, h.covered, h.covered_share, h.predicted_keep_share, h.partial_redact_share, h.never_returned_share) == (4, 2, 0.5, 0.25, 0.0, 0.25)
    b = t.loc[("dev", "body")]
    assert (b.n, b.covered_share, b.partial_redact_share) == (4, 0.75, 0.25)
    assert t.loc[("dev", "all")].n == 8 and t.loc[("train", "body")].n == 1
    assert ns["position_table"]([]).empty


def test_examples_csv_has_position(ns):
    recs = [{"source": "crapii", "split": "dev", "doc_id": "d", "label": "PERSON_PRIVATE", "category": "never_returned",
             "shape": "", "title": "", "start": 5, "end": 8, "text": "Ann", "context": "c", "position": "header"}]
    assert "position" in ns["taxonomy_examples"](recs).columns
