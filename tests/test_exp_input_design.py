"""Tests for the helper cells of notebooks/exp_llm_input_design.ipynb. No Ollama, no model: tests/fake_ollama.py stands in; documents are synthetic."""
import hashlib
import inspect
import json
import os
import re
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
NB = ROOT / "notebooks" / "exp_llm_input_design.ipynb"
ALL = ["orig_max", "orig_both", "orig_none", "origred_max", "origred_both", "origred_none"]


@pytest.fixture(scope="module")
def ns(tmp_path_factory):
    os.environ["EXP_REPO"] = str(ROOT)
    os.environ["EXP_WORKDIR"] = str(tmp_path_factory.mktemp("work"))
    nb = nbformat.read(NB, as_version=4)
    g = {"__name__": "nb_helpers"}
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code" and "helpers" in c.metadata.get("tags", []):
            exec(compile(c.source, f"cell{i}", "exec"), g)
    return g


TEXT = ("Maria Gonzalez lives at 12 Oak Street and wrote to Martin Luther King. " * 3 + "The meeting was held in Paris in 2019. " * 4)


def synth_doc(ns):
    """A synthetic doc with detector rows: private person (both detectors), famous person (GLiNER only), city (Presidio only), a year (adjacent spans)."""
    def find(sub, k=0):
        i = -1
        for _ in range(k + 1):
            i = TEXT.index(sub, i + 1)
        return i, i + len(sub)
    gl, pr = [], []
    for k in range(3):
        s, e = find("Maria Gonzalez", k)
        gl.append({"start": s, "end": e, "label": "PERSON_PRIVATE", "score": 0.9})
        pr.append({"start": s + 2, "end": e, "label": "PERSON_PRIVATE", "score": 0.6})
        s, e = find("Martin Luther King", k)
        gl.append({"start": s, "end": e, "label": "PERSON_PRIVATE", "score": 0.4})
    for k in range(4):
        s, e = find("Paris", k)
        pr.append({"start": s, "end": e, "label": "LOCATION_OTHER", "score": 0.8})
        s, e = find("2019", k)
        gl.append({"start": s, "end": e, "label": "DATE_OTHER", "score": None})
    doc = {"doc_id": "T1", "source": "crapii", "text": TEXT, "split": "train",
           "spans": [{"start": 0, "end": 14, "label": "ZZGOLDSENTINEL", "attrs": {}}]}
    cl = ns["build_clusters"](gl, pr)
    ns["docs"] = {"T1": doc}
    ns["PLANS"] = {"T1": ns["build_plan"](doc, cl)}
    return doc, cl, ns["PLANS"]["T1"]


# ---------------------------------------------------------------- clusters
def test_cluster_rules(ns):
    c = ns["build_clusters"](
        [{"start": 0, "end": 10, "label": "PERSON_PRIVATE", "score": 0.5}, {"start": 10, "end": 15, "label": "ORG", "score": 0.9},
         {"start": 30, "end": 40, "label": "EMAIL", "score": None}],
        [{"start": 8, "end": 12, "label": "LOCATION_OTHER", "score": 0.5}, {"start": 50, "end": 55, "label": "PERSON_PRIVATE", "score": 0.7},
         {"start": 35, "end": 45, "label": "URL_PERSONAL", "score": 0.99}])
    assert [x["id"] for x in c] == ["P1", "P2", "P3"] or len(c) == 3
    first = c[0]
    # [0,10) overlaps [8,12) which overlaps [10,15): one transitive cluster; extent 0..15
    assert (first["start"], first["end"]) == (0, 15) and first["n_members"] == 3
    assert first["g"] == 0.9 and first["p"] == 0.5 and first["max"] == 0.9 and first["label"] == "ORG"      # best member = highest score
    assert first["group"] == "both" and first["disputed"]                                              # gap 0.4 > 0.2
    rule = c[1]                                                                                          # rule span (null -> 1.0) + Presidio 0.99
    assert rule["g"] == 1.0 and rule["p"] == 0.99 and rule["label"] == "EMAIL" and not rule["disputed"]
    only_p = c[2]
    assert only_p["g"] is None and only_p["p"] == 0.7 and only_p["group"] == "presidio" and only_p["disputed"]


def test_adjacent_spans_do_not_merge_and_ties_pick_longest(ns):
    c = ns["build_clusters"]([{"start": 0, "end": 5, "label": "ORG", "score": 0.5}, {"start": 5, "end": 9, "label": "ORG", "score": 0.5}], [])
    assert len(c) == 2
    c = ns["build_clusters"]([{"start": 0, "end": 4, "label": "ORG", "score": 0.5}], [{"start": 1, "end": 9, "label": "LOCATION_OTHER", "score": 0.5}])
    assert len(c) == 1 and c[0]["label"] == "LOCATION_OTHER"                                           # tie on score -> longest span


# ---------------------------------------------------------------- prompts (a)-(f)
def user_of(ns, sc, ch):
    return ns["render_messages"](sc, ns["docs"]["T1"]["text"], ch)[1]["content"]


def test_a_b_original_always_redacted_only_in_origred(ns):
    doc, cl, plan = synth_doc(ns)
    for ch in plan["chunks"]:
        if not ch["cands"]:
            continue
        for sc in ALL:
            u = user_of(ns, sc, ch)
            assert doc["text"][ch["start"]:ch["end"]] in u                                             # (a) original text always
            assert ("REDACTED TEXT:" in u) == sc.startswith("origred")                                 # (b) redacted text iff origred
            assert ("CANDIDATES:" in u) == sc.startswith("orig_")                                      # table iff orig
            assert ("<P" in u) == sc.startswith("origred")


def test_c_score_fields(ns):
    doc, cl, plan = synth_doc(ns)
    ch = next(c for c in plan["chunks"] if len(c["cands"]) >= 3)
    n = len(ch["cands"])
    for sc in ALL:
        msgs = ns["render_messages"](sc, doc["text"], ch)
        full = msgs[0]["content"] + msgs[1]["content"]
        u = msgs[1]["content"]
        if sc.endswith("_max"):
            assert "gliner=" not in full and "presidio=" not in full and "gliner" not in u and "presidio" not in u
            assert full.count("conf=") == n if sc.startswith("origred") else "conf" in u.splitlines()[-n - 1]
        elif sc.endswith("_both"):
            assert "conf" not in u
            if sc.startswith("origred"):
                assert u.count("gliner=") == n and u.count("presidio=") == n                           # both fields for EVERY candidate
                assert "presidio=none" in u                                                            # a detector that did not fire shows none
            else:
                head = u.split("CANDIDATES:\n")[1].splitlines()[0]
                assert head.endswith("gliner | presidio")
        else:
            assert "conf" not in u and "gliner" not in u and "presidio" not in u


def test_max_shows_one_number_never_the_raw_pair(ns):
    doc, cl, plan = synth_doc(ns)
    c = next(x for x in cl if x["g"] is not None and x["p"] is not None)
    assert ns["placeholder"](c, "max") == f"<{c['id']}: {c['label']} | conf={c['max']:.2f}>"
    assert ns["placeholder"](c, "both") == f"<{c['id']}: {c['label']} | gliner={c['g']:.2f} | presidio={c['p']:.2f}>"
    assert ns["placeholder"](c, "none") == f"<{c['id']}: {c['label']}>"
    only_g = next(x for x in cl if x["p"] is None)
    assert "presidio=none" in ns["placeholder"](only_g, "both")


def test_d_ids_and_chunks_identical_across_scenarios(ns):
    doc, cl, plan = synth_doc(ns)
    assert [c["id"] for c in cl] == [f"P{i}" for i in range(1, len(cl) + 1)]
    assert [c["start"] for c in cl] == sorted(c["start"] for c in cl)
    for ch in plan["chunks"]:
        assert all(ch["start"] <= c["start"] and c["end"] <= ch["end"] for c in ch["cands"])         # never split across chunks
        seen = {}
        for sc in ALL:
            u = user_of(ns, sc, ch)
            ids = re.findall(r"^(P\d+) \| ", u, flags=re.M) if sc.startswith("orig_") else re.findall(r"<(P\d+): ", u)
            seen[sc] = ids
        assert all(v == [c["id"] for c in ch["cands"]] for v in seen.values()), seen
    assert sum(len(c["cands"]) for c in plan["chunks"]) == len(cl)


def test_chunk_cap_and_boundaries(ns):
    text = "Alice met Bob. " * 200
    cands = [{"start": m.start(), "end": m.end(), "id": f"P{i}"} for i, m in enumerate(re.finditer(r"Alice|Bob", text), 1)]
    chunks = ns["make_chunks"](text, cands, size=1500, max_cands=25)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(text) and all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
    for s, e in chunks:
        assert sum(s <= c["start"] < e for c in cands) <= 25
        assert not any(c["start"] < e < c["end"] for c in cands)


def test_e_no_gold_in_prompts(ns):
    doc, cl, plan = synth_doc(ns)
    assert list(inspect.signature(ns["render_messages"]).parameters) == ["scenario", "text", "ch", "mask"]      # nothing gold-shaped can be passed in
    for ch in plan["chunks"]:
        for sc in ALL:
            blob = json.dumps(ns["render_messages"](sc, doc["text"], ch)).lower()
            assert "zzgoldsentinel" not in blob and "gold" not in blob
    assert not any({"cls", "gold", "class"} & set(c) for c in cl)


def test_f_cache_keys_differ(ns):
    doc, cl, plan = synth_doc(ns)
    ch = next(c for c in plan["chunks"] if c["cands"])
    keys = {sc: ns["chunk_key"]("T1", ch, sc, ns["render_messages"](sc, doc["text"], ch)) for sc in ALL}
    assert len(set(keys.values())) == 6
    k = keys["orig_max"]
    assert k[:2] == ("T1", ch["chunk_id"]) and k[2] == "orig_max" and k[3] == ns["PROMPT_VERSION"] and k[4] == ns["OLLAMA_MODEL"] and len(k[5]) == 12
    old = ns["PROMPT_VERSION"]
    ns["PROMPT_VERSION"] = old + "_x"
    try:
        assert ns["chunk_key"]("T1", ch, "orig_max", ns["render_messages"]("orig_max", doc["text"], ch)) != k
    finally:
        ns["PROMPT_VERSION"] = old


def test_mask_keeps_length_and_placeholders(ns):
    doc, cl, plan = synth_doc(ns)
    ch = next(c for c in plan["chunks"] if c["cands"])
    real, masked = ns["render_messages"]("origred_both", doc["text"], ch), ns["render_messages"]("origred_both", doc["text"], ch, mask=True)
    assert "Maria" not in masked[1]["content"] and "<P1:" in masked[1]["content"]
    assert real[0] == masked[0]


# ---------------------------------------------------------------- verdict handling (g), (h)
def test_g_unknown_id_ignored_and_llm_only_removes(ns):
    raw = json.dumps({"decisions": [{"id": "P1", "keep_redacted": False, "reason": "PUBLIC_FIGURE"}, {"id": "P999", "keep_redacted": False, "reason": "OTHER_NOT_PII"}]})
    dec, n_missing, n_unknown = ns["parse_decisions"](raw, ["P1", "P2"])
    assert dec == {"P1": (False, "PUBLIC_FIGURE")} and n_missing == 1 and n_unknown == 1
    doc, cl, plan = synth_doc(ns)
    final = ns["apply_verdicts"](cl, {"P1": (False, "x"), "P999": (False, "x"), "P_new": (True, "x")})
    assert [c["id"] for c in final] == [c["id"] for c in cl if c["id"] != "P1"]                          # P2.. unchanged (missing ids keep), nothing added


def test_h_parse_failure_falls_back_to_keep(ns, monkeypatch):
    seeds = []

    def garbage(messages, seed):
        seeds.append(seed)
        return {"content": "not json at all", "prompt_tokens": 10, "eval_tokens": 3, "done_reason": "stop", "error": None, "latency_s": 0.01}
    monkeypatch.setitem(ns, "ollama_chat", garbage)
    body = ns["call_chunk"]([{"role": "user", "content": "x"}], ["P1", "P2"])
    assert body["parse_failure"] and body["decisions"] == {"P1": [True, "PARSE_FAILURE"], "P2": [True, "PARSE_FAILURE"]}
    assert seeds == [ns["SEED"] + a for a in range(ns["MAX_RETRIES"] + 1)]                              # retries use seed + attempt


def test_transport_errors_are_not_cached_and_stop_after_three(ns, tmp_path, monkeypatch):
    import fake_ollama
    doc, cl, plan = synth_doc(ns)
    srv, url = fake_ollama.start_server(0)
    port = srv.server_address[1]
    srv.shutdown()
    srv.server_close()                                                                               # nothing listens on this port any more
    monkeypatch.setitem(ns, "OLLAMA_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setitem(ns, "CACHE_DIR", tmp_path)
    (tmp_path / "incoming").mkdir()
    monkeypatch.setitem(ns, "CHUNK_CHARS", 100)
    monkeypatch.setitem(ns, "PLANS", {"T1": ns["build_plan"](doc, cl)})
    cache = ns["LLMCache"]()
    assert sum(1 for c in ns["PLANS"]["T1"]["chunks"] if c["cands"]) >= 3
    with pytest.raises(ns["ConsecutiveCallErrors"]):
        ns["run_scenario"]("orig_max", ["T1"], cache)
    assert not list(tmp_path.glob("llm_*.jsonl")) and not cache.rows


def test_fake_server_end_to_end_and_resume(ns, tmp_path, monkeypatch):
    import fake_ollama
    doc, cl, plan = synth_doc(ns)
    srv, url = fake_ollama.start_server(0)
    monkeypatch.setitem(ns, "OLLAMA_URL", url)
    monkeypatch.setitem(ns, "CACHE_DIR", tmp_path)
    (tmp_path / "incoming").mkdir()
    cache = ns["LLMCache"]()
    info = ns["run_scenario"]("origred_both", ["T1"], cache)
    assert info["n_called"] == info["n_tasks"] > 0
    info2 = ns["run_scenario"]("origred_both", ["T1"], ns["LLMCache"]())                               # a fresh cache object reads the files: nothing re-run
    assert info2["n_called"] == 0 and info2["n_cached"] == info["n_tasks"]
    srv.shutdown()


# ---------------------------------------------------------------- 2x2 labels (i)
def test_i_two_by_two_corner_is_the_interaction(ns, monkeypatch):
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 200)
    pts = {"orig_max": 0.50, "orig_both": 0.52, "origred_max": 0.60, "origred_both": 0.70}
    monkeypatch.setitem(ns, "COMPLETE", list(pts))
    monkeypatch.setitem(ns, "get_point_reps", lambda view, variant, s, docset="all": ({"f2": pts[s]}, pd.DataFrame({"f2": pts[s] + noise})))
    tab, eff = ns["two_by_two"]("f2", variant="plain")
    inter = (0.70 - 0.60) - (0.52 - 0.50)
    main_a, main_b = ((0.60 - 0.50) + (0.70 - 0.52)) / 2, ((0.52 - 0.50) + (0.70 - 0.60)) / 2
    corner = tab.iloc[2, 2]
    assert "INTERACTION" in corner and f"{inter:+.3f}" in corner
    assert f"{main_a:+.3f}" not in corner and f"{main_b:+.3f}" not in corner                            # a main effect is never in the corner
    assert tab.iloc[0, 2].startswith("@A1") and tab.iloc[1, 2].startswith("@A2")                          # right margin: simple effects of B
    assert tab.iloc[2, 0].startswith("A effect @B1") and f"{0.60 - 0.50:+.3f}" in tab.iloc[2, 0]
    assert tab.iloc[2, 1].startswith("A effect @B2") and f"{0.70 - 0.52:+.3f}" in tab.iloc[2, 1]
    assert f"{main_a:+.3f}" in eff.loc["main effect A (origred - orig, avg over B)", "delta [95% CI]"]
    assert f"{main_b:+.3f}" in eff.loc["main effect B (both - max, avg over A)", "delta [95% CI]"]
    assert f"{inter:+.3f}" in eff.loc["A x B interaction", "delta [95% CI]"]
    assert list(tab.index)[:2] == ["A1 orig", "A2 origred"] and list(tab.columns)[:2] == ["B1 max", "B2 both"]


def test_f2_file_names_and_variants(ns):
    assert [ns["f2_name"](v) for v in ("plain", "scoped", "conventions", "scoped_conventions")] == [
        "f2_2x2", "f2_2x2_scoped", "f2_2x2_conventions", "f2_2x2_scoped_conventions"]
    assert set(ns["VARIANTS"]) == {"plain", "scoped", "conventions", "scoped_conventions"}
    assert ns["PE"].__name__ == "src.pipeline_eval" and ns["NL"].__name__ == "src.ner_layer"             # the imported scorers, not copies


def test_mcnemar_exact(ns):
    assert ns["mcnemar_exact"](0, 0) == 1.0
    assert ns["mcnemar_exact"](5, 5) == 1.0
    assert abs(ns["mcnemar_exact"](0, 8) - 2 / 256) < 1e-12


# ---------------------------------------------------------------- corruption checks (validation)
@pytest.fixture()
def tiny(tmp_path, ns):
    """A synthetic 40-doc sample with correct manifest, plus clean GLiNER/Presidio rows (offsets and texts consistent)."""
    base = tmp_path / "sample"
    base.mkdir()
    docs = []
    for i in range(40):
        t = f"Doc {i}. " + "Anna Smith visited Berlin on 5 May 2020 and emailed anna@example.org. " * 6
        docs.append({"doc_id": f"d{i}", "source": "crapii", "text": t, "spans": [], "split": "train"})
    (base / "sample_train.jsonl").write_text("\n".join(json.dumps(d) for d in docs), encoding="utf-8")
    (base / "sample_ids.json").write_text(json.dumps([d["doc_id"] for d in docs]), encoding="utf-8")
    man = {"n_docs": 40, "fingerprint": hashlib.sha1("\n".join(sorted(d["doc_id"] for d in docs)).encode()).hexdigest()[:12],
           "text_sha1": {d["doc_id"]: hashlib.sha1(d["text"].encode()).hexdigest() for d in docs}, "counts_per_source": {"crapii": 40}}
    (base / "sample_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    gl, pr = [], []
    for d in docs:
        for m in re.finditer(r"Anna Smith|Berlin", d["text"]):
            gl.append({"doc_id": d["doc_id"], "start": m.start(), "end": m.end(), "text": m.group(), "label": "PERSON_PRIVATE", "score": 0.8})
            pr.append({"doc_id": d["doc_id"], "start": m.start(), "end": m.end(), "text": m.group(), "entity_type": "PERSON", "score": 0.7})
    return base, gl, pr, tmp_path


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_validation_passes_on_clean_inputs(ns, tiny):
    base, gl, pr, tmp = tiny
    D = ns["load_and_validate"](write_rows(tmp / "g.jsonl", gl), write_rows(tmp / "p.jsonl", pr), base, verbose=False)
    assert len(D["ids"]) == 40 and sum(len(v) for v in D["clusters"].values()) == len(gl)


def test_offsets_shifted_on_2_percent_stop_validation(ns, tiny):
    base, gl, pr, tmp = tiny
    bad = [dict(r) for r in gl]
    for i in range(0, len(bad), 50):
        bad[i]["start"] += 1
        bad[i]["end"] += 1                                     # 2% of rows now point at the wrong text
    with pytest.raises(ValueError, match="normalization"):
        ns["load_and_validate"](write_rows(tmp / "g.jsonl", bad), write_rows(tmp / "p.jsonl", pr), base, verbose=False)


def test_unmapped_presidio_type_gives_readable_error(ns, tiny):
    base, gl, pr, tmp = tiny
    bad = [dict(r) for r in pr]
    bad[0]["entity_type"] = "MARTIAN_GLYPH"
    with pytest.raises(ValueError, match=r"MARTIAN_GLYPH.*does not map|does not map.*MARTIAN_GLYPH"):
        ns["load_and_validate"](write_rows(tmp / "g.jsonl", gl), write_rows(tmp / "p.jsonl", bad), base, verbose=False)


def test_doc_id_outside_sample_is_rejected(ns, tiny):
    base, gl, pr, tmp = tiny
    bad = [dict(r) for r in gl] + [{**gl[0], "doc_id": "not_in_sample"}]
    with pytest.raises(ValueError, match="not in sample_ids.json"):
        ns["load_and_validate"](write_rows(tmp / "g.jsonl", bad), write_rows(tmp / "p.jsonl", pr), base, verbose=False)


def test_unknown_gliner_label_is_rejected(ns, tiny):
    base, gl, pr, tmp = tiny
    bad = [dict(r) for r in gl]
    bad[0]["label"] = "PER"
    with pytest.raises(ValueError, match="not project labels"):
        ns["load_and_validate"](write_rows(tmp / "g.jsonl", bad), write_rows(tmp / "p.jsonl", pr), base, verbose=False)


# ---------------------------------------------------------------- hygiene
def test_notebook_has_no_outputs_and_no_execution_counts():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None


def test_notebook_contains_no_document_text():
    p = ROOT / "inputs" / "experiment_sample" / "sample_train.jsonl"
    if not p.exists():
        pytest.skip("sample not present")
    nbtext = NB.read_text(encoding="utf-8")
    frag = 0
    for line in open(p, encoding="utf-8"):
        t = json.loads(line)["text"]
        for i in range(0, max(0, len(t) - 60), 400):
            frag += t[i:i + 60] in nbtext
    assert frag == 0
