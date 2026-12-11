"""Tests for src/llm_a1b1.py (the v2 A1B1 LLM step) with a fake chat function: no Ollama, no data files."""
import json

import pytest

pytest.importorskip("pydantic")

from src import llm_a1b1 as A  # noqa: E402
from src import llm_inputs as LI  # noqa: E402

TEXT = "Ann Lee met Bob Stone in Paris. Later Ann Lee wrote to Bob Stone again."


def _union():
    rows = []
    for s, e, lab, g, p in [(0, 7, "PERSON_PRIVATE", 0.9, 0.85), (12, 21, "PERSON_PRIVATE", 0.8, None), (25, 30, "DEMOGRAPHIC", 0.4, None),
                            (38, 45, "PERSON_PRIVATE", 0.95, None), (55, 64, "PERSON_PRIVATE", 0.7, 0.85)]:
        rows.append({"start": s, "end": e, "label": lab, "score": max(g, p or 0), "top_source": "gliner" if g >= (p or 0) else "presidio",
                     "gliner_score": g, "presidio_score": p, "gliner_label": lab, "presidio_label": lab if p else None})
    return rows


def _package():
    plan = LI.build_plan("d1", TEXT, _union(), None)
    (pkg,) = LI.packages_for(plan, TEXT, "A1B1")
    return pkg


def _fake(answer):
    """chat(messages, seed) that answers with answer(pids) -> list of (pid, keep, reason)."""
    calls = []

    def chat(messages, seed):
        pids = [ln.split(" | ")[0] for ln in messages[1]["content"].split("CANDIDATES:\n")[1].splitlines()[1:]]
        calls.append((pids, seed))
        dec = [{"id": i, "keep_redacted": k, "reason": r} for i, k, r in answer(pids)]
        return {"content": json.dumps({"decisions": dec}), "prompt_tokens": 100, "eval_tokens": 10, "done_reason": "stop",
                "latency_s": 0.01, "error": None}
    return chat, calls


def test_one_candidate_per_occurrence_and_conf_is_max():
    cl, owner = A.clusters_from_package(_package())
    assert [c["id"] for c in cl] == ["P1", "P2", "P3", "P4", "P5"]
    assert len(set(owner.values())) == 5                                        # every occurrence has its own v2 id
    assert owner["P1"] == "<PERSON_PRIVATE_1>" and owner["P4"] == "<PERSON_PRIVATE_3>"
    assert [c["max"] for c in cl] == [0.9, 0.8, 0.4, 0.95, 0.85]


def test_prompt_is_orig_max_table():
    chunks, _ = A.plan_package(_package())
    sys_msg, user = chunks[0]["messages"][0]["content"], chunks[0]["messages"][1]["content"]
    assert "CANDIDATES table" in sys_msg and "conf (0 to 1)" in sys_msg and "REDACTED TEXT" not in user
    assert user.startswith("ORIGINAL TEXT:\n" + TEXT)
    assert 'P3 | DEMOGRAPHIC | "Paris" | 25-30 | ' in user and user.rstrip().endswith("| 0.85")


def test_each_occurrence_decided_on_its_own():
    chat, _ = _fake(lambda pids: [(i, i in ("P1",), "PRIVATE_PERSON" if i == "P1" else "PUBLIC_PLACE") for i in pids])
    out = A.make_decide(chat)(_package())
    meta = out.pop("_meta")
    owner = A.clusters_from_package(_package())[1]
    assert out[owner["P1"]]["keep_redacted"] is True                 # same name as P4, decided separately
    assert out[owner["P4"]]["keep_redacted"] is False
    assert all(out[owner[p]]["keep_redacted"] is False for p in ("P2", "P3", "P5"))
    assert meta["parse_failures"] == 0 and meta["chunks"] == 1


def test_missing_occurrence_leaves_id_out_and_v2_keeps_it():
    chat, _ = _fake(lambda pids: [(i, False, "GENERIC_TERM") for i in pids if i != "P5"])
    pkg = _package()
    out = A.make_decide(chat)(pkg)
    owner = A.clusters_from_package(pkg)[1]
    assert owner["P5"] not in out and out[owner["P2"]]["keep_redacted"] is False
    dec, _, n_missing, _ = LI.normalize_decisions(out, LI.package_ids(pkg))
    assert dec[owner["P5"]] == (True, "MISSING") and n_missing == 1


def test_parse_failure_keeps_everything_after_retries():
    calls = []

    def chat(messages, seed):
        calls.append(seed)
        return {"content": "not json", "prompt_tokens": 1, "eval_tokens": 1, "done_reason": "stop", "latency_s": 0.0, "error": None}
    out = A.make_decide(chat)(_package())
    meta = out.pop("_meta")
    assert calls == [A.SEED, A.SEED + 1, A.SEED + 2]
    assert all(v["keep_redacted"] for v in out.values()) and meta["parse_failures"] == 1


def test_transport_error_raises():
    def chat(messages, seed):
        return {"content": None, "prompt_tokens": None, "eval_tokens": None, "done_reason": None, "latency_s": 0.0, "error": "URLError: down"}
    with pytest.raises(A.TransportError):
        A.make_decide(chat)(_package())


def test_unknown_ids_cannot_add_redactions():
    chat, _ = _fake(lambda pids: [(i, True, "PRIVATE_PERSON") for i in pids] + [("P99", True, "PRIVATE_PERSON")])
    out = A.make_decide(chat)(_package())
    assert out.pop("_meta")["unknown_ids"] == 1
    assert set(out) == set(LI.package_ids(_package()))


def test_split_package_is_refused():
    plan = LI.build_plan("d1", TEXT, _union(), 35)
    pkgs = LI.packages_for(plan, TEXT, "A1B1")
    assert len(pkgs) > 1
    with pytest.raises(ValueError, match="MAX_CHUNK_CHARS = None"):
        A.plan_package(pkgs[0])


def test_chunks_respect_candidate_cap():
    text = " ".join(f"N{i:03d}." for i in range(60))
    cands = [{"id": f"P{i + 1}", "start": 6 * i, "end": 6 * i + 4, "label": "PERSON_PRIVATE", "max": 0.9} for i in range(60)]
    chunks = A.build_chunks(text, cands)
    assert max(len(c["cands"]) for c in chunks) <= A.MAX_CAND_PER_CHUNK
    assert sum(len(c["cands"]) for c in chunks) == 60
