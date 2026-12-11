#!/usr/bin/env python
"""FAKE GLiNER-like and Presidio-like prediction files for the real experiment sample. FOR TESTING THE NOTEBOOK ONLY.

Built from the gold spans of inputs/experiment_sample/sample_train.jsonl (train split only) plus synthetic noise, so the notebook's validation,
clustering, headroom, run and evaluation cells can be exercised end to end. The numbers they produce say NOTHING about real detector quality.

Noise: dropped gold spans, shifted-but-overlapping boundaries, wider Presidio spans, wrong labels, false positives (capitalised words, famous names that are
present in the text, years and months as non-PII dates), Presidio-only spans, GLiNER-only spans, rule spans with a null score (emails, URLs), spans that overlap
across the two sources, and documents with no spans at all.

Usage: python scripts/make_fake_predictions.py [--sample inputs/experiment_sample] [--out inputs/test_fake] [--seed 42]
Output (gitignored, contains document text): <out>/gliner_sample.jsonl, <out>/presidio_sample.jsonl
"""
import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRESIDIO_TYPE = {"PERSON_PRIVATE": "PERSON", "PERSON_PUBLIC": "PERSON", "EMAIL": "EMAIL_ADDRESS", "PHONE": "PHONE_NUMBER", "ID_NUM": "US_SSN",
                 "STREET_ADDRESS": "LOCATION", "DOB": "DATE_TIME", "DATE_OTHER": "DATE_TIME", "LOCATION_OTHER": "LOCATION", "URL_PERSONAL": "URL",
                 "OTHER_PII": "SOCIAL_HANDLE", "DEMOGRAPHIC": "NRP", "ORG": "ORGANIZATION"}
FAMOUS = ["Martin Luther King", "Abraham Lincoln", "Albert Einstein", "Barack Obama", "William Shakespeare", "Napoleon", "Gandhi", "Steve Jobs", "Shakespeare",
          "Lincoln", "Einstein", "Obama", "Churchill", "Mozart"]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL = re.compile(r"https?://[^\s)\]>]+|www\.[^\s)\]>]+")
YEAR = re.compile(r"\b(?:1[5-9]\d\d|20[0-2]\d)\b")
MONTH = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b(?: \d{1,2}(?:, \d{4})?)?")
CAPWORD = re.compile(r"\b[A-Z][a-z]{3,}\b")
FP_GL_LABELS = ["PERSON_PRIVATE", "LOCATION_OTHER", "ORG", "DATE_OTHER", "PERSON_PRIVATE"]
FP_PR_TYPES = ["PERSON", "LOCATION", "DATE_TIME", "ORGANIZATION", "PERSON", "NRP"]


class Occupancy:
    """Non-overlapping spans inside one source (a real NER model is flat)."""

    def __init__(self):
        self.spans = []

    def free(self, s, e):
        return all(e <= a or s >= b for a, b in self.spans)

    def add(self, s, e):
        self.spans.append((s, e))


def jitter(rng, s, e, n, p_shift, p_wide=0.0):
    """Boundary noise that keeps the span overlapping the original and non-empty."""
    if rng.random() < p_shift and e - s >= 3:
        s2 = s + rng.randint(0, min(2, e - s - 2))
        e2 = e - rng.randint(0, min(2, e - s2 - 1))
        s, e = s2, e2
    if rng.random() < p_wide:
        s, e = max(0, s - rng.randint(1, 8)), min(n, e + rng.randint(1, 8))
    return s, e


def make_doc(doc, rng, rows_g, rows_p):
    text, n, did = doc["text"], len(doc["text"]), doc["doc_id"]
    if rng.random() < 0.06:                                    # documents with no spans at all
        return
    occ_g, occ_p = Occupancy(), Occupancy()
    gold = [(s["start"], s["end"], s["label"]) for s in doc["spans"] if s["end"] > s["start"]]

    def emit_g(s, e, label, score, source="gliner"):
        if e > s and text[s:e].strip() and occ_g.free(s, e):
            occ_g.add(s, e)
            rows_g.append({"doc_id": did, "start": s, "end": e, "text": text[s:e], "label": label, "score": score, "source": source})

    def emit_p(s, e, etype, score):
        if e > s and text[s:e].strip() and occ_p.free(s, e):
            occ_p.add(s, e)
            rows_p.append({"doc_id": did, "start": s, "end": e, "text": text[s:e], "entity_type": etype, "score": round(score, 4)})

    for m in EMAIL.finditer(text):                             # rule spans: null score
        if rng.random() < 0.9:
            emit_g(m.start(), m.end(), "EMAIL", None, "rule")
    for m in URL.finditer(text):
        if rng.random() < 0.7:
            emit_g(m.start(), m.end(), "URL_PERSONAL", None, "rule")
    for s, e, label in gold:
        if rng.random() < 0.80:                                # GLiNER finds it (else: dropped)
            s2, e2 = jitter(rng, s, e, n, 0.25)
            lab = label if rng.random() > 0.08 else rng.choice(["PERSON_PRIVATE", "OTHER_PII", "ORG", "LOCATION_OTHER"])
            emit_g(s2, e2, lab, round(min(1.0, max(0.01, rng.betavariate(5, 2))), 4))
        if rng.random() < 0.55:                                # Presidio finds it (else: GLiNER-only or missed)
            s2, e2 = jitter(rng, s, e, n, 0.3, p_wide=0.15)
            emit_p(s2, e2, PRESIDIO_TYPE.get(label, "PERSON"), min(1.0, max(0.05, rng.betavariate(4, 3))))
    free_gold = lambda s, e: all(e <= a or s >= b for a, b, _ in gold)
    for pat, g_lab, p_type, p_g, p_p in ((YEAR, "DATE_OTHER", "DATE_TIME", 0.35, 0.5), (MONTH, "DATE_OTHER", "DATE_TIME", 0.35, 0.5)):
        for m in pat.finditer(text):                           # non-PII dates
            if free_gold(m.start(), m.end()):
                if rng.random() < p_g:
                    emit_g(m.start(), m.end(), g_lab, round(rng.betavariate(3, 4), 4))
                if rng.random() < p_p:
                    emit_p(m.start(), m.end(), p_type, rng.betavariate(5, 3))
    for name in FAMOUS:                                        # famous names (false positives under "private person")
        for m in re.finditer(re.escape(name), text):
            if free_gold(m.start(), m.end()):
                if rng.random() < 0.7:
                    emit_g(m.start(), m.end(), "PERSON_PRIVATE", round(rng.betavariate(6, 2), 4))
                if rng.random() < 0.6:
                    emit_p(m.start(), m.end(), "PERSON", rng.betavariate(6, 2))
    words = [m for m in CAPWORD.finditer(text) if free_gold(m.start(), m.end())]
    rng.shuffle(words)
    for m in words[:rng.randint(0, 5)]:                        # GLiNER false positives
        emit_g(m.start(), m.end(), rng.choice(FP_GL_LABELS), round(rng.betavariate(2, 4), 4))
    for m in words[5:5 + rng.randint(0, 4)]:                   # Presidio-only false positives
        emit_p(m.start(), m.end(), rng.choice(FP_PR_TYPES), rng.betavariate(3, 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", default="inputs/experiment_sample")
    ap.add_argument("--out", default="inputs/test_fake")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    sample, out = (ROOT / a.sample), (ROOT / a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_g, rows_p, n_docs = [], [], 0
    with open(sample / "sample_train.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                doc = json.loads(line)
                assert doc.get("split") == "train", "only train docs are read"
                make_doc(doc, random.Random(f"{a.seed}-{doc['doc_id']}"), rows_g, rows_p)
                n_docs += 1
    for name, rows in (("gliner_sample.jsonl", rows_g), ("presidio_sample.jsonl", rows_p)):
        with open(out / name, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"FAKE predictions for {n_docs} docs -> {out.relative_to(ROOT)}: gliner {len(rows_g)} rows ({sum(r['source'] == 'rule' for r in rows_g)} rule spans), presidio {len(rows_p)} rows")


if __name__ == "__main__":
    main()
