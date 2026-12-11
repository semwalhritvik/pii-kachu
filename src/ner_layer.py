"""Layer 1 (NER) as selected for Presentation 2: nvidia/gliner-PII + rules, unioned with Presidio.

A faithful port of the `u_pn_own+T` candidate in notebooks/detector_conventions.ipynb (branch
gliner-baseline-eval-conventions, commit 9542543). Nothing here was re-tuned:

  1. GLiNER part: nvidia/gliner-PII (pinned revision), base prompts, 1,200-char windows with 200-char overlap,
     flat NER, inference floor 0.05. Rules: drop PERSON spans that are pronouns or have no capital letter, EMAIL
     spans without "@", URL spans without a URL shape. The "address" prompt maps to ADDRESS (STREET_ADDRESS).
     Kept when score >= GLINER_THRESHOLD (0.05, tuned on dev).
  2. Presidio part: vanilla Presidio (spaCy en_core_web_lg), kept when score >= PRESIDIO_THRESHOLD (0.60, tuned on dev).
  3. Union: overlapping spans from either part merge into one span covering both; the label and score come from the
     higher-scoring span (ties: the span that sorts first, Presidio before GLiNER at the same start).
  4. Title rule: a PERSON span grows left over capitalised titles directly in front of it ("Mr", "Judge", ...).
  5. Unified labels: coarse type -> unified label; a DATE with a birth cue in the 40 characters before it is DOB.
     Only spans with a redact label are redacted.

Thresholds were tuned on dev only (one threshold per part, shared by CRAPII and TAB). The scorer at the bottom
reproduces the conventions notebook's per-document counts (strict span matching, gold by unified label).
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np

# ---------------------------------------------------------------- configuration (as selected; do not tune here)
GLINER_MODEL_ID = "nvidia/gliner-PII"
GLINER_REVISION = "bd23e8ef4425fd04e34c5204ab49ffaa706eae79"      # pinned Hugging Face commit
GLINER_MIN_SCORE = 0.05            # inference floor (part of the conventions notebook's cache key)
GLINER_THRESHOLD = 0.05            # dev-tuned part threshold
PRESIDIO_THRESHOLD = 0.60          # dev-tuned part threshold
WINDOW_CHARS, OVERLAP_CHARS, BATCH_SIZE = 1200, 200, 8
SPACY_MODEL, LANGUAGE = "en_core_web_lg", "en"

UNIFIED_LABELS = ["PERSON_PRIVATE", "PERSON_PUBLIC", "EMAIL", "PHONE", "ID_NUM", "STREET_ADDRESS", "DOB",
                  "DATE_OTHER", "LOCATION_OTHER", "URL_PERSONAL", "OTHER_PII", "DEMOGRAPHIC", "ORG"]
KEEP_LABELS = ["PERSON_PUBLIC", "ORG", "DATE_OTHER", "LOCATION_OTHER"]
REDACT_LABELS = ["PERSON_PRIVATE", "EMAIL", "PHONE", "ID_NUM", "STREET_ADDRESS", "DOB",
                 "URL_PERSONAL", "OTHER_PII", "DEMOGRAPHIC"]

# GLiNER prompt -> coarse type (prompt order is the order sent to the model; "address" remapped to ADDRESS)
GLINER_TO_COARSE = {
    "person": "PERSON", "organization": "ORG", "location": "LOCATION", "address": "ADDRESS",
    "date": "DATE", "time": "DATE", "case number": "ID_NUM", "identification number": "ID_NUM",
    "nationality": "DEMOGRAPHIC", "occupation": "DEMOGRAPHIC", "age": "DEMOGRAPHIC",
    "email": "EMAIL", "phone number": "PHONE", "url": "URL", "username": "OTHER",
}
GLINER_PROMPTS = list(GLINER_TO_COARSE)

PRESIDIO_TO_COARSE = {
    "PERSON": "PERSON", "LOCATION": "LOCATION", "DATE_TIME": "DATE", "NRP": "DEMOGRAPHIC",
    "ORGANIZATION": "ORG", "EMAIL_ADDRESS": "EMAIL", "PHONE_NUMBER": "PHONE", "URL": "URL",
    "ECHR_APP_NO": "ID_NUM", "SOCIAL_HANDLE": "OTHER",
}
_ID_HINTS = ("SSN", "NUMBER", "LICENSE", "PASSPORT", "CARD", "IBAN", "CRYPTO", "NHS", "ITIN",
             "IP_ADDRESS", "CODE", "_ID", "AADHAAR", "PAN", "NRIC", "ABN", "ACN", "TFN", "MEDICARE")
PRESIDIO_NLP_CONFIG = {
    "nlp_engine_name": "spacy",
    "models": [{"lang_code": LANGUAGE, "model_name": SPACY_MODEL}],
    "ner_model_configuration": {
        "model_to_presidio_entity_mapping": {
            "PER": "PERSON", "PERSON": "PERSON", "NORP": "NRP",
            "FAC": "LOCATION", "LOC": "LOCATION", "GPE": "LOCATION", "LOCATION": "LOCATION",
            "ORG": "ORGANIZATION", "ORGANIZATION": "ORGANIZATION",
            "DATE": "DATE_TIME", "TIME": "DATE_TIME",
        },
        "low_confidence_score_multiplier": 0.4,
        "low_score_entity_names": [],
        "labels_to_ignore": ["CARDINAL", "EVENT", "LANGUAGE", "LAW", "MONEY",
                             "ORDINAL", "PERCENT", "PRODUCT", "QUANTITY", "WORK_OF_ART"],
    },
}

COARSE_TO_UNIFIED = {"PERSON": "PERSON_PRIVATE", "ADDRESS": "STREET_ADDRESS", "LOCATION": "LOCATION_OTHER",
                     "DATE": "DATE_OTHER", "ORG": "ORG", "DEMOGRAPHIC": "DEMOGRAPHIC", "ID_NUM": "ID_NUM",
                     "EMAIL": "EMAIL", "PHONE": "PHONE", "URL": "URL_PERSONAL", "OTHER": "OTHER_PII"}

PRONOUNS = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
            "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
            "she", "her", "hers", "herself", "they", "them", "their", "theirs", "themselves",
            "it", "its", "itself", "one", "someone", "somebody", "everyone", "everybody"}
_URL_SHAPE = re.compile(r"https?://|www\.|\w\.[a-z]{2,}", flags=re.I)
_BIRTH_CUE = re.compile(r"\b(?:born|birth|birthday|DOB|D\.O\.B)\b[^.\n]{0,25}$", flags=re.I)
TITLE_WORDS = ["Mr", "Mrs", "Ms", "Miss", "Mx", "Dr", "Prof", "Professor", "Sir", "Dame", "Lord", "Lady",
               "Judge", "Justice", "Rev", "Madam", "Mme", "Mlle", "Messrs"]
_TITLES_BEFORE = re.compile(r"(?:(?<![\w.])(?:" + "|".join(sorted(TITLE_WORDS, key=len, reverse=True))
                            + r")\.?[ \t]+)+$")
_WS = re.compile(r"\s")


# ---------------------------------------------------------------- raw model calls
def gliner_windows(text, size=WINDOW_CHARS, overlap=OVERLAP_CHARS):
    """(start, end) windows covering the whole text, breaking on whitespace, consecutive ones overlapping."""
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = max(text.rfind(c, start + size // 2, end) for c in " \n\t")
            end = cut if cut > start else end
        out.append((start, end))
        if end >= n:
            break
        m = _WS.search(text, end - overlap, end)
        start = m.end() if m else end
    return out


class NERLayer:
    """Loads both models once. `raw_*` return model output in the conventions notebook's cache format
    ({start, end, entity_type, score}, score rounded to 4 places); `run` applies the full layer."""

    def __init__(self, device="auto"):
        import os
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # Apple GPU: run any op MPS lacks on the CPU instead of failing
        import torch
        from gliner import GLiNER
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        self.device = pick_device() if device == "auto" else device
        self.gliner = GLiNER.from_pretrained(GLINER_MODEL_ID, revision=GLINER_REVISION).to(self.device).eval()
        engine = NlpEngineProvider(nlp_configuration=PRESIDIO_NLP_CONFIG).create_engine()
        self.analyzer = AnalyzerEngine(nlp_engine=engine, supported_languages=[LANGUAGE])

    def raw_gliner(self, text):
        wins = gliner_windows(text)
        if not wins:
            return []
        results = self.gliner.inference([text[a:b] for a, b in wins], GLINER_PROMPTS, flat_ner=True,
                                        threshold=GLINER_MIN_SCORE, batch_size=BATCH_SIZE)
        cands = []
        for i, ((a, b), ents) in enumerate(zip(wins, results)):
            lo = 0 if i == 0 else (a + wins[i - 1][1]) // 2     # each window owns spans starting between overlap midpoints
            hi = len(text) if i == len(wins) - 1 else (wins[i + 1][0] + b) // 2
            for e in ents:
                if lo <= a + e["start"] < hi:
                    cands.append({"start": a + e["start"], "end": a + e["end"], "entity_type": e["label"],
                                  "score": round(float(e["score"]), 4)})
        kept = []
        for c in sorted(cands, key=lambda c: -c["score"]):        # resolve cross-window overlaps greedily by score
            if all(c["end"] <= k["start"] or c["start"] >= k["end"] for k in kept):
                kept.append(c)
        return sorted(kept, key=lambda c: (c["start"], c["end"]))

    def raw_presidio(self, text):
        res = self.analyzer.analyze(text=text, language=LANGUAGE, score_threshold=0.0)
        return [{"start": r.start, "end": r.end, "entity_type": r.entity_type, "score": round(float(r.score), 4)} for r in res]

    def run(self, text):
        return layer_from_raw(text, self.raw_gliner(text), self.raw_presidio(text))

    def close(self):
        """Release both models and the accelerator's cached memory (frees RAM for the LLM step on 16 GB machines)."""
        import gc
        import torch
        self.gliner = self.analyzer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def pick_device():
    """cuda (NVIDIA) > mps (Apple silicon GPU) > cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------- post-processing (pure functions of raw output)
def presidio_coarse(entity_type):
    if entity_type in PRESIDIO_TO_COARSE:
        return PRESIDIO_TO_COARSE[entity_type]
    return "ID_NUM" if any(h in entity_type for h in _ID_HINTS) else "OTHER"


def gliner_coarse(entity_type):
    return GLINER_TO_COARSE.get(entity_type, "OTHER")


def keep_span(span_text, coarse):
    t = span_text.strip()
    if coarse == "PERSON":
        return t.lower() not in PRONOUNS and any(ch.isupper() for ch in t)
    if coarse == "EMAIL":
        return "@" in t
    if coarse == "URL":
        return bool(_URL_SHAPE.search(t))
    return True


def unified_label(text, start, coarse):
    if coarse == "DATE":
        return "DOB" if _BIRTH_CUE.search(text, max(0, start - 40), start) else "DATE_OTHER"
    return COARSE_TO_UNIFIED[coarse]


def extend_titles(text, spans):
    """PERSON spans grow left over capitalised titles directly in front of them."""
    out = []
    for p in spans:
        if p["entity_type"] == "PERSON":
            m = _TITLES_BEFORE.search(text, max(0, p["start"] - 40), p["start"])
            if m:
                p = {**p, "start": m.start()}
        out.append(p)
    return out


def gliner_part(text, raw):
    """Rules + threshold on raw GLiNER output; coarse entity types."""
    out = []
    for p in raw:
        c = gliner_coarse(p["entity_type"])
        if keep_span(text[p["start"]:p["end"]], c) and p["score"] >= GLINER_THRESHOLD:
            out.append({"start": p["start"], "end": p["end"], "entity_type": c, "score": p["score"], "from": ["gliner"],
                        "raw_type": p["entity_type"]})
    return out


def presidio_part(raw):
    """Threshold on raw Presidio output; coarse entity types."""
    return [{"start": p["start"], "end": p["end"], "entity_type": presidio_coarse(p["entity_type"]), "score": p["score"],
             "from": ["presidio"], "raw_type": p["entity_type"]} for p in raw if p["score"] >= PRESIDIO_THRESHOLD]


def merge_union_extent(spans):
    """Overlapping spans merge into one covering both; type and score come from the higher-scoring span.
    Identical to the conventions notebook, plus a `members` list (the part spans inside each merged span)."""
    out = []
    for s in sorted(spans, key=lambda s: (s["start"], -s["end"])):
        if out and s["start"] < out[-1]["end"]:
            o = out[-1]
            top = o if o["score"] >= s["score"] else s
            out[-1] = {"start": o["start"], "end": max(o["end"], s["end"]), "entity_type": top["entity_type"],
                       "score": top["score"], "from": sorted(set(o["from"]) | set(s["from"])),
                       "members": o["members"] + [s]}
        else:
            out.append({**s, "members": [s]})
    return out


def flagged(text, spans):
    """Unified labels; keep spans with a redact label, highest score first, one per offset pair (as the scorer does)."""
    labelled = sorted(({**p, "label": unified_label(text, p["start"], p["entity_type"])} for p in spans),
                      key=lambda p: -p["score"])
    out, seen = [], set()
    for p in labelled:
        if p["label"] in REDACT_LABELS and (p["start"], p["end"]) not in seen:
            seen.add((p["start"], p["end"]))
            out.append(p)
    return out


def _best(members, part):
    ms = [m for m in members if part in m["from"]]
    return max(ms, key=lambda m: m["score"]) if ms else None


def layer_from_raw(text, raw_gliner, raw_presidio):
    """Full Layer 1 from raw model output. Returns
      gliner:   GLiNER part spans (rules + threshold + title rule), every label, with unified `label`
      presidio: Presidio part spans (threshold + title rule), every label, with unified `label`
      union:    final Layer 1 redactions: merged spans with a redact label, each with the best GLiNER and Presidio
                member (label and score) or None where that part found nothing."""
    g, p = gliner_part(text, raw_gliner), presidio_part(raw_presidio)
    merged = extend_titles(text, merge_union_extent(p + g))          # Presidio first, as in the conventions notebook
    union = []
    for u in flagged(text, merged):
        bg, bp = _best(u["members"], "gliner"), _best(u["members"], "presidio")
        union.append({"start": u["start"], "end": u["end"], "label": u["label"], "score": u["score"],
                      "top_source": "presidio" if (bp is not None and bp["score"] == u["score"] and bp["entity_type"] == u["entity_type"]
                                                   and (bg is None or bp["score"] >= bg["score"])) else "gliner",
                      "gliner_label": None if bg is None else unified_label(text, bg["start"], bg["entity_type"]),
                      "gliner_score": None if bg is None else bg["score"],
                      "presidio_label": None if bp is None else unified_label(text, bp["start"], bp["entity_type"]),
                      "presidio_type": None if bp is None else bp["raw_type"],
                      "presidio_score": None if bp is None else bp["score"]})
    def part_rows(spans):
        return [{**s, "label": unified_label(text, s["start"], s["entity_type"]),
                 "redact": unified_label(text, s["start"], s["entity_type"]) in REDACT_LABELS}
                for s in sorted(extend_titles(text, spans), key=lambda s: (s["start"], s["end"]))]
    return {"gliner": part_rows(g), "presidio": part_rows(p), "union": sorted(union, key=lambda s: (s["start"], s["end"]))}


# ---------------------------------------------------------------- scorer (conventions notebook, full view)
MATCH_THRESHOLD = 1.0


def _mask(n, spans):
    m = np.zeros(n, dtype=bool)
    for s in spans:
        m[max(0, s["start"]):min(n, s["end"])] = True
    return m


def _flatten_longest_first(spans):
    kept = []
    for span in sorted(spans, key=lambda s: (-(s["end"] - s["start"]), s["start"])):
        if all(span["end"] <= k["start"] or span["start"] >= k["end"] for k in kept):
            kept.append(span)
    return kept


def conventions_counts(doc, spans: Iterable[dict], exclude_ignored=True):
    """Per-document counts exactly as detector_conventions.ipynb's evaluate_document (gold by unified label;
    TAB ignored spans excluded; strict matching). `spans` are the redacted spans ({start, end})."""
    text = doc["text"]
    n = len(text)
    spans = list(spans)
    nonws = np.fromiter((not ch.isspace() for ch in text), dtype=bool, count=n)
    red = [s for s in doc["spans"] if s["label"] in REDACT_LABELS]
    pii = _mask(n, red) & nonws
    evaluated = nonws.copy()
    if exclude_ignored:
        evaluated &= ~(_mask(n, doc.get("ignored_spans") or []) & ~pii)
    pii_spans = [s for s in _flatten_longest_first(red) if evaluated[s["start"]:s["end"]].any()]
    fm = _mask(n, spans) & evaluated
    unc = pii & ~fm
    fully = 0
    for s in pii_spans:
        ev = evaluated[s["start"]:s["end"]]
        fully += (fm[s["start"]:s["end"]] & ev).sum() / ev.sum() >= MATCH_THRESHOLD
    n_pred = n_tp = 0
    for p in spans:
        ev = evaluated[p["start"]:p["end"]]
        if not ev.any():
            continue
        n_pred += 1
        n_tp += (pii[p["start"]:p["end"]] & ev).sum() / ev.sum() >= MATCH_THRESHOLD
    return {"flagged_character_count": int(fm.sum()), "flagged_pii_character_count": int((fm & pii).sum()),
            "annotated_pii_character_count": int(pii.sum()), "uncovered_pii_character_count": int(unc.sum()),
            "pii_document": bool(pii.any()), "leaking_pii_document": bool(unc.any()),
            "evaluated_pii_span_count": len(pii_spans), "fully_covered_pii_span_count": int(fully),
            "evaluated_predicted_span_count": n_pred, "pii_only_predicted_span_count": int(n_tp)}


def pooled_metrics(rows):
    """Pooled span precision / recall / F2 and leakage from a list of conventions_counts rows."""
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    p = s["pii_only_predicted_span_count"] / s["evaluated_predicted_span_count"] if s["evaluated_predicted_span_count"] else float("nan")
    r = s["fully_covered_pii_span_count"] / s["evaluated_pii_span_count"] if s["evaluated_pii_span_count"] else float("nan")
    f2 = 0.0 if not r else 5 * p * r / (4 * p + r)
    return {"docs": len(rows), "gold_spans": s["evaluated_pii_span_count"], "pred_spans": s["evaluated_predicted_span_count"],
            "span_precision": p, "span_recall": r, "span_f2": f2,
            "char_leakage_pct": 100 * s["uncovered_pii_character_count"] / max(s["annotated_pii_character_count"], 1),
            "doc_leakage_pct": 100 * s["leaking_pii_document"] / max(s["pii_document"], 1),
            "char_over_redaction_pct": 100 * (s["flagged_character_count"] - s["flagged_pii_character_count"]) / max(s["flagged_character_count"], 1)}
