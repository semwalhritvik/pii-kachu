"""A FAKE local Ollama server for testing notebooks/exp_llm_input_design.ipynb (no model involved).

Answers /api/tags and /api/chat. The "verdicts" are a trivial rule on the detector label and confidence in the prompt (un-redact places, organisations,
non-PII dates and very low confidence), with some deterministic noise: a sprinkle of invented ids, missing ids, and a few prompts whose answer is always
unparsable (to exercise the parse-failure fallback). Real model behaviour is NOT represented.

Run standalone:  python tests/fake_ollama.py --port 11999 [--delay 0.02]
"""
import argparse
import hashlib
import http.server
import json
import re
import threading
import time

UNREDACT_LABELS = {"LOCATION_OTHER", "DATE_OTHER", "ORG", "PERSON_PUBLIC"}


def candidates_in(user):
    """[(id, label, low_confidence)] read from either prompt format (candidate table or redacted-text placeholders)."""
    out = []
    if "CANDIDATES:\n" in user:
        for line in user.split("CANDIDATES:\n", 1)[1].splitlines()[1:]:
            parts = [p.strip() for p in line.split(" | ")]
            if len(parts) >= 5 and re.fullmatch(r"P\d+", parts[0]):
                nums = [float(x) for x in parts[5:] if re.fullmatch(r"[0-9.]+", x)]
                out.append((parts[0], parts[1], bool(nums) and max(nums) < 0.3))
    elif "REDACTED TEXT:\n" in user:
        for m in re.finditer(r"<(P\d+): (\w+)([^>]*)>", user.split("REDACTED TEXT:\n", 1)[1]):
            nums = [float(x) for x in re.findall(r"=([0-9.]+)", m.group(3))]
            out.append((m.group(1), m.group(2), bool(nums) and max(nums) < 0.3))
    return out


def answer(messages, seed):
    """JSON text of the fake model's answer (or garbage)."""
    user = messages[-1]["content"]
    h = int(hashlib.sha1((user + "|never").encode()).hexdigest(), 16)
    if h % 300 == 0:
        return "I cannot help with that {not json"                       # unparsable for every seed
    h2 = int(hashlib.sha1(f"{user}|{seed}".encode()).hexdigest(), 16)
    if h2 % 40 == 0:
        return "Sure! Here are my decisions: <oops>"                     # unparsable for this seed only (a retry succeeds)
    dec = []
    for i, (cid, label, low) in enumerate(candidates_in(user)):
        if (h2 + i) % 23 == 0:
            continue                                                       # a missing id
        keep = not (label in UNREDACT_LABELS or low)
        dec.append({"id": cid, "keep_redacted": keep, "reason": "PRIVATE_PERSON" if keep else "OTHER_NOT_PII"})
    if h2 % 17 == 0:
        dec.append({"id": "P99999", "keep_redacted": False, "reason": "OTHER_NOT_PII"})   # an id that does not exist
    return json.dumps({"decisions": dec})


def make_handler(delay):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"models": [{"name": "qwen3:8b"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(delay)
            msgs = req["messages"]
            txt = answer(msgs, req.get("options", {}).get("seed", 0))
            n_in = sum(len(m["content"]) for m in msgs)
            self._send({"message": {"role": "assistant", "content": txt}, "done": True, "done_reason": "stop",
                        "prompt_eval_count": n_in // 4, "eval_count": max(1, len(txt) // 4)})
    return H


def start_server(port=0, delay=0.0):
    """Start the fake server in a daemon thread; returns (server, base_url)."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), make_handler(delay))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11999)
    ap.add_argument("--delay", type=float, default=0.0)
    a = ap.parse_args()
    srv, url = start_server(a.port, a.delay)
    print("fake ollama at", url, flush=True)
    threading.Event().wait()
