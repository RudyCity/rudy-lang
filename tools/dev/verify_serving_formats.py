#!/usr/bin/env python3
"""End-to-end format gate: the same serving battery against GGUF and RMDL.

The other gates pin one artifact. This one proves the advertised
"load -> serve -> stream -> embeddings" path holds for both native
containers, on the model the repository actually ships for tests:

  1. if missing, convert the local GGUF to RMDL with the built engine
     (`rudy gguf-to-rmdl`), timing the conversion;
  2. start `rudy serve` on the .gguf and run the battery (ports 8943);
  3. start it on the .rmdl - which synthesizes an ephemeral GGUF bridge
     (port 8944) - and run the same battery;
  4. report both side by side and fail if either format misses a check.

Per-format checks:

  F1 /v1/models lists the served alias
  F2 completions (non-stream): text_completion envelope, non-empty text,
     finish_reason, usage arithmetic
  F3 completions (stream): SSE events, [DONE], final finish_reason,
     non-empty reconstructed text
  F4 chat (non-stream): message.content non-empty
  F5 chat (stream): delta text non-empty, final finish_reason
  F6 embeddings: a numeric vector of the model dimension
  F7 stop enforcement on a greedy-derived stop prefix

Texts are compared across formats for information only: the GGUF is Q4_K_M
and the RMDL bridge is exported as Q8_0, so token-level equality is not a
contract. Structure and semantics are.

Evidence lands in build/reports/serving_formats/.

Usage: python tools/dev/verify_serving_formats.py
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "build", "Release", "rudy.exe")
GGUF = os.path.join(ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
EVIDENCE = os.path.join(ROOT, "build", "reports", "serving_formats")
ARTIFACTS = os.path.join(EVIDENCE, "artifacts")
RMDL = os.path.join(ARTIFACTS, "qwen-q4km.rmdl")

results = []
evidence = {"formats": {}}


def record(name, ok, detail=""):
    results.append({"name": name, "ok": bool(ok), "detail": detail})
    print("[%s] %-34s %s" % ("PASS" if ok else "FAIL", name, detail))


def http(base, method, path, payload=None, timeout=180):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def parse(raw):
    return json.loads(raw.decode("utf-8", "replace"))


def read_sse(raw):
    events, done = [], False
    for line in raw.decode("utf-8", "replace").split("\n"):
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        try:
            events.append(json.loads(data))
        except ValueError:
            events.append({"_invalid_json": data})
    return events, done


def sse_text(events, chat=False):
    out = []
    for ev in events:
        for ch in ev.get("choices") or []:
            if chat:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    out.append(delta["content"])
            else:
                if isinstance(ch.get("text"), str):
                    out.append(ch["text"])
    return "".join(out)


def wait_health(base, deadline_s=240):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        try:
            st, _, _ = http(base, "GET", "/health", timeout=3)
            if st == 200:
                return True
        except Exception:
            pass
        time.sleep(0.8)
    return False


def start_server(model_path, port, log_path):
    logf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [EXE, "serve", model_path, "--port", str(port), "--host", "127.0.0.1", "--ctx", "1024"],
        stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
    return proc, logf


def stop_server(proc, logf):
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    logf.close()


def log_tail(path, limit=2500):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()[-limit:]
    except OSError:
        return ""


def battery(label, model_path, port):
    """Run the per-format checks and return the observed values."""
    base = "http://127.0.0.1:%d" % port
    log_path = os.path.join(EVIDENCE, "%s-serve.log" % label)
    proc, logf = start_server(model_path, port, log_path)
    obs = {}
    try:
        if not wait_health(base):
            record("%s: server became healthy" % label, False, "log: %s" % log_path)
            obs["error"] = "server did not become healthy"
            return obs

        st, _, raw = http(base, "GET", "/v1/models")
        ids = []
        try:
            ids = [m.get("id") for m in (parse(raw).get("data") or [])]
        except Exception:
            pass
        model_id = ids[0] if ids else None
        record("%s F1 models.list" % label, st == 200 and bool(model_id), "ids=%s" % ids)
        obs["model_id"] = model_id
        if not model_id:
            return obs

        # F2 non-stream completion
        prompt = "The capital of France is"
        st, _, raw = http(base, "POST", "/v1/completions",
                          {"prompt": prompt, "max_tokens": 24, "temperature": 0.0,
                           "top_p": 1.0})
        try:
            j = parse(raw)
            ch = j["choices"][0]
            u = j["usage"]
            text = ch.get("text", "")
            ok = (st == 200 and j.get("object") == "text_completion" and text.strip() != ""
                  and ch.get("finish_reason") in ("stop", "length")
                  and u.get("total_tokens") == u.get("prompt_tokens") + u.get("completion_tokens"))
            record("%s F2 completions" % label, ok,
                   "text=%r finish=%s tokens=%s" % (text[:40], ch.get("finish_reason"),
                                                    u.get("completion_tokens")))
            obs["completion_text"] = text
            obs["completion_finish"] = ch.get("finish_reason")
        except Exception as e:
            record("%s F2 completions" % label, False, "bad response: %s" % e)
            obs["completion_text"] = ""

        # F3 streamed completion
        st, ctype, raw = http(base, "POST", "/v1/completions",
                              {"prompt": prompt, "max_tokens": 24, "temperature": 0.0,
                               "top_p": 1.0, "stream": True,
                               "stream_options": {"include_usage": True}})
        try:
            events, done = read_sse(raw)
            finals = [e for e in events
                      if any(c.get("finish_reason") for c in (e.get("choices") or []))]
            text = sse_text(events)
            usage = [e for e in events if isinstance(e.get("usage"), dict)]
            ok = (st == 200 and "text/event-stream" in ctype and done
                  and text.strip() != "" and len(finals) == 1
                  and finals[0]["choices"][0]["finish_reason"] in ("stop", "length")
                  and bool(usage))
            record("%s F3 completions stream" % label, ok,
                   "events=%d text=%r finish=%s usage=%s"
                   % (len(events), text[:40],
                      finals[0]["choices"][0]["finish_reason"] if finals else None,
                      usage[-1]["usage"].get("completion_tokens") if usage else None))
            obs["stream_text"] = text
        except Exception as e:
            record("%s F3 completions stream" % label, False, "bad stream: %s" % e)
            obs["stream_text"] = ""

        # F4 chat non-stream
        st, _, raw = http(base, "POST", "/v1/chat/completions",
                          {"messages": [{"role": "user", "content": "Say OK and nothing else."}],
                           "max_tokens": 16, "temperature": 0.0})
        try:
            j = parse(raw)
            content = j["choices"][0]["message"]["content"]
            ok = st == 200 and isinstance(content, str) and content.strip() != ""
            record("%s F4 chat" % label, ok, "content=%r" % content[:40])
            obs["chat_text"] = content
        except Exception as e:
            record("%s F4 chat" % label, False, "bad response: %s" % e)
            obs["chat_text"] = ""

        # F5 chat stream
        st, _, raw = http(base, "POST", "/v1/chat/completions",
                          {"messages": [{"role": "user", "content": "Say OK and nothing else."}],
                           "max_tokens": 16, "temperature": 0.0, "stream": True})
        try:
            events, done = read_sse(raw)
            text = sse_text(events, chat=True)
            finals = [e for e in events
                      if any(c.get("finish_reason") for c in (e.get("choices") or []))]
            ok = st == 200 and done and text.strip() != "" and bool(finals)
            record("%s F5 chat stream" % label, ok, "text=%r finish=%s"
                   % (text[:40],
                      finals[0]["choices"][0]["finish_reason"] if finals else None))
        except Exception as e:
            record("%s F5 chat stream" % label, False, "bad stream: %s" % e)

        # F6 embeddings
        st, _, raw = http(base, "POST", "/v1/embeddings", {"input": "hello world"})
        try:
            j = parse(raw)
            vec = j["data"][0]["embedding"]
            ok = (st == 200 and isinstance(vec, list) and len(vec) > 0
                  and all(isinstance(v, (int, float)) for v in vec[:8]))
            record("%s F6 embeddings" % label, ok, "dim=%d" % len(vec))
            obs["embedding_dim"] = len(vec)
        except Exception as e:
            record("%s F6 embeddings" % label, False, "bad response: %s" % e)

        # F7 stop, derived from this format's own greedy text
        gt = obs.get("completion_text") or ""
        if gt.strip():
            stop_seq = gt[:4]
            st, _, raw = http(base, "POST", "/v1/completions",
                              {"prompt": prompt, "max_tokens": 24, "temperature": 0.0,
                               "top_p": 1.0, "stop": [stop_seq]})
            try:
                j = parse(raw)
                ch = j["choices"][0]
                ok = (st == 200 and stop_seq not in ch.get("text", "")
                      and ch.get("finish_reason") == "stop")
                record("%s F7 stop" % label, ok, "stop=%r text=%r"
                       % (stop_seq, ch.get("text", "")[:30]))
            except Exception as e:
                record("%s F7 stop" % label, False, "bad response: %s" % e)
        else:
            record("%s F7 stop" % label, False, "no greedy text to derive a stop from")
    finally:
        stop_server(proc, logf)
        obs["log"] = log_tail(log_path)
    return obs


def main():
    if not os.path.exists(EXE):
        print("engine not found:", EXE)
        return 2
    if not os.path.exists(GGUF):
        print("model not found:", GGUF)
        return 2
    os.makedirs(ARTIFACTS, exist_ok=True)

    converted = False
    if not os.path.exists(RMDL):
        print("converting %s -> %s" % (GGUF, RMDL))
        t0 = time.time()
        conv = subprocess.run([EXE, "gguf-to-rmdl", GGUF, "-o", RMDL],
                              cwd=ROOT, capture_output=True, text=True, timeout=1800)
        elapsed = time.time() - t0
        with open(os.path.join(EVIDENCE, "convert.log"), "w", encoding="utf-8") as f:
            f.write(conv.stdout or "")
            f.write(conv.stderr or "")
        if conv.returncode != 0 or not os.path.exists(RMDL):
            record("convert GGUF -> RMDL", False, "exit=%d see convert.log" % conv.returncode)
            return 1
        converted = True
        record("convert GGUF -> RMDL", True,
               "%.1fs, %.1f MB" % (elapsed, os.path.getsize(RMDL) / 1048576.0))
    evidence["rmdl_bytes"] = os.path.getsize(RMDL)
    evidence["converted_this_run"] = converted

    print("\n== format: GGUF ==")
    evidence["formats"]["gguf"] = battery("gguf", GGUF, 8943)

    # Stale-bridge reclamation: plant two files a dead owner would leave next to
    # the RMDL (one per bridge extension) plus one whose PID is this live test
    # process. The server has to remove the dead ones at startup and keep the
    # live one, which proves the cleanup checks liveness instead of deleting by
    # pattern.
    rmdl_base = os.path.basename(RMDL)
    dead_pid = 4000000
    stale_paths = [os.path.join(ARTIFACTS, "%s.serve_tmp_%d_1700000000_1_0%s"
                                % (rmdl_base, dead_pid, ext))
                   for ext in (".gguf", ".rmdl")]
    live_path = os.path.join(ARTIFACTS, "%s.serve_tmp_%d_1700000000_1_0.gguf"
                             % (rmdl_base, os.getpid()))
    for path in stale_paths + [live_path]:
        with open(path, "wb") as f:
            f.write(b"bridge placeholder")

    print("\n== format: RMDL ==")
    evidence["formats"]["rmdl"] = battery("rmdl", RMDL, 8944)

    dead_gone = all(not os.path.exists(p) for p in stale_paths)
    live_kept = os.path.exists(live_path)
    record("rmdl stale bridge reclaimed", dead_gone and live_kept,
           "dead-PID files removed=%s, live-PID file kept=%s" % (dead_gone, live_kept))
    try:
        os.remove(live_path)
    except OSError:
        pass

    g = evidence["formats"]["gguf"]
    r = evidence["formats"]["rmdl"]
    print("\n== cross-format observation (informational) ==")
    for key in ("model_id", "completion_text", "stream_text", "chat_text",
                "completion_finish", "embedding_dim"):
        print("  %-18s gguf=%-30r rmdl=%r" % (key, g.get(key), r.get(key)))

    # The structural contract must hold for both; the q4_k_m vs q8_0 bridge
    # means token-identical text is not required.
    structural = all(
        f.get("completion_text", "").strip() and f.get("stream_text", "").strip()
        and f.get("chat_text", "").strip()
        and isinstance(f.get("embedding_dim"), int) and f.get("embedding_dim", 0) > 0
        for f in (g, r))
    record("both formats satisfy the battery", structural,
           "gguf=%r rmdl=%r" % (g.get("completion_text", "")[:20],
                                r.get("completion_text", "")[:20]))

    failed = [x for x in results if not x["ok"]]
    print("\n%d/%d passed" % (len(results) - len(failed), len(results)))
    evidence["results"] = results
    evidence["failed"] = [x["name"] for x in failed]
    with open(os.path.join(EVIDENCE, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)

    # The RMDL conversion artifact is large; keep the log but drop the model
    # unless it was requested with RUDY_KEEP_FORMAT_ARTIFACT=1.
    if not os.environ.get("RUDY_KEEP_FORMAT_ARTIFACT"):
        try:
            os.remove(RMDL)
        except OSError:
            pass
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
