#!/usr/bin/env python3
"""Gate for the legacy OpenAI completions endpoint of `rudy serve`.

Starts the freshly built engine on a private 127.0.0.1 port with the local
qwen 0.5B Q4_K_M model and asserts the /v1/completions contract added in
"feat(ai): stream /v1/completions and honour the full sampling field set":

  T1  non-stream envelope: text_completion object, non-empty text, real usage
  T2  max_tokens budget exhausted -> finish_reason "length"
  T3  greedy determinism: temperature 0 twice -> identical text
  T4  stop (string form) truncates the completion, finish_reason "stop"
  T5  echo prepends the prompt to the choice text
  T6  n=3 returns three real choices with indices 0..2 and summed usage
  T7  stream: SSE envelope, null finish_reason per chunk, final stop/length
  T8  stream + stream_options.include_usage -> usage chunk before [DONE]
  T9  stream honours the stop list and never emits the stop text
  T10 honest 400s: logprobs > 0, stream + n > 1, suffix
  T11 logprobs: null is "not requested" (200, not an error)
  T12 seeded determinism (skipped with a printed reason when the engine has no
      native sampler chain and says so on stderr; greedy T3 still runs)
  T13 /health still answers after the pass

Every check records the request and the response it is asserting on, so the
evidence file shows what the server actually said. Written to
build/reports/serving_completions/.

Usage: python tools/dev/verify_serving_completions.py
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "build", "Release", "rudy.exe")
MODEL = os.path.join(ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
PORT = 8931
BASE = "http://127.0.0.1:%d" % PORT
EVIDENCE = os.path.join(ROOT, "build", "reports", "serving_completions")
SERVER_LOG = os.path.join(ROOT, "build", "_serving_completions.log")

results = []
transcript = []


def record(name, ok, detail="", request=None, response=None):
    results.append({"name": name, "ok": bool(ok), "detail": detail})
    print("[%s] %-30s %s" % ("PASS" if ok else "FAIL", name, detail))
    if request is not None or response is not None:
        transcript.append({"test": name, "ok": bool(ok), "detail": detail,
                           "request": request, "response": response})


def http(method, path, payload=None, timeout=120):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def parse_json(raw):
    return json.loads(raw.decode("utf-8", "replace"))


def completions(payload, timeout=120):
    return http("POST", "/v1/completions", payload, timeout=timeout)


def read_sse(raw):
    """Parse an SSE body into (events, done_seen)."""
    events = []
    done = False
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


def sse_text(events):
    out = []
    for ev in events:
        for ch in ev.get("choices") or []:
            t = ch.get("text")
            if isinstance(t, str):
                out.append(t)
    return "".join(out)


def wait_health(deadline_s=240):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        try:
            st, _, _ = http("GET", "/health", timeout=3)
            if st == 200:
                return True
        except Exception:
            pass
        time.sleep(0.7)
    return False


def server_log_text():
    try:
        with open(SERVER_LOG, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def structured_error(raw, status, want_status, want_code=None):
    """True when the body is a structured invalid_request_error envelope.

    This server names the offending request field in the OpenAI `code`
    member (`param` is null); the doc for these refusals says the field name
    is machine-readable, so that is what the gate asserts.
    """
    try:
        j = parse_json(raw)
    except ValueError:
        return False
    err = j.get("error") or {}
    if status != want_status or err.get("type") != "invalid_request_error":
        return False
    if want_code is not None and err.get("code") != want_code:
        return False
    return True


def main():
    if not os.path.exists(EXE):
        print("engine not found:", EXE)
        return 2
    if not os.path.exists(MODEL):
        print("model not found:", MODEL)
        return 2
    os.makedirs(EVIDENCE, exist_ok=True)

    logf = open(SERVER_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [EXE, "serve", MODEL, "--port", str(PORT), "--host", "127.0.0.1", "--ctx", "1024"],
        stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
    print("server pid", proc.pid, "- waiting for model load...")
    try:
        if not wait_health():
            print("server did not become healthy; log tail:")
            logf.flush()
            print(server_log_text()[-2500:])
            return 2

        # Precondition: this gate asserts on real generated text. Without the
        # llama.cpp driver beside the executable the server falls back to the
        # pure-C GGUF engine, which answers 200 with empty text for this model;
        # that is an environment problem, not a completions-contract failure, so
        # report it as such instead of emitting 15 misleading failures.
        st, _, raw = completions({"prompt": "The capital of France is", "max_tokens": 8,
                                  "temperature": 0.0})
        probe_text = ""
        try:
            probe_text = parse_json(raw)["choices"][0]["text"]
        except Exception:
            pass
        if probe_text.strip() == "" and "Rudy C11 pure GGUF engine" in server_log_text():
            print("[BLOCKED] the server is running the pure-C GGUF engine (no llama.cpp "
                  "driver beside the executable) and it produced no tokens, so this gate "
                  "cannot judge the completions contract. Deploy llama.dll + ggml*.dll "
                  "next to build/Release/rudy.exe (or set RUDY_LLAMA_DLL to an absolute "
                  "llama.dll) and re-run.")
            return 3

        base_req = {"prompt": "The capital of France is", "max_tokens": 24,
                    "temperature": 0.0, "top_p": 1.0}

        # T1 non-stream envelope
        st, ctype, raw = completions(dict(base_req))
        try:
            j = parse_json(raw)
            ch = (j.get("choices") or [{}])[0]
            text = ch.get("text", "")
            usage = j.get("usage") or {}
            ok = (st == 200 and j.get("object") == "text_completion"
                  and isinstance(text, str) and text.strip() != ""
                  and ch.get("finish_reason") in ("stop", "length")
                  and isinstance(usage.get("prompt_tokens"), int)
                  and isinstance(usage.get("completion_tokens"), int)
                  and usage.get("total_tokens") == usage["prompt_tokens"] + usage["completion_tokens"]
                  and str(j.get("id", "")).startswith("cmpl-"))
            record("T1 non-stream envelope", ok, "%s text=%r finish=%r usage=%s"
                   % (st, text[:40], ch.get("finish_reason"), usage), base_req, j)
        except Exception as e:
            record("T1 non-stream envelope", False, "bad response: %s" % e, base_req,
                   raw[:800].decode("utf-8", "replace"))

        # T3 greedy determinism (needs T1's text for T4)
        greedy_text = ""
        st, ctype, raw = completions(dict(base_req))
        st2, _, raw2 = completions(dict(base_req))
        try:
            t1 = parse_json(raw)["choices"][0]["text"]
            t2 = parse_json(raw2)["choices"][0]["text"]
            greedy_text = t1
            ok = st == 200 and st2 == 200 and t1 == t2 and t1.strip() != ""
            record("T3 greedy determinism", ok, "%s/%s identical=%s text=%r"
                   % (st, st2, t1 == t2, t1[:40]), base_req, {"run1": t1, "run2": t2})
        except Exception as e:
            record("T3 greedy determinism", False, "bad response: %s" % e)

        # T2 length finish reason: a counting prompt cannot emit EOG this fast
        len_req = {"prompt": "Continue the sequence with bare numbers only: 1 2 3 4 5 6",
                   "max_tokens": 6, "temperature": 0.0, "top_p": 1.0}
        st, _, raw = completions(dict(len_req))
        try:
            j = parse_json(raw)
            ch = j["choices"][0]
            ok = st == 200 and ch["finish_reason"] == "length"
            record("T2 finish_reason length", ok, "%s finish=%r text=%r"
                   % (st, ch["finish_reason"], ch.get("text", "")[:40]), len_req, j)
        except Exception as e:
            record("T2 finish_reason length", False, "bad response: %s" % e)

        # T4 stop enforcement, non-stream. Use a prefix of the greedy output as
        # the stop string: a correct server truncates at offset 0.
        stop_req = None
        if greedy_text.strip():
            stop_seq = greedy_text[:4]
            stop_req = dict(base_req, stop=stop_seq)
            st, _, raw = completions(dict(stop_req))
            try:
                j = parse_json(raw)
                ch = j["choices"][0]
                text = ch.get("text", "")
                ok = (st == 200 and ch["finish_reason"] == "stop"
                      and stop_seq not in text)
                record("T4 stop truncates", ok, "%s stop=%r text=%r finish=%r"
                       % (st, stop_seq, text[:40], ch["finish_reason"]), stop_req, j)
            except Exception as e:
                record("T4 stop truncates", False, "bad response: %s" % e)
        else:
            record("T4 stop truncates", False, "no greedy text to derive a stop from")

        # T5 echo prepends the prompt
        echo_req = {"prompt": "The capital of France is", "max_tokens": 8,
                    "temperature": 0.0, "top_p": 1.0, "echo": True}
        st, _, raw = completions(dict(echo_req))
        try:
            j = parse_json(raw)
            text = j["choices"][0]["text"]
            ok = st == 200 and text.startswith("The capital of France is")
            record("T5 echo prepends prompt", ok, "%s text=%r" % (st, text[:70]), echo_req, j)
        except Exception as e:
            record("T5 echo prepends prompt", False, "bad response: %s" % e)

        # T6 n choices
        n_req = {"prompt": "Name one colour:", "max_tokens": 8, "n": 3,
                 "temperature": 0.9, "top_p": 0.95}
        st, _, raw = completions(dict(n_req))
        try:
            j = parse_json(raw)
            choices = j.get("choices") or []
            idx = [c.get("index") for c in choices]
            texts = [c.get("text", "") for c in choices]
            ok = (st == 200 and len(choices) == 3 and idx == [0, 1, 2]
                  and all(isinstance(t, str) for t in texts)
                  and j["usage"]["completion_tokens"] >= 1)
            record("T6 n=3 real choices", ok, "%s count=%d idx=%s distinct=%d texts=%s"
                   % (st, len(choices), idx, len(set(texts)), [t[:16] for t in texts]),
                   n_req, j)
        except Exception as e:
            record("T6 n=3 real choices", False, "bad response: %s" % e)

        # T7 stream envelope
        stream_req = {"prompt": "The capital of France is", "max_tokens": 16,
                      "temperature": 0.0, "top_p": 1.0, "stream": True}
        st, ctype, raw = http("POST", "/v1/completions", dict(stream_req))
        events, done = read_sse(raw)
        try:
            finals = [e for e in events if any(c.get("finish_reason") for c in (e.get("choices") or []))]
            objs = [e.get("object") for e in events]
            data_chunks = [e for e in events
                           if any(c.get("finish_reason") is None for c in (e.get("choices") or []))]
            text = sse_text(data_chunks)
            ok = (st == 200 and "text/event-stream" in ctype and done
                  and len(events) >= 2 and all(o == "text_completion" for o in objs)
                  and len(finals) == 1
                  and finals[0]["choices"][0]["finish_reason"] in ("stop", "length")
                  and text.strip() != "")
            record("T7 stream SSE envelope", ok,
                   "%s ctype=%s events=%d data_chunks=%d done=%s finish=%r text=%r"
                   % (st, ctype.split(";")[0], len(events), len(data_chunks), done,
                      finals[0]["choices"][0]["finish_reason"] if finals else None, text[:40]),
                   stream_req, raw[:4000].decode("utf-8", "replace"))
        except Exception as e:
            record("T7 stream SSE envelope", False, "bad stream: %s" % e, stream_req,
                   raw[:800].decode("utf-8", "replace"))

        # T8 stream usage chunk
        usage_req = dict(stream_req, stream_options={"include_usage": True})
        st, ctype, raw = http("POST", "/v1/completions", dict(usage_req))
        events, done = read_sse(raw)
        try:
            usage_events = [e for e in events if isinstance(e.get("usage"), dict)]
            ok = False
            detail = "no usage chunk"
            if usage_events:
                u = usage_events[-1]["usage"]
                ok = (st == 200 and done and len(usage_events) == 1
                      and usage_events[-1].get("choices") == []
                      and isinstance(u.get("prompt_tokens"), int)
                      and isinstance(u.get("completion_tokens"), int)
                      and u.get("total_tokens") == u["prompt_tokens"] + u["completion_tokens"])
                detail = "%s usage=%s choices=%s" % (st, u, usage_events[-1].get("choices"))
            record("T8 stream include_usage", ok, detail, usage_req,
                   raw[-1500:].decode("utf-8", "replace"))
        except Exception as e:
            record("T8 stream include_usage", False, "bad stream: %s" % e)

        # T9 stream stop enforcement
        if greedy_text.strip():
            stop_seq = greedy_text[:4]
            sstop_req = dict(stream_req, stop=[stop_seq])
            st, ctype, raw = http("POST", "/v1/completions", dict(sstop_req))
            events, done = read_sse(raw)
            try:
                text = sse_text(events)
                finals = [e for e in events
                          if any(c.get("finish_reason") for c in (e.get("choices") or []))]
                ok = (st == 200 and done and stop_seq not in text
                      and len(finals) == 1
                      and finals[0]["choices"][0]["finish_reason"] == "stop")
                record("T9 stream stop", ok, "%s done=%s stop=%r text=%r finish=%r"
                       % (st, done, stop_seq, text[:40],
                          finals[0]["choices"][0]["finish_reason"] if finals else None),
                       sstop_req, raw[:4000].decode("utf-8", "replace"))
            except Exception as e:
                record("T9 stream stop", False, "bad stream: %s" % e)
        else:
            record("T9 stream stop", False, "no greedy text to derive a stop from")

        # T10 honest 400s
        bad_log = {"prompt": "hi", "max_tokens": 4, "logprobs": 5}
        st, _, raw = completions(dict(bad_log))
        ok = structured_error(raw, st, 400, "logprobs")
        record("T10a 400 logprobs", ok, "%s body=%s" % (st, raw[:200].decode("utf-8", "replace")),
               bad_log, raw[:600].decode("utf-8", "replace"))

        bad_n = {"prompt": "hi", "max_tokens": 4, "n": 2, "stream": True}
        st, _, raw = completions(dict(bad_n))
        ok = structured_error(raw, st, 400, "n")
        record("T10b 400 stream+n>1", ok, "%s body=%s" % (st, raw[:200].decode("utf-8", "replace")),
               bad_n, raw[:600].decode("utf-8", "replace"))

        bad_suffix = {"prompt": "hi", "max_tokens": 4, "suffix": " world"}
        st, _, raw = completions(dict(bad_suffix))
        ok = structured_error(raw, st, 400, "suffix")
        record("T10c 400 suffix", ok, "%s body=%s" % (st, raw[:200].decode("utf-8", "replace")),
               bad_suffix, raw[:600].decode("utf-8", "replace"))

        # T11 "logprobs": null is not a request
        null_log = {"prompt": "The capital of France is", "max_tokens": 4,
                    "temperature": 0.0, "logprobs": None}
        st, _, raw = completions(dict(null_log))
        ok = st == 200
        record("T11 logprobs null accepted", ok, "%s" % st, null_log,
               raw[:400].decode("utf-8", "replace"))

        # T12 seeded determinism, only when the backend can honour a seed
        seed_req = {"prompt": "Name one colour:", "max_tokens": 8,
                    "temperature": 0.9, "seed": 1234}
        st, _, raw_a = completions(dict(seed_req))
        st2, _, raw_b = completions(dict(seed_req))
        chain_missing = "native sampler backend is unavailable" in server_log_text()
        if chain_missing:
            print("[SKIP] T12 seeded determinism   engine reported no native sampler "
                  "chain; seed is documented as not applied")
            results.append({"name": "T12 seeded determinism", "ok": None,
                            "detail": "skipped: no native sampler backend"})
        else:
            try:
                ja = parse_json(raw_a)
                jb = parse_json(raw_b)
                ta = ja["choices"][0]["text"]
                tb = jb["choices"][0]["text"]
                ok = st == 200 and st2 == 200 and ta == tb
                record("T12 seeded determinism", ok, "%s/%s identical=%s text=%r"
                       % (st, st2, ta == tb, ta[:40]), seed_req, {"run1": ja, "run2": jb})
            except Exception as e:
                record("T12 seeded determinism", False, "bad response: %s" % e)

        # T13 alive
        st, _, raw = http("GET", "/health", timeout=10)
        try:
            j = parse_json(raw)
            ok = st == 200 and j.get("status") == "ok"
            record("T13 health after pass", ok, "%s status=%s" % (st, j.get("status")))
        except Exception as e:
            record("T13 health after pass", False, "invalid JSON: %s" % e)

    finally:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        logf.close()

    failed = [r for r in results if r["ok"] is False]
    skipped = [r for r in results if r["ok"] is None]
    total = len(results) - len(skipped)
    print("\n%d/%d passed, %d skipped" % (total - len(failed), total, len(skipped)))

    summary = {"port": PORT, "model": MODEL,
               "passed": total - len(failed), "total": total,
               "skipped": [r["name"] for r in skipped],
               "failed": [r["name"] for r in failed],
               "results": results}
    with open(os.path.join(EVIDENCE, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(EVIDENCE, "transcript.jsonl"), "w", encoding="utf-8") as f:
        for row in transcript:
            f.write(json.dumps(row) + "\n")
    try:
        with open(SERVER_LOG, encoding="utf-8", errors="replace") as src, \
                open(os.path.join(EVIDENCE, "server.log"), "w", encoding="utf-8") as dst:
            dst.write(src.read())
    except OSError:
        pass

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
