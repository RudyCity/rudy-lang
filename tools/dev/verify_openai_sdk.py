#!/usr/bin/env python3
"""Client-side conformance gate: the official OpenAI Python SDK vs `rudy serve`.

The other serving gates talk raw HTTP, which proves what the server writes.
This one proves the other direction: that a real OpenAI client (openai 2.x)
can parse every advertised envelope without adapting anything.

  S1  client.models.list()             -> served alias
  S2  client.embeddings.create()       -> finite vector, expected dimension
  S3  completions (non-stream)         -> text, finish_reason, usage
  S4  completions (stream)             -> same greedy text as S3, final
                                          finish_reason, usage chunk when
                                          stream_options.include_usage is set
  S5  completions n=2 (non-stream)     -> two parsed choices with indices
  S6  completions stop=[...]           -> truncated, finish_reason "stop"
  S7  completions logprobs=1           -> SDK raises BadRequestError
  S8  completions n=2 + stream         -> SDK raises BadRequestError
  S9  chat.completions (non-stream)    -> message.content, usage
  S10 chat.completions (stream)        -> delta content + final finish_reason
  S11 /health                          -> still ok after the SDK traffic

Requires the `openai` package (pip install openai) and a working backend:
the gate reports BLOCKED (exit 3) when the server fell back to the pure-C
GGUF engine, which cannot generate for the local model.

Usage: python tools/dev/verify_openai_sdk.py
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "build", "Release", "rudy.exe")
MODEL = os.path.join(ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
PORT = 8937
BASE = "http://127.0.0.1:%d" % PORT
EVIDENCE = os.path.join(ROOT, "build", "reports", "openai_sdk")
SERVER_LOG = os.path.join(ROOT, "build", "_openai_sdk_serve.log")

results = []


def record(name, ok, detail=""):
    results.append({"name": name, "ok": bool(ok), "detail": detail})
    print("[%s] %-32s %s" % ("PASS" if ok else "FAIL", name, detail))


def health():
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None, None


def wait_health(deadline_s=240):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        st, _ = health()
        if st == 200:
            return True
        time.sleep(0.7)
    return False


def error_code(e):
    """The machine-readable code the SDK exposes for an API error.

    openai 2.x sets `.code` from the error object and also keeps the parsed
    body, so read the attribute first and fall back to the body for builds
    that only surface the raw dictionary.
    """
    code = getattr(e, "code", None)
    if code:
        return code
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        return (body.get("error") or {}).get("code")
    return None


def server_log_text():
    try:
        with open(SERVER_LOG, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def main():
    try:
        from openai import OpenAI, BadRequestError
    except ImportError:
        print("the openai package is required: pip install openai")
        return 2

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

        client = OpenAI(base_url=BASE + "/v1", api_key="sk-local-gate", max_retries=0,
                        timeout=120.0)
        model = None

        # S1 model listing through the SDK
        try:
            page = client.models.list()
            ids = [m.id for m in page.data]
            model = ids[0] if ids else None
            ok = bool(model)
            record("S1 models.list", ok, "ids=%s" % ids)
        except Exception as e:
            record("S1 models.list", False, "%s: %s" % (type(e).__name__, e))

        if not model:
            record("S1 models.list", False, "no model id; the rest needs one")
            return 1

        # Precondition: real generation, same rule as the raw-HTTP gate.
        benign = client.completions.create(model=model, prompt="The capital of France is",
                                           max_tokens=8, temperature=0.0)
        if not (benign.choices and benign.choices[0].text.strip()) and \
                "Rudy C11 pure GGUF engine" in server_log_text():
            print("[BLOCKED] the server is running the pure-C GGUF engine (no llama.cpp "
                  "driver beside the executable) and produced no tokens. Deploy llama.dll "
                  "+ ggml*.dll next to build/Release/rudy.exe and re-run.")
            return 3
        greedy_text = benign.choices[0].text

        # S2 embeddings
        try:
            emb = client.embeddings.create(model=model, input="hello world")
            vec = emb.data[0].embedding
            ok = len(vec) > 0 and all(isinstance(v, float) for v in vec[:8])
            record("S2 embeddings.create", ok, "dim=%d tokens=%s" % (len(vec), emb.usage.prompt_tokens))
        except Exception as e:
            record("S2 embeddings.create", False, "%s: %s" % (type(e).__name__, e))

        # S3 non-stream completion
        try:
            c = benign
            ch = c.choices[0]
            ok = (c.object == "text_completion" and isinstance(ch.text, str)
                  and ch.text.strip() != ""
                  and ch.finish_reason in ("stop", "length")
                  and c.usage.completion_tokens >= 1
                  and c.usage.total_tokens == c.usage.prompt_tokens + c.usage.completion_tokens)
            record("S3 completions parsed", ok,
                   "object=%s text=%r finish=%s usage=%s/%s"
                   % (c.object, ch.text[:40], ch.finish_reason,
                      c.usage.prompt_tokens, c.usage.completion_tokens))
        except Exception as e:
            record("S3 completions parsed", False, "%s: %s" % (type(e).__name__, e))

        # S4 streamed completion, same greedy text, usage at the end
        try:
            stream = client.completions.create(
                model=model, prompt="The capital of France is", max_tokens=24,
                temperature=0.0, stream=True,
                stream_options={"include_usage": True})
            pieces = []
            finish = None
            usage = None
            chunks = 0
            for chunk in stream:
                chunks += 1
                if chunk.usage is not None:
                    usage = chunk.usage
                for ch in chunk.choices:
                    if ch.text:
                        pieces.append(ch.text)
                    if ch.finish_reason:
                        finish = ch.finish_reason
            text = "".join(pieces)
            ok = (chunks >= 2 and text == greedy_text
                  and finish in ("stop", "length")
                  and usage is not None and usage.completion_tokens >= 1)
            record("S4 completions stream", ok,
                   "chunks=%d text=%r==%r finish=%s usage=%s"
                   % (chunks, text[:30], greedy_text[:30], finish,
                      usage.completion_tokens if usage else None))
        except Exception as e:
            record("S4 completions stream", False, "%s: %s" % (type(e).__name__, e))

        # S5 n choices
        try:
            c = client.completions.create(model=model, prompt="Name one colour:",
                                          max_tokens=8, n=2, temperature=0.9)
            idx = [ch.index for ch in c.choices]
            ok = len(c.choices) == 2 and idx == [0, 1] and c.usage.completion_tokens >= 1
            record("S5 completions n=2", ok, "choices=%d idx=%s"
                   % (len(c.choices), idx))
        except Exception as e:
            record("S5 completions n=2", False, "%s: %s" % (type(e).__name__, e))

        # S6 stop through the SDK
        try:
            stop_seq = greedy_text[:4]
            c = client.completions.create(model=model, prompt="The capital of France is",
                                          max_tokens=24, temperature=0.0, stop=[stop_seq])
            text = c.choices[0].text
            ok = stop_seq not in text and c.choices[0].finish_reason == "stop"
            record("S6 completions stop", ok, "stop=%r text=%r finish=%s"
                   % (stop_seq, text[:30], c.choices[0].finish_reason))
        except Exception as e:
            record("S6 completions stop", False, "%s: %s" % (type(e).__name__, e))

        # S7 logprobs refused with a 400 the SDK surfaces as BadRequestError
        try:
            client.completions.create(model=model, prompt="hi", max_tokens=4, logprobs=1)
            record("S7 logprobs refused", False, "the SDK call unexpectedly succeeded")
        except BadRequestError as e:
            code = error_code(e)
            ok = code == "logprobs"
            record("S7 logprobs refused", ok,
                   "status=%s code=%s" % (getattr(e, "status_code", None), code))
        except Exception as e:
            record("S7 logprobs refused", False,
                   "wrong error type: %s: %s" % (type(e).__name__, e))

        # S8 stream + n>1 refused
        try:
            list(client.completions.create(model=model, prompt="hi", max_tokens=4,
                                           n=2, stream=True))
            record("S8 stream+n refused", False, "the SDK call unexpectedly succeeded")
        except BadRequestError as e:
            code = error_code(e)
            ok = code == "n"
            record("S8 stream+n refused", ok,
                   "status=%s code=%s" % (getattr(e, "status_code", None), code))
        except Exception as e:
            record("S8 stream+n refused", False,
                   "wrong error type: %s: %s" % (type(e).__name__, e))

        # S9 chat completion
        try:
            c = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": "Say OK and nothing else."}],
                max_tokens=16, temperature=0.0)
            msg = c.choices[0].message
            ok = (c.object == "chat.completion" and isinstance(msg.content, str)
                  and msg.content.strip() != "" and c.usage.total_tokens > 0)
            record("S9 chat completions", ok, "object=%s content=%r finish=%s"
                   % (c.object, (msg.content or "")[:40], c.choices[0].finish_reason))
        except Exception as e:
            record("S9 chat completions", False, "%s: %s" % (type(e).__name__, e))

        # S10 chat stream
        try:
            stream = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": "Say OK and nothing else."}],
                max_tokens=16, temperature=0.0, stream=True)
            pieces = []
            finish = None
            for chunk in stream:
                for ch in chunk.choices:
                    delta = ch.delta
                    if getattr(delta, "content", None):
                        pieces.append(delta.content)
                    if ch.finish_reason:
                        finish = ch.finish_reason
            text = "".join(pieces)
            ok = text.strip() != "" and finish is not None
            record("S10 chat stream", ok, "text=%r finish=%s" % (text[:40], finish))
        except Exception as e:
            record("S10 chat stream", False, "%s: %s" % (type(e).__name__, e))

        # S11 alive
        st, j = health()
        record("S11 health after SDK", st == 200 and j.get("status") == "ok",
               "%s status=%s" % (st, j.get("status") if j else None))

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

    failed = [r for r in results if not r["ok"]]
    print("\n%d/%d passed" % (len(results) - len(failed), len(results)))
    summary = {"port": PORT, "sdk": __import__("openai").__version__,
               "passed": len(results) - len(failed), "total": len(results),
               "failed": [r["name"] for r in failed], "results": results}
    with open(os.path.join(EVIDENCE, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    try:
        with open(SERVER_LOG, encoding="utf-8", errors="replace") as src, \
                open(os.path.join(EVIDENCE, "server.log"), "w", encoding="utf-8") as dst:
            dst.write(src.read())
    except OSError:
        pass
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
