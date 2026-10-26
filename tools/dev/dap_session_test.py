#!/usr/bin/env python3
"""dap_session_test.py - end-to-end DAP acceptance for P3-3 (Task 36).

Drives a REAL `rudy dap examples/27_asyncio_coroutines.rdy` session:

  initialize -> launch -> setBreakpoints(line 25) -> configurationDone
  -> expect stopped(breakpoint) at line 25
  -> stackTrace (1 frame, <module>) -> scopes -> variables(globals contain task1)
  -> evaluate(task1) -> continue -> exited + terminated -> disconnect

Transport: requests go to the child's stdin (pipe); the child's stdout is
redirected to a temp FILE and polled - the same "redirect stdout to a file
before concluding anything" protocol the project learned in P2-10 (pipe +
reader-thread starvation on Windows made the threaded variant unreliable).
Prints [t36-dap-e2e] N. name ... OK/FAIL lines; exit 0 only when all pass.

Usage: python tools/dev/dap_session_test.py [script.rdy]
"""

import json
import os
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUDY = os.path.join(REPO, "rudy.exe")
DEFAULT_SCRIPT = os.path.join(REPO, "examples", "27_asyncio_coroutines.rdy")

tests = []
fails = 0


def check(cond, name, extra=""):
    global fails
    tests.append(name)
    ok = bool(cond)
    if not ok:
        fails += 1
    print(f"[t36-dap-e2e] {len(tests)}. {name} ... {'OK' if ok else 'FAIL'}"
          + (f" ({extra})" if extra and not ok else ""), flush=True)
    return ok


class DapSession:
    """Lockstep DAP driver: stdin pipe in, stdout polled from a file."""

    def __init__(self, exe, script):
        fd, self.out_path = tempfile.mkstemp(prefix="t36_dap_", suffix=".out")
        os.close(fd)
        self.out_file = open(self.out_path, "wb")
        self.proc = subprocess.Popen(
            [exe, "dap", script],
            stdin=subprocess.PIPE, stdout=self.out_file,
            stderr=subprocess.DEVNULL)
        self.offset = 0
        self.buf = b""
        self.responses = {}
        self.events = []
        self._seq = 0

    def send(self, command, args=None):
        self._seq += 1
        msg = {"seq": self._seq, "type": "request", "command": command}
        if args is not None:
            msg["arguments"] = args
        body = json.dumps(msg).encode("utf-8")
        self.proc.stdin.write(b"Content-Length: "
                              + str(len(body)).encode() + b"\r\n\r\n" + body)
        self.proc.stdin.flush()
        return self._seq

    def pump(self):
        with open(self.out_path, "rb") as f:
            f.seek(self.offset)
            chunk = f.read()
        if not chunk:
            return
        self.offset += len(chunk)
        self.buf += chunk
        while True:
            idx = self.buf.find(b"\r\n\r\n")
            if idx < 0:
                break  # partial header: keep whole buf, wait for more
            header = self.buf[:idx].decode("utf-8", "replace")
            clen = None
            for line in header.split("\r\n"):
                if line.lower().startswith("content-length:"):
                    clen = int(line.split(":", 1)[1].strip())
            if clen is None:
                self.buf = b""
                break
            total = idx + 4 + clen
            if len(self.buf) < total:
                break
            body = self.buf[idx + 4: total]
            self.buf = self.buf[total:]
            try:
                msg = json.loads(body.decode("utf-8", "replace"))
            except Exception:
                continue
            if msg.get("type") == "response" and "request_seq" in msg:
                self.responses[msg["request_seq"]] = msg
            else:
                self.events.append(msg)

    def wait_response(self, want_id, timeout=15):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.pump()
            if want_id in self.responses:
                return self.responses[want_id]
            time.sleep(0.05)
        return None

    def wait_event(self, event, timeout=25):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.pump()
            for i, ev in enumerate(self.events):
                if ev.get("event") == event:
                    return self.events.pop(i)
            time.sleep(0.05)
        return None

    def close(self, timeout=10):
        try:
            self.send("disconnect", {})
        except OSError:
            pass
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.out_file.close()
        try:
            os.unlink(self.out_path)
        except OSError:
            pass
        return self.proc.returncode


def main():
    script = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SCRIPT
    exe = RUDY if os.path.exists(RUDY) else "rudy"
    print(f"[t36-dap-e2e] target: {exe} dap {script}", flush=True)

    s = DapSession(exe, script)

    # initialize
    rid = s.send("initialize", {"adapterID": "rudy"})
    init = s.wait_response(rid)
    check(init is not None and init.get("success") is True, "initialize response")
    check(init is not None and init.get("body", {}).get("supportsConfigurationDoneRequest") is True,
          "initialize capabilities")

    # launch + breakpoints + configurationDone
    rid = s.send("launch", {"program": script})
    launch = s.wait_response(rid)
    check(launch is not None and launch.get("success") is True, "launch response")
    rid = s.send("setBreakpoints", {
        "source": {"name": os.path.basename(script), "path": script},
        "breakpoints": [{"line": 33}],
    })
    sbp = s.wait_response(rid)
    bp_ok = (sbp is not None and sbp.get("success") is True
             and sbp.get("body", {}).get("breakpoints", [{}])[0].get("verified") is True)
    check(bp_ok, "setBreakpoints verified at line 33")
    rid = s.send("configurationDone", {})
    cdone = s.wait_response(rid)
    check(cdone is not None and cdone.get("success") is True, "configurationDone response")

    # stopped(breakpoint)
    stopped = s.wait_event("stopped")
    check(stopped is not None and stopped.get("body", {}).get("reason") == "breakpoint",
          "stopped(breakpoint) event")

    # stackTrace
    rid = s.send("stackTrace", {"threadId": 1})
    st = s.wait_response(rid)
    frames = st.get("body", {}).get("stackFrames", []) if st else []
    check(len(frames) >= 1, "stackTrace has frames")
    check(frames and frames[0].get("line") == 33, "top frame at line 33",
          extra=str(frames[:1]))

    # scopes + variables (globals)
    rid = s.send("scopes", {"frameId": 0})
    sc = s.wait_response(rid)
    scopes = sc.get("body", {}).get("scopes", []) if sc else []
    globals_ref = None
    locals_ref = None
    for scope in scopes:
        if scope.get("name") == "Globals":
            globals_ref = scope.get("variablesReference")
        if scope.get("name") == "Locals":
            locals_ref = scope.get("variablesReference")
    check(globals_ref is not None, "scopes expose Globals")
    rid = s.send("variables", {"variablesReference": globals_ref or 0})
    variables = s.wait_response(rid)
    names = [v.get("name") for v in (variables.get("body", []) if variables else [])]
    check("task1" in names, "globals expose task1", extra=str(names[:12]))

    # evaluate (globals parity with rdb `p`)
    rid = s.send("evaluate", {"expression": "task1", "frameId": 0})
    ev = s.wait_response(rid)
    check(ev is not None and ev.get("success") is True, "evaluate task1")

    # locals scope
    check(locals_ref is not None, "scopes expose Locals")
    rid = s.send("variables", {"variablesReference": locals_ref or 0})
    lv = s.wait_response(rid)
    check(lv is not None and isinstance(lv.get("body"), list), "variables(locals) list")

    # clear breakpoints mid-session (the bp line re-fires on asyncio
    # re-entries), then continue to completion
    rid = s.send("setBreakpoints", {
        "source": {"name": os.path.basename(script), "path": script},
        "breakpoints": [],
    })
    sbp2 = s.wait_response(rid)
    check(sbp2 is not None and sbp2.get("success") is True,
          "setBreakpoints clear mid-session")
    rid = s.send("continue", {})
    cont = s.wait_response(rid)
    check(cont is not None and cont.get("success") is True, "continue response")
    exited = s.wait_event("exited")
    check(exited is not None and exited.get("body", {}).get("exitCode") == 0,
          "exited with code 0")
    terminated = s.wait_event("terminated")
    check(terminated is not None, "terminated event")

    # disconnect
    rc = s.close()
    check(rc == 0, "clean disconnect exit", extra=str(rc))

    print(f"[t36-dap-e2e] {'PASS' if fails == 0 else 'FAIL'} "
          f"({len(tests) - fails}/{len(tests)})", flush=True)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
