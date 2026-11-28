# Rudy Lang R8-E23 - Suite 223 Timeout Isolation

Date: 2026-11-02 (Asia/Jakarta)
Workspace: <REPO>, master, in-place only.
Verdict: DIAGNOSTIC WORK PASS; full 232-suite release gate INCOMPLETE / NO-GO.

## Diagnosis

Rudy registers 232 first-party test suites; index 223 is testNativeInferenceSuite, which includes real BitNet b1.58 I2_S GGUF forward, prefill, F32 and I8_S parity, and a costly R5 native generation suite with high-level text-generation, truncation, and callback abort cases. It is not an LFM3 streaming regression.

Previously recorded:
- 2026-11-02-rudy-e22-full-suite.json: full 232-suite runner timed out at 180.36 sec; 222 passed and suite 223 had begun. No final summary.
- 2026-11-02-rudy-e22-native-inference-suite.json: isolated suite 223 timed out at 340.328 sec after R5 streaming-detokenizer passed, before subsequent text generation completed.
- 2026-11-02-rudy-e22-tail-suites.json: 9/9 suites 224–232 passed on a FROZEN earlier binary. This does not certify current build.

New R8-E23 observations:
- Suite 223 probe of shared binary: TIMEOUT at 45.64 sec, after BitNet R4 single-layer parity. No assertion failure in logged segment.
- Shared release executable was locked by another Rudy process with command line 'rudy_test.exe 223 223'. It was NOT stopped. A separate build was made in build/r8e23_diagnostics (not a Git worktree), and MSVC Release build succeeded.
- Diagnostic build isolated suite 223 timed out after 160.609 sec; R4 30-layer full-forward and Indonesian I8_S parity had passed.
- Same diagnostics binary with explicit per-stage CPU trace timed out after 165.516 sec. Marker '30-layer-forward-start' at 34.535 process CPU seconds, 'R5-generation-start' at 154.478 CPU seconds. Thus R4 full-model/prefill stage consumed approximately 119.94 process CPU seconds. No logged assertion error; R5 is only starting when short timeout expires.
- The fact that earlier run progressed farther at 340 sec is consistent with an expensive workload, not proof of a deadlock or of suite success. R5 may still have an actual defect after these markers, so it must be completed.

## Improvements delivered

1. tools/ai/rudy_r8e23_suite_runner.py runs only named/numbered first-party Rudy suites with independent time budgets and process isolation. It stores immutable executable SHA256, registered count, suite name/order, return code, timeout flag, complete per-suite log, elapsed time and JSON manifest.
2. Strict PASS contract: exact suite PASS line AND 'ALL 1 TEST SUITES PASSED' summary AND exit code zero. Partial progress is NOT PASS. Timeout kills only the runner-owned test process tree and does not kill another agent's running Rudy.
3. A '--resume' mode rechecks executable SHA, suite list and order, timeout, tracing flag and original successful log content. Only verified PASS entries can be reused. Incompatible source executable hash is rejected.
4. Diagnostic tracing in tests/test_suite_native_inference.c and tests/test_native_bitnet_generation.c is opt-in via RUDY_NATIVE_R8E23_TRACE=1, or runner --trace-native. No assertions, test payloads or test execution order are skipped.
5. Four strict runner unit tests PASS. Live current native Chat and Generate suites PASS 2/2 with recorded exit code. Separate diagnostics binary native Chat PASS, followed by successful proof of '--resume' validation of that PASS entry. A resume attempt against a changed binary correctly failed closed.
6. git diff --check passed on the modified C tests.

Evidence:
- docs/audits/2026-11-02-rudy-r8e23-native-fast-suite.json
- docs/audits/2026-11-02-rudy-r8e23-native-inference-45s.json
- docs/audits/2026-11-02-rudy-r8e23-diagnostics-probe.json
- docs/audits/2026-11-02-rudy-r8e23-traced-probe.json
- docs/audits/2026-11-02-rudy-r8e23-resume-proof.json

## Mandatory next gates

1. Run isolated suite 223 from a verified source snapshot with an honest per-suite time budget, e.g. 900 to 1200 seconds; keep native trace enabled. Investigate any true assertion failure before marking PASS.
2. Run remaining suites 1 through 232 on one identical executable SHA, saving each log. Use --resume if interrupted; do not merge unrelated frozen-executable passes.
3. Compare real native BitNet generation against expected GGUF output and transactional rollback when it finishes. Do not weaken assertions or omit heavy tests.
4. Run Instabox 4 vCPU/8GiB p50/p95, peak RSS, multi-session fairness and independent BF16 long-context quality separately. Those gates remain NO-GO.
5. No blanket git stage/reset/clean, no new worktree, no process-wide kills and no commit or push in this step.

Example:
python tools/ai/rudy_r8e23_suite_runner.py --binary build/r8e23_diagnostics/Release/rudy_test.exe --suite testNativeInferenceSuite --timeout 1200 --trace-native --output docs/audits/rudy-r8e23-suite223-final.json

For full 232 matrix, run from the same binary hash with --start 1 --end 232 --timeout 1200, then --resume on interruption.
