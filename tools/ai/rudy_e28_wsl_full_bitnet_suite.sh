#!/usr/bin/env bash
# E28 POSIX unpartitioned #223, native WSL ext4 GGUF, bounded live process.
# IMPORTANT: WSL smoke != production InstaBox 4vCPU/8GiB certification.
set -uo pipefail
exe="/tmp/rudy-e28-linux-build/rudy_test"
model_dir="/tmp/rudy-e28-model-run"
report="/mnt/g/project/rudy-lang/docs/audits/2026-11-02-rudy-e28-linux-full-suite-223.json"
log="/tmp/rudy-e28-linux-full-suite-223.log"
test -x "$exe" || exit 12
test -s "$model_dir/models/ggml-model-i2_s.gguf" || exit 13
cd "$model_dir" || exit 14
unset RUDY_NATIVE_INFERENCE_PART RUDY_NATIVE_FORWARD_PART RUDY_BITNET_R5_PART RUDY_BITNET_R5_FAILURE_PART
export RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1
export RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32=4
export RUDY_BITNET_PARALLEL_CPU_BUDGET=4
start="$(date +%s)"
timeout --signal=TERM --kill-after=5s 480s "$exe" testNativeInferenceSuite > "$log" 2>&1
rc=$?
end="$(date +%s)"
python3 - "$report" "$log" "$rc" "$start" "$end" <<'PY'
import hashlib,json,pathlib,sys
report,log,code,started,finished=sys.argv[1:]
src=pathlib.Path(log).read_bytes()
needed=[
  b'BitNet 30-Layer Forward & Prompt Prefill Parity',
  b'R5 P1-G2 truncation defense',
  b'R5 P1-G3 detokenizer feed failure',
  b'R5 P1-G4 transactional callback abort',
  b'Native Inference Runtime Suite: ALL ASSERTIONS PASSED',
  b'Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY',
]
pass_ok=int(code)==0 and all(x in src for x in needed) and b'[SKIP]' not in src
result={
 'status':'PASS' if pass_ok else 'INCOMPLETE_OR_FAILED',
 'is_monolithic_232_suite_run':False,
 'is_unpartitioned_native_suite_223_run':True,
 'is_instabox_4vcpu_8gib_certification':False,
 'platform':'Ubuntu WSL2 Linux x86_64 GCC 13.3',
 'exe':"/tmp/rudy-e28-linux-build/rudy_test",
 'model_on_native_ext4':True,
 'env':{'RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32':'1',
        'RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32':'4',
        'RUDY_BITNET_PARALLEL_CPU_BUDGET':'4'},
 'exit_code':int(code),'elapsed_seconds_wall':int(finished)-int(started),
 'log_file':str(log),'log_sha256':hashlib.sha256(src).hexdigest(),
 'required_markers':[x.decode() for x in needed],
 'all_required_markers_present':all(x in src for x in needed),
 'no_skipped_fixture':b'[SKIP]' not in src,
 'limitations':['Windows-mounted source model copied to native ext4 for I/O fairness',
                'Shared WSL host is not Linux container 4vCPU cgroup quota',
                'Dirty working tree; frozen GCC-built binary; no clean CI']
}
pathlib.Path(report).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':result['status'],'exit':result['exit_code'],
                  'seconds':result['elapsed_seconds_wall'],'report':report}))
PY
exit "$rc"
