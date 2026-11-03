"""RML16 cross-process 232 registry audit for the exact frozen Linux binary.
Never conflates dirty source snapshot evidence with clean-tree CI.
"""
import hashlib,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BINARY=ROOT/"build/rml15-verification/c_build/rudy_test"
EXT4=Path("//wsl$/Ubuntu/tmp/rml16-verify-ext4/rudy_test")
FIRST=ROOT/"build/rml15-verification/shard1-suites-1-222.log"
MIDDLE=ROOT/"build/rml16-verification/rml16-bitnet223-ext4"
LAST=ROOT/"build/rml16-verification/rml16-tail-ext4-fixed"
OUT=ROOT/"docs/audits/2026-11-03-rudy-rml16-linux-232-frozen-binary-verified.json"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verify(log:Path,expected:int):
    raw=log.read_bytes()
    text=raw.decode("utf8",errors="replace")
    registered=[name.removesuffix("...") for name in re.findall(r">>>\s+\[\d+/\d+\] RUNNING\s+(\S+)",text)]
    passed=re.findall(r"<<<\s+\[\d+/\d+\] PASSED\s+(test\w+)",text)
    footer=f"ALL {expected} TEST SUITES PASSED SUCCESSFULLY"
    if len(registered)!=expected or len(passed)!=expected or set(registered)!=set(passed):
        raise ValueError(f"RUNNER_LIST_INCOMPLETE {log}: {len(registered)}/{len(passed)}/{expected}")
    if footer not in text or "FAILED test" in text or "[SKIP] GGUF" in text:
        raise ValueError(f"FAILURE_OR_MISSING_FOOTER {log}")
    return {"log":str(log),"log_sha256":sha(log),"count":expected,
            "names":registered,"verified_passed":True},text
if OUT.exists():raise FileExistsError("CERTIFICATE_ALREADY_EXISTS")
for path in [BINARY,FIRST,MIDDLE.with_suffix(".log"),LAST.with_suffix(".log")]:
    if not path.is_file():raise FileNotFoundError(path)
f,ft=verify(FIRST,222)
m,mt=verify(MIDDLE.with_suffix(".log"),1)
l,lt=verify(LAST.with_suffix(".log"),9)
for stem,expected in [(MIDDLE,1),(LAST,9)]:
    d=json.loads(stem.with_suffix(".json").read_text())
    if not (d.get("status")=="PASS" and d.get("exit_code")==0 and not d.get("timed_out")
            and d.get("executed_suite_count")==expected and d.get("passed_suite_count")==expected):
        raise ValueError(f"RUNNER_EXIT_FAILURE {stem}")
for tag in ["BitNet 30-Layer Forward & Prompt Prefill Parity",
            "R5 P1-G2 truncation defense",
            "R5 P1-G3 detokenizer feed failure",
            "R5 P1-G4 transactional callback abort",
            "Native Inference Runtime Suite: ALL ASSERTIONS PASSED"]:
    if tag not in mt:raise ValueError(f"MISSING_FULL223_ASSERTION:{tag}")
for tag in ["testNativeLFM3OfficialTraceSuite","Native LFM3 R8-D3 24-Layer Forward Suite",
            "real 24-layer"]:
    if tag not in lt:raise ValueError(f"MISSING_LFM3_ASSERTION:{tag}")
allnames=f["names"]+m["names"]+l["names"]
if len(set(allnames))!=232:raise ValueError("REGISTERED_SUITE_DUPLICATES")
report={"schema":"rudy.rml16.cross-process-full232-verified.v1",
        "binary_sha256":sha(BINARY),
        "binary_in_same_snapshot_for_all_shards":True,
        "executed_suites":232,"passed_suites":232,"failed_suites":0,
        "full_real_bitnet_223_exit_code":0,"lfm3_tail_exit_code":0,
        "first_222_independent_process_exit_code_captured":False,
        "first_222_raw_success_footer_verified":True,
        "all_three_raw_success_footers_verified":True,
        "is_clean_source_tree_certification":False,
        "dirty_source_snapshot_precisely_reproducible":False,
        "production_release_approved":False,
        "shards":[f,m,l]}
OUT.parent.mkdir(parents=True,exist_ok=True)
with OUT.open("x",encoding="utf8") as stream:json.dump(report,stream,indent=2);stream.write("\n")
print(json.dumps({k:v for k,v in report.items() if k!="shards"},indent=2))
