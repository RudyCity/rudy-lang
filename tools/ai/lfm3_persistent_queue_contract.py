#!/usr/bin/env python3
"""No-model, deterministic fail-closed contract tests for POSIX LFM3 queue CLI."""
from __future__ import annotations
import argparse
import subprocess

def run(exe,input_text,expected_code):
    result=subprocess.run([exe,"--dry-run"],input=input_text,text=True,
        capture_output=True,timeout=10,check=False)
    if result.returncode!=expected_code:
        raise AssertionError((result.returncode,expected_code,result.stdout,result.stderr))
    return result.stdout

def main():
    p=argparse.ArgumentParser()
    p.add_argument("executable")
    args=p.parse_args()
    exe=args.executable
    input_text="a\tone\na\ttwo\nb\tthree\nb\tfour\nc\tfive\nc\tsix\nFLUSH\nQUIT\n"
    a=run(args.executable,input_text,0)
    result=[s.split(" tenant=")[-1] for s in a.splitlines() if s.startswith("DRY_RESULT ")]
    assert result==["a","b","c","a","b","c"],result
    assert "EXIT_OK served=6 model_loads=0" in a
    b=run(args.executable,"a\tone\nFLUSH\nb\ttwo\nFLUSH\nQUIT\n",0)
    assert b.count("BATCH_OK jobs=1 model_reloads=0")==2
    assert "EXIT_OK served=2 model_loads=0" in b
    rejects=[
       ("a\tpending\nQUIT\n",8),
       ("b!ad\tX\nFLUSH\n",10),
       ("a\t\nFLUSH\n",10),
       ("a\t"+("x"*257)+"\nFLUSH\n",10),
       ("a\tok\n"*5+"FLUSH\n",10),
       ("x\tok\n"*13+"FLUSH\n",10),
       (("a\tok\n"*4)+("b\tok\n"*4)+("c\tok\n"*4)+"d\tok\nFLUSH\n",10),
       ("a\tok\nb\tok\nc\tok\nd\tok\ne\tok\nFLUSH\n",10),
       ("a\tok\n",12),
       ("a\t"+chr(27)+"bad\n",10),
    ]
    for bad,code in rejects:
        run(args.executable,bad,code)
    import os
    for bad in ("0", "-1", "600001", "abc", "1ms"):
        env=os.environ.copy()
        env["RUDY_LFM3_JOB_DEADLINE_MS"]=bad
        result=subprocess.run([args.executable,"--dry-run"],
            input="QUIT\n",text=True,capture_output=True,env=env,timeout=10)
        assert result.returncode==13,(bad,result.stdout,result.stderr)
    valid=os.environ.copy()
    valid["RUDY_LFM3_JOB_DEADLINE_MS"]="5000"
    good=subprocess.run([args.executable,"--dry-run"],input="QUIT\n",
        text=True,capture_output=True,env=valid,timeout=10)
    assert good.returncode==0

    # E31: queued-only cancellation cannot reach model execution or publish
    # a token. Reused slot gets a new, immutable ordinal, preserving safety.
    result=run(exe,
        "a\tone\nb\tone\nCANCEL 0\na\ttwo\nFLUSH\nQUIT\n",0)
    assert "CANCEL_OK ordinal=0 tenant=a" in result,result
    lines=[s for s in result.splitlines() if s.startswith("DRY_RESULT ")]
    assert lines==["DRY_RESULT ordinal=2 tenant=a",
                   "DRY_RESULT ordinal=1 tenant=b"],lines
    assert "BATCH_OK jobs=2 model_reloads=0" in result
    assert "EXIT_OK served=2 model_loads=0 canceled=1" in result

    # Reclaim a tenant lane after its final pending request is canceled.
    result=run(exe,
        "a\tone\nb\ttwo\nc\tthree\nd\tfour\n"
        "CANCEL 1\ne\tfive\nFLUSH\nQUIT\n",0)
    outputs=[s.split(" tenant=")[-1] for s in result.splitlines()
             if s.startswith("DRY_RESULT ")]
    assert outputs==["a","e","c","d"],outputs
    assert "EXIT_OK served=4 model_loads=0 canceled=1" in result

    # Canceled jobs must release live queue capacity and per-tenant quota.
    filled="".join(f"{t}\tjob{i}\n" for t in "abc" for i in range(4))
    result=run(exe,filled+"CANCEL 0\nCANCEL 4\n"
               "a\treplacement\nb\treplacement\nFLUSH\nQUIT\n",0)
    assert "BATCH_OK jobs=12 model_reloads=0" in result
    assert "EXIT_OK served=12 model_loads=0 canceled=2" in result
    assert "DRY_RESULT ordinal=12 tenant=a" in result
    assert "DRY_RESULT ordinal=13 tenant=b" in result

    result=run(exe,"a\tone\nCANCEL 0\nFLUSH\n"
                   "b\ttwo\nFLUSH\nQUIT\n",0)
    assert "EMPTY_BATCH" in result
    assert "DRY_RESULT ordinal=0 tenant=b" in result
    assert "EXIT_OK served=1 model_loads=0 canceled=1" in result

    for text in ("CANCEL ","CANCEL -1","CANCEL +1",
                 "CANCEL 00","CANCEL 999999999999999999999999999",
                 "CANCEL 1","a\tone\nCANCEL 1",
                 "a\tone\nCANCEL 0\nCANCEL 0"):
        result=subprocess.run([exe,"--dry-run"],input=text+"\n",
            capture_output=True,text=True,timeout=10)
        assert result.returncode==14,(text,result.stdout,result.stderr)
        assert "CANCEL_REJECTED" in result.stderr
    print("PASS E31 native queue: stable cancel IDs, slot/tenant reuse, fair order, "
          "overcapacity recovery, 8 negative cancellation contracts")
    print("PASS bounded queue fair round-robin, repeated flush, 10 negative admissions, deadline validation")
if __name__=="__main__":
    main()
