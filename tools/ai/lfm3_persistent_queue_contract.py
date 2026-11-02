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
    print("PASS bounded queue fair round-robin, repeated flush, 10 negative admissions")
if __name__=="__main__":
    main()
