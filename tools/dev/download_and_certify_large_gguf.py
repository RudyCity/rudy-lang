#!/usr/bin/env python3
"""Opt-in downloader + real-weight validation for 32B/70B GGUF models.

DRY RUN by default.  Full weights are large; only --download explicitly
transfers them. Uses huggingface_hub/hf_xet cache/resume and records revision.
Once complete, runs strict local inference certification. No fake success.
"""
import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
MODELS={
  "32B":("bartowski/Qwen2.5-32B-Instruct-GGUF",
         "Qwen2.5-32B-Instruct-IQ2_XXS.gguf"),
  "70B":("bartowski/Llama-3.3-70B-Instruct-GGUF",
         "Llama-3.3-70B-Instruct-IQ2_XXS.gguf"),
}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family",choices=tuple(MODELS),required=True)
    ap.add_argument("--destination",default="build/large-models",
                    help="space required: ~9 GB for 32B, ~19 GB for 70B")
    ap.add_argument("--download",action="store_true",
                    help="explicitly authorize the multi-GB transfer")
    ap.add_argument("--test-once-downloaded",action="store_true")
    ap.add_argument("--physical-ram-ceiling-gib",type=float,default=8)
    args=ap.parse_args()
    target=(ROOT/args.destination).resolve()
    repo, filename=MODELS[args.family]
    try:
        from huggingface_hub import HfApi,hf_hub_download
        info=HfApi().model_info(repo,files_metadata=True)
        siblings={x.rfilename:x for x in info.siblings}
        if filename not in siblings:
            raise RuntimeError(f"Requested GGUF absent from {repo}: {filename}")
        size=siblings[filename].size
        if not size or size < 6*1024**3:
            raise RuntimeError("Publisher metadata missing/unexpected file size")
        free=shutil.disk_usage(target if target.is_dir() else ROOT).free
        report={"family":args.family,"repository":repo,"filename":filename,
                "revision":info.sha,"expected_size":size,
                "target_folder":str(target),"free_bytes_in_checked_filesystem":free,
                "download_authorized":bool(args.download),
                "status":"DRY_RUN"}
        print(json.dumps(report,indent=2),flush=True)
        if not args.download:
            print("DRY RUN ONLY. Supply --download to transfer actual weights.",flush=True)
            return 0
        if free < size + 2*1024**3:
            raise RuntimeError("Insufficient disk free space; keep >=2 GiB spare")
        target.mkdir(parents=True,exist_ok=True)
        full=Path(hf_hub_download(repo_id=repo,filename=filename,revision=info.sha,
                                  local_dir=str(target)))
        if full.stat().st_size != size:
            raise RuntimeError(f"Downloaded size mismatch {full.stat().st_size} != {size}")
        print("Real GGUF downloaded and size matched:",full,flush=True)
        if args.test_once_downloaded:
            cmd=[sys.executable,str(ROOT/"tools/dev/certify_large_gguf.py"),
                 "--family",args.family,"--model",str(full),
                 "--device-ram-ceiling-gib",str(args.physical_ram_ceiling_gib)]
            result=subprocess.run(cmd,cwd=ROOT,check=False)
            return result.returncode
        return 0
    except Exception as exc:
        print("NOT CERTIFIED: "+str(exc),file=sys.stderr,flush=True)
        return 1

if __name__=="__main__":
    raise SystemExit(main())
