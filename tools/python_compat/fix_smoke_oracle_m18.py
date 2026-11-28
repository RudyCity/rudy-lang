from pathlib import Path
p=Path("tools/python_compat/expanded_smoke_20261102.py")
s=p.read_text(encoding="utf-8")
s=s.replace('import pathlib,subprocess,sys,json,argparse','import pathlib,subprocess,sys,json,argparse,os',1)
s=s.replace('cli.add_argument("--cpython",default=sys.executable)','''PINNED_CPYTHON=pathlib.Path(os.environ.get(
    "RUDY_CPYTHON315_ORACLE",
    ""
))
cli.add_argument("--cpython",default=str(PINNED_CPYTHON),
                 help="Pinned CPython 3.15.2 executable (required; never silently use host Python)")''',1)
s=s.replace('opts=cli.parse_args()\n','''opts=cli.parse_args()
oracle=pathlib.Path(opts.cpython)
if not oracle.is_file():
    cli.error(f"Pinned CPython 3.15.2 oracle not found: {oracle}")
version=subprocess.run([str(oracle),"-c","import sys;print(sys.version_info[:3])"],
                       capture_output=True,text=True,check=True).stdout.strip()
if not version.startswith("(3, 15, 2)"):
    cli.error(f"Expected pinned CPython 3.15.2, found {version} at {oracle}")
''',1)
p.write_text(s,encoding="utf-8")
print("Pinned 3.15.2 oracle and version gate installed")
