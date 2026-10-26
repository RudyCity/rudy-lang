#!/usr/bin/env python3
"""make_vsix.py - package editors/vscode into a VSIX (P3-3, Task 36).

A VSIX is a ZIP with three parts:
  [Content_Types].xml          content-type map
  extension.vsixmanifest       v2.0 package manifest
  extension/...                the extension payload

No vsce/npm needed - the extension is dependency-free by design. The script
also verifies the produced archive (entries + manifest identity + JSON
well-formedness) and prints PASS/FAIL checks.

Usage:  python tools/dev/make_vsix.py            # build + verify
        python tools/dev/make_vsix.py verify-only # verify existing dist
"""

import json
import os
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXT_DIR = os.path.join(REPO, "editors", "vscode")
DIST_DIR = os.path.join(EXT_DIR, "dist")

PAYLOAD = [
    "package.json",
    "extension.js",
    "debugAdapter.js",
    "README.md",
    "language-configuration.json",
    "snippets/rudy.json",
    "syntaxes/rudy.tmLanguage.json",
]

CONTENT_TYPES = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="json" ContentType="application/json"/>
  <Default Extension="vsixmanifest" ContentType="text/xml"/>
  <Default Extension="js" ContentType="application/javascript"/>
</Types>
"""

MANIFEST_TMPL = """<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{id}" Version="{version}" Publisher="{publisher}"/>
    <DisplayName>{display}</DisplayName>
    <Description xml:space="preserve">{description}</Description>
    <Categories>Programming Languages,Linters,Snippets,Debuggers</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{engine}"/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="ui,workspace"/>
    </Properties>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>
  </Assets>
</PackageManifest>
"""


def build():
    pkg_path = os.path.join(EXT_DIR, "package.json")
    with open(pkg_path, "r", encoding="utf-8-sig") as f:
        pkg = json.load(f)
    version = pkg["version"]
    out_name = f"{pkg['name']}-{version}.vsix"
    out_path = os.path.join(DIST_DIR, out_name)
    os.makedirs(DIST_DIR, exist_ok=True)

    manifest = MANIFEST_TMPL.format(
        id=pkg["name"], version=version, publisher=pkg["publisher"],
        display=pkg["displayName"],
        description=pkg.get("description", "Rudy language support"),
        engine=pkg["engines"]["vscode"])

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("extension.vsixmanifest", manifest)
        for rel in PAYLOAD:
            src = os.path.join(EXT_DIR, rel)
            with open(src, "rb") as f:
                z.writestr("extension/" + rel.replace(os.sep, "/"), f.read())
    return out_path, pkg


def verify(out_path, pkg):
    checks = []

    def check(cond, name):
        checks.append((bool(cond), name))

    with zipfile.ZipFile(out_path) as z:
        names = set(z.namelist())
        check("[Content_Types].xml" in names, "content types present")
        check("extension.vsixmanifest" in names, "vsix manifest present")
        for rel in PAYLOAD:
            check(f"extension/{rel}" in names, f"payload: {rel}")
        manifest = z.read("extension.vsixmanifest").decode("utf-8")
        check(f'Version="{pkg["version"]}"' in manifest, "manifest version matches package.json")
        check(f'Id="{pkg["name"]}"' in manifest, "manifest identity matches package.json")
        pkg_back = json.loads(z.read("extension/package.json").decode("utf-8"))
        check(pkg_back.get("main") == "./extension.js", "package.json main wired")
        check("rudy" in (pkg_back.get("contributes", {}).get("debuggers") or [{}])[0]
              .get("type", ""), "debugger type rudy contributed")
    ok = all(c for c, _ in checks)
    for i, (c, name) in enumerate(checks, 1):
        print(f"[t36-vsix] {i}. {name} ... {'OK' if c else 'FAIL'}")
    print(f"[t36-vsix] {'PASS' if ok else 'FAIL'} ({sum(c for c, _ in checks)}/{len(checks)}) "
          f"-> {out_path}")
    return 0 if ok else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "verify-only":
        dist = sorted(
            (f for f in os.listdir(DIST_DIR) if f.endswith(".vsix")),
            key=lambda f: os.path.getmtime(os.path.join(DIST_DIR, f)))
        if not dist:
            print("no vsix in dist")
            return 1
        with open(os.path.join(EXT_DIR, "package.json"), "r", encoding="utf-8-sig") as f:
            pkg = json.load(f)
        return verify(os.path.join(DIST_DIR, dist[-1]), pkg)
    out_path, pkg = build()
    return verify(out_path, pkg)


if __name__ == "__main__":
    sys.exit(main())
