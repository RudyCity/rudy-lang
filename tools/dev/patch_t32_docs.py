#!/usr/bin/env python3
"""T32 docs — KNOWN-ISSUES Task 32 block, CHANGELOG [Unreleased] bullet,
GRAND_PLAN Task 32 update."""
import io
import sys

ROOT = r"G:\project\rudy-lang"
fails = []


def patch(path, old, new, expect=1):
    p = ROOT + "\\" + path.replace("/", "\\")
    data = io.open(p, "rb").read()
    for enc in (lambda s: s.encode("utf-8"),
                lambda s: s.encode("utf-8").replace(b"\n", b"\r\n")):
        ob = enc(old)
        if ob in data:
            n = data.count(ob)
            if n != expect:
                fails.append("%s count=%d" % (path, n))
                return
            nb = enc(new)
            data = data.replace(ob, nb)
            io.open(p, "wb").write(data)
            print("PATCHED", path)
            return
    fails.append("%s: anchor not found" % path)


KI32 = """### Task 32 (2026-10-26): tail tranche via evidence-driven remote session - 180 -> 202/220

A remote session re-ran the battery evidence extractor over
`build/zai/t25_b_*.log`, classified all 38 failing suites by freed-by /
allocated-by stacks, and landed rooting fixes at 30+ sites across 21 files
(`tools/dev/patch_t32_round1*.py`, `round2*.py`, `round3.py`):

- Push/pop VM-stack windows for fresh C locals spanning later allocations:
  `jsEvalJsx` (attrName/tagStr), `sqliteExecuteInternal` row shapes,
  `webAppFetch` finalResponse, `webContextDispatchMethod` json/text/html res,
  web_handlers jwt payload/varsDict, `reactHydratePageNative`
  htmlVal/jsonProps, `rnCreateDimensions` window/screen dims,
  `nnBitLinearNative` weight, `createReactNativeModule` API dicts,
  `ggufLoadNative` model, `OP_RAISE_FROM` instance+cause+key,
  `qjsBootstrapNodeEnv` module dicts, and the autograd chains
  (LatentWorldModel concat/h/delta, ComplexLinear matmul temps,
  MultiheadAttention Q/K/V/Kt/scores/attn/context).
- `dictSetByCString` conversions for both-fresh fresh-key sites:
  `qjsValueToRudy`, `parseHttpHeadersString`, `urlDecodeQueryNative` (x4),
  `prologQueryNative`, `wrapTestResponse`, `getOrCreateVarsDict`,
  semantic_ast_embed sStr pairs, and the `rStr`/`eStr` macro families in
  react_engine / audit_auto_heal / ai_autoheal_engine / e2e_runner
  (92 mechanical lines), react_server_actions action_id, web status/deny.
- `parsePathComponents` keeps its four results rooted until the caller
  pushes them; `rnCreateDimensions` holds its dims dicts until stored.

Measured (same battery protocol, per-suite `build/zai/t32_s_<suite>.log`,
full-battery `t32_fs_<suite>.log`):

- Stress-GC battery: **202/220 pass** (was 180/220; 22 suites fixed, zero
  regressions - every remaining failure also fails pre-T32; suites 26/77
  are flaky-LSan reports present in both the pre and post runs).
- Normal battery 220/220; differential fuzz n=100 seed=1000 at 100/100
  parity; no new LSan sources.
- Remaining 18-suite hard core: the SEGV trio (23 `vmExecuteUnpackEx`,
  46/48 `blackenObject:452`) plus cross-function windows (24 sqlite query
  result items, 85 pathlib caller, 128 intern-table key lifetime,
  162 webAppFetch sibling, 174/182 web jwt chain, 192 llama context,
  193/194 latent/complex forwards, 199 server-action registry probe,
  200 autoheal SEGV, 203 bpe/rmdl context, 210 generator yield
  double-free). These need full-dump per-suite analysis (freed-object
  allocation sites several frames deep); one more focused session with the
  battery as the oracle.

"""

patch("benchmarks/KNOWN-ISSUES.md",
      "(26, 77) - evidence per suite in `build/zai/t25_b_<suite>.log`, same fix\ndiscipline.\n\n## KI-26:",
      "(26, 77) - evidence per suite in `build/zai/t25_b_<suite>.log`, same fix\ndiscipline.\n\n" + KI32 + "## KI-26:")

CL32 = ("- **The KI-27 stress tail shrank from 38 to 18 suites (180/220 -> 202/220 under ASan+stress, zero regressions, Task 32)**: "
        "the per-suite freed-by evidence drove 30+ targeted roots across 21 files - fresh C locals now sit in push/pop VM-stack windows whenever a later "
        "allocation can trigger a collection (jsx attribute/tag strings, sqlite row shapes, web framework response/context dicts, jwt payload/vars dicts, "
        "hydration strings, react-native dims/API dicts, gguf/llama models, the OP_RAISE_FROM instance+cause+key triple, node module dicts, and the full "
        "autograd chains in LatentWorldModel, ComplexLinear and MultiheadAttention), and 100+ both-fresh `dictSet` sites with literal keys converted to "
        "`dictSetByCString` (qjs bridge, http/url/prolog/webtest/semantic pairs, plus the `rStr`/`eStr` macro families in react_engine, audit_auto_heal, "
        "ai_autoheal_engine and e2e_runner). Normal battery 220/220, differential fuzz 100/100 parity, no new LSan sources; the remaining 18-suite hard core "
        "(SEGV trio + cross-function windows) is evidenced per suite in `build/zai/t32_fs_*.log` for the next session.\n")

patch("CHANGELOG.md",
      "### Fixed\n\n- **The unrooted construction-window class was systemic",
      "### Fixed\n\n" + CL32 + "- **The unrooted construction-window class was systemic")

GP32 = ("  - **Update (2026-10-26, Task 32): KI-27's stress tail shrank 38 -> 18 suites; the battery is 202/220 clean.** "
        "An evidence-driven remote session classified every failing suite by freed-by stack and landed 30+ roots across 21 files "
        "(push/pop windows for fresh C locals + `dictSetByCString` for both-fresh literal-key pairs, including the full autograd chains "
        "and the `rStr`/`eStr` macro families). Normal 220/220, fuzz 100/100 parity. The remaining 18-suite hard core (SEGV trio + "
        "cross-function windows) is evidenced per suite in `build/zai/t32_fs_*.log`; next step is full-dump analysis, one focused session.\n")

patch("GRAND_PLAN.md",
      "the remaining tail (38 memory-error windows + 2 assertion failures) is evidenced per suite in `build/zai/t25_b_*.log`.",
      "the remaining tail (38 memory-error windows + 2 assertion failures) is evidenced per suite in `build/zai/t25_b_*.log`.\n" + GP32)

print("---")
if fails:
    for f in fails:
        print("  !!", f)
    sys.exit(1)
print("DOCS_OK")
