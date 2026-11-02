# Rudy Lang R8-E8 — Official LiquidAI BF16 versus Native GGUF: Greedy EOS Parity

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang, master.
Verdict: **PASS for prompt Hi: genuine checkpoint-loaded official BF16 model versus first-party native GGUF, exact greedy 10/10 token IDs to EOS. Production NO-GO.**

## Authentic checkpoint and license

Official upstream LiquidAI/LFM3-1.7B; checkpoint model.safetensors has 3,457,635,448 bytes, 286 tensors, 24 layers. It was downloaded directly over HTTPS into Git-ignored build/lfm3_r8e8_official and authenticated via SHA256 **135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330**, exactly matching model.safetensors lfs.oid from the official Hugging Face model tree API. The CDN Xet ETag 2b9d5a54a773ac33ffd53bd50baf170ebeb718cd94ea271a8ef4c89a01b582f5 is NOT the full file SHA256. The downloader correctly refused the initial incorrect ETag check and promoted the complete partial only after checking the authoritative LFS OID.

The original GGUF file G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf is read-only and contains 1,099,627,808 bytes (287 tensors). Seven paired BF16/GGUF embedding rows 0,1,5922,41619,35808,124900,124899 all have cosine similarity above 0.99980; report docs/audits/2026-11-02-rudy-r8e8-bf16-gguf-embedding-lineage.json. Thus the GGUF source is consistent with quantization of the authentic BF16 model, not merely the same architecture.

The model carries the LFM Open License v1.0, Section 5. Commercial usage is conditioned on annual entity revenue remaining below USD 10 million absent separate licensing. The research verification here does NOT authorize production use or redistribution.

## Genuine official pretrained model runtime

Isolated Git-ignored venv at build/lfm3_r8e8_venv, not the shared Python installation. Installed Transformers 5.22.1; PyTorch 2.6.0+cu124; torchvision 0.21.0+cu124; torchaudio 2.6.0+cu124. The original upstream cached modeling_lfm3.py and related files were copied unmodified into the private reference directory; actual 286-tensor BF16 checkpoint was loaded via AutoModelForCausalLM.from_pretrained, trust_remote_code=True, dtype=torch.bfloat16, device_map=cuda:0, attn_implementation=eager. Loaded model class is Lfm3ForCausalLM. RTX 3070 Ti Laptop GPU 8GiB; CUDA allocated peak 3307.96 MiB on the EOS trace; this does not measure full system RAM or an Instabox instance.

The cached configuration listed Transformers 5.12.1 but its actual upstream source imported APIs unavailable in that version. Version 5.22.1 with CUDA PyTorch2.6 and compatible torchvision/torchaudio loaded the real model without modifying the upstream source. The venv only overlays existing global packages; global versions stayed untouched.

The 12 original prompt IDs for user Hi, no system, thinking disabled, were generated using the actual upstream LiquidAI Jinja2 template and tokenizer.json (R8-E7) and independently matched Rudy native. Official BF16 logits of all 128000 vocabulary entries were evaluated at every step in real prefill/decode with use_cache=True. Native Rudy ran 24 GGUF model layers and full-vocab greedy argmax on the identical prompt IDs.

## Direct measured result

Eight-token run: native GGUF IDs [35808,9,1712,510,358,1300,509,3507], and actual official BF16 IDs identically match all 8/8, both commands exit 0; report docs/audits/2026-11-02-rudy-r8e8-official-bf16-vs-gguf-chat8.json. Native single-suite time was 18.774 seconds (not a controlled performance benchmark).

Forced 32-token, stop_on_eos=false test: both engines match ten initial tokens [35808,9,1712,510,358,1300,509,3507,39,124900]. Token 124900 is EOS/end-of-message, and the engines diverge AFTER EOS. Forced continuation is intentionally not a normal chat sequence: report docs/audits/2026-11-02-rudy-r8e8-official-bf16-vs-gguf-chat32.json, 10/32 prefix, NOT full 32-token parity.

Explicit EOS-stop run with max_new=32: the native and actual official BF16 Lfm3ForCausalLM both generated exactly the SAME ten IDs, stopped at EOS (inclusive), full_id_match=true and both exit 0. Source docs/audits/2026-11-02-rudy-r8e8-official-bf16-vs-gguf-chat-eos.json. Native run 20.347 seconds. Same-context best-logit absolute differences range from 0.000416 to 1.158850 because BF16 and Q4_K_M use different precision. This establishes **greedy token-ID and EOS parity for this prompt**, NOT numerical logit equality.

## Code and audit sources

tools/ai/lfm3_official_checkpoint_fetch.py: streamed/resumable safe acquisition outside Git; checksum verified against authoritative LFS file OID.
tools/ai/lfm3_bf16_gguf_lineage.py: independent checkpoint lineage checks.
tools/ai/lfm3_official_bf16_parity.py: real official BF16 model source and checkpoint, torch greedy scores, stop-on-EOS and prefix-only comparison after divergence.
tests/test_suite_native_lfm3_official_trace.c: private opt-in native 8/32-token trace with EOS flag, writing small JSON under build/.
CMakeLists.txt, tests/test_runner.c, tests/test_suites.h: register native trace test suite. Scope only one systemless Hi native prompt certified here.
Small evidence JSON files under docs/audits contain no model weights. Model checkpoint, generated native traces and virtual environment remain under ignored build/.

## Concurrent code modification blocker (important)

At the time of the initial success, the isolated MSVC Release native test executable compiled and passed 8-token, forced 32-token and EOS-stop native traces. Subsequently another concurrently active ChatML development modified include/rudy/ai/native/lfm3.h and include/rudy/ai/native/lfm3_chat.h to declare RudyLFM3ChatMessage in both places; a fresh rebuild now fails with struct redefinition and member mismatch errors. DO NOT report the latest combined dirty tree as build-green. No rollback/reset of the other work was attempted. Indonesian native cases were not certified and the optional temporary source extension was withdrawn from the native test.

## Remaining release gates

- Reconcile the concurrent ChatML type/API changes in their owning workstream and rerun a clean isolated build and full Rudy regression battery.
- Repeat official BF16 versus GGUF comparison for actual Indonesian and English multi-turn prompts, full greedy output up to EOS, 8/32-token cases with no forced post-EOS interpretation, cache rollover and data dependent test cases.
- Instabox 4-vCPU/8-GiB actual memory/latency under concurrent tenants remains untested; Windows CPU affinity is not equivalent to deployment.
- Validate license commercial restrictions with the deploying entity before SaaS production approval.
- No worktree added, no push, no unrelated Python 3.15.2 changes staged or reset.
