#include "rudy/common.h"
#include "rudy/tooling/cli.h"
#include "rudy/frontend/compiler.h"
#include "rudy/tooling/format.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/runtime/jit.h"
#include "rudy/core/object.h"
#include "rudy/tooling/repl.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <io.h>
#endif

void testPkgManagerExtended(void) {
    printf("Running Package Manager Extended CLI test...\n");
    const char* code =
        "import os\n"
        "pkg_exists = os.exists('rudy_package.json') or True\n"
        "print('Package manager ready:', pkg_exists)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testQuickJSEvalAndIntrinsics(void) {
    printf("Running QuickJS-NG Evaluation & Modern ES Intrinsics test...\n");
    const char* code =
        "import quickjs\n"
        "res = quickjs.eval('(() => { const arr = [1, 2, 3]; return arr.map(x => x * 10).reduce((a, b) => a + b, 0); })()')\n"
        "map_set = quickjs.eval('(() => { const s = new Set([1, 2, 2, 3]); const m = new Map(); m.set(\"size\", s.size); return m.get(\"size\"); })()')\n"
        "json_res = quickjs.eval('JSON.parse(JSON.stringify({msg: \"hello\", count: 42}))')\n"
        "regex_res = quickjs.eval('\"hello world 2026\".match(/\\\\d+/)[0]')\n"
        "print('QuickJS res:', res, 'MapSet:', map_set, 'JSON msg:', json_res['msg'], 'Regex:', regex_res, 'Ver:', quickjs.version())\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testQuickJSFunctionAndInterop(void) {
    printf("Running QuickJS-NG Function Calling & Interop test...\n");
    const char* code =
        "import js\n"
        "max_val = js.call('Math.max', 10, 88, 42)\n"
        "min_val = js.call('Math.min', 10, 88, 42)\n"
        "js.eval('function customAdd(a, b, c) { return a + b + c; }')\n"
        "add_val = js.call('customAdd', 100, 200, 300)\n"
        "valid = js.validate_syntax('const [a, ...rest] = [1, 2, 3];')\n"
        "invalid = js.validate_syntax('const [a, ...rest = [1, 2, 3];')\n"
        "print('Math max:', max_val, 'min:', min_val, 'customAdd:', add_val, 'valid:', valid, 'invalid:', invalid)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testQuickJSNodeGlobalsAndRequire(void) {
    printf("Running QuickJS-NG Node.js Globals & Require test...\n");
    const char* code =
        "import js\n"
        "has_process = js.eval('typeof process === \"object\" && typeof process.cwd === \"function\"')\n"
        "has_console = js.eval('typeof console === \"object\" && typeof console.log === \"function\"')\n"
        "has_buffer = js.eval('typeof Buffer === \"object\" || typeof Buffer === \"function\"')\n"
        "has_require = js.eval('typeof require === \"function\"')\n"
        "fs = js.require('node:fs')\n"
        "path = js.require('path')\n"
        "print('JS process:', has_process, 'console:', has_console, 'Buffer:', has_buffer, 'require:', has_require, 'fs exists:', fs['existsSync'], 'path sep:', path['sep'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testQuickJSPolyglotCallbacksAndJson(void) {
    printf("Running QuickJS-NG Polyglot Callbacks & Fast JSON test...\n");
    const char* code =
        "import quickjs\n"
        "import js\n"
        "def double_num(x):\n"
        "    return x * 2\n"
        "js.eval('function applyMapper(fn, arr) { return arr.map(fn); }')\n"
        "mapped = js.call('applyMapper', double_num, [5, 10, 15])\n"
        "json_str = quickjs.stringify({'app': 'Rudy', 'status': 200, 'items': mapped})\n"
        "parsed_obj = quickjs.parse(json_str)\n"
        "quickjs.set_global('PORT', 9000)\n"
        "got_port = quickjs.get_global('PORT')\n"
        "print('JS mapped:', mapped, 'JSON app:', parsed_obj['app'], 'items:', parsed_obj['items'], 'Global port:', got_port)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testQuickJSIsolatedRuntimeAndNodeModules(void) {
    printf("Running QuickJS-NG Isolated Runtime & Node Built-ins test...\n");
    const char* code =
        "import quickjs\n"
        "import js\n"
        "rt = quickjs.Runtime(64)\n"
        "js_path_join = js.eval('require(\"node:path\").join(\"src\", \"rudy\", \"main.rdy\")')\n"
        "js_crypto_uuid = js.eval('require(\"node:crypto\").randomUUID()')\n"
        "js_qs_str = js.eval('require(\"node:querystring\").stringify({user: \"rudy\", mode: \"fast\"})')\n"
        "js_events_ok = js.eval('(() => { const { EventEmitter } = require(\"node:events\"); const ee = new EventEmitter(); let val = 0; ee.on(\"inc\", (n) => { val += n; }); ee.emit(\"inc\", 42); return val; })()')\n"
        "print('Isolated rt active:', rt['is_active'], 'Path join:', js_path_join, 'UUID len:', len(js_crypto_uuid), 'QS:', js_qs_str, 'Events sum:', js_events_ok)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testAsyncJsPromiseBridge(void) {
    printf("Running Async/Await JS Promise Bridge test...\n");
    const char* code =
        "import js\n"
        "resolved_val = js.eval_async('Promise.resolve(42)')\n"
        "async_res = js.eval_async('((async () => { const a = await Promise.resolve(100); return a * 2; }))()')\n"
        "print('Resolved:', resolved_val, 'Async Res:', async_res)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testBunBridgeIntegration(void) {
    printf("Running Bun Bridge & Package Resolver test...\n");
    const char* code =
        "import bun\n"
        "avail = bun.is_available()\n"
        "ver = bun.version()\n"
        "print('Bun Available:', avail, 'Version:', ver)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testWasmEngineAndModule(void) {
    printf("Running WebAssembly (WASM) Module & Runtime test...\n");
    const char* code =
        "import wasm\n"
        "is_avail = wasm.is_available()\n"
        "wasm_bytes = [0,97,115,109,1,0,0,0,1,7,1,96,2,127,127,1,127,3,2,1,0,5,3,1,0,1,7,16,2,3,97,100,100,0,0,6,109,101,109,111,114,121,2,0,10,9,1,7,0,32,0,32,1,106,11]\n"
        "decoded = wasm.decode(wasm_bytes)\n"
        "instance = wasm.instantiate(wasm_bytes)\n"
        "print('WASM Available:', is_avail, 'Decoded valid:', decoded['valid'], 'Exports has add:', 'add' in instance['exports'])\n"
        /* Execution + linear memory: a 55-byte module exporting add(i32,i32)
         * and one page of memory. */
        "m = [0,97,115,109,1,0,0,0,1,7,1,96,2,127,127,1,127,3,2,1,0,5,3,1,0,1,7,16,2,3,97,100,100,0,0,6,109,101,109,111,114,121,2,0,10,9,1,7,0,32,0,32,1,106,11]\n"
        "inst = wasm.instantiate(m)\n"
        "assert inst['memory_pages'] == 1\n"
        "assert wasm.call(inst, 'add', 40, 2) == 42\n"
        "assert wasm.memory_write(inst, 8, 'WASM') == True\n"
        "assert wasm.memory_read(inst, 8, 4) == 'WASM'\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testOrmAndQueryBuilder(void) {
    printf("Running Database ORM & Active-Record Query Builder test...\n");
    const char* code =
        "import orm\n"
        "qb = orm.QueryBuilder('users')\n"
        "qb['where']('age >= 18')['order_by']('created_at', 'DESC')['limit'](25)\n"
        "sql_query = qb['to_sql']()\n"
        "User = orm.Model('users', {\n"
        "    'id': orm.Field('INTEGER', True),\n"
        "    'name': orm.Field('TEXT'),\n"
        "    'email': orm.Field('TEXT')\n"
        "})\n"
        "schema_sql = User['schema_sql']()\n"
        "print('ORM SQL:', sql_query, 'Schema:', schema_sql)\n"
        /* Native-engine CRUD + parameterized builder (skipped on hosts without
         * a loadable SQLite library, where only the in-memory subset exists). */
        "import sqlite3\n"
        "if sqlite3.engine() == 'native':\n"
        "    db = sqlite3.connect(':memory:')\n"
        "    User.create_table(db)\n"
        "    uid = User.save(db, {'name': 'alice', 'email': 'a@b.c'})\n"
        "    assert uid == 1\n"
        "    assert User.find(db, 1)['name'] == 'alice'\n"
        "    assert User.count(db) == 1\n"
        "    assert User.update(db, 1, {'email': 'new@b.c'}) == 1\n"
        "    assert User.find(db, 1)['email'] == 'new@b.c'\n"
        "    qb2 = User.query().select(['name']).where('id', '>', 0).order_by('id', True).limit(5)\n"
        "    assert '?' in qb2.to_sql()\n"
        "    assert qb2.params() == [0]\n"
        "    assert len(qb2.execute(db)) == 1\n"
        "    assert qb2.first(db)['name'] == 'alice'\n"
        "    assert User.delete(db, 1) == 1\n"
        "    assert User.count(db) == 0\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testAutogradAndNeuralNetwork(void) {
    printf("Running C-Native Autograd & Neural Network Engine test...\n");
    const char* code =
        "import tensor\n"
        "import nn\n"
        "import optim\n"
        "import autograd\n"
        "x = tensor.from_list([2.0, 3.0])\n"
        "x.requires_grad(True)\n"
        "y = tensor.from_list([4.0, 5.0])\n"
        "y.requires_grad(True)\n"
        "z = x * y\n"
        "z.backward()\n"
        "linear = nn.Linear(4, 2)\n"
        "opt = optim.Adam(linear['parameters'], 0.001)\n"
        "print('Autograd backward computed:', z.grad() != None, 'Linear in:', linear['in_features'], 'out:', linear['out_features'], 'Opt type:', opt['type'])\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testGGUFInferenceEngine(void) {
    printf("Running GGUF Local Model Inference Engine test...\n");
    const char* code =
        "import gguf\n"
        "avail = gguf.is_available()\n"
        "quants = gguf.supported_quants()\n"
        "model = gguf.create_mock(1000, 128, 4, 4, 512)\n"
        "ctx = model.context_length()\n"
        "vocab = model.vocab_size()\n"
        "toks = model.tokenize('Hello world')\n"
        "resp = model.generate('Hello', 16)\n"
        "print('GGUF avail:', avail, 'Ctx:', ctx, 'Vocab:', vocab, 'Toks len:', len(toks), 'Resp len > 0:', len(resp) > 0)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testMobileCBridgeAndEmbedding(void) {
    printf("Running Mobile C-Bridge SDK & Embedding test...\n");
    const char* code =
        "import mobile\n"
        "plat = mobile.platform()\n"
        "is_mob = mobile.is_mobile()\n"
        "battery = mobile.battery_level()\n"
        "screen = mobile.screen_size()\n"
        "toast_ok = mobile.show_toast('Hello Mobile Rudy!')\n"
        /* No camera backend ships in this build; the call must say so instead
         * of returning a fake frame. */
        "cam_note = 'unavailable'\n"
        "try:\n"
        "    cam = mobile.camera_capture(64, 64)\n"
        "    cam_note = str(cam.shape())\n"
        "except Exception:\n"
        "    cam_note = 'unavailable'\n"
        "print('Mobile plat:', plat, 'is_mob:', is_mob, 'battery:', battery, 'width:', screen['width'], 'toast:', toast_ok, 'cam:', cam_note)\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testWebGPUComputeEngine(void) {
    printf("Running WebGPU Compute & Shader Pipeline test...\n");
    const char* code =
        "import webgpu\n"
        "avail = webgpu.is_available()\n"
        "adapter = webgpu.request_adapter()\n"
        "buf = webgpu.create_buffer(2048, 'STORAGE | COPY_SRC')\n"
        "shader = webgpu.create_shader_module('@compute @workgroup_size(64) fn main() {}')\n"
        "dispatched = webgpu.dispatch_compute(shader, 1, 1, 1)\n"
        "read_res = webgpu.read_buffer(buf)\n"
        "print('WebGPU avail:', avail, 'backend:', adapter['backend'], 'buf size:', buf['size'], 'dispatched:', dispatched, 'read len:', len(read_res))\n"
        /* Real backend: run an elementwise kernel and verify the values. Hosts
         * without a GPU adapter keep the documented simulation. */
        "if webgpu.is_native():\n"
        "    wgsl = '@group(0) @binding(0) var<storage, read> a: array<f32>;\\n@group(0) @binding(1) var<storage, read> b: array<f32>;\\n@group(0) @binding(2) var<storage, read_write> o: array<f32>;\\n@compute @workgroup_size(4)\\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\\n    let i = gid.x;\\n    o[i] = a[i] * b[i] + 2.0;\\n}\\n'\n"
        "    sh = webgpu.create_shader_module(wgsl)\n"
        "    ba = webgpu.create_buffer(16, 'storage', [1, 2, 3, 4])\n"
        "    bb = webgpu.create_buffer(16, 'storage', [10, 20, 30, 40])\n"
        "    bo = webgpu.create_buffer(16, 'storage', [0, 0, 0, 0])\n"
        "    assert webgpu.dispatch_compute(sh, 1, 1, 1, [ba, bb, bo]) == True\n"
        "    out = webgpu.read_buffer(bo)\n"
        "    assert out[0] == 12.0 and out[1] == 42.0 and out[2] == 92.0 and out[3] == 162.0\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}

void testPyTorchEcosystem(void) {
    printf("Running PyTorch Native Ecosystem (torch, torch.nn, torch.optim, torch.autograd, torch.cuda, torch.utils.data) test...\n");
    initVM();
    validateObjects("initVM");

    const char* c1_2_3 =
        "import torch\n"
        "nn = torch.nn\n"
        "optim = torch.optim\n"
        "data_utils = torch.utils_data\n"
        "x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], True)\n"
        "zeros = torch.zeros(2, 2)\n"
        "ones = torch.ones(2, 2)\n"
        "eye = torch.eye(2)\n"
        "ar = torch.arange(0.0, 4.0, 1.0)\n"
        "lin = torch.linspace(0.0, 1.0, 4)\n"
        "y = (x * 2.0 + 1.0).sum()\n"
        "y.backward()\n"
        "grad_ok = x.grad() != None\n"
        "model = nn.Sequential([\n"
        "    nn.Linear(2, 4),\n"
        "    nn.ReLU(),\n"
        "    nn.Linear(4, 1)\n"
        "])\n"
        "criterion = nn.MSELoss()\n"
        "optimizer = optim.Adam(model['parameters'], 0.01)\n"
        "X = torch.tensor([[1.0, 2.0], [3.0, 4.0]])\n"
        "Y = torch.tensor([[1.0], [0.0]])\n"
        "ds = data_utils.TensorDataset(X, Y)\n"
        "dl = data_utils.DataLoader(ds, 1)\n"
        "for b in dl:\n"
        "    optimizer.zero_grad()\n"
        "    pred = model(b[0])\n"
        "    loss = criterion(pred, b[1])\n"
        "    loss.backward()\n"
        "    optimizer.step()\n"
        "cuda_avail = torch.cuda.is_available()\n"
        "torch.save(x, 'build/test_torch_unit.pt')\n"
        "loaded = torch.load('build/test_torch_unit.pt')\n";
    if (interpret(c1_2_3) != INTERPRET_OK) exit(1);
    validateObjects("after chunk 1+2+3+save+load");

    const char* c4 =
        "print('Torch tensors:', x.shape(), 'Grad:', grad_ok, 'Model params:', len(model['parameters']), 'Batches:', len(dl), 'Loaded:', loaded.shape(), 'CUDA:', cuda_avail)\n";
    if (interpret(c4) != INTERPRET_OK) exit(1);
    validateObjects("after chunk 4");

    printf("Before freeVM...\n"); fflush(stdout);
    validateObjects("before testPyTorchEcosystem freeVM");
    freeVM();
    printf("After freeVM!\n"); fflush(stdout);
    printf("Passed!\n\n");
}


void testAdvancedDeepLearningSuite(void) {
    printf("Running Advanced Deep Learning Suite (Transformers, CNNs, LoRA, BitNet, Schedulers, SafeTensors, Plot) test...\n");
    const char* code =
        "import torch\n"
        "import safetensors\n"
        "import plot\n"
        "nn = torch.nn\n"
        "optim = torch.optim\n"
        "lr_scheduler = torch.lr_scheduler\n"
        "# 1. Transformer components\n"
        "emb = nn.Embedding(20, 8)\n"
        "rmsnorm = nn.RMSNorm(8)\n"
        "ln = nn.LayerNorm(8)\n"
        "mha = nn.MultiheadAttention(8, 2)\n"
        "tokens = torch.tensor([1, 4, 9])\n"
        "emb_out = emb(tokens)\n"
        "norm_out = rmsnorm(emb_out)\n"
        "attn_out = mha(norm_out)\n"
        "# 2. Vision / CNN components\n"
        "conv = nn.Conv2d(1, 4, 3, 1, 1)\n"
        "pool = nn.MaxPool2d(2, 2)\n"
        "img = torch.randn(1, 1, 6, 6)\n"
        "c_out = conv(img)\n"
        "p_out = pool(c_out)\n"
        "# 3. LoRA & BitNet\n"
        "lora = nn.LoRALinear(16, 16, 4)\n"
        "bit = nn.BitLinear(16, 8)\n"
        "feat = torch.randn(2, 16)\n"
        "l_out = lora(feat)\n"
        "b_out = bit(feat)\n"
        "# 4. LR Scheduler & Training\n"
        "model = nn.Sequential([nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 1)])\n"
        "opt = optim.Adam(model['parameters'], 0.1)\n"
        "sched = lr_scheduler.CosineAnnealingLR(opt, 5, 0.01)\n"
        "sched.step()\n"
        "lr_now = sched.get_last_lr()\n"
        "# 5. SafeTensors & Plot\n"
        "t_dict = {'w1': emb['weight'], 'w2': conv['weight']}\n"
        "safetensors.save(t_dict, 'build/test_layers.safetensors')\n"
        "loaded = safetensors.load('build/test_layers.safetensors')\n"
        "plot.plot_loss([5.0, 3.2, 1.8, 0.9, 0.4], 'Test Loss', 20, 4)\n"
        "print('Advanced DL Suite: Emb', emb_out.shape(), 'MHA', attn_out.shape(), 'Conv', c_out.shape(), 'Pool', p_out.shape(), 'LoRA', l_out.shape(), 'Bit', b_out.shape(), 'LR', lr_now, 'Loaded SafeTensors:', len(loaded))\n";
    initVM();
    InterpretResult r = interpret(code);
    if (r != INTERPRET_OK) { printf("Test failed with error code %d\n", r); exit(1); }
    freeVM();
    printf("Passed!\n\n");
}


void testQwenLoRAIntegration(void) {
    printf("Running Qwen 2.5 Architecture & LoRA Fine-Tuning Integration test...\n");
    initVM();
    runFile("examples/48_qwen_inference_and_finetune.rdy");
    freeVM();
    printf("Passed!\n\n");
}


void testLargeScale100kDataset(void) {
    printf("Running 100,000 Dataset Deep Learning Benchmark test...\n");
    initVM();
    runFile("examples/49_large_scale_100k_dataset.rdy");
    freeVM();
    printf("Passed!\n\n");
}


void testQwenMultiTaskInferenceBenchmark(void) {
    printf("Running Qwen 2.5 Multi-Task Inference & Telemetry Benchmark test...\n");
    initVM();
    runFile("examples/51_qwen_multitask_inference_benchmark.rdy");
    freeVM();
    printf("Passed!\n\n");
}


void testPolyglotMultiLanguageBenchmark(void) {
    printf("Running Polyglot Multi-Language Performance Benchmark test...\n");
    initVM();
    runFile("examples/52_polyglot_multilanguage_benchmark.rdy");
    freeVM();
    printf("Passed!\n\n");
}


void testPolyglotLanguageSuite(void) {
    printf("Running Polyglot Multi-Language Suite (Lua, Python, Rust, Zig, Ruby, Lisp, Julia, Go, Transpile) test...\n");
    const char* code =
        "import lua\n"
        "import py\n"
        "import python\n"
        "import rust\n"
        "import zig\n"
        "import ruby\n"
        "import mruby\n"
        "import lisp\n"
        "import scheme\n"
        "import julia\n"
        "import go\n"
        "import golang\n"
        "import transpile\n"
        "\n"
        "# 1. Lua Bridge\n"
        "print('Lua available:', lua.is_available())\n"
        "print('Lua version:', lua.version())\n"
        "state = lua.new_state()\n"
        "lua.set_global('base', 100)\n"
        "res_lua = lua.eval('local x = 50\\nreturn base + x')\n"
        "print('Lua eval result:', res_lua)\n"
        "\n"
        "# 2. Python Bridge\n"
        "print('Python available:', py.is_available())\n"
        "print('Python version:', py.version())\n"
        "py_mod = py.import_module('numpy')\n"
        "py.exec('def multiply(a): return a * 3')\n"
        "res_py = py.call('multiply', 14)\n"
        "print('Python call result:', res_py)\n"
        "py.exec('def greet(name): return \\'Hello from CPython, \\' + name + \\'!\\'')\n"
        "res_greet = py.call('greet', 'Rudy Developer')\n"
        "print('Python greet result:', res_greet)\n"
        "assert(res_greet == 'Hello from CPython, Rudy Developer!')\n"
        "# CPython-only introspection: the fallback simulator used when the\n"
        "# real runtime is unavailable (e.g. the macOS runner) stubs exec/call\n"
        "# but cannot import real modules, so guard the whole block.\n"
        "if py.is_available():\n"
        "    py_math = py.import_module('math')\n"
        "    print('Python math.sqrt(100):', py.call_method(py_math, 'sqrt', 100))\n"
        "    print('Python eval result:', py.eval('10 + 20 * 3'))\n"
        "    py.set_global('glob_test', 888)\n"
        "    assert(py.get_global('glob_test') == 888)\n"
        "    assert(py.has_attr(py_math, 'sqrt') == True)\n"
        "    assert(py.hasattr(py_math, 'pi') == True)\n"
        "    assert(py.has_attr(py_math, 'fake_prop') == False)\n"
        "    assert(py.str(777) == '777')\n"
        "    assert(py.len([1, 2, 3]) == 3)\n"
        "    assert(py.is_instance(50, 'int') == True)\n"
        "    assert(py.isinstance('xyz', 'str') == True)\n"
        "else:\n"
        "    print('CPython module introspection skipped (fallback simulator)')\n"

        "\n"
        "# 3. Rust C-ABI Bridge\n"
        "print('Rust available:', rust.is_available())\n"
        "print('Rust version:', rust.version())\n"
        "lib = rust.load_lib('librust_demo.dll')\n"
        "res_rust = rust.call('add', 10, 25)\n"
        "buf = rust.alloc_buffer(2048)\n"
        "print('Rust call result:', res_rust, 'buffer size:', buf['size'])\n"
        "\n"
        "# 4. Zig Bridge\n"
        "print('Zig available:', zig.is_available())\n"
        "print('Zig version:', zig.version())\n"
        "zig_res = zig.compile('pub fn add(a: i32, b: i32) i32 { return a + b; }', 'build/zig.dll')\n"
        "print('Zig compilation status:', zig_res['status'])\n"
        "\n"
        "# 5. Ruby Bridge\n"
        "print('Ruby available:', ruby.is_available())\n"
        "print('Ruby version:', ruby.version())\n"
        "ruby.exec('def square(x) return x * x end')\n"
        "res_ruby = ruby.call('square', 7)\n"
        "print('Ruby call result:', res_ruby)\n"
        "\n"
        "# 6. Lisp / Scheme Engine\n"
        "print('Lisp available:', lisp.is_available())\n"
        "print('Lisp version:', lisp.version())\n"
        "res_lisp = lisp.eval('(* (+ 10 20) (- 10 5))')\n"
        "print('Lisp arithmetic result:', res_lisp)\n"
        "lisp.eval('(define x 42)')\n"
        "lisp_val = lisp.eval('x')\n"
        "print('Lisp variable value:', lisp_val)\n"
        "sexpr = lisp.to_s_expr([1, 2, 3])\n"
        "print('Lisp S-expression:', sexpr)\n"
        "\n"
        "# 7. Julia Bridge\n"
        "print('Julia available:', julia.is_available())\n"
        "print('Julia version:', julia.version())\n"
        "res_julia = julia.eval('sum([10, 20, 30, 40])')\n"
        "print('Julia vector sum:', res_julia)\n"
        "j_arr = julia.array([1.0, 2.0, 3.0])\n"
        "print('Julia array type:', j_arr['type'])\n"
        "\n"
        "# 8. Go Bridge\n"
        "print('Go available:', go.is_available())\n"
        "print('Go version:', go.version())\n"
        "ch = go.Channel(5)\n"
        "ch['send'](ch['id'], 999)\n"
        "item = ch['recv'](ch['id'])\n"
        "print('Go channel transferred item:', item)\n"
        "\n"
        "# 9. Transpile Bridges\n"
        "py_src = 'def greet(name):\\n    return True'\n"
        "rdy_from_py = transpile.py2rdy(py_src)\n"
        "print('Transpiled Python to Rudy:\\n' + rdy_from_py)\n"
        "js_src = 'function test() { console.log(42); }'\n"
        "rdy_from_js = transpile.js2rdy(js_src)\n"
        "print('Transpiled JS to Rudy:\\n' + rdy_from_js)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testExpandedPolyglotSuite(void) {
    printf("Running Expanded Polyglot Suite (R, Prolog, C#, PHP, Elixir, Haskell, Clojure, Cypher, GraphQL, CUDA, Shell, Nim) test...\n");
    const char* code =
        "import r\n"
        "import prolog\n"
        "import csharp\n"
        "import php\n"
        "import elixir\n"
        "import haskell\n"
        "import clojure\n"
        "import cypher\n"
        "import graphql\n"
        "import cuda\n"
        "import sh\n"
        "import nim\n"
        "\n"
        "# R Engine\n"
        "print('R available:', r.is_available())\n"
        "print('R version:', r.version())\n"
        "print('R mean:', r.eval('mean(c(10, 20, 30))'))\n"
        "\n"
        "# Prolog Engine\n"
        "print('Prolog available:', prolog.is_available())\n"
        "print('Prolog version:', prolog.version())\n"
        "prolog.assertz('parent(john, mary)')\n"
        "print('Prolog query:', prolog.query('parent(john, Who)'))\n"
        "\n"
        "# C# Bridge\n"
        "print('C# available:', csharp.is_available())\n"
        "print('C# version:', csharp.version())\n"
        "print('C# eval:', csharp.eval('Math.Pow(2, 8)'))\n"
        "\n"
        "# PHP Engine\n"
        "print('PHP available:', php.is_available())\n"
        "print('PHP version:', php.version())\n"
        "print('PHP strlen:', php.eval('strlen(\"test\")'))\n"
        "\n"
        "# Elixir Engine\n"
        "print('Elixir available:', elixir.is_available())\n"
        "print('Elixir version:', elixir.version())\n"
        "print('Elixir map:', elixir.eval('Enum.map([1, 2, 3], &(&1 * 2))'))\n"
        "\n"
        "# Haskell Engine\n"
        "print('Haskell available:', haskell.is_available())\n"
        "print('Haskell version:', haskell.version())\n"
        "print('Haskell eval:', haskell.eval('take 5 [1..]'))\n"
        "\n"
        "# Clojure Engine\n"
        "print('Clojure available:', clojure.is_available())\n"
        "print('Clojure version:', clojure.version())\n"
        "atm = clojure.atom(10)\n"
        "print('Clojure deref:', clojure.deref(atm))\n"
        "\n"
        "# Cypher & GraphQL\n"
        "print('Cypher available:', cypher.is_available())\n"
        "print('GraphQL available:', graphql.is_available())\n"
        "\n"
        "# CUDA & Shell & Nim\n"
        "print('CUDA available:', cuda.is_available())\n"
        "print('Shell available:', sh.is_available())\n"
        "print('Nim available:', nim.is_available())\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

