#include "rudy/stdlib/builtin_internal.h"
#include "rudy/polyglot/lua_bridge.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/polyglot/rust_bridge.h"
#include "rudy/polyglot/zig_bridge.h"
#include "rudy/polyglot/ruby_bridge.h"
#include "rudy/polyglot/lisp_bridge.h"
#include "rudy/polyglot/julia_bridge.h"
#include "rudy/polyglot/go_bridge.h"
#include "rudy/polyglot/transpile_bridges.h"
#include "rudy/polyglot/r_bridge.h"
#include "rudy/polyglot/prolog_bridge.h"
#include "rudy/polyglot/csharp_bridge.h"
#include "rudy/polyglot/php_bridge.h"
#include "rudy/polyglot/elixir_bridge.h"
#include "rudy/polyglot/haskell_bridge.h"
#include "rudy/polyglot/clojure_bridge.h"
#include "rudy/polyglot/graph_bridges.h"
#include "rudy/polyglot/cuda_bridge.h"
#include "rudy/polyglot/shell_bridge.h"

#define REG_NAT(m, n, fn, a) defineNativeInTable(&(m)->globals, n, fn, a)

void registerBuiltinPolyglot(void) {
    ObjModule* luaMod = getOrCreateModule("lua");
    REG_NAT(luaMod, "is_available", luaIsAvailableNative, 0);
    REG_NAT(luaMod, "version", luaVersionNative, 0);
    REG_NAT(luaMod, "new_state", luaNewStateNative, 0);
    REG_NAT(luaMod, "eval", luaEvalNative, 1);
    REG_NAT(luaMod, "exec", luaExecNative, 1);
    REG_NAT(luaMod, "call", luaCallNative, -1);
    REG_NAT(luaMod, "set_global", luaSetGlobalNative, 2);
    REG_NAT(luaMod, "get_global", luaGetGlobalNative, 1);
    REG_NAT(luaMod, "table_to_dict", luaTableToDictNative, 1);

    const char* pyNames[] = {"python", "py", NULL};
    for (int i = 0; pyNames[i] != NULL; i++) {
        ObjModule* pyMod = getOrCreateModule(pyNames[i]);
        REG_NAT(pyMod, "is_available", pythonIsAvailableNative, 0);
        REG_NAT(pyMod, "version", pythonVersionNative, 0);
        REG_NAT(pyMod, "eval", pythonEvalNative, 1);
        REG_NAT(pyMod, "exec", pythonExecNative, 1);
        REG_NAT(pyMod, "import_module", pythonImportModuleNative, 1);
        REG_NAT(pyMod, "call", pythonCallNative, -1);
        REG_NAT(pyMod, "call_method", pythonCallMethodNative, -1);
        REG_NAT(pyMod, "get_attr", pythonGetAttrNative, 2);
        REG_NAT(pyMod, "getattr", pythonGetAttrNative, 2);
        REG_NAT(pyMod, "set_attr", pythonSetAttrNative, 3);
        REG_NAT(pyMod, "setattr", pythonSetAttrNative, 3);
        REG_NAT(pyMod, "Runtime", pythonRuntimeNative, -1);
        REG_NAT(pyMod, "runtime", pythonRuntimeNative, -1);
        REG_NAT(pyMod, "to_tensor", pythonToTensorNative, 1);
        REG_NAT(pyMod, "from_tensor", pythonFromTensorNative, 1);
        REG_NAT(pyMod, "release", pythonReleaseHandleNative, 1);
        REG_NAT(pyMod, "gc_collect", pythonGcCollectNative, 0);
        REG_NAT(pyMod, "call_kw", pythonCallKwNative, -1);
        REG_NAT(pyMod, "dir", pythonDirNative, 1);
        REG_NAT(pyMod, "has_attr", pythonHasAttrNative, 2);
        REG_NAT(pyMod, "hasattr", pythonHasAttrNative, 2);
        REG_NAT(pyMod, "del_attr", pythonDelAttrNative, 2);
        REG_NAT(pyMod, "delattr", pythonDelAttrNative, 2);
        REG_NAT(pyMod, "str", pythonStrNative, 1);
        REG_NAT(pyMod, "repr", pythonReprNative, 1);
        REG_NAT(pyMod, "len", pythonLenNative, 1);
        REG_NAT(pyMod, "is_instance", pythonIsInstanceNative, 2);
        REG_NAT(pyMod, "isinstance", pythonIsInstanceNative, 2);
        REG_NAT(pyMod, "to_rudy", pythonToRudyNative, 1);
        REG_NAT(pyMod, "tuple", pythonTupleNative, -1);
        REG_NAT(pyMod, "set_global", pythonSetGlobalNative, 2);
        REG_NAT(pyMod, "get_global", pythonGetGlobalNative, 1);
    }

    ObjModule* rustMod = getOrCreateModule("rust");
    REG_NAT(rustMod, "is_available", rustIsAvailableNative, 0);
    REG_NAT(rustMod, "version", rustVersionNative, 0);
    REG_NAT(rustMod, "load_lib", rustLoadLibNative, 1);
    REG_NAT(rustMod, "call", rustCallNative, -1);
    REG_NAT(rustMod, "build_crate", rustBuildCrateNative, -1);
    REG_NAT(rustMod, "alloc_buffer", rustAllocBufferNative, 1);
    REG_NAT(rustMod, "free_buffer", rustFreeBufferNative, 1);

    ObjModule* zigMod = getOrCreateModule("zig");
    REG_NAT(zigMod, "is_available", zigIsAvailableNative, 0);
    REG_NAT(zigMod, "version", zigVersionNative, 0);
    REG_NAT(zigMod, "compile", zigCompileNative, -1);
    REG_NAT(zigMod, "run", zigRunNative, -1);
    REG_NAT(zigMod, "eval_c", zigEvalCNative, 1);
    REG_NAT(zigMod, "build_lib", zigBuildLibNative, -1);

    const char* rubyNames[] = {"ruby", "mruby", NULL};
    for (int i = 0; rubyNames[i] != NULL; i++) {
        ObjModule* rubyMod = getOrCreateModule(rubyNames[i]);
        REG_NAT(rubyMod, "is_available", rubyIsAvailableNative, 0);
        REG_NAT(rubyMod, "version", rubyVersionNative, 0);
        REG_NAT(rubyMod, "eval", rubyEvalNative, 1);
        REG_NAT(rubyMod, "exec", rubyExecNative, 1);
        REG_NAT(rubyMod, "call", rubyCallNative, -1);
        REG_NAT(rubyMod, "set_global", rubySetGlobalNative, 2);
        REG_NAT(rubyMod, "get_global", rubyGetGlobalNative, 1);
    }

    const char* lispNames[] = {"lisp", "scheme", NULL};
    for (int i = 0; lispNames[i] != NULL; i++) {
        ObjModule* lispMod = getOrCreateModule(lispNames[i]);
        REG_NAT(lispMod, "is_available", lispIsAvailableNative, 0);
        REG_NAT(lispMod, "version", lispVersionNative, 0);
        REG_NAT(lispMod, "eval", lispEvalNative, 1);
        REG_NAT(lispMod, "parse", lispParseNative, 1);
        REG_NAT(lispMod, "to_s_expr", lispToSExprNative, 1);
        REG_NAT(lispMod, "define", lispDefineNative, 2);
    }

    ObjModule* juliaMod = getOrCreateModule("julia");
    REG_NAT(juliaMod, "is_available", juliaIsAvailableNative, 0);
    REG_NAT(juliaMod, "version", juliaVersionNative, 0);
    REG_NAT(juliaMod, "eval", juliaEvalNative, 1);
    REG_NAT(juliaMod, "exec", juliaExecNative, 1);
    REG_NAT(juliaMod, "call", juliaCallNative, -1);
    REG_NAT(juliaMod, "array", juliaArrayNative, 1);

    const char* goNames[] = {"go", "golang", NULL};
    for (int i = 0; goNames[i] != NULL; i++) {
        ObjModule* goMod = getOrCreateModule(goNames[i]);
        REG_NAT(goMod, "is_available", goIsAvailableNative, 0);
        REG_NAT(goMod, "version", goVersionNative, 0);
        REG_NAT(goMod, "load_plugin", goLoadPluginNative, 1);
        REG_NAT(goMod, "call", goCallNative, -1);
        REG_NAT(goMod, "Channel", goChannelNative, 1);
    }

    ObjModule* trMod = getOrCreateModule("transpile");
    REG_NAT(trMod, "py2rdy", transpilePy2RdyNative, 1);
    REG_NAT(trMod, "js2rdy", transpileJs2RdyNative, 1);
    REG_NAT(trMod, "lua2rdy", transpileLua2RdyNative, 1);
    REG_NAT(trMod, "convert", transpileConvertNative, -1);

    ObjModule* rMod = getOrCreateModule("r");
    REG_NAT(rMod, "is_available", rIsAvailableNative, 0);
    REG_NAT(rMod, "version", rVersionNative, 0);
    REG_NAT(rMod, "eval", rEvalNative, 1);
    REG_NAT(rMod, "exec", rExecNative, 1);
    REG_NAT(rMod, "call", rCallNative, -1);
    REG_NAT(rMod, "vector", rVectorNative, 1);
    REG_NAT(rMod, "summary", rSummaryNative, 1);

    ObjModule* prologMod = getOrCreateModule("prolog");
    REG_NAT(prologMod, "is_available", prologIsAvailableNative, 0);
    REG_NAT(prologMod, "version", prologVersionNative, 0);
    REG_NAT(prologMod, "assertz", prologAssertzNative, 1);
    REG_NAT(prologMod, "rule", prologRuleNative, 2);
    REG_NAT(prologMod, "query", prologQueryNative, 1);
    REG_NAT(prologMod, "retract", prologRetractNative, 1);
    REG_NAT(prologMod, "clear", prologClearNative, 0);

    ObjModule* csMod = getOrCreateModule("csharp");
    REG_NAT(csMod, "is_available", csharpIsAvailableNative, 0);
    REG_NAT(csMod, "version", csharpVersionNative, 0);
    REG_NAT(csMod, "compile", csharpCompileNative, -1);
    REG_NAT(csMod, "eval", csharpEvalNative, 1);
    REG_NAT(csMod, "load_assembly", csharpLoadAssemblyNative, 1);
    REG_NAT(csMod, "call", csharpCallNative, -1);

    ObjModule* phpMod = getOrCreateModule("php");
    REG_NAT(phpMod, "is_available", phpIsAvailableNative, 0);
    REG_NAT(phpMod, "version", phpVersionNative, 0);
    REG_NAT(phpMod, "eval", phpEvalNative, 1);
    REG_NAT(phpMod, "exec", phpExecNative, 1);
    REG_NAT(phpMod, "render", phpRenderNative, 1);
    REG_NAT(phpMod, "call", phpCallNative, -1);

    ObjModule* elixirMod = getOrCreateModule("elixir");
    REG_NAT(elixirMod, "is_available", elixirIsAvailableNative, 0);
    REG_NAT(elixirMod, "version", elixirVersionNative, 0);
    REG_NAT(elixirMod, "eval", elixirEvalNative, 1);
    REG_NAT(elixirMod, "spawn", elixirSpawnNative, -1);
    REG_NAT(elixirMod, "send", elixirSendNative, 2);
    REG_NAT(elixirMod, "match", elixirPatternMatchNative, 2);

    ObjModule* haskellMod = getOrCreateModule("haskell");
    REG_NAT(haskellMod, "is_available", haskellIsAvailableNative, 0);
    REG_NAT(haskellMod, "version", haskellVersionNative, 0);
    REG_NAT(haskellMod, "eval", haskellEvalNative, 1);
    REG_NAT(haskellMod, "lazy", haskellLazyNative, 1);
    REG_NAT(haskellMod, "curry", haskellCurryNative, 1);

    ObjModule* cljMod = getOrCreateModule("clojure");
    REG_NAT(cljMod, "is_available", clojureIsAvailableNative, 0);
    REG_NAT(cljMod, "version", clojureVersionNative, 0);
    REG_NAT(cljMod, "eval", clojureEvalNative, 1);
    REG_NAT(cljMod, "atom", clojureAtomNative, 1);
    REG_NAT(cljMod, "deref", clojureDerefNative, 1);
    REG_NAT(cljMod, "reset", clojureResetNative, 2);
    REG_NAT(cljMod, "assoc", clojureAssocNative, -1);

    ObjModule* cypherMod = getOrCreateModule("cypher");
    REG_NAT(cypherMod, "is_available", cypherIsAvailableNative, 0);
    REG_NAT(cypherMod, "version", cypherVersionNative, 0);
    REG_NAT(cypherMod, "query", cypherQueryNative, 1);
    REG_NAT(cypherMod, "match", cypherMatchNative, 1);

    ObjModule* gqlMod = getOrCreateModule("graphql");
    REG_NAT(gqlMod, "is_available", graphqlIsAvailableNative, 0);
    REG_NAT(gqlMod, "version", graphqlVersionNative, 0);
    REG_NAT(gqlMod, "schema", graphqlSchemaNative, 1);
    REG_NAT(gqlMod, "query", graphqlQueryNative, 1);
    REG_NAT(gqlMod, "mutate", graphqlMutateNative, 1);

    ObjModule* cudaMod = getOrCreateModule("cuda");
    REG_NAT(cudaMod, "is_available", cudaIsAvailableNative, 0);
    REG_NAT(cudaMod, "version", cudaVersionNative, 0);
    REG_NAT(cudaMod, "device_count", cudaDeviceCountNative, 0);
    REG_NAT(cudaMod, "device_name", cudaDeviceNameNative, 0);
    REG_NAT(cudaMod, "compile_ptx", cudaCompilePtxNative, 1);
    REG_NAT(cudaMod, "launch_kernel", cudaLaunchKernelNative, -1);
    REG_NAT(cudaMod, "alloc_device", cudaAllocDeviceNative, 1);
    REG_NAT(cudaMod, "free_device", cudaFreeDeviceNative, 1);
    REG_NAT(cudaMod, "mem_info", cudaMemInfoNative, 0);

    const char* shNames[] = {"shell", "sh", NULL};
    for (int i = 0; shNames[i] != NULL; i++) {
        ObjModule* shMod = getOrCreateModule(shNames[i]);
        REG_NAT(shMod, "is_available", shellIsAvailableNative, 0);
        REG_NAT(shMod, "version", shellVersionNative, 0);
        REG_NAT(shMod, "run", shellRunNative, 1);
        REG_NAT(shMod, "pipe", shellPipeNative, -1);
        REG_NAT(shMod, "which", shellWhichNative, 1);
    }

    ObjModule* nimMod = getOrCreateModule("nim");
    REG_NAT(nimMod, "is_available", nimIsAvailableNative, 0);
    REG_NAT(nimMod, "version", nimVersionNative, 0);
    REG_NAT(nimMod, "compile", nimCompileNative, -1);
    REG_NAT(nimMod, "run", nimRunNative, 1);
    REG_NAT(nimMod, "eval_c", nimEvalCNative, 1);
}
