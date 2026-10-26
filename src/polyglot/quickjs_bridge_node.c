#include "rudy/polyglot/quickjs_internal.h"
#include "rudy/runtime/vm.h" /* T32: push/pop for rooting windows */

void qjsBootstrapNodeEnv(QuickJSRuntime* qrt) {
    if (!qrt || !qrt->ctx || qrt->nodeEnvBootstrapped) return;

    JSContext* ctx = qrt->ctx;
    JSValue globalObj = JS_GetGlobalObject(ctx);

    // 1. require() function
    JSValue requireFn = JS_NewCFunction(ctx, jsNodeRequire, "require", 1);
    JS_SetPropertyStr(ctx, globalObj, "require", requireFn);

    // 2. process object
    Value processMod = nodeCreateProcessModule();
    push(processMod); /* T32 */
    JSValue processObj = rudyValueToQjs(ctx, processMod);
    JS_SetPropertyStr(ctx, globalObj, "process", processObj);
    pop(); /* T32 */

    // 3. Buffer object & methods
    Value bufferMod = nodeCreateBufferModule();
    push(bufferMod); /* T32 */
    JSValue bufferObj = rudyValueToQjs(ctx, bufferMod);
    JS_SetPropertyStr(ctx, globalObj, "Buffer", bufferObj);
    pop(); /* T32 */

    // 4. Enhanced console and Node.js built-in polyfills
    const char* nodePolyfill =
        "(function() {\n"
        "    if (typeof globalThis.console === 'undefined') { globalThis.console = {}; }\n"
        "    if (!globalThis.console.dir) { globalThis.console.dir = function(x) { console.log(JSON.stringify(x, null, 2)); }; }\n"
        "    if (!globalThis.console.time) { globalThis._times = {}; globalThis.console.time = function(l) { globalThis._times[l] = Date.now(); }; }\n"
        "    if (!globalThis.console.timeEnd) { globalThis.console.timeEnd = function(l) { var d = Date.now() - (globalThis._times[l] || Date.now()); console.log(l + ': ' + d + 'ms'); }; }\n"
        "    const isWin = typeof process !== 'undefined' && process.platform === 'win32';\n"
        "    const sep = isWin ? '\\\\' : '/';\n"
        "    const path = {\n"
        "        sep: sep,\n"
        "        delimiter: isWin ? ';' : ':',\n"
        "        join: function(...parts) {\n"
        "            return parts.filter(Boolean).join(sep).replace(/[\\\\\\/]+/g, sep);\n"
        "        },\n"
        "        resolve: function(...parts) { return path.join(...parts); },\n"
        "        dirname: function(p) {\n"
        "            if (!p) return '.';\n"
        "            const idx = Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\\\'));\n"
        "            return idx > 0 ? p.slice(0, idx) : (idx === 0 ? p[0] : '.');\n"
        "        },\n"
        "        basename: function(p, ext) {\n"
        "            if (!p) return '';\n"
        "            const idx = Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\\\'));\n"
        "            let b = idx >= 0 ? p.slice(idx + 1) : p;\n"
        "            if (ext && b.endsWith(ext)) b = b.slice(0, -ext.length);\n"
        "            return b;\n"
        "        },\n"
        "        extname: function(p) {\n"
        "            if (!p) return '';\n"
        "            const b = path.basename(p);\n"
        "            const idx = b.lastIndexOf('.');\n"
        "            return idx > 0 ? b.slice(idx) : '';\n"
        "        },\n"
        "        isAbsolute: function(p) {\n"
        "            if (!p) return false;\n"
        "            if (isWin) return /^[a-zA-Z]:[\\\\\\/]/.test(p) || p.startsWith('\\\\\\\\');\n"
        "            return p.startsWith('/');\n"
        "        }\n"
        "    };\n"
        "    class EventEmitter {\n"
        "        constructor() { this._events = {}; }\n"
        "        on(event, listener) {\n"
        "            if (!this._events[event]) this._events[event] = [];\n"
        "            this._events[event].push(listener);\n"
        "            return this;\n"
        "        }\n"
        "        once(event, listener) {\n"
        "            const g = (...args) => { this.removeListener(event, g); listener.apply(this, args); };\n"
        "            return this.on(event, g);\n"
        "        }\n"
        "        emit(event, ...args) {\n"
        "            if (!this._events[event]) return false;\n"
        "            for (const fn of [...this._events[event]]) { fn.apply(this, args); }\n"
        "            return true;\n"
        "        }\n"
        "        removeListener(event, listener) {\n"
        "            if (!this._events[event]) return this;\n"
        "            this._events[event] = this._events[event].filter(l => l !== listener);\n"
        "            return this;\n"
        "        }\n"
        "        removeAllListeners(event) {\n"
        "            if (event) delete this._events[event]; else this._events = {};\n"
        "            return this;\n"
        "        }\n"
        "        listenerCount(event) { return (this._events[event] || []).length; }\n"
        "    }\n"
        "    const crypto = {\n"
        "        randomUUID: function() {\n"
        "            return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {\n"
        "                const r = Math.random() * 16 | 0;\n"
        "                const v = c === 'x' ? r : (r & 0x3 | 0x8);\n"
        "                return v.toString(16);\n"
        "            });\n"
        "        },\n"
        "        randomBytes: function(size) {\n"
        "            const buf = new Uint8Array(size);\n"
        "            for (let i = 0; i < size; i++) buf[i] = Math.floor(Math.random() * 256);\n"
        "            return buf;\n"
        "        },\n"
        "        randomInt: function(min, max) {\n"
        "            if (max === undefined) { max = min; min = 0; }\n"
        "            return Math.floor(Math.random() * (max - min)) + min;\n"
        "        }\n"
        "    };\n"
        "    const querystring = {\n"
        "        parse: function(qs) {\n"
        "            const out = {};\n"
        "            if (!qs) return out;\n"
        "            qs = qs.replace(/^\\?/, '');\n"
        "            for (const pair of qs.split('&')) {\n"
        "                if (!pair) continue;\n"
        "                const [k, v] = pair.split('=');\n"
        "                out[decodeURIComponent(k)] = v !== undefined ? decodeURIComponent(v) : '';\n"
        "            }\n"
        "            return out;\n"
        "        },\n"
        "        stringify: function(obj) {\n"
        "            if (!obj) return '';\n"
        "            return Object.entries(obj)\n"
        "                .map(([k, v]) => encodeURIComponent(k) + '=' + encodeURIComponent(v))\n"
        "                .join('&');\n"
        "        },\n"
        "        escape: encodeURIComponent,\n"
        "        unescape: decodeURIComponent\n"
        "    };\n"
        "    const assert = function(val, msg) { if (!val) throw new Error(msg || 'Assertion failed'); };\n"
        "    assert.ok = assert;\n"
        "    assert.strictEqual = function(a, b, msg) { if (a !== b) throw new Error(msg || `Expected ${a} === ${b}`); };\n"
        "    assert.deepStrictEqual = function(a, b, msg) { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(msg || 'Deep equality failed'); };\n"
        "    assert.throws = function(fn) { let th = false; try { fn(); } catch(e) { th = true; } if (!th) throw new Error('Expected throw'); };\n"
        "    globalThis.__node_builtins__ = {\n"
        "        path: path,\n"
        "        events: { EventEmitter: EventEmitter },\n"
        "        crypto: crypto,\n"
        "        querystring: querystring,\n"
        "        assert: assert\n"
        "    };\n"
        "})();\n";
    JSValue polyRes = JS_Eval(ctx, nodePolyfill, strlen(nodePolyfill), "<bootstrap>", JS_EVAL_TYPE_GLOBAL);
    JS_FreeValue(ctx, polyRes);

    // 5. globalThis.rudy object for symmetric JS -> Rudy execution
    JSValue rudyObj = JS_NewObject(ctx);
    JS_SetPropertyStr(ctx, rudyObj, "version", JS_NewString(ctx, RUDY_VERSION));
    JS_SetPropertyStr(ctx, globalObj, "rudy", rudyObj);

    JS_FreeValue(ctx, globalObj);
    qrt->nodeEnvBootstrapped = true;
}

void qjsInstallCommonJSLoader(QuickJSRuntime* qrt) {
    qjsBootstrapNodeEnv(qrt);
}

// -----------------------------------------------------------------------------
// Evaluation & Syntax Validation
// -----------------------------------------------------------------------------

