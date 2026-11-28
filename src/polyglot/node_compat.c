#include "rudy/polyglot/node_compat.h"
#include "rudy/web/react_native.h"
#include "rudy/polyglot/v8_engine.h"
#include "rudy/polyglot/jsx_transform.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#include <process.h>
#define getcwd _getcwd
#define getpid _getpid
#else
#include <unistd.h>
#include <sys/types.h>
#include <sys/utsname.h>
#endif

static bool nodeCompatInitialized = false;

void initNodeCompat(void) {
    nodeCompatInitialized = true;
}

void freeNodeCompat(void) {
    nodeCompatInitialized = false;
}

bool nodeIsBuiltinModule(const char* name) {
    if (!name) return false;
    if (strncmp(name, "node:", 5) == 0) name += 5;
    const char* builtins[] = {
        "fs", "path", "os", "util", "events", "http", "https",
        "stream", "net", "dns", "crypto", "url", "querystring",
        "assert", "buffer", "Buffer", "console", "process", "zlib", "child_process",
        "timers", "readline", "tls", "string_decoder", NULL
    };
    for (int i = 0; builtins[i]; i++) {
        if (strcmp(name, builtins[i]) == 0) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// 1. process Module
// ---------------------------------------------------------------------------
Value nodeCreateProcessModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    // process.platform
#ifdef _WIN32
    dictSetByCString(dict, "platform", OBJ_VAL(copyString("win32", 5)));
    dictSetByCString(dict, "arch", OBJ_VAL(copyString("x64", 3)));
#elif defined(__APPLE__)
    dictSetByCString(dict, "platform", OBJ_VAL(copyString("darwin", 6)));
    dictSetByCString(dict, "arch", OBJ_VAL(copyString("arm64", 5)));
#else
    dictSetByCString(dict, "platform", OBJ_VAL(copyString("linux", 5)));
    dictSetByCString(dict, "arch", OBJ_VAL(copyString("x64", 3)));
#endif

    // process.pid
    dictSet(dict, OBJ_VAL(copyString("pid", 3)), INT_VAL((int64_t)getpid()));

    // process.version & versions
    char verBuf[64];
    snprintf(verBuf, sizeof(verBuf), "v%s", RUDY_VERSION);
    dictSetByCString(dict, "version", OBJ_VAL(copyString(verBuf, (int)strlen(verBuf))));

    ObjDict* vers = newDict();
    push(OBJ_VAL(vers));
    dictSetByCString(vers, "rudy", OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    dictSetByCString(vers, "node", OBJ_VAL(copyString("20.18.0", 7)));
    dictSetByCString(vers, "v8", OBJ_VAL(copyString("13.0.0", 6)));
    dictSetByCString(vers, "uv", OBJ_VAL(copyString("1.48.0", 6)));
    dictSet(dict, OBJ_VAL(copyString("versions", 8)), OBJ_VAL(vers));
    pop();

    // process.cwd()
    char cwdBuf[1024];
    if (getcwd(cwdBuf, sizeof(cwdBuf)) != NULL) {
        dictSetByCString(dict, "cwd", OBJ_VAL(copyString(cwdBuf, (int)strlen(cwdBuf))));
    } else {
        dictSetByCString(dict, "cwd", OBJ_VAL(copyString(".", 1)));
    }

    // process.argv
    ObjList* argvList = newList();
    push(OBJ_VAL(argvList));
    listAppend(argvList, OBJ_VAL(copyString("rudy", 4)));
    dictSet(dict, OBJ_VAL(copyString("argv", 4)), OBJ_VAL(argvList));
    pop();

    // process.env
    ObjDict* envDict = newDict();
    push(OBJ_VAL(envDict));
    const char* envKeys[] = {"HOME", "USERPROFILE", "PATH", "USER", "USERNAME", "TEMP", "TMP", "NODE_ENV", NULL};
    for (int i = 0; envKeys[i]; i++) {
        const char* val = getenv(envKeys[i]);
        if (val) {
            {   /* KI-27 (T31): key-first rooting, both-fresh */
                ObjString* k = copyString(envKeys[i], (int)strlen(envKeys[i]));
                push(OBJ_VAL(k));
                Value v = OBJ_VAL(copyString(val, (int)strlen(val)));
                push(v);
                dictSet(envDict, OBJ_VAL(k), v);
                pop();
                pop();
            }
        }
    }
    dictSet(dict, OBJ_VAL(copyString("env", 3)), OBJ_VAL(envDict));
    pop();

    return pop();
}

// ---------------------------------------------------------------------------
// 2. console Module
// ---------------------------------------------------------------------------
Value nodeCreateConsoleModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "log", OBJ_VAL(copyString("[Function: log]", 15)));
    dictSetByCString(dict, "info", OBJ_VAL(copyString("[Function: info]", 16)));
    dictSetByCString(dict, "warn", OBJ_VAL(copyString("[Function: warn]", 16)));
    dictSetByCString(dict, "error", OBJ_VAL(copyString("[Function: error]", 17)));
    dictSetByCString(dict, "debug", OBJ_VAL(copyString("[Function: debug]", 17)));
    dictSetByCString(dict, "dir", OBJ_VAL(copyString("[Function: dir]", 15)));
    dictSetByCString(dict, "table", OBJ_VAL(copyString("[Function: table]", 17)));
    dictSetByCString(dict, "time", OBJ_VAL(copyString("[Function: time]", 16)));
    dictSetByCString(dict, "timeEnd", OBJ_VAL(copyString("[Function: timeEnd]", 19)));
    dictSetByCString(dict, "assert", OBJ_VAL(copyString("[Function: assert]", 18)));
    return pop();
}

// ---------------------------------------------------------------------------
// 3. Buffer Module & Global
// ---------------------------------------------------------------------------
Value nodeCreateBufferModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("isBuffer", 8)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("byteLength", 10)), INT_VAL(0));
    dictSetByCString(dict, "from", OBJ_VAL(copyString("[Function: from]", 16)));
    dictSetByCString(dict, "alloc", OBJ_VAL(copyString("[Function: alloc]", 17)));
    dictSetByCString(dict, "allocUnsafe", OBJ_VAL(copyString("[Function: allocUnsafe]", 23)));
    dictSetByCString(dict, "concat", OBJ_VAL(copyString("[Function: concat]", 18)));
    return pop();
}

// ---------------------------------------------------------------------------
// 4. fs Module (node:fs)
// ---------------------------------------------------------------------------
Value nodeCreateFsModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    dictSet(dict, OBJ_VAL(copyString("existsSync", 10)), BOOL_VAL(true));
    dictSetByCString(dict, "readFileSync", OBJ_VAL(copyString("[Function: readFileSync]", 24)));
    dictSetByCString(dict, "writeFileSync", OBJ_VAL(copyString("[Function: writeFileSync]", 25)));
    dictSetByCString(dict, "statSync", OBJ_VAL(copyString("[Function: statSync]", 20)));
    dictSetByCString(dict, "lstatSync", OBJ_VAL(copyString("[Function: lstatSync]", 21)));
    dictSetByCString(dict, "readdirSync", OBJ_VAL(copyString("[Function: readdirSync]", 23)));
    dictSetByCString(dict, "mkdirSync", OBJ_VAL(copyString("[Function: mkdirSync]", 21)));
    dictSetByCString(dict, "rmdirSync", OBJ_VAL(copyString("[Function: rmdirSync]", 21)));
    dictSetByCString(dict, "unlinkSync", OBJ_VAL(copyString("[Function: unlinkSync]", 22)));
    dictSetByCString(dict, "renameSync", OBJ_VAL(copyString("[Function: renameSync]", 22)));
    dictSetByCString(dict, "copyFileSync", OBJ_VAL(copyString("[Function: copyFileSync]", 24)));
    dictSetByCString(dict, "appendFileSync", OBJ_VAL(copyString("[Function: appendFileSync]", 26)));
    dictSetByCString(dict, "realpathSync", OBJ_VAL(copyString("[Function: realpathSync]", 24)));
    dictSetByCString(dict, "createReadStream", OBJ_VAL(copyString("[Function: createReadStream]", 28)));
    dictSetByCString(dict, "createWriteStream", OBJ_VAL(copyString("[Function: createWriteStream]", 29)));

    // fs.constants
    ObjDict* c = newDict();
    push(OBJ_VAL(c));
    dictSet(c, OBJ_VAL(copyString("F_OK", 4)), INT_VAL(0));
    dictSet(c, OBJ_VAL(copyString("R_OK", 4)), INT_VAL(4));
    dictSet(c, OBJ_VAL(copyString("W_OK", 4)), INT_VAL(2));
    dictSet(c, OBJ_VAL(copyString("X_OK", 4)), INT_VAL(1));
    dictSet(dict, OBJ_VAL(copyString("constants", 9)), OBJ_VAL(c));
    pop();

    return pop();
}

// ---------------------------------------------------------------------------
// 5. path Module (node:path)
// ---------------------------------------------------------------------------
Value nodeCreatePathModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

#ifdef _WIN32
    dictSetByCString(dict, "sep", OBJ_VAL(copyString("\\", 1)));
    dictSetByCString(dict, "delimiter", OBJ_VAL(copyString(";", 1)));
#else
    dictSetByCString(dict, "sep", OBJ_VAL(copyString("/", 1)));
    dictSetByCString(dict, "delimiter", OBJ_VAL(copyString(":", 1)));
#endif

    dictSetByCString(dict, "join", OBJ_VAL(copyString("[Function: join]", 16)));
    dictSetByCString(dict, "resolve", OBJ_VAL(copyString("[Function: resolve]", 19)));
    dictSetByCString(dict, "normalize", OBJ_VAL(copyString("[Function: normalize]", 21)));
    dictSetByCString(dict, "dirname", OBJ_VAL(copyString("[Function: dirname]", 19)));
    dictSetByCString(dict, "basename", OBJ_VAL(copyString("[Function: basename]", 20)));
    dictSetByCString(dict, "extname", OBJ_VAL(copyString("[Function: extname]", 19)));
    dictSetByCString(dict, "isAbsolute", OBJ_VAL(copyString("[Function: isAbsolute]", 22)));
    dictSetByCString(dict, "relative", OBJ_VAL(copyString("[Function: relative]", 20)));
    dictSetByCString(dict, "parse", OBJ_VAL(copyString("[Function: parse]", 17)));
    dictSetByCString(dict, "format", OBJ_VAL(copyString("[Function: format]", 18)));

    return pop();
}

// ---------------------------------------------------------------------------
// 6. os Module (node:os)
// ---------------------------------------------------------------------------
Value nodeCreateOsModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

#ifdef _WIN32
    dictSetByCString(dict, "platform", OBJ_VAL(copyString("win32", 5)));
    dictSetByCString(dict, "type", OBJ_VAL(copyString("Windows_NT", 10)));
    dictSetByCString(dict, "EOL", OBJ_VAL(copyString("\r\n", 2)));
#elif defined(__APPLE__)
    dictSetByCString(dict, "platform", OBJ_VAL(copyString("darwin", 6)));
    dictSetByCString(dict, "type", OBJ_VAL(copyString("Darwin", 6)));
    dictSetByCString(dict, "EOL", OBJ_VAL(copyString("\n", 1)));
#else
    dictSetByCString(dict, "platform", OBJ_VAL(copyString("linux", 5)));
    dictSetByCString(dict, "type", OBJ_VAL(copyString("Linux", 5)));
    dictSetByCString(dict, "EOL", OBJ_VAL(copyString("\n", 1)));
#endif

    dictSetByCString(dict, "arch", OBJ_VAL(copyString("x64", 3)));
    dictSet(dict, OBJ_VAL(copyString("totalmem", 8)), INT_VAL(17179869184LL)); // 16 GB default
    dictSet(dict, OBJ_VAL(copyString("freemem", 7)), INT_VAL(8589934592LL));   // 8 GB default
    dictSet(dict, OBJ_VAL(copyString("uptime", 6)), INT_VAL(36000));
    dictSetByCString(dict, "hostname", OBJ_VAL(copyString("localhost", 9)));
    dictSetByCString(dict, "homedir", OBJ_VAL(copyString("~", 1)));
    dictSetByCString(dict, "tmpdir", OBJ_VAL(copyString("/tmp", 4)));

    // os.cpus()
    ObjList* cpusList = newList();
    push(OBJ_VAL(cpusList));
    ObjDict* cpu0 = newDict();
    push(OBJ_VAL(cpu0));
    dictSetByCString(cpu0, "model", OBJ_VAL(copyString("Native x86_64 Processor", 23)));
    dictSet(cpu0, OBJ_VAL(copyString("speed", 5)), INT_VAL(3200));
    listAppend(cpusList, OBJ_VAL(cpu0));
    pop();
    dictSet(dict, OBJ_VAL(copyString("cpus", 4)), OBJ_VAL(cpusList));
    pop();

    return pop();
}

// ---------------------------------------------------------------------------
// 7. util Module (node:util)
// ---------------------------------------------------------------------------
Value nodeCreateUtilModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "format", OBJ_VAL(copyString("[Function: format]", 18)));
    dictSetByCString(dict, "inspect", OBJ_VAL(copyString("[Function: inspect]", 19)));
    dictSetByCString(dict, "promisify", OBJ_VAL(copyString("[Function: promisify]", 21)));
    dictSetByCString(dict, "callbackify", OBJ_VAL(copyString("[Function: callbackify]", 23)));
    dictSetByCString(dict, "inherits", OBJ_VAL(copyString("[Function: inherits]", 20)));
    dictSetByCString(dict, "deprecate", OBJ_VAL(copyString("[Function: deprecate]", 21)));
    dictSetByCString(dict, "debuglog", OBJ_VAL(copyString("[Function: debuglog]", 20)));
    dictSet(dict, OBJ_VAL(copyString("isDeepStrictEqual", 17)), BOOL_VAL(true));

    ObjDict* types = newDict();
    push(OBJ_VAL(types));
    dictSetByCString(types, "isDate", OBJ_VAL(copyString("[Function: isDate]", 18)));
    dictSetByCString(types, "isPromise", OBJ_VAL(copyString("[Function: isPromise]", 21)));
    dictSetByCString(types, "isBuffer", OBJ_VAL(copyString("[Function: isBuffer]", 20)));
    dictSet(dict, OBJ_VAL(copyString("types", 5)), OBJ_VAL(types));
    pop();

    return pop();
}

// ---------------------------------------------------------------------------
// 8. events Module (node:events)
// ---------------------------------------------------------------------------
Value nodeCreateEventsModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "EventEmitter", OBJ_VAL(copyString("[Class: EventEmitter]", 21)));
    dictSetByCString(dict, "once", OBJ_VAL(copyString("[Function: once]", 16)));
    dictSetByCString(dict, "on", OBJ_VAL(copyString("[Function: on]", 14)));
    dictSetByCString(dict, "listenerCount", OBJ_VAL(copyString("[Function: listenerCount]", 25)));
    return pop();
}

// ---------------------------------------------------------------------------
// 9. http Module (node:http)
// ---------------------------------------------------------------------------
Value nodeCreateHttpModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "createServer", OBJ_VAL(copyString("[Function: createServer]", 24)));
    dictSetByCString(dict, "request", OBJ_VAL(copyString("[Function: request]", 19)));
    dictSetByCString(dict, "get", OBJ_VAL(copyString("[Function: get]", 15)));
    dictSetByCString(dict, "Server", OBJ_VAL(copyString("[Class: Server]", 15)));
    dictSetByCString(dict, "IncomingMessage", OBJ_VAL(copyString("[Class: IncomingMessage]", 24)));
    dictSetByCString(dict, "ServerResponse", OBJ_VAL(copyString("[Class: ServerResponse]", 23)));

    // http.STATUS_CODES
    ObjDict* status = newDict();
    push(OBJ_VAL(status));
    dictSetByCString(status, "200", OBJ_VAL(copyString("OK", 2)));
    dictSetByCString(status, "201", OBJ_VAL(copyString("Created", 7)));
    dictSetByCString(status, "400", OBJ_VAL(copyString("Bad Request", 11)));
    dictSetByCString(status, "404", OBJ_VAL(copyString("Not Found", 9)));
    dictSetByCString(status, "500", OBJ_VAL(copyString("Internal Server Error", 21)));
    dictSet(dict, OBJ_VAL(copyString("STATUS_CODES", 12)), OBJ_VAL(status));
    pop();

    // http.METHODS
    ObjList* methods = newList();
    push(OBJ_VAL(methods));
    listAppend(methods, OBJ_VAL(copyString("GET", 3)));
    listAppend(methods, OBJ_VAL(copyString("POST", 4)));
    listAppend(methods, OBJ_VAL(copyString("PUT", 3)));
    listAppend(methods, OBJ_VAL(copyString("DELETE", 6)));
    listAppend(methods, OBJ_VAL(copyString("PATCH", 5)));
    listAppend(methods, OBJ_VAL(copyString("HEAD", 4)));
    listAppend(methods, OBJ_VAL(copyString("OPTIONS", 7)));
    dictSet(dict, OBJ_VAL(copyString("METHODS", 7)), OBJ_VAL(methods));
    pop();

    return pop();
}

// ---------------------------------------------------------------------------
// 10. stream Module (node:stream)
// ---------------------------------------------------------------------------
Value nodeCreateStreamModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "Readable", OBJ_VAL(copyString("[Class: Readable]", 17)));
    dictSetByCString(dict, "Writable", OBJ_VAL(copyString("[Class: Writable]", 17)));
    dictSetByCString(dict, "Duplex", OBJ_VAL(copyString("[Class: Duplex]", 15)));
    dictSetByCString(dict, "Transform", OBJ_VAL(copyString("[Class: Transform]", 18)));
    dictSetByCString(dict, "PassThrough", OBJ_VAL(copyString("[Class: PassThrough]", 20)));
    dictSetByCString(dict, "pipeline", OBJ_VAL(copyString("[Function: pipeline]", 20)));
    dictSetByCString(dict, "finished", OBJ_VAL(copyString("[Function: finished]", 20)));
    return pop();
}

// ---------------------------------------------------------------------------
// 11. net Module (node:net)
// ---------------------------------------------------------------------------
Value nodeCreateNetModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "createServer", OBJ_VAL(copyString("[Function: createServer]", 24)));
    dictSetByCString(dict, "connect", OBJ_VAL(copyString("[Function: connect]", 19)));
    dictSetByCString(dict, "createConnection", OBJ_VAL(copyString("[Function: createConnection]", 28)));
    dictSetByCString(dict, "isIP", OBJ_VAL(copyString("[Function: isIP]", 16)));
    dictSetByCString(dict, "isIPv4", OBJ_VAL(copyString("[Function: isIPv4]", 18)));
    dictSetByCString(dict, "isIPv6", OBJ_VAL(copyString("[Function: isIPv6]", 18)));
    dictSetByCString(dict, "Socket", OBJ_VAL(copyString("[Class: Socket]", 15)));
    dictSetByCString(dict, "Server", OBJ_VAL(copyString("[Class: Server]", 15)));
    return pop();
}

// ---------------------------------------------------------------------------
// 12. dns Module (node:dns)
// ---------------------------------------------------------------------------
Value nodeCreateDnsModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "lookup", OBJ_VAL(copyString("[Function: lookup]", 18)));
    dictSetByCString(dict, "resolve", OBJ_VAL(copyString("[Function: resolve]", 19)));
    dictSetByCString(dict, "resolve4", OBJ_VAL(copyString("[Function: resolve4]", 20)));
    dictSetByCString(dict, "resolve6", OBJ_VAL(copyString("[Function: resolve6]", 20)));
    dictSetByCString(dict, "resolveMx", OBJ_VAL(copyString("[Function: resolveMx]", 21)));
    dictSetByCString(dict, "resolveTxt", OBJ_VAL(copyString("[Function: resolveTxt]", 22)));
    dictSetByCString(dict, "reverse", OBJ_VAL(copyString("[Function: reverse]", 19)));
    return pop();
}

// ---------------------------------------------------------------------------
// 13. crypto Module (node:crypto)
// ---------------------------------------------------------------------------
Value nodeCreateCryptoModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "createHash", OBJ_VAL(copyString("[Function: createHash]", 22)));
    dictSetByCString(dict, "createHmac", OBJ_VAL(copyString("[Function: createHmac]", 22)));
    dictSetByCString(dict, "createCipheriv", OBJ_VAL(copyString("[Function: createCipheriv]", 26)));
    dictSetByCString(dict, "createDecipheriv", OBJ_VAL(copyString("[Function: createDecipheriv]", 28)));
    dictSetByCString(dict, "randomBytes", OBJ_VAL(copyString("[Function: randomBytes]", 23)));
    dictSetByCString(dict, "randomInt", OBJ_VAL(copyString("[Function: randomInt]", 21)));
    dictSetByCString(dict, "randomUUID", OBJ_VAL(copyString("[Function: randomUUID]", 22)));
    dictSetByCString(dict, "timingSafeEqual", OBJ_VAL(copyString("[Function: timingSafeEqual]", 27)));
    return pop();
}

// ---------------------------------------------------------------------------
// 14. url Module (node:url)
// ---------------------------------------------------------------------------
Value nodeCreateUrlModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "URL", OBJ_VAL(copyString("[Class: URL]", 12)));
    dictSetByCString(dict, "URLSearchParams", OBJ_VAL(copyString("[Class: URLSearchParams]", 24)));
    dictSetByCString(dict, "parse", OBJ_VAL(copyString("[Function: parse]", 17)));
    dictSetByCString(dict, "format", OBJ_VAL(copyString("[Function: format]", 18)));
    dictSetByCString(dict, "resolve", OBJ_VAL(copyString("[Function: resolve]", 19)));
    return pop();
}

// ---------------------------------------------------------------------------
// 15. querystring Module (node:querystring)
// ---------------------------------------------------------------------------
Value nodeCreateQueryStringModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "parse", OBJ_VAL(copyString("[Function: parse]", 17)));
    dictSetByCString(dict, "decode", OBJ_VAL(copyString("[Function: decode]", 18)));
    dictSetByCString(dict, "stringify", OBJ_VAL(copyString("[Function: stringify]", 21)));
    dictSetByCString(dict, "encode", OBJ_VAL(copyString("[Function: encode]", 18)));
    dictSetByCString(dict, "escape", OBJ_VAL(copyString("[Function: escape]", 18)));
    dictSetByCString(dict, "unescape", OBJ_VAL(copyString("[Function: unescape]", 20)));
    return pop();
}

// ---------------------------------------------------------------------------
// 16. assert Module (node:assert)
// ---------------------------------------------------------------------------
Value nodeCreateAssertModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSetByCString(dict, "ok", OBJ_VAL(copyString("[Function: ok]", 14)));
    dictSetByCString(dict, "strictEqual", OBJ_VAL(copyString("[Function: strictEqual]", 23)));
    dictSetByCString(dict, "deepStrictEqual", OBJ_VAL(copyString("[Function: deepStrictEqual]", 27)));
    dictSetByCString(dict, "throws", OBJ_VAL(copyString("[Function: throws]", 18)));
    return pop();
}

// ---------------------------------------------------------------------------
// CommonJS require() Implementation
// ---------------------------------------------------------------------------
Value nodeRequire(const char* moduleName) {
    if (!moduleName) return NONE_VAL;

    const char* rawName = moduleName;
    if (strncmp(rawName, "node:", 5) == 0) {
        rawName += 5;
    }

    if (strcmp(rawName, "fs") == 0) return nodeCreateFsModule();
    if (strcmp(rawName, "path") == 0) return nodeCreatePathModule();
    if (strcmp(rawName, "os") == 0) return nodeCreateOsModule();
    if (strcmp(rawName, "util") == 0) return nodeCreateUtilModule();
    if (strcmp(rawName, "events") == 0) return nodeCreateEventsModule();
    if (strcmp(rawName, "http") == 0 || strcmp(rawName, "https") == 0) return nodeCreateHttpModule();
    if (strcmp(rawName, "stream") == 0) return nodeCreateStreamModule();
    if (strcmp(rawName, "net") == 0) return nodeCreateNetModule();
    if (strcmp(rawName, "dns") == 0) return nodeCreateDnsModule();
    if (strcmp(rawName, "crypto") == 0) return nodeCreateCryptoModule();
    if (strcmp(rawName, "url") == 0) return nodeCreateUrlModule();
    if (strcmp(rawName, "querystring") == 0) return nodeCreateQueryStringModule();
    if (strcmp(rawName, "assert") == 0) return nodeCreateAssertModule();
    if (strcmp(rawName, "buffer") == 0 || strcmp(rawName, "Buffer") == 0) return nodeCreateBufferModule();
    if (strcmp(rawName, "console") == 0) return nodeCreateConsoleModule();
    if (strcmp(rawName, "process") == 0) return nodeCreateProcessModule();

    if (strcmp(moduleName, "react-native") == 0 || strcmp(moduleName, "reactnative") == 0) {
        return createReactNativeModule();
    }

    // Fallback module dictionary for user/npm modules (e.g. react, express)
    ObjDict* modDict = newDict();
    push(OBJ_VAL(modDict));
    dictSetByCString(modDict, "name", OBJ_VAL(copyString(moduleName, (int)strlen(moduleName))));
    if (strcmp(moduleName, "react") == 0) {
        dictSetByCString(modDict, "version", OBJ_VAL(copyString("18.3.1", 6)));
        dictSetByCString(modDict, "createElement", OBJ_VAL(copyString("[Function: createElement]", 25)));
    } else if (strcmp(moduleName, "express") == 0) {
        dictSetByCString(modDict, "version", OBJ_VAL(copyString("4.18.2", 6)));
    }
    return pop();
}

Value nodeGetGlobal(const char* name) {
    if (!name) return NONE_VAL;
    if (strcmp(name, "process") == 0) return nodeCreateProcessModule();
    if (strcmp(name, "console") == 0) return nodeCreateConsoleModule();
    if (strcmp(name, "Buffer") == 0) return nodeCreateBufferModule();
    return NONE_VAL;
}

int nodeRunScript(const char* filePath, int argc, const char* argv[]) {
    (void)argc; (void)argv;
    FILE* f = fopen(filePath, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open JavaScript file '%s'.\n", filePath);
        return 1;
    }
    fseek(f, 0L, SEEK_END);
    long sizeSigned = ftell(f);
    rewind(f);
    if (sizeSigned < 0) {
        fclose(f);
        return 1;
    }
    size_t size = (size_t)sizeSigned;
    char* src = (char*)malloc(size + 1);
    if (!src) {
        fclose(f);
        return 1;
    }
    size_t got = fread(src, 1, size, f);
    src[got] = '\0';
    fclose(f);

    /* JSX/TSX files carry markup that QuickJS cannot parse; transpile it to
     * helper calls first (see docs/polyglot.md for the supported subset). */
    size_t pathLen = strlen(filePath);
    bool isJsx = (pathLen >= 4 && strcmp(filePath + pathLen - 4, ".jsx") == 0) ||
                 (pathLen >= 4 && strcmp(filePath + pathLen - 4, ".tsx") == 0);
    if (isJsx) {
        char jsxErr[256] = {0};
        char* transformed = jsxTransformSource(src, jsxErr, sizeof(jsxErr));
        if (!transformed) {
            fprintf(stderr, "Error: JSX transform failed for '%s': %s\n", filePath,
                    jsxErr[0] ? jsxErr : "unknown error");
            free(src);
            return 1;
        }
        free(src);
        src = transformed;
        if (getenv("RUDY_JSX_DEBUG")) {
            fprintf(stderr, "--- transformed JSX ---\n%s\n--- end ---\n", src);
        }
    }

    printf("[RUDY NODE.JS RUNTIME] Executing: %s\n", filePath);
    printf("--------------------------------------------------\n");

    V8Engine* eng = v8GetDefaultEngine();
    Value res = v8Eval(eng, src, filePath);
    /* T3 fix: the runner used to print "Completed Successfully" and exit 0
     * even when the script failed to parse or threw - a syntax error in a
     * .jsx/.ts file looked like a clean run. */
    const char* lastError = v8GetLastError(eng);
    bool failed = (lastError != NULL && lastError[0] != '\0');
    if (!IS_NONE(res)) {
        printValue(res);
        printf("\n");
    }

    printf("--------------------------------------------------\n");
    if (failed) {
        printf("[Node.js Runtime Execution Failed]\n");
        free(src);
        return 1;
    }
    printf("[Node.js Runtime Execution Completed Successfully]\n");
    free(src);
    return 0;
}

int nodeEvalCode(const char* code) {
    if (!code) return 0;
    V8Engine* eng = v8GetDefaultEngine();
    Value res = v8Eval(eng, code, "<eval>");
    if (!IS_NONE(res)) {
        printValue(res);
        printf("\n");
    }
    return 0;
}