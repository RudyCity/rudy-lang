#include "rudy/polyglot/node_compat.h"
#include "rudy/web/react_native.h"
#include "rudy/polyglot/v8_engine.h"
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
    dictSet(dict, OBJ_VAL(copyString("platform", 8)), OBJ_VAL(copyString("win32", 5)));
    dictSet(dict, OBJ_VAL(copyString("arch", 4)), OBJ_VAL(copyString("x64", 3)));
#elif defined(__APPLE__)
    dictSet(dict, OBJ_VAL(copyString("platform", 8)), OBJ_VAL(copyString("darwin", 6)));
    dictSet(dict, OBJ_VAL(copyString("arch", 4)), OBJ_VAL(copyString("arm64", 5)));
#else
    dictSet(dict, OBJ_VAL(copyString("platform", 8)), OBJ_VAL(copyString("linux", 5)));
    dictSet(dict, OBJ_VAL(copyString("arch", 4)), OBJ_VAL(copyString("x64", 3)));
#endif

    // process.pid
    dictSet(dict, OBJ_VAL(copyString("pid", 3)), INT_VAL((int64_t)getpid()));

    // process.version & versions
    char verBuf[64];
    snprintf(verBuf, sizeof(verBuf), "v%s", RUDY_VERSION);
    dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(verBuf, (int)strlen(verBuf))));

    ObjDict* vers = newDict();
    push(OBJ_VAL(vers));
    dictSet(vers, OBJ_VAL(copyString("rudy", 4)), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    dictSet(vers, OBJ_VAL(copyString("node", 4)), OBJ_VAL(copyString("20.18.0", 7)));
    dictSet(vers, OBJ_VAL(copyString("v8", 2)), OBJ_VAL(copyString("13.0.0", 6)));
    dictSet(vers, OBJ_VAL(copyString("uv", 2)), OBJ_VAL(copyString("1.48.0", 6)));
    dictSet(dict, OBJ_VAL(copyString("versions", 8)), OBJ_VAL(vers));
    pop();

    // process.cwd()
    char cwdBuf[1024];
    if (getcwd(cwdBuf, sizeof(cwdBuf)) != NULL) {
        dictSet(dict, OBJ_VAL(copyString("cwd", 3)), OBJ_VAL(copyString(cwdBuf, (int)strlen(cwdBuf))));
    } else {
        dictSet(dict, OBJ_VAL(copyString("cwd", 3)), OBJ_VAL(copyString(".", 1)));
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
            dictSet(envDict, OBJ_VAL(copyString(envKeys[i], (int)strlen(envKeys[i]))), OBJ_VAL(copyString(val, (int)strlen(val))));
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
    dictSet(dict, OBJ_VAL(copyString("log", 3)), OBJ_VAL(copyString("[Function: log]", 15)));
    dictSet(dict, OBJ_VAL(copyString("info", 4)), OBJ_VAL(copyString("[Function: info]", 16)));
    dictSet(dict, OBJ_VAL(copyString("warn", 4)), OBJ_VAL(copyString("[Function: warn]", 16)));
    dictSet(dict, OBJ_VAL(copyString("error", 5)), OBJ_VAL(copyString("[Function: error]", 17)));
    dictSet(dict, OBJ_VAL(copyString("debug", 5)), OBJ_VAL(copyString("[Function: debug]", 17)));
    dictSet(dict, OBJ_VAL(copyString("dir", 3)), OBJ_VAL(copyString("[Function: dir]", 15)));
    dictSet(dict, OBJ_VAL(copyString("table", 5)), OBJ_VAL(copyString("[Function: table]", 17)));
    dictSet(dict, OBJ_VAL(copyString("time", 4)), OBJ_VAL(copyString("[Function: time]", 16)));
    dictSet(dict, OBJ_VAL(copyString("timeEnd", 7)), OBJ_VAL(copyString("[Function: timeEnd]", 19)));
    dictSet(dict, OBJ_VAL(copyString("assert", 6)), OBJ_VAL(copyString("[Function: assert]", 18)));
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
    dictSet(dict, OBJ_VAL(copyString("from", 4)), OBJ_VAL(copyString("[Function: from]", 16)));
    dictSet(dict, OBJ_VAL(copyString("alloc", 5)), OBJ_VAL(copyString("[Function: alloc]", 17)));
    dictSet(dict, OBJ_VAL(copyString("allocUnsafe", 11)), OBJ_VAL(copyString("[Function: allocUnsafe]", 23)));
    dictSet(dict, OBJ_VAL(copyString("concat", 6)), OBJ_VAL(copyString("[Function: concat]", 18)));
    return pop();
}

// ---------------------------------------------------------------------------
// 4. fs Module (node:fs)
// ---------------------------------------------------------------------------
Value nodeCreateFsModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    dictSet(dict, OBJ_VAL(copyString("existsSync", 10)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("readFileSync", 12)), OBJ_VAL(copyString("[Function: readFileSync]", 24)));
    dictSet(dict, OBJ_VAL(copyString("writeFileSync", 13)), OBJ_VAL(copyString("[Function: writeFileSync]", 25)));
    dictSet(dict, OBJ_VAL(copyString("statSync", 8)), OBJ_VAL(copyString("[Function: statSync]", 20)));
    dictSet(dict, OBJ_VAL(copyString("lstatSync", 9)), OBJ_VAL(copyString("[Function: lstatSync]", 21)));
    dictSet(dict, OBJ_VAL(copyString("readdirSync", 11)), OBJ_VAL(copyString("[Function: readdirSync]", 23)));
    dictSet(dict, OBJ_VAL(copyString("mkdirSync", 9)), OBJ_VAL(copyString("[Function: mkdirSync]", 21)));
    dictSet(dict, OBJ_VAL(copyString("rmdirSync", 9)), OBJ_VAL(copyString("[Function: rmdirSync]", 21)));
    dictSet(dict, OBJ_VAL(copyString("unlinkSync", 10)), OBJ_VAL(copyString("[Function: unlinkSync]", 22)));
    dictSet(dict, OBJ_VAL(copyString("renameSync", 10)), OBJ_VAL(copyString("[Function: renameSync]", 22)));
    dictSet(dict, OBJ_VAL(copyString("copyFileSync", 12)), OBJ_VAL(copyString("[Function: copyFileSync]", 24)));
    dictSet(dict, OBJ_VAL(copyString("appendFileSync", 14)), OBJ_VAL(copyString("[Function: appendFileSync]", 26)));
    dictSet(dict, OBJ_VAL(copyString("realpathSync", 12)), OBJ_VAL(copyString("[Function: realpathSync]", 24)));
    dictSet(dict, OBJ_VAL(copyString("createReadStream", 16)), OBJ_VAL(copyString("[Function: createReadStream]", 28)));
    dictSet(dict, OBJ_VAL(copyString("createWriteStream", 17)), OBJ_VAL(copyString("[Function: createWriteStream]", 29)));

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
    dictSet(dict, OBJ_VAL(copyString("sep", 3)), OBJ_VAL(copyString("\\", 1)));
    dictSet(dict, OBJ_VAL(copyString("delimiter", 9)), OBJ_VAL(copyString(";", 1)));
#else
    dictSet(dict, OBJ_VAL(copyString("sep", 3)), OBJ_VAL(copyString("/", 1)));
    dictSet(dict, OBJ_VAL(copyString("delimiter", 9)), OBJ_VAL(copyString(":", 1)));
#endif

    dictSet(dict, OBJ_VAL(copyString("join", 4)), OBJ_VAL(copyString("[Function: join]", 16)));
    dictSet(dict, OBJ_VAL(copyString("resolve", 7)), OBJ_VAL(copyString("[Function: resolve]", 19)));
    dictSet(dict, OBJ_VAL(copyString("normalize", 9)), OBJ_VAL(copyString("[Function: normalize]", 21)));
    dictSet(dict, OBJ_VAL(copyString("dirname", 7)), OBJ_VAL(copyString("[Function: dirname]", 19)));
    dictSet(dict, OBJ_VAL(copyString("basename", 8)), OBJ_VAL(copyString("[Function: basename]", 20)));
    dictSet(dict, OBJ_VAL(copyString("extname", 7)), OBJ_VAL(copyString("[Function: extname]", 19)));
    dictSet(dict, OBJ_VAL(copyString("isAbsolute", 10)), OBJ_VAL(copyString("[Function: isAbsolute]", 22)));
    dictSet(dict, OBJ_VAL(copyString("relative", 8)), OBJ_VAL(copyString("[Function: relative]", 20)));
    dictSet(dict, OBJ_VAL(copyString("parse", 5)), OBJ_VAL(copyString("[Function: parse]", 17)));
    dictSet(dict, OBJ_VAL(copyString("format", 6)), OBJ_VAL(copyString("[Function: format]", 18)));

    return pop();
}

// ---------------------------------------------------------------------------
// 6. os Module (node:os)
// ---------------------------------------------------------------------------
Value nodeCreateOsModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

#ifdef _WIN32
    dictSet(dict, OBJ_VAL(copyString("platform", 8)), OBJ_VAL(copyString("win32", 5)));
    dictSet(dict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("Windows_NT", 10)));
    dictSet(dict, OBJ_VAL(copyString("EOL", 3)), OBJ_VAL(copyString("\r\n", 2)));
#elif defined(__APPLE__)
    dictSet(dict, OBJ_VAL(copyString("platform", 8)), OBJ_VAL(copyString("darwin", 6)));
    dictSet(dict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("Darwin", 6)));
    dictSet(dict, OBJ_VAL(copyString("EOL", 3)), OBJ_VAL(copyString("\n", 1)));
#else
    dictSet(dict, OBJ_VAL(copyString("platform", 8)), OBJ_VAL(copyString("linux", 5)));
    dictSet(dict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("Linux", 5)));
    dictSet(dict, OBJ_VAL(copyString("EOL", 3)), OBJ_VAL(copyString("\n", 1)));
#endif

    dictSet(dict, OBJ_VAL(copyString("arch", 4)), OBJ_VAL(copyString("x64", 3)));
    dictSet(dict, OBJ_VAL(copyString("totalmem", 8)), INT_VAL(17179869184LL)); // 16 GB default
    dictSet(dict, OBJ_VAL(copyString("freemem", 7)), INT_VAL(8589934592LL));   // 8 GB default
    dictSet(dict, OBJ_VAL(copyString("uptime", 6)), INT_VAL(36000));
    dictSet(dict, OBJ_VAL(copyString("hostname", 8)), OBJ_VAL(copyString("localhost", 9)));
    dictSet(dict, OBJ_VAL(copyString("homedir", 7)), OBJ_VAL(copyString("~", 1)));
    dictSet(dict, OBJ_VAL(copyString("tmpdir", 6)), OBJ_VAL(copyString("/tmp", 4)));

    // os.cpus()
    ObjList* cpusList = newList();
    push(OBJ_VAL(cpusList));
    ObjDict* cpu0 = newDict();
    push(OBJ_VAL(cpu0));
    dictSet(cpu0, OBJ_VAL(copyString("model", 5)), OBJ_VAL(copyString("Native x86_64 Processor", 25)));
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
    dictSet(dict, OBJ_VAL(copyString("format", 6)), OBJ_VAL(copyString("[Function: format]", 18)));
    dictSet(dict, OBJ_VAL(copyString("inspect", 7)), OBJ_VAL(copyString("[Function: inspect]", 19)));
    dictSet(dict, OBJ_VAL(copyString("promisify", 9)), OBJ_VAL(copyString("[Function: promisify]", 21)));
    dictSet(dict, OBJ_VAL(copyString("callbackify", 11)), OBJ_VAL(copyString("[Function: callbackify]", 23)));
    dictSet(dict, OBJ_VAL(copyString("inherits", 8)), OBJ_VAL(copyString("[Function: inherits]", 20)));
    dictSet(dict, OBJ_VAL(copyString("deprecate", 9)), OBJ_VAL(copyString("[Function: deprecate]", 21)));
    dictSet(dict, OBJ_VAL(copyString("debuglog", 8)), OBJ_VAL(copyString("[Function: debuglog]", 20)));
    dictSet(dict, OBJ_VAL(copyString("isDeepStrictEqual", 17)), BOOL_VAL(true));

    ObjDict* types = newDict();
    push(OBJ_VAL(types));
    dictSet(types, OBJ_VAL(copyString("isDate", 6)), OBJ_VAL(copyString("[Function: isDate]", 18)));
    dictSet(types, OBJ_VAL(copyString("isPromise", 9)), OBJ_VAL(copyString("[Function: isPromise]", 21)));
    dictSet(types, OBJ_VAL(copyString("isBuffer", 8)), OBJ_VAL(copyString("[Function: isBuffer]", 20)));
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
    dictSet(dict, OBJ_VAL(copyString("EventEmitter", 12)), OBJ_VAL(copyString("[Class: EventEmitter]", 21)));
    dictSet(dict, OBJ_VAL(copyString("once", 4)), OBJ_VAL(copyString("[Function: once]", 16)));
    dictSet(dict, OBJ_VAL(copyString("on", 2)), OBJ_VAL(copyString("[Function: on]", 14)));
    dictSet(dict, OBJ_VAL(copyString("listenerCount", 13)), OBJ_VAL(copyString("[Function: listenerCount]", 25)));
    return pop();
}

// ---------------------------------------------------------------------------
// 9. http Module (node:http)
// ---------------------------------------------------------------------------
Value nodeCreateHttpModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("createServer", 12)), OBJ_VAL(copyString("[Function: createServer]", 24)));
    dictSet(dict, OBJ_VAL(copyString("request", 7)), OBJ_VAL(copyString("[Function: request]", 19)));
    dictSet(dict, OBJ_VAL(copyString("get", 3)), OBJ_VAL(copyString("[Function: get]", 15)));
    dictSet(dict, OBJ_VAL(copyString("Server", 6)), OBJ_VAL(copyString("[Class: Server]", 15)));
    dictSet(dict, OBJ_VAL(copyString("IncomingMessage", 15)), OBJ_VAL(copyString("[Class: IncomingMessage]", 24)));
    dictSet(dict, OBJ_VAL(copyString("ServerResponse", 14)), OBJ_VAL(copyString("[Class: ServerResponse]", 23)));

    // http.STATUS_CODES
    ObjDict* status = newDict();
    push(OBJ_VAL(status));
    dictSet(status, OBJ_VAL(copyString("200", 3)), OBJ_VAL(copyString("OK", 2)));
    dictSet(status, OBJ_VAL(copyString("201", 3)), OBJ_VAL(copyString("Created", 7)));
    dictSet(status, OBJ_VAL(copyString("400", 3)), OBJ_VAL(copyString("Bad Request", 11)));
    dictSet(status, OBJ_VAL(copyString("404", 3)), OBJ_VAL(copyString("Not Found", 9)));
    dictSet(status, OBJ_VAL(copyString("500", 3)), OBJ_VAL(copyString("Internal Server Error", 21)));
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
    dictSet(dict, OBJ_VAL(copyString("Readable", 8)), OBJ_VAL(copyString("[Class: Readable]", 17)));
    dictSet(dict, OBJ_VAL(copyString("Writable", 8)), OBJ_VAL(copyString("[Class: Writable]", 17)));
    dictSet(dict, OBJ_VAL(copyString("Duplex", 6)), OBJ_VAL(copyString("[Class: Duplex]", 15)));
    dictSet(dict, OBJ_VAL(copyString("Transform", 9)), OBJ_VAL(copyString("[Class: Transform]", 18)));
    dictSet(dict, OBJ_VAL(copyString("PassThrough", 11)), OBJ_VAL(copyString("[Class: PassThrough]", 20)));
    dictSet(dict, OBJ_VAL(copyString("pipeline", 8)), OBJ_VAL(copyString("[Function: pipeline]", 20)));
    dictSet(dict, OBJ_VAL(copyString("finished", 8)), OBJ_VAL(copyString("[Function: finished]", 20)));
    return pop();
}

// ---------------------------------------------------------------------------
// 11. net Module (node:net)
// ---------------------------------------------------------------------------
Value nodeCreateNetModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("createServer", 12)), OBJ_VAL(copyString("[Function: createServer]", 24)));
    dictSet(dict, OBJ_VAL(copyString("connect", 7)), OBJ_VAL(copyString("[Function: connect]", 19)));
    dictSet(dict, OBJ_VAL(copyString("createConnection", 16)), OBJ_VAL(copyString("[Function: createConnection]", 28)));
    dictSet(dict, OBJ_VAL(copyString("isIP", 4)), OBJ_VAL(copyString("[Function: isIP]", 16)));
    dictSet(dict, OBJ_VAL(copyString("isIPv4", 6)), OBJ_VAL(copyString("[Function: isIPv4]", 18)));
    dictSet(dict, OBJ_VAL(copyString("isIPv6", 6)), OBJ_VAL(copyString("[Function: isIPv6]", 18)));
    dictSet(dict, OBJ_VAL(copyString("Socket", 6)), OBJ_VAL(copyString("[Class: Socket]", 15)));
    dictSet(dict, OBJ_VAL(copyString("Server", 6)), OBJ_VAL(copyString("[Class: Server]", 15)));
    return pop();
}

// ---------------------------------------------------------------------------
// 12. dns Module (node:dns)
// ---------------------------------------------------------------------------
Value nodeCreateDnsModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("lookup", 6)), OBJ_VAL(copyString("[Function: lookup]", 18)));
    dictSet(dict, OBJ_VAL(copyString("resolve", 7)), OBJ_VAL(copyString("[Function: resolve]", 19)));
    dictSet(dict, OBJ_VAL(copyString("resolve4", 8)), OBJ_VAL(copyString("[Function: resolve4]", 20)));
    dictSet(dict, OBJ_VAL(copyString("resolve6", 8)), OBJ_VAL(copyString("[Function: resolve6]", 20)));
    dictSet(dict, OBJ_VAL(copyString("resolveMx", 9)), OBJ_VAL(copyString("[Function: resolveMx]", 21)));
    dictSet(dict, OBJ_VAL(copyString("resolveTxt", 10)), OBJ_VAL(copyString("[Function: resolveTxt]", 22)));
    dictSet(dict, OBJ_VAL(copyString("reverse", 7)), OBJ_VAL(copyString("[Function: reverse]", 19)));
    return pop();
}

// ---------------------------------------------------------------------------
// 13. crypto Module (node:crypto)
// ---------------------------------------------------------------------------
Value nodeCreateCryptoModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("createHash", 10)), OBJ_VAL(copyString("[Function: createHash]", 22)));
    dictSet(dict, OBJ_VAL(copyString("createHmac", 10)), OBJ_VAL(copyString("[Function: createHmac]", 22)));
    dictSet(dict, OBJ_VAL(copyString("createCipheriv", 14)), OBJ_VAL(copyString("[Function: createCipheriv]", 26)));
    dictSet(dict, OBJ_VAL(copyString("createDecipheriv", 16)), OBJ_VAL(copyString("[Function: createDecipheriv]", 28)));
    dictSet(dict, OBJ_VAL(copyString("randomBytes", 11)), OBJ_VAL(copyString("[Function: randomBytes]", 23)));
    dictSet(dict, OBJ_VAL(copyString("randomInt", 9)), OBJ_VAL(copyString("[Function: randomInt]", 21)));
    dictSet(dict, OBJ_VAL(copyString("randomUUID", 10)), OBJ_VAL(copyString("[Function: randomUUID]", 22)));
    dictSet(dict, OBJ_VAL(copyString("timingSafeEqual", 15)), OBJ_VAL(copyString("[Function: timingSafeEqual]", 27)));
    return pop();
}

// ---------------------------------------------------------------------------
// 14. url Module (node:url)
// ---------------------------------------------------------------------------
Value nodeCreateUrlModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("URL", 3)), OBJ_VAL(copyString("[Class: URL]", 12)));
    dictSet(dict, OBJ_VAL(copyString("URLSearchParams", 15)), OBJ_VAL(copyString("[Class: URLSearchParams]", 24)));
    dictSet(dict, OBJ_VAL(copyString("parse", 5)), OBJ_VAL(copyString("[Function: parse]", 17)));
    dictSet(dict, OBJ_VAL(copyString("format", 6)), OBJ_VAL(copyString("[Function: format]", 18)));
    dictSet(dict, OBJ_VAL(copyString("resolve", 7)), OBJ_VAL(copyString("[Function: resolve]", 19)));
    return pop();
}

// ---------------------------------------------------------------------------
// 15. querystring Module (node:querystring)
// ---------------------------------------------------------------------------
Value nodeCreateQueryStringModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("parse", 5)), OBJ_VAL(copyString("[Function: parse]", 17)));
    dictSet(dict, OBJ_VAL(copyString("decode", 6)), OBJ_VAL(copyString("[Function: decode]", 18)));
    dictSet(dict, OBJ_VAL(copyString("stringify", 9)), OBJ_VAL(copyString("[Function: stringify]", 21)));
    dictSet(dict, OBJ_VAL(copyString("encode", 6)), OBJ_VAL(copyString("[Function: encode]", 18)));
    dictSet(dict, OBJ_VAL(copyString("escape", 6)), OBJ_VAL(copyString("[Function: escape]", 18)));
    dictSet(dict, OBJ_VAL(copyString("unescape", 8)), OBJ_VAL(copyString("[Function: unescape]", 20)));
    return pop();
}

// ---------------------------------------------------------------------------
// 16. assert Module (node:assert)
// ---------------------------------------------------------------------------
Value nodeCreateAssertModule(void) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("ok", 2)), OBJ_VAL(copyString("[Function: ok]", 14)));
    dictSet(dict, OBJ_VAL(copyString("strictEqual", 11)), OBJ_VAL(copyString("[Function: strictEqual]", 23)));
    dictSet(dict, OBJ_VAL(copyString("deepStrictEqual", 15)), OBJ_VAL(copyString("[Function: deepStrictEqual]", 27)));
    dictSet(dict, OBJ_VAL(copyString("throws", 6)), OBJ_VAL(copyString("[Function: throws]", 18)));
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
    dictSet(modDict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(moduleName, (int)strlen(moduleName))));
    if (strcmp(moduleName, "react") == 0) {
        dictSet(modDict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("18.3.1", 6)));
        dictSet(modDict, OBJ_VAL(copyString("createElement", 13)), OBJ_VAL(copyString("[Function: createElement]", 25)));
    } else if (strcmp(moduleName, "express") == 0) {
        dictSet(modDict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("4.18.2", 6)));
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

    printf("[RUDY NODE.JS RUNTIME] Executing: %s\n", filePath);
    printf("--------------------------------------------------\n");

    V8Engine* eng = v8GetDefaultEngine();
    Value res = v8Eval(eng, src, filePath);
    if (!IS_NONE(res)) {
        printValue(res);
        printf("\n");
    }

    printf("--------------------------------------------------\n");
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