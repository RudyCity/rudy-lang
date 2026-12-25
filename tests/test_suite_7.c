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
#include "rudy/web/http_server.h"
#include "test_suites.h"
#include "db_mock_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <assert.h>
#ifdef _WIN32
#include <io.h>
#endif

void testPythonCliFlags(void) {
    /* Clear warning-related environment variables so initCliOptions()'s
     * PYTHONWARNINGS/RUDYWARNINGS inheritance doesn't pollute the
     * deterministic warnOptionCount assertions below. GFI-09 guard rail:
     * also clear PYTHONDONTWRITEBYTECODE/PYTHONUNBUFFERED - initCliOptions()
     * inherits those too, and a developer shell exporting them flipped the
     * default-value check below into a spurious exit(1) (the same
     * environment-sensitivity class as the Windows shutil quirk). */
#ifdef _WIN32
    _putenv("PYTHONWARNINGS=");
    _putenv("RUDYWARNINGS=");
    _putenv("PYTHONDONTWRITEBYTECODE=");
    _putenv("PYTHONUNBUFFERED=");
#else
    unsetenv("PYTHONWARNINGS");
    unsetenv("RUDYWARNINGS");
    unsetenv("PYTHONDONTWRITEBYTECODE");
    unsetenv("PYTHONUNBUFFERED");
#endif
    printf("Running complete Python CLI flags and options test...\n");

    /* 1. Test initCliOptions */
    RudyCliOptions opts;
    initCliOptions(&opts);
    if (opts.optimize != 0 || opts.dontWriteBytecode != false || opts.interactive != false) {
        printf("initCliOptions failed default checks\n");
        exit(1);
    }

    /* 2. Test single flags parsing */
    const char* args1[] = {"rudy", "-b", "-B", "-d", "-E", "-i", "-q", "-s", "-S", "-u", "-v", "-x", "-O", "-OO"};
    int r1 = parseCliOptions((int)(sizeof(args1) / sizeof(args1[0])), args1, &opts);
    if (r1 != 0 || !opts.dontWriteBytecode || !opts.ignoreEnvironment || !opts.interactive ||
        !opts.quiet || !opts.noUserSite || !opts.noSite || !opts.unbuffered ||
        opts.verbose != 1 || !opts.skipFirstLine || !opts.debug || opts.optimize != 2) {
        printf("Single flags parsing failed\n");
        exit(1);
    }

    /* 3. Test bundled flags parsing (-uB, -Oq, -iv, -bb) */
    initCliOptions(&opts);
    const char* args2[] = {"rudy", "-uB", "-Oq", "-iv", "-bb"};
    int r2 = parseCliOptions((int)(sizeof(args2) / sizeof(args2[0])), args2, &opts);
    if (r2 != 0 || !opts.unbuffered || !opts.dontWriteBytecode || opts.optimize != 1 ||
        !opts.quiet || !opts.interactive || opts.verbose != 1 || opts.bytesWarning != 2) {
        printf("Bundled flags parsing failed\n");
        exit(1);
    }

    /* 4. Test argument options (-c, -m, -W, -X) */
    initCliOptions(&opts);
    const char* args3[] = {"rudy", "-W", "ignore", "-X", "dev", "-X", "utf8", "-X", "showrefcount", "-c", "print(100)", "arg1", "arg2"};
    int r3 = parseCliOptions((int)(sizeof(args3) / sizeof(args3[0])), args3, &opts);
    if (r3 != 0 || opts.warnOptionCount != 1 || strcmp(opts.warnOptions[0], "ignore") != 0 ||
        !opts.xDev || !opts.xUtf8 || !opts.xShowRefCount ||
        opts.commandStr == NULL || strcmp(opts.commandStr, "print(100)") != 0 ||
        opts.scriptArgc != 3 || strcmp(opts.scriptArgv[0], "-c") != 0 ||
        strcmp(opts.scriptArgv[1], "arg1") != 0 || strcmp(opts.scriptArgv[2], "arg2") != 0) {
        printf("Argument options parsing failed\n");
        exit(1);
    }

    /* 5. Test -m module execution args */
    initCliOptions(&opts);
    const char* args4[] = {"rudy", "-m", "http.server", "8080"};
    int r4 = parseCliOptions((int)(sizeof(args4) / sizeof(args4[0])), args4, &opts);
    if (r4 != 0 || opts.moduleName == NULL || strcmp(opts.moduleName, "http.server") != 0 ||
        opts.scriptArgc != 2 || strcmp(opts.scriptArgv[1], "8080") != 0) {
        printf("-m parsing failed\n");
        exit(1);
    }

    /* 6. Test stdin '-' and positional script args */
    initCliOptions(&opts);
    const char* args5[] = {"rudy", "-", "alpha", "beta"};
    int r5 = parseCliOptions((int)(sizeof(args5) / sizeof(args5[0])), args5, &opts);
    if (r5 != 0 || !opts.readStdin || opts.scriptArgc != 3 || strcmp(opts.scriptArgv[0], "-") != 0 ||
        strcmp(opts.scriptArgv[1], "alpha") != 0) {
        printf("Stdin flag parsing failed\n");
        exit(1);
    }

    /* 7. Test sys module setup with sys.argv, sys.flags, sys.path, sys.warnoptions, sys.dont_write_bytecode, sys.version_info */
    initVM();
    initCliOptions(&opts);
    const char* runArgs[] = {"rudy", "-O", "-B", "-W", "default", "test_app.rdy", "hello", "world"};
    parseCliOptions((int)(sizeof(runArgs) / sizeof(runArgs[0])), runArgs, &opts);
    setupSysModule(&opts);

    const char* code =
        "import sys\n"
        "if sys.argv[0] != 'test_app.rdy': raise 'argv[0] mismatch'\n"
        "if sys.argv[1] != 'hello': raise 'argv[1] mismatch'\n"
        "if sys.argv[2] != 'world': raise 'argv[2] mismatch'\n"
        "if len(sys.argv) != 3: raise 'len(argv) mismatch'\n"
        "if sys.flags['optimize'] != 1: raise 'optimize flag mismatch'\n"
        "if sys.flags['dont_write_bytecode'] != 1: raise 'dont_write_bytecode flag mismatch'\n"
        "if sys.dont_write_bytecode != True: raise 'dont_write_bytecode mismatch'\n"
        "if len(sys.warnoptions) != 1: raise 'warnoptions mismatch'\n"
        "if sys.warnoptions[0] != 'default': raise 'warnoptions[0] mismatch'\n"
        "if sys.version_info[0] != 7: raise 'version_info mismatch'\n"
        "if sys.implementation['name'] != 'rudy': raise 'impl name mismatch'\n"
        "if __debug__ != False: raise '__debug__ mismatch'\n"
        "if __name__ != '__main__': raise '__name__ mismatch'\n";

    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("sys module Python CLI verification failed with error %d\n", res);
        exit(1);
    }
    freeVM();

    /* 8. Test executeCli with inline -c execution */
    initVM();
    initCliOptions(&opts);
    const char* cArgs[] = {"rudy", "-c", "import sys\nres = 10 * 4\nif res != 40: raise 'failed'"};
    parseCliOptions((int)(sizeof(cArgs) / sizeof(cArgs[0])), cArgs, &opts);
    int exitCode = executeCli(&opts);
    if (exitCode != 0) {
        printf("executeCli -c failed with exit code %d\n", exitCode);
        exit(1);
    }
    freeVM();

    /* 9. Test dryRun flag (-n and --dry-run) */
    initCliOptions(&opts);
    const char* dryArgs1[] = {"rudy", "-n", "examples/01_hello.rdy"};
    parseCliOptions((int)(sizeof(dryArgs1) / sizeof(dryArgs1[0])), dryArgs1, &opts);
    if (!opts.dryRun || opts.scriptFile == NULL || strcmp(opts.scriptFile, "examples/01_hello.rdy") != 0) {
        printf("-n dryRun parsing failed\n");
        exit(1);
    }

    initCliOptions(&opts);
    const char* dryArgs2[] = {"rudy", "--dry-run", "-c", "x = 10 + 20"};
    parseCliOptions((int)(sizeof(dryArgs2) / sizeof(dryArgs2[0])), dryArgs2, &opts);
    if (!opts.dryRun || opts.commandStr == NULL || strcmp(opts.commandStr, "x = 10 + 20") != 0) {
        printf("--dry-run commandStr parsing failed\n");
        exit(1);
    }

    initVM();
    int dryCode = executeCli(&opts);
    if (dryCode != 0) {
        printf("executeCli --dry-run -c failed\n");
        exit(1);
    }
    freeVM();

    printf("Passed!\n\n");
}


void testDatabaseSuite(void) {
    printf("Running SQL & NoSQL Database Engine Suite (PostgreSQL, MySQL, Redis, MongoDB, Cassandra, Neo4j) test...\n");
    const char* code =
        "import postgres\n"
        "import pg\n"
        "import mysql\n"
        "import redis\n"
        "import mongo\n"
        "import cassandra\n"
        "import neo4j\n"
        "\n"
        "# 1. PostgreSQL\n"
        "pg_conn = postgres.connect('postgresql://localhost:5432/appdb')\n"
        "pg_res = pg_conn.execute('SELECT * FROM cluster_nodes')\n"
        "print('Postgres Dialect:', pg_conn['dialect'])\n"
        "print('Postgres Rows:', len(pg_res['rows']))\n"
        "\n"
        "# 2. MySQL\n"
        "my_conn = mysql.connect('mysql://localhost:3306/shop')\n"
        "my_res = my_conn.query('SELECT * FROM accounts')\n"
        "print('MySQL Engine:', my_conn['engine'])\n"
        "\n"
        "# 3. Redis NoSQL\n"
        "r = redis.Redis()\n"
        "r.set('rudy_key', 'blazing_fast_c11', 3600)\n"
        "val = r.get('rudy_key')\n"
        "print('Redis Retrieved:', val)\n"
        "info = r.info()\n"
        "print('Redis Engine:', info['engine'])\n"
        "\n"
        "# 4. MongoDB Document Store\n"
        "client = mongo.MongoClient()\n"
        "db = client.get_database('main_db')\n"
        "col = db.get_collection('users')\n"
        "docs = col.find()\n"
        "print('Mongo Docs Count:', len(docs))\n"
        "\n"
        "# 5. Cassandra CQL\n"
        "cass = cassandra.connect()\n"
        "cql_res = cass.execute_cql('SELECT * FROM events')\n"
        "print('Cassandra Status:', cql_res['status'])\n"
        "\n"
        "# 6. Neo4j Graph Database\n"
        "graph = neo4j.connect()\n"
        "cypher_res = graph.run_cypher('MATCH (n) RETURN n')\n"
        "print('Neo4j Status:', cypher_res['status'])\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Database Test Suite failed with error code %d\n", res);
        exit(1);
    }
    freeVM();

    /* Wire clients over a real TCP socket, against the in-process mock
     * servers (Redis RESP + PostgreSQL simple protocol). */
    int redisPort = dbMockStartRedis();
    int pgPort = dbMockStartPostgres();
    int mysqlPort = dbMockStartMysql();
    int mongoPort = dbMockStartMongo();
    int cassandraPort = dbMockStartCassandra();
    int neo4jPort = dbMockStartNeo4j();
    if (redisPort > 0 && pgPort > 0 && mysqlPort > 0 && mongoPort > 0 && cassandraPort > 0 && neo4jPort > 0) {
        char wire[2560];
        snprintf(wire, sizeof(wire),
            "import redis\n"
            "import postgres\n"
            "r = redis.connect('127.0.0.1', %d)\n"
            "assert r['simulated'] == False\n"
            "assert r.ping() == 'PONG'\n"
            "assert r.set('k', 'v') == True\n"
            "assert r.get('k') == 'v'\n"
            "assert r.incr('n', 5) == 5\n"
            "assert r.exists('k') == 1\n"
            "assert r.delete('k') == 1\n"
            "assert r.get('k') == None\n"
            "r.close()\n"
            "p = postgres.connect('postgresql://tester@127.0.0.1:%d/appdb', 2000)\n"
            "assert p['simulated'] == False\n"
            "res = p.execute('SELECT 1')\n"
            "assert res['status'] == 'success'\n"
            "assert res['columns'] == ['n']\n"
            "assert res['rows'][0]['n'] == 42\n"
            "assert res['row_count'] == 1\n"
            "ddl = p.execute('CREATE TABLE t (a int)')\n"
            "assert ddl['command'] == 'OK'\n"
            "p.close()\n"
            "import mysql\n"
            "m = mysql.connect('mysql://root:secret@127.0.0.1:%d/appdb', 2000)\n"
            "assert m['simulated'] == False\n"
            "mres = m.query('SELECT 42')\n"
            "assert mres['status'] == 'success'\n"
            "assert mres['columns'] == ['n']\n"
            "assert mres['rows'][0]['n'] == 42\n"
            "mddl = m.execute('INSERT INTO t VALUES (1)')\n"
            "assert mddl['affected_rows'] == 1\n"
            "assert mddl['last_insert_id'] == 7\n"
            "m.close()\n"
            "import mongo\n"
            "cl = mongo.MongoClient('mongodb://127.0.0.1:%d/appdb', 2000)\n"
            "assert cl['simulated'] == False\n"
            "mdb = cl.get_database('appdb')\n"
            "mcol = mdb.get_collection('users')\n"
            "assert mcol.insert_one({'name': 'alice', 'age': 30}) == True\n"
            "docs = mcol.find({})\n"
            "assert len(docs) == 1 and docs[0]['name'] == 'alice' and docs[0]['age'] == 30\n"
            "assert mcol.count({}) == 1\n"
            "assert mcol.update_one({'name': 'alice'}, {'age': 31}) == 1\n"
            "assert mcol.delete_many({}) == 1\n"
            "assert cl.ping() == True\n"
            "cl.close()\n"
            "import cassandra\n"
            "ca = cassandra.connect('cassandra://127.0.0.1:%d', 'cassandra', 'secret', 2000)\n"
            "assert ca['simulated'] == False\n"
            "cres = ca.execute_cql('SELECT n FROM t')\n"
            "assert cres['status'] == 'success'\n"
            "assert cres['columns'] == ['n']\n"
            "assert cres['rows'][0]['n'] == 42\n"
            "cddl = ca.execute_cql('CREATE TABLE t (n int)')\n"
            "assert cddl['command'] == 'VOID'\n"
            "ca.close()\n"
            "import neo4j\n"
            "n4 = neo4j.connect('bolt://neo4j:secret@127.0.0.1:%d', 'secret', 2000)\n"
            "assert n4['simulated'] == False\n"
            "nres = n4.run_cypher('MATCH (n) RETURN n')\n"
            "assert nres['status'] == 'success'\n"
            "assert nres['columns'] == ['n']\n"
            "assert nres['rows'][0][0] == 42\n"
            "assert nres['record_count'] == 1\n"
            "n4.close()\n"
            "print('DB wire clients: redis + postgres + mysql + mongo + cassandra + neo4j OK')\n",
            redisPort, pgPort, mysqlPort, mongoPort, cassandraPort, neo4jPort);
        initVM();
        InterpretResult wireRes = interpret(wire);
        freeVM();
        dbMockStopAll();
        if (wireRes != INTERPRET_OK) {
            printf("DB wire client test failed with error code %d\n", wireRes);
            exit(1);
        }
    } else {
        printf("DB mock servers unavailable; skipping wire assertions\n");
    }

    printf("Passed!\n\n");
}


void testLlmAndRagSuite(void) {
    printf("Running Native LLM Inference & RAG AI Pipeline (llm, rag, ai) test...\n");
    const char* code =
        "import llm\n"
        "import rag\n"
        "import ai\n"
        "\n"
        "# 1. LLM Chat\n"
        "chat_res = llm.chat('Jelaskan keunggulan Rudy dibanding Node.js')\n"
        "print('LLM Model:', chat_res['model'])\n"
        "print('Tokens:', chat_res['tokens_generated'])\n"
        "\n"
        "# 2. Vector Embedding\n"
        "vec = llm.embed('Rudy ANSI C11 Virtual Machine')\n"
        "print('Vector Dim:', len(vec))\n"
        "\n"
        "# 3. Models list\n"
        "models = llm.models()\n"
        "print('Models count > 0:', len(models) > 0)\n"
        "\n"
        "# 4. RAG Search & Question Answering\n"
        "hits = rag.search('memory architecture')\n"
        "print('RAG Hits Count:', len(hits))\n"
        "ans = rag.ask('Bagaimana garbage collector bekerja?')\n"
        "print('RAG Sources:', ans['sources_count'])\n";
    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("LLM & RAG Test Suite failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}


void testMustHaveEcosystemSuite(void) {
    printf("Running Must-Have Ecosystem Suite (Pkg, Web, LSP, SSL, PM)...\n");
    const char* code =
        "import pkg\n"
        "import web\n"
        "import lsp\n"
        "import ssl\n"
        "import edge\n"
        "\n"
        "# 1. Package Manager\n"
        "print('Pkg module loaded:', pkg.version)\n"
        "\n"
        "# 2. Web Framework & Declarative Edge Routing\n"
        "app = web.App()\n"
        "res_json = web.json({'status': 'ok', 'count': 42})\n"
        "res_html = web.html('<h1>Rudy Web Framework</h1>')\n"
        "cors_mw = web.cors()\n"
        "log_mw = web.logger()\n"
        "app.use(cors_mw)\n"
        "def get_user_h(c):\n"
        "    return c.json({'user_id': c.param('id'), 'q': c.query('filter')}, 200)\n"
        "def post_item_h(c):\n"
        "    return c.text('Created', 201)\n"
        "app.get('/api/users/:id', get_user_h)\n"
        "app.post('/api/items', post_item_h)\n"
        "f_res = app.fetch({'method': 'GET', 'url': '/api/users/99?filter=active'})\n"
        "if f_res['status'] != 200 or f_res['data']['user_id'] != '99':\n"
        "    raise 'GET route failed'\n"
        "f_post = app.fetch({'method': 'POST', 'url': '/api/items'})\n"
        "if f_post['status'] != 201 or f_post['body'] != 'Created':\n"
        "    raise 'POST route failed'\n"
        "f_404 = app.fetch('/nonexistent')\n"
        "if f_404['status'] != 404:\n"
        "    raise '404 route failed'\n"
        "e_res = edge.handle(app, {'method': 'GET', 'url': '/api/users/99?filter=active'})\n"
        "if e_res['status'] != 200:\n"
        "    raise 'Edge handle failed'\n"
        "kv = edge.KV('TEST_KV')\n"
        "kv.put('k1', 'v1')\n"
        "if kv.get('k1') != 'v1':\n"
        "    raise 'KV get failed'\n"
        "d1 = edge.D1('TEST_DB')\n"
        "d1_res = d1.exec('CREATE TABLE t (id INT)')\n"
        "if d1_res['status'] != 'ok':\n"
        "    raise 'D1 exec failed'\n"
        "q = edge.Queue('TEST_Q')\n"
        "q.send({'id': 1})\n"
        "if q.size() != 1:\n"
        "    raise 'Queue send failed'\n"
        "def cron_h(evt):\n"
        "    return {'cron_ok': True}\n"
        "app.scheduled(cron_h)\n"
        "s_res = edge.trigger_scheduled(app, {'cron': '* * * * *'})\n"
        "if not s_res['cron_ok']:\n"
        "    raise 'Scheduled trigger failed'\n"
        "def q_h(b):\n"
        "    return {'acked': len(b['messages'])}\n"
        "app.queue(q_h)\n"
        "b_res = edge.trigger_queue(app, {'queue': 'TEST_Q', 'messages': q.messages()})\n"
        "if b_res['acked'] != 1:\n"
        "    raise 'Queue trigger failed'\n"
        "r2 = edge.R2('TEST_R2')\n"
        "r2.put('item1', 'hello')\n"
        "if not r2.get('item1'):\n"
        "    raise 'R2 put/get failed'\n"
        "vdb = edge.Vectorize('TEST_VEC')\n"
        "vdb.insert([1.0, 2.0])\n"
        "v_res = vdb.query([1.0, 2.0], 1)\n"
        "if v_res['count'] != 1:\n"
        "    raise 'Vectorize query failed'\n"
        "ai = edge.AI()\n"
        "ai_res = ai.run('llama', 'hi')\n"
        "if not ai_res['response']:\n"
        "    raise 'AI run failed'\n"
        "rl_mw = edge.rate_limit(50, 60)\n"
        "etag_mw = edge.etag()\n"
        "do_ns = edge.DurableObject('TEST_DO')\n"
        "do_id = do_ns.id_from_name('room1')\n"
        "do_stub = do_ns.get(do_id)\n"
        "if not do_stub:\n"
        "    raise 'Durable Object failed'\n"
        "hd = edge.Hyperdrive('TEST_HD')\n"
        "hd_conn = hd.connect()\n"
        "if not hd_conn['accelerated']:\n"
        "    raise 'Hyperdrive failed'\n"
        "an = edge.Analytics('TEST_AN')\n"
        "an_res = an.write_data_point({'blobs': ['a']})\n"
        "if an_res['status'] != 'written':\n"
        "    raise 'Analytics write failed'\n"
        "svc = edge.Service('TEST_SVC')\n"
        "svc_res = svc.rpc('callMethod', [])\n"
        "if svc_res['status'] != 'rpc_ok':\n"
        "    raise 'Service RPC failed'\n"
        "browser = edge.Browser()\n"
        "scr_res = browser.screenshot('https://rudy.dev')\n"
        "if scr_res['status'] != 'captured':\n"
        "    raise 'Browser screenshot failed'\n"
        "print('Web App Port:', app['port'])\n"
        "print('Web JSON Type:', res_json['type'])\n"
        "print('Web CORS Enabled:', cors_mw['enabled'])\n"
        "print('Web Edge Route User ID:', f_res['data']['user_id'])\n"
        "print('Web Edge 404 Status:', f_404['status'])\n"
        "print('Edge Module Loaded:', edge.name)\n"
        "print('Edge KV Verified:', kv.get('k1'))\n"
        "print('Edge D1 Verified:', d1_res['status'])\n"
        "print('Edge Queue Verified:', b_res['acked'])\n"
        "print('Edge Cron Verified:', s_res['cron_ok'])\n"
        "print('Edge R2 Verified:', r2.get('item1')['key'])\n"
        "print('Edge Vectorize Verified:', v_res['count'])\n"
        "print('Edge AI Verified:', ai_res['model'])\n"
        "print('Edge Rate Limit Limit:', rl_mw['limit'])\n"
        "print('Edge ETag Enabled:', etag_mw['enabled'])\n"
        "print('Edge DO Verified:', do_id)\n"
        "print('Edge Hyperdrive Verified:', hd_conn['accelerated'])\n"
        "print('Edge Analytics Verified:', an_res['status'])\n"
        "print('Edge Service Verified:', svc_res['status'])\n"
        "print('Edge Browser Verified:', scr_res['status'])\n"
        "\n"
        "# 3. Language Server Protocol (LSP)\n"
        "valid_code = lsp.check('def hello():\\n    return 42\\n')\n"
        "print('LSP Syntax Check Valid:', valid_code)\n"
        "\n"
        "# 4. SSL & TLS\n"
        "print('SSL Available:', ssl.is_available())\n"
        "cert = ssl.create_cert('rudy.dev')\n"
        "print('SSL Cert Domain:', cert['domain'])\n"
        "print('SSL Cert TLS:', cert['tls_version'])\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Must-Have Ecosystem Suite failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testWasmCompilerAndPlayground(void) {
    printf("Running WebAssembly & Browser Playground Suite...\n");
    const char* code =
        "import wasm\n"
        "print('WASM Available:', wasm.is_available())\n"
        "compiled = wasm.compile('def add(a, b): return a + b')\n"
        "print('WASM Format:', compiled['format'])\n"
        "print('WASM Size:', compiled['size'])\n"
        "print('WASM Valid:', compiled['is_valid'])\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("WASM Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testJitOptimizerAndSIMD(void) {
    printf("Running Tier-2 Optimizing JIT & SIMD Vectorization Suite...\n");
    const char* code =
        "import jit\n"
        "opt = jit.optimize()\n"
        "print('JIT Opt Tier:', opt['tier'])\n"
        "print('JIT Opt Status:', opt['status'])\n"
        "simd = jit.simd_info()\n"
        "print('SIMD Vector Bits:', simd['vector_width_bits'])\n"
        "stats = jit.stats()\n"
        "print('Super-instructions fused:', stats['super_instructions_fused'])\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("JIT & SIMD Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testPackageManagerAndPubGrub(void) {
    printf("Running Package Manager & PubGrub Registry Suite...\n");
    const char* code =
        "import pkg\n"
        "print('Pkg Name:', pkg.name)\n"
        "print('Pkg Version:', pkg.version)\n"
        "search_res = pkg.search('torch')\n"
        "print('Pkg Search Status:', search_res)\n"
        "lock_res = pkg.lock()\n"
        "print('PubGrub Lock Status:', lock_res)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Pkg Manager Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testAsyncWebFrameworkAndORM(void) {
    printf("Running Async Web Framework & Full ORM Migrations Suite...\n");
    const char* code =
        "import web\n"
        "import orm\n"
        "spec = web.openapi_spec()\n"
        "print('OpenAPI Version:', spec['openapi'])\n"
        "route_match = web.match_route('/api/users/:id', '/api/users/42')\n"
        "print('Route Match ID:', route_match['id'])\n"
        "sse = web.sse_event('update', '{\"status\":\"alive\"}', 101)\n"
        "print('SSE Event Non-Empty:', len(sse) > 0)\n"
        "mig = orm.migration('001', 'create_users', 'CREATE TABLE users (id INT);', 'DROP TABLE users;')\n"
        "print('Migration Registered:', mig)\n"
        "applied = orm.migrate('test.db')\n"
        "print('Migrations Applied Count:', applied)\n"
        "pool = orm.pool('127.0.0.1', 5432, 20)\n"
        "print('ORM Pool Status:', pool['status'])\n"
        "rel = orm.has_many('Post', 'user_id')\n"
        "print('ORM Relation Type:', rel['type'])\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Async Web & ORM Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testMobileToolchainSuite(void) {
    printf("Running Mobile CLI Toolchain Suite...\n");
    const char* code =
        "import mobile\n"
        "print('Mobile Platform:', mobile.platform())\n"
        "print('Is Mobile Device:', mobile.is_mobile())\n"
        "scr = mobile.screen_size()\n"
        "print('Mobile Screen Width:', scr['width'])\n"
        "init_res = mobile.init('test_app', 'flutter')\n"
        "print('Mobile Init Status:', init_res)\n"
        "build_res = mobile.build('android', true)\n"
        "print('Mobile Build Status:', build_res)\n"
        "bridge_res = mobile.generate_bridges('build/mobile_test')\n"
        "print('Mobile Bridges Status:', bridge_res)\n";

    initVM();
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Mobile Toolchain Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testEnterpriseWebGuardsSuite(void) {
    printf("Running Enterprise Web Guards Suite (JWT, Request-ID, IP-Filter, Variadic Route Guards)...\n");
    const char* code =
        "import web\n"
        "import jwt\n"
        "\n"
        "# 1. Test Request ID Middleware\n"
        "app_req = web.App()\n"
        "app_req.use(web.request_id())\n"
        "def ping(c):\n"
        "    rid = c.var('request_id')\n"
        "    return c.json({'rid': rid})\n"
        "app_req.get('/ping', ping)\n"
        "r1 = app_req.fetch({'method': 'GET', 'url': '/ping', 'headers': {}})\n"
        "if r1['status'] != 200 or not ('X-Request-Id' in r1) or not r1['data']['rid']:\n"
        "    exit(130)\n"
        "\n"
        "# 2. Test JWT Auth Guard\n"
        "app_jwt = web.App()\n"
        "app_jwt.use(web.jwt_auth('my_jwt_secret'))\n"
        "def profile(c):\n"
        "    uid = c.var('user_id')\n"
        "    return c.json({'uid': uid})\n"
        "app_jwt.get('/profile', profile)\n"
        "\n"
        "# 2a. Reject request without token\n"
        "r_no_tok = app_jwt.fetch({'method': 'GET', 'url': '/profile', 'headers': {}})\n"
        "if r_no_tok['status'] != 401:\n"
        "    exit(131)\n"
        "\n"
        "# 2b. Reject request with invalid token\n"
        "r_bad_tok = app_jwt.fetch({'method': 'GET', 'url': '/profile', 'headers': {'Authorization': 'Bearer bad_token_value'}})\n"
        "if r_bad_tok['status'] != 401:\n"
        "    exit(132)\n"
        "\n"
        "# 2c. Accept valid JWT token\n"
        "tok = jwt.encode({'sub': 'user_42', 'name': 'Alice'}, 'my_jwt_secret')\n"
        "r_valid = app_jwt.fetch({'method': 'GET', 'url': '/profile', 'headers': {'Authorization': 'Bearer ' + tok}})\n"
        "if r_valid['status'] != 200 or r_valid['data']['uid'] != 'user_42':\n"
        "    exit(133)\n"
        "\n"
        "# 3. Test IP Filter Guard (Deny & Allow)\n"
        "app_ip = web.App()\n"
        "app_ip.use(web.ip_filter({'deny': ['10.0.0.99'], 'allow': ['127.0.0.1', '192.168.1.5']}))\n"
        "app_ip.get('/secure', lambda c: c.text('OK'))\n"
        "\n"
        "# 3a. Denied IP (peer address, not a header)\n"
        "r_deny = app_ip.fetch({'method': 'GET', 'url': '/secure', 'client_ip': '10.0.0.99'})\n"
        "if r_deny['status'] != 403:\n"
        "    exit(134)\n"
        "\n"
        "# 3b. Non-whitelisted IP\n"
        "r_not_allowed = app_ip.fetch({'method': 'GET', 'url': '/secure', 'client_ip': '172.16.0.1'})\n"
        "if r_not_allowed['status'] != 403:\n"
        "    exit(135)\n"
        "\n"
        "# 3c. Allowed IP\n"
        "r_allowed = app_ip.fetch({'method': 'GET', 'url': '/secure', 'client_ip': '192.168.1.5'})\n"
        "if r_allowed['status'] != 200:\n"
        "    exit(136)\n"
        "\n"
        "# 3d. A spoofed forwarded header must not decide the verdict\n"
        "r_spoof = app_ip.fetch({'method': 'GET', 'url': '/secure', 'client_ip': '172.16.0.1', 'headers': {'CF-Connecting-IP': '192.168.1.5'}})\n"
        "if r_spoof['status'] != 403:\n"
        "    exit(137)\n"
        "\n"
        "# 3e. trust_proxy opts in to the forwarded header explicitly\n"
        "app_ip_trust = web.App()\n"
        "app_ip_trust.use(web.ip_filter({'allow': ['192.168.1.5'], 'trust_proxy': True}))\n"
        "app_ip_trust.get('/secure', lambda c: c.text('OK'))\n"
        "r_trust = app_ip_trust.fetch({'method': 'GET', 'url': '/secure', 'client_ip': '10.1.1.1', 'headers': {'CF-Connecting-IP': '192.168.1.5'}})\n"
        "if r_trust['status'] != 200:\n"
        "    exit(138)\n"
        "\n"
        "# 4. Test Variadic Per-Route Guards\n"
        "app_rg = web.App()\n"
        "def guard_pass(c):\n"
        "    c.var('role', 'admin')\n"
        "    return None\n"
        "\n"
        "def guard_fail(c):\n"
        "    return c.json({'error': 'Blocked by guard'}, 403)\n"
        "\n"
        "def endpoint_success(c):\n"
        "    return c.json({'ok': True, 'role': c.var('role')})\n"
        "\n"
        "app_rg.get('/admin/pass', guard_pass, endpoint_success)\n"
        "app_rg.get('/admin/blocked', guard_fail, endpoint_success)\n"
        "\n"
        "res_pass = app_rg.fetch({'method': 'GET', 'url': '/admin/pass', 'headers': {}})\n"
        "if res_pass['status'] != 200 or res_pass['data']['role'] != 'admin':\n"
        "    exit(137)\n"
        "\n"
        "res_blocked = app_rg.fetch({'method': 'GET', 'url': '/admin/blocked', 'headers': {}})\n"
        "if res_blocked['status'] != 403:\n"
        "    exit(138)\n"
        "\n"
        "print('Enterprise Web Guards Suite: ALL PASSED')\n";
    initVM();
    char* c = _strdup(code);
    InterpretResult res = interpret(c);
    free(c);
    if (res != INTERPRET_OK) {
        printf("Enterprise Web Guards Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testWebBackendSuite(void) {
    printf("Running Web Backend Suite (Sessions, Rate Limiting, Multipart Uploads)...\n");

    /* Transport-level gzip codec: round-trip the exported helper and check the
     * RFC 1952 magic. This is the codec the socket writer negotiates per
     * request, so a broken encoder would corrupt every compressed response. */
    {
        const char* payload =
            "Rudy backend compression round-trip payload. "
            "Rudy backend compression round-trip payload. "
            "Rudy backend compression round-trip payload.";
        size_t inLen = strlen(payload);
        char gz[2048];
        size_t gzLen = 0;
        assert(httpGzipCompress(payload, inLen, gz, sizeof(gz), &gzLen));
        assert(gzLen > 18 && gzLen < sizeof(gz));
        assert((unsigned char)gz[0] == 0x1f && (unsigned char)gz[1] == 0x8b);
        char out[2048];
        size_t outLen = 0;
        assert(httpGzipDecompress(gz, gzLen, out, sizeof(out), &outLen));
        assert(outLen == inLen);
        assert(memcmp(out, payload, inLen) == 0);
        printf("  gzip codec round-trip: %zu bytes -> %zu bytes OK\n", inLen, gzLen);
    }

    const char* code =
        "import web\n"
        "import os\n"
        "\n"
        "# 1. Server-side sessions with a signed cookie\n"
        "app = web.App()\n"
        "app.use(web.session({'secret': 'unit_test_secret', 'ttl': 120, 'cookie': 'sid'}))\n"
        "def login(c):\n"
        "    c.session('user', 'alice')\n"
        "    return c.json({'ok': True})\n"
        "def whoami(c):\n"
        "    return c.json({'user': c.session('user'), 'sid': c.session_id()})\n"
        "def logout(c):\n"
        "    c.session_destroy()\n"
        "    return c.json({'bye': True})\n"
        "def rotate(c):\n"
        "    c.session('role', 'temp')\n"
        "    c.session_regenerate()\n"
        "    return c.json({'role_after_rotate': c.session('role')})\n"
        "app.get('/login', login)\n"
        "app.get('/me', whoami)\n"
        "app.get('/logout', logout)\n"
        "app.get('/rotate', rotate)\n"
        "r_login = app.fetch({'method': 'GET', 'url': '/login'})\n"
        "if r_login['status'] != 200:\n"
        "    exit(140)\n"
        "set_cookie = r_login.get('Set-Cookie')\n"
        "if set_cookie == None or not set_cookie.startswith('sid='):\n"
        "    exit(141)\n"
        "if 'HttpOnly' not in set_cookie or 'SameSite=' not in set_cookie:\n"
        "    exit(142)\n"
        "pair = set_cookie.split(';')[0]\n"
        "r_me = app.fetch({'method': 'GET', 'url': '/me', 'headers': {'Cookie': pair}})\n"
        "if r_me['data']['user'] != 'alice':\n"
        "    exit(143)\n"
        "if len(r_me['data']['sid']) != 32:\n"
        "    exit(160)\n"
        "r_forged = app.fetch({'method': 'GET', 'url': '/me', 'headers': {'Cookie': 'sid=00000000000000000000000000000000.aaaaaaaaaaaaaaaa'}})\n"
        "if r_forged['data']['user'] != None:\n"
        "    exit(144)\n"
        "r_logout = app.fetch({'method': 'GET', 'url': '/logout', 'headers': {'Cookie': pair}})\n"
        "bye_cookie = r_logout.get('Set-Cookie')\n"
        "if bye_cookie == None or 'Max-Age=0' not in bye_cookie:\n"
        "    exit(145)\n"
        "r_after = app.fetch({'method': 'GET', 'url': '/me', 'headers': {'Cookie': pair}})\n"
        "if r_after['data']['user'] != None:\n"
        "    exit(146)\n"
        "r_rotate = app.fetch({'method': 'GET', 'url': '/rotate'})\n"
        "if r_rotate['data']['role_after_rotate'] != None:\n"
        "    exit(156)\n"
        "if r_rotate.get('Set-Cookie') == None:\n"
        "    exit(157)\n"
        "\n"
        "# 2. Per-client rate limiting\n"
        "rl = web.App()\n"
        "rl.use(web.rate_limit({'limit': 2, 'window': 60}))\n"
        "rl.get('/r', lambda c: c.text('ok'))\n"
        "r_a = rl.fetch({'method': 'GET', 'url': '/r', 'client_ip': '203.0.113.7'})\n"
        "r_b = rl.fetch({'method': 'GET', 'url': '/r', 'client_ip': '203.0.113.7'})\n"
        "r_c = rl.fetch({'method': 'GET', 'url': '/r', 'client_ip': '203.0.113.7'})\n"
        "if r_a['status'] != 200 or r_b['status'] != 200 or r_c['status'] != 429:\n"
        "    exit(147)\n"
        "if r_c.get('Retry-After') == None:\n"
        "    exit(148)\n"
        "if r_c.get('X-RateLimit-Remaining') != '0':\n"
        "    exit(149)\n"
        "r_other = rl.fetch({'method': 'GET', 'url': '/r', 'client_ip': '203.0.113.8'})\n"
        "if r_other['status'] != 200:\n"
        "    exit(150)\n"
        "\n"
        "# 3. Multipart uploads: text field + file payload + disk persistence\n"
        "up = web.App()\n"
        "def upload(c):\n"
        "    f = c.file('avatar')\n"
        "    saved = c.save_file('avatar', 'rudy_upload_probe.bin') if f else False\n"
        "    return c.json({'title': c.form('title'), 'name': f['filename'] if f else None,\n"
        "                   'content': f['content'] if f else None, 'saved': saved})\n"
        "up.post('/upload', upload)\n"
        "body = ('--XYZ\\r\\n'\n"
        "        'Content-Disposition: form-data; name=\"title\"\\r\\n'\n"
        "        '\\r\\n'\n"
        "        'Hello Rudy\\r\\n'\n"
        "        '--XYZ\\r\\n'\n"
        "        'Content-Disposition: form-data; name=\"avatar\"; filename=\"a.txt\"\\r\\n'\n"
        "        'Content-Type: text/plain\\r\\n'\n"
        "        '\\r\\n'\n"
        "        'BINARY123\\r\\n'\n"
        "        '--XYZ--\\r\\n')\n"
        "r_up = up.fetch({'method': 'POST', 'url': '/upload',\n"
        "                 'headers': {'Content-Type': 'multipart/form-data; boundary=XYZ'},\n"
        "                 'body': body})\n"
        "if r_up['status'] != 200:\n"
        "    exit(151)\n"
        "if r_up['data']['title'] != 'Hello Rudy' or r_up['data']['name'] != 'a.txt':\n"
        "    exit(152)\n"
        "if r_up['data']['content'] != 'BINARY123' or not r_up['data']['saved']:\n"
        "    exit(153)\n"
        "if not os.path.exists('rudy_upload_probe.bin') or os.path.getsize('rudy_upload_probe.bin') != 9:\n"
        "    exit(154)\n"
        "os.remove('rudy_upload_probe.bin')\n"
        "\n"
        "# 4. JSON request bodies decode once and feed c.validate\n"
        "js = web.App()\n"
        "def create_item(c):\n"
        "    body = c.json_body()\n"
        "    v = c.validate({'name': 'string', 'age': 'int'})\n"
        "    return c.json({'name': body['name'], 'age': body['age'], 'valid': v['valid']})\n"
        "js.post('/items', create_item)\n"
        "r_js = js.fetch({'method': 'POST', 'url': '/items',\n"
        "                 'headers': {'Content-Type': 'application/json'},\n"
        "                 'body': '{\"name\": \"rudy\", \"age\": 3}'})\n"
        "if r_js['status'] != 200 or r_js['data']['name'] != 'rudy' or r_js['data']['age'] != 3:\n"
        "    exit(158)\n"
        "if not r_js['data']['valid']:\n"
        "    exit(159)\n"
        "\n"
        "# 5. URL-encoded forms still work through the same lazy parser\n"
        "ue = web.App()\n"
        "ue.post('/f', lambda c: c.json({'v': c.form('a')}))\n"
        "r_form = ue.fetch({'method': 'POST', 'url': '/f',\n"
        "                   'headers': {'Content-Type': 'application/x-www-form-urlencoded'},\n"
        "                   'body': 'a=hello%20world'})\n"
        "if r_form['data']['v'] != 'hello world':\n"
        "    exit(155)\n"
        "print('Web Backend Suite: ALL PASSED')\n";
    initVM();
    char* c = _strdup(code);
    InterpretResult res = interpret(c);
    free(c);
    if (res != INTERPRET_OK) {
        printf("Web Backend Test failed with error code %d\n", res);
        exit(1);
    }
    freeVM();
    printf("Passed!\n\n");
}

void testSuperagentBlockersRemediationSuite(void) {
    printf("Running Superagent Blockers Remediation Suite (Nested Comprehensions, Local Scoping, 16-bit Constants)...\n");

    const char* code1 =
        "# 1. Nested List Comprehensions\n"
        "expected_tools = ['searchProducts', 'checkOngkir', 'cancelOrder']\n"
        "tools_counter = {'searchProducts': 3, 'checkOngkir': 1, 'cancelOrder': 0}\n"
        "nested_single = [[1 for t in expected_tools if tools_counter[t] > 0]]\n"
        "if len(nested_single) != 1 or nested_single[0] != [1, 1]:\n"
        "    exit(139)\n"
        "covered_tools = sum([1 for t in expected_tools if tools_counter[t] > 0])\n"
        "if covered_tools != 2:\n"
        "    exit(140)\n"
        "nested_res = [[x * 2 for x in [1, 2]] for _ in [1, 2]]\n"
        "if len(nested_res) != 2 or nested_res[0] != [2, 4] or nested_res[1] != [2, 4]:\n"
        "    exit(141)\n"
        "\n"
        "# 2. Local Scope Isolation\n"
        "class Model:\n"
        "    def run(self):\n"
        "        out = [99, 100]\n"
        "        return out\n"
        "m = Model()\n"
        "r = m.run()\n"
        "if r != [99, 100]:\n"
        "    exit(142)\n"
        "if 'out' in globals():\n"
        "    exit(143)\n"
        "def isolated_func():\n"
        "    scoped_val = 'hello_world'\n"
        "    return scoped_val\n"
        "if isolated_func() != 'hello_world':\n"
        "    exit(144)\n"
        "if 'scoped_val' in globals():\n"
        "    exit(145)\n"
        "# Explicit global\n"
        "shared_state = 1\n"
        "def mutate():\n"
        "    global shared_state\n"
        "    shared_state = 42\n"
        "mutate()\n"
        "if shared_state != 42:\n"
        "    exit(146)\n"
        "# Function local accumulator loop\n"
        "def acc_loop():\n"
        "    arr = []\n"
        "    for i in range(3):\n"
        "        arr.append(i)\n"
        "    return arr\n"
        "if acc_loop() != [0, 1, 2]:\n"
        "    exit(147)\n"
        "if 'arr' in globals():\n"
        "    exit(148)\n";

    initVM();
    InterpretResult res1 = interpret(code1);
    if (res1 != INTERPRET_OK) {
        printf("Superagent Blockers Test 1 failed with error code %d\n", res1);
        exit(1);
    }
    freeVM();

    char code2[16384];
    int offset = snprintf(code2, sizeof(code2), "count = 0\n");
    for (int i = 0; i < 300; i++) {
        offset += snprintf(code2 + offset, sizeof(code2) - offset, "s%d = 'constant_string_%d'\ncount = count + 1\n", i, i);
    }
    offset += snprintf(code2 + offset, sizeof(code2) - offset, "if count != 300:\n    exit(147)\n");

    initVM();
    InterpretResult res2 = interpret(code2);
    if (res2 != INTERPRET_OK) {
        printf("Superagent Blockers 16-bit constants test failed with error code %d\n", res2);
        exit(1);
    }
    freeVM();

    printf("Superagent Blockers Remediation Suite: ALL PASSED\n");
    printf("Passed!\n\n");
}

void testCallbackRegressionScriptsSuite(void) {
    printf("Running callback/dunder and sort-key unwind regression scripts...\n");
    initVM();
    runFile("tests/callback_raise_regression.rdy");
    freeVM();
    initVM();
    runFile("tests/sort_key_regression.rdy");
    freeVM();
    printf("Passed!\n\n");
}

