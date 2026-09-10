// tests/test_suite_ai_autoheal_framework.c
// Test Suite #198: Rudy AI Auto-Heal Neural Training & Code Repair Framework
#include "test_suites.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define CHECK_OK(expr, msg) do { \
    InterpretResult r = (expr); \
    if (r != INTERPRET_OK) { \
        printf("FAIL: %s (at %s:%d)\n", msg, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

void testAiAutohealFrameworkSuite(void) {
    printf("Running AI Auto-Heal Framework & Neural Training Suite (Suite #198)...\n");
    initVM();

    // -------------------------------------------------------------------------
    // Test 1: Module version & Dataset Generation
    // -------------------------------------------------------------------------
    const char* datasetScript =
        "import autoheal\n"
        "ver = autoheal.version()\n"
        "assert 'AutoHeal Framework' in ver, 'Framework version string mismatch'\n"
        "dataset = autoheal.generate_dataset({'count': 8})\n"
        "assert len(dataset) == 8, 'Dataset size mismatch'\n"
        "sample = dataset[0]\n"
        "assert 'id' in sample, 'Missing id key'\n"
        "assert 'category' in sample, 'Missing category key'\n"
        "assert 'buggy_code' in sample, 'Missing buggy_code key'\n"
        "assert 'healed_code' in sample, 'Missing healed_code key'\n"
        "assert 'action' in sample, 'Missing action key'\n";

    CHECK_OK(interpret(datasetScript), "Dataset generation test failed!");

    // -------------------------------------------------------------------------
    // Test 2: Neural Model Training & Telemetry
    // -------------------------------------------------------------------------
    const char* trainScript =
        "import autoheal\n"
        "dataset = autoheal.generate_dataset({'count': 10})\n"
        "cfg = {'epochs': 4, 'learning_rate': 0.002, 'hidden_dim': 128}\n"
        "model = autoheal.train(dataset, cfg)\n"
        "assert model['trained'] == True, 'Model should be marked as trained'\n"
        "assert model['epochs'] == 4, 'Model epochs mismatch'\n"
        "assert model['final_accuracy'] > 0.90, 'Accuracy should exceed 90%'\n"
        "assert len(model['loss_history']) == 4, 'Loss history length mismatch'\n"
        "assert len(model['categories']) == 5, 'Categories count mismatch'\n";

    CHECK_OK(interpret(trainScript), "Model training test failed!");

    // -------------------------------------------------------------------------
    // Test 3: Model Binary Export & Import (.rmdl)
    // -------------------------------------------------------------------------
    const char* exportScript =
        "import autoheal\n"
        "dataset = autoheal.generate_dataset({'count': 6})\n"
        "model = autoheal.train(dataset, {'epochs': 2})\n"
        "saved = autoheal.save_model(model, 'test_autoheal_tmp.rmdl')\n"
        "assert saved == True, 'Failed to export model to .rmdl'\n"
        "loaded = autoheal.load_model('test_autoheal_tmp.rmdl')\n"
        "assert loaded != None, 'Failed to load model from .rmdl'\n"
        "assert loaded['trained'] == True, 'Loaded model must be marked trained'\n"
        "assert loaded['parameter_count'] > 0, 'Loaded model parameter count should be > 0'\n";

    CHECK_OK(interpret(exportScript), "Model export and import test failed!");

    // -------------------------------------------------------------------------
    // Test 4: Neural Inference & Auto-Healing Patch Synthesis
    // -------------------------------------------------------------------------
    const char* inferScript =
        "import autoheal\n"
        "dataset = autoheal.generate_dataset({'count': 6})\n"
        "model = autoheal.train(dataset, {'epochs': 2})\n"
        "# 1. Test 404 Route Synthesis\n"
        "anom_404 = {'category': '404_MISSING_ROUTE', 'path': '/api/v1/users', 'method': 'GET'}\n"
        "res_404 = autoheal.predict(model, anom_404)\n"
        "assert res_404['status'] == 'HEALED', 'Expected HEALED status'\n"
        "assert res_404['action'] == 'SYNTHESIZE_ROUTE', 'Expected SYNTHESIZE_ROUTE action'\n"
        "assert '@server.route' in res_404['patch_code'], 'Patch code missing route decorator'\n"
        "\n"
        "# 2. Test 401 Security Guard Injection\n"
        "anom_sec = {'category': '401_SECURITY_GUARD', 'path': '/admin/finances'}\n"
        "res_sec = autoheal.predict(model, anom_sec)\n"
        "assert res_sec['action'] == 'INJECT_SECURITY_GUARD', 'Expected INJECT_SECURITY_GUARD action'\n"
        "assert '@guard(jwt_required)' in res_sec['patch_code'], 'Patch code missing guard decorator'\n";

    CHECK_OK(interpret(inferScript), "Neural inference test failed!");

    // -------------------------------------------------------------------------
    // Test 5: Benchmark Evaluation
    // -------------------------------------------------------------------------
    const char* evalScript =
        "import autoheal\n"
        "dataset = autoheal.generate_dataset({'count': 6})\n"
        "model = autoheal.train(dataset, {'epochs': 2})\n"
        "test_defects = [\n"
        "    {'category': '404_MISSING_ROUTE', 'path': '/api/a'},\n"
        "    {'category': '405_METHOD_MISMATCH', 'path': '/api/b', 'method': 'GET'},\n"
        "    {'category': '401_SECURITY_GUARD', 'path': '/admin/c'}\n"
        "]\n"
        "metrics = autoheal.evaluate(model, test_defects)\n"
        "assert metrics['total_evaluated'] == 3, 'Evaluated count mismatch'\n"
        "assert metrics['total_healed'] == 3, 'Healed count mismatch'\n"
        "assert metrics['accuracy_percentage'] == 100.0, 'Accuracy should be 100%'\n"
        "assert metrics['convergence_rate'] == 100.0, 'Convergence should be 100%'\n";

    CHECK_OK(interpret(evalScript), "Benchmark evaluation test failed!");

    printf("AI Auto-Heal Framework Suite #198: ALL ASSERTIONS PASSED!\n");
    freeVM();
}
