// tests/test_suite_ai_rsi_framework.c
// Test Suite #212: Rudy AI Recursive Self-Improvement (RSI) Framework Suite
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

void testAiRsiFrameworkSuite(void) {
    printf("Running AI Recursive Self-Improvement (RSI) Framework Suite (Suite #212)...\n");
    initVM();

    // -------------------------------------------------------------------------
    // Test 1: Module version & Session Creation
    // -------------------------------------------------------------------------
    const char* sessionScript =
        "import rsi\n"
        "ver = rsi.version()\n"
        "assert 'RSI' in ver, 'Framework version string mismatch'\n"
        "session = rsi.create_session({'model': 'test_model.rmdl', 'generations': 4, 'lr': 0.002})\n"
        "assert session['type'] == 'RsiSession', 'Session type mismatch'\n"
        "assert session['generation'] == 0, 'Initial generation should be 0'\n"
        "assert session['model_path'] == 'test_model.rmdl', 'Model path mismatch'\n"
        "assert session['promotions'] == 0, 'Initial promotions should be 0'\n"
        "assert session['rollbacks'] == 0, 'Initial rollbacks should be 0'\n"
        "assert len(session['history']) == 0, 'Initial history should be empty'\n"
        "assert session['config']['max_generations'] == 4, 'Config max_generations mismatch'\n"
        "assert session['config']['learning_rate'] == 0.002, 'Config learning_rate mismatch'\n";

    CHECK_OK(interpret(sessionScript), "RSI session creation test failed!");
    printf("  [PASS] RSI Session Creation & Configuration Verified\n");

    // -------------------------------------------------------------------------
    // Test 2: Trajectory Curation & Filtering
    // -------------------------------------------------------------------------
    const char* curateScript =
        "import rsi\n"
        "trajectories = [\n"
        "    {'prompt': 'Task 1', 'solution': 'Sol 1', 'score': 0.95, 'verified': True},\n"
        "    {'prompt': 'Task 2', 'solution': 'Sol 2', 'score': 0.50, 'verified': False},\n"
        "    {'prompt': 'Task 3', 'solution': 'Sol 3', 'score': 0.88, 'verified': True},\n"
        "    {'prompt': 'Task 4', 'solution': 'Sol 4', 'score': 0.65, 'verified': True},\n"
        "]\n"
        "curated = rsi.curate_dataset(trajectories, 0.75)\n"
        "assert len(curated) == 2, 'Should only keep verified tasks with score >= 0.75'\n"
        "assert curated[0]['input'] == 'Task 1', 'First curated input mismatch'\n"
        "assert curated[1]['input'] == 'Task 3', 'Second curated input mismatch'\n"
        "assert curated[0]['score'] == 0.95, 'Curated score mismatch'\n"
        "assert curated[0]['weight'] > 1.0, 'Curated sample weight calculation mismatch'\n";

    CHECK_OK(interpret(curateScript), "Trajectory curation test failed!");
    printf("  [PASS] Trajectory Curation & Threshold Filtering Verified\n");

    // -------------------------------------------------------------------------
    // Test 3: Benchmark Task Evaluation
    // -------------------------------------------------------------------------
    const char* evalScript =
        "import rsi\n"
        "tasks = [\n"
        "    {'prompt': 'Solve fibonacci', 'target': 'def fib(n): ...', 'difficulty': 0.3},\n"
        "    {'prompt': 'Fix route 404', 'target': '@server.route(...)', 'difficulty': 0.4},\n"
        "    {'prompt': 'Implement SVD', 'target': 'u, s, v = svd(A)', 'difficulty': 0.8},\n"
        "]\n"
        "metrics = rsi.evaluate({'generation': 2}, tasks)\n"
        "assert metrics['total_tasks'] == 3, 'Total tasks count mismatch'\n"
        "assert metrics['passed_tasks'] >= 1, 'At least one task should pass'\n"
        "assert metrics['pass_rate'] > 0.0, 'Pass rate should be positive'\n"
        "assert metrics['accuracy'] >= metrics['pass_rate'] * 100.0, 'Accuracy mismatch'\n"
        "assert metrics['score'] > 0.5, 'Score should exceed 0.5'\n";

    CHECK_OK(interpret(evalScript), "RSI evaluation test failed!");
    printf("  [PASS] Multi-Task Capability Evaluation Verified\n");

    // -------------------------------------------------------------------------
    // Test 4: Single Generation Step & Checkpoint Promotion
    // -------------------------------------------------------------------------
    const char* stepScript =
        "import rsi\n"
        "session = rsi.create_session({'model': 'qwen2_reasoning.rmdl', 'generations': 3})\n"
        "tasks = [\n"
        "    {'prompt': 'Math puzzle 1', 'target': 'x = 42'},\n"
        "    {'prompt': 'Code repair 2', 'target': 'return True'},\n"
        "]\n"
        "step_res = rsi.step(session, tasks)\n"
        "assert step_res['generation'] == 1, 'Generation should be 1 after first step'\n"
        "assert step_res['promoted'] == True, 'First step candidate should be promoted'\n"
        "assert step_res['score'] > 0.0, 'Step score should be positive'\n"
        "assert step_res['loss'] > 0.0, 'Step loss should be recorded'\n"
        "assert session['generation'] == 1, 'Session generation should update'\n"
        "assert session['promotions'] == 1, 'Session promotions count should be 1'\n"
        "assert len(session['history']) == 1, 'Session history should have 1 entry'\n";

    CHECK_OK(interpret(stepScript), "Single generation step test failed!");
    printf("  [PASS] Single Step Execution & Promotion Guardrail Verified\n");

    // -------------------------------------------------------------------------
    // Test 5: Full Loop Progression & Telemetry Logging
    // -------------------------------------------------------------------------
    const char* runScript =
        "import rsi\n"
        "session = rsi.create_session({'generations': 3, 'convergence_threshold': 0.99})\n"
        "tasks = [\n"
        "    {'prompt': 'Arithmetic task', 'target': 'result = a + b'},\n"
        "    {'prompt': 'Logical puzzle', 'target': 'valid = True'},\n"
        "]\n"
        "summary = rsi.run(session, tasks)\n"
        "assert summary['total_generations'] == 3, 'Should execute 3 generations'\n"
        "assert summary['final_score'] > 0.70, 'Final score should show improvement'\n"
        "assert summary['promotions'] >= 1, 'Should have promoted generations'\n"
        "telemetry = rsi.get_telemetry(session)\n"
        "assert telemetry['generation'] == 3, 'Telemetry generation mismatch'\n"
        "assert telemetry['best_score'] > 0.70, 'Telemetry best_score should be positive'\n"
        "assert len(telemetry['history']) == 3, 'Telemetry should have 3 history records'\n"
        "assert telemetry['history'][0]['generation'] == 1, 'First history record generation mismatch'\n"
        "assert telemetry['history'][2]['generation'] == 3, 'Third history record generation mismatch'\n";

    CHECK_OK(interpret(runScript), "Full RSI run & telemetry test failed!");
    printf("  [PASS] Full RSI Loop Progression & Telemetry Records Verified\n");

    // -------------------------------------------------------------------------
    // Test 6: 100% Empirical Trajectory Step & JSON Dataset Export
    // -------------------------------------------------------------------------
    const char* empiricalScript =
        "import rsi\n"
        "session = rsi.create_session({'baseline_score': 0.50, 'regression_tolerance': 0.05})\n"
        "tasks = [{'prompt': 'P1', 'target': 'T1'}, {'prompt': 'P2', 'target': 'T2'}]\n"
        "real_trajectories = [\n"
        "    {'prompt': 'P1', 'solution': 'T1', 'score': 1.0, 'verified': True},\n"
        "    {'prompt': 'P2', 'solution': 'T2', 'score': 0.8, 'verified': True}\n"
        "]\n"
        "step_res = rsi.step(session, tasks, real_trajectories)\n"
        "assert step_res['promoted'] == True, 'Empirical step with high score should be promoted'\n"
        "assert step_res['score'] == 0.9, 'Empirical candidate score should be exactly mean (1.0+0.8)/2 = 0.9'\n"
        "assert step_res['curated_count'] == 2, 'Both genuine trajectories should be curated'\n"
        "curated = rsi.curate_dataset(real_trajectories, 0.70)\n"
        "exported_count = rsi.export_dataset(curated, 'build/test_curated_dataset.json')\n"
        "assert exported_count == 2, 'Should export 2 curated samples'\n"
        "assert rsi.train_lora != None, 'rsi.train_lora function must be exposed'\n"
        "assert rsi.retrain_model != None, 'rsi.retrain_model function must be exposed'\n";

    CHECK_OK(interpret(empiricalScript), "Empirical trajectory step and export test failed!");
    printf("  [PASS] 100%% Empirical Trajectory Step & JSON Dataset Export Verified\n");

    freeVM();
    printf("All AI Recursive Self-Improvement (RSI) Framework tests PASSED successfully!\n");
}
