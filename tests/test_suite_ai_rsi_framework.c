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

    // -------------------------------------------------------------------------
    // Test 7: Direct Preference Optimization (DPO) Dataset & Training
    // -------------------------------------------------------------------------
    const char* dpoScript =
        "import rsi\n"
        "trajectories = [\n"
        "    {'prompt': 'Solve X', 'solution': 'Sol_Correct', 'score': 1.0, 'verified': True},\n"
        "    {'prompt': 'Solve X', 'solution': 'Sol_Wrong', 'score': 0.2, 'verified': False},\n"
        "    {'prompt': 'Code Y', 'solution': 'Sol_Good', 'score': 0.9, 'verified': True},\n"
        "    {'prompt': 'Code Y', 'solution': 'Sol_Bad', 'score': 0.1, 'verified': False},\n"
        "]\n"
        "pref_pairs = rsi.curate_preference_dataset(trajectories, 0.20)\n"
        "assert len(pref_pairs) == 2, 'Should curate 2 preference pairs'\n"
        "assert pref_pairs[0]['chosen'] == 'Sol_Correct', 'Chosen mismatch'\n"
        "assert pref_pairs[0]['rejected'] == 'Sol_Wrong', 'Rejected mismatch'\n"
        "assert pref_pairs[0]['margin'] >= 0.7, 'Margin mismatch'\n"
        "exported_pref = rsi.export_preference_dataset(pref_pairs, 'build/test_pref_dataset.json')\n"
        "assert exported_pref == 2, 'Should export 2 preference pairs'\n"
        "dpo_res = rsi.train_dpo('test_base.rmdl', 'build/test_dpo.lora', {'dataset': 'build/test_pref_dataset.json', 'epochs': 2, 'rank': 4, 'beta': 0.1})\n"
        "assert dpo_res['success'] == True, 'DPO training should succeed'\n"
        "assert dpo_res['method'] == 'DPO', 'DPO method mismatch'\n"
        "assert dpo_res['epochs'] == 2, 'DPO epochs mismatch'\n";

    CHECK_OK(interpret(dpoScript), "DPO curation and training test failed!");
    printf("  [PASS] DPO Preference Harvesting, Export & Alignment Training Verified\n");

    // -------------------------------------------------------------------------
    // Test 8: Anti-Catastrophic Forgetting Anchor Benchmark Guard
    // -------------------------------------------------------------------------
    const char* anchorScript =
        "import rsi\n"
        "session = rsi.create_session({'generations': 2, 'baseline_score': 0.60, 'anchor_tolerance': 0.05})\n"
        "tasks = [{'prompt': 'T1', 'target': 'A1'}]\n"
        "trajectories = [{'prompt': 'T1', 'solution': 'A1', 'score': 0.95, 'verified': True}]\n"
        "# Case A: Stable anchor tasks -> PROMOTED\n"
        "stable_anchors = [{'score': 0.90}, {'score': 0.85}]\n"
        "step_ok = rsi.step(session, tasks, trajectories, stable_anchors)\n"
        "assert step_ok['promoted'] == True, 'Step with stable anchors should promote'\n"
        "# Case B: Degraded anchor tasks -> ROLLBACK_FORGETTING\n"
        "degraded_anchors = [{'score': 0.20}, {'score': 0.30}]\n"
        "step_fail = rsi.step(session, tasks, trajectories, degraded_anchors)\n"
        "assert step_fail['promoted'] == False, 'Step with degraded anchors must rollback'\n"
        "assert 'FORGETTING' in step_fail['action'], 'Action must indicate forgetting rollback'\n";

    CHECK_OK(interpret(anchorScript), "Anti-Catastrophic Forgetting Guard test failed!");
    printf("  [PASS] Anti-Catastrophic Forgetting Anchor Benchmark Guard Verified\n");

    // -------------------------------------------------------------------------
    // Test 9: Direct LoRA Model Fusion & Merge (rsi.merge_lora)
    // -------------------------------------------------------------------------
    const char* mergeScript =
        "import rsi\n"
        "import torch\n"
        "toy = {'layers.0.attention.wq': torch.randn([32, 32]), 'layers.0.attention.wo': torch.randn([32, 32])}\n"
        "torch.save_model(toy, 'build/test_merge_base.rmdl')\n"
        "merge_res = rsi.merge_lora('build/test_merge_base.rmdl', 'build/test_dpo.lora', 'build/test_merged.rmdl', {'precision': 'q4_0', 'scaling': 1.0})\n"
        "assert merge_res['success'] == True, 'LoRA merge must succeed'\n"
        "assert merge_res['output_path'] == 'build/test_merged.rmdl', 'Output path mismatch'\n";

    CHECK_OK(interpret(mergeScript), "Direct LoRA Model Merge test failed!");
    printf("  [PASS] Direct LoRA Model Fusion & Merge Verified\n");

    // -------------------------------------------------------------------------
    // Test 10: Interactive HTML & SVG Dashboard Export (rsi.export_dashboard)
    // -------------------------------------------------------------------------
    const char* dashScript =
        "import rsi\n"
        "session = rsi.create_session({'generations': 2, 'baseline_score': 0.60})\n"
        "tasks = [{'prompt': 'Task 1', 'target': 'T1'}]\n"
        "rsi.step(session, tasks)\n"
        "dash_ok = rsi.export_dashboard(session, 'build/test_rsi_dashboard.html')\n"
        "assert dash_ok == True, 'Dashboard export must succeed'\n";

    CHECK_OK(interpret(dashScript), "Dashboard export test failed!");
    printf("  [PASS] Interactive HTML & SVG Telemetry Dashboard Export Verified\n");

    freeVM();
    printf("All AI Recursive Self-Improvement (RSI) Framework tests PASSED successfully!\n");
}
