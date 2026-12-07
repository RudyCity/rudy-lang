#ifdef NDEBUG
#error "rudy_test must never be built with NDEBUG: assert() is the test oracle"
#endif

#include "rudy/common.h"
#ifdef _WIN32
#include <direct.h>   /* _mkdir */
#else
#include <sys/stat.h> /* mkdir */
#endif
#include "rudy/tooling/cli.h"
#include "rudy/frontend/compiler.h"
#include "rudy/tooling/format.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/runtime/jit.h"
#include "rudy/core/object.h"
#include "rudy/tooling/repl.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdbool.h>
#ifdef _WIN32
#include <io.h>
#include <direct.h>
#else
#include <unistd.h>
#endif

typedef struct {
    const char* name;
    void (*fn)(void);
} TestCase;

static const TestCase testCases[] = {
    {"testEvalExecSuite", testEvalExecSuite},
    {"testBytesByteArraySuite", testBytesByteArraySuite},
    {"testBytesMethodsSuite", testBytesMethodsSuite},
    {"testBacklogParitySuite", testBacklogParitySuite},
    {"testPythonParityRound2Suite", testPythonParityRound2Suite},
    {"testComplexSuite", testComplexSuite},
    {"testBasic", testBasic},
    {"testIsNotAndNotIn", testIsNotAndNotIn},
    {"testPythonPortingBugFixes", testPythonPortingBugFixes},
    {"testChainedComparisons", testChainedComparisons},
    {"testFunctionsAndRecursion", testFunctionsAndRecursion},
    {"testListsAndDicts", testListsAndDicts},
    {"testForLoop", testForLoop},
    {"testOOP", testOOP},
    {"testFStringsAndComprehensions", testFStringsAndComprehensions},
    {"testExceptions", testExceptions},
    {"testStandardModules", testStandardModules},
    {"testTensorEngine", testTensorEngine},
    {"testGenerators", testGenerators},
    {"testPatternMatching", testPatternMatching},
    {"testFromImport", testFromImport},
    {"testBytecodeSerialization", testBytecodeSerialization},
    {"testContextManagersWith", testContextManagersWith},
    {"testLambdasAndDecorators", testLambdasAndDecorators},
    {"testRandomAndHashlib", testRandomAndHashlib},
    {"testMultiAssignment", testMultiAssignment},
    {"testSqliteDatabase", testSqliteDatabase},
    {"testRegexEngine", testRegexEngine},
    {"testBase64AndCsv", testBase64AndCsv},
    {"testMultithreading", testMultithreading},
    {"testJitAndSuperInstructions", testJitAndSuperInstructions},
    {"testJitPageLeak", testJitPageLeak},
    {"testJitAcrossVmLifetimes", testJitAcrossVmLifetimes},
    {"testGpuAcceleration", testGpuAcceleration},
    {"testGenerationalGc", testGenerationalGc},
    {"testGcWriteBarrier", testGcWriteBarrier},
    {"testPropertyWriteBarrier", testPropertyWriteBarrier},
    {"testDictWriteBarrier", testDictWriteBarrier},
    {"testListIndexWriteBarrier", testListIndexWriteBarrier},
    {"testClosedUpvalueWriteBarrier", testClosedUpvalueWriteBarrier},
    {"testRememberedSetReset", testRememberedSetReset},
    {"testFreadShortRead", testFreadShortRead},
    {"testGcGenerationalOldKeepsYoung", testGcGenerationalOldKeepsYoung},
    {"testAsyncIoAndActorModel", testAsyncIoAndActorModel},
    {"testV724Hardening", testV724Hardening},
    {"testStandaloneBundler", testStandaloneBundler},
    {"testFormat", testFormat},
    {"testActorPoolAndChannel", testActorPoolAndChannel},
    {"testCompactRecords", testCompactRecords},
    {"testTypeAnnotations", testTypeAnnotations},
    {"testSafeNavigationAndCoalescing", testSafeNavigationAndCoalescing},
    {"testPipelineOperator", testPipelineOperator},
    {"testNativeEnums", testNativeEnums},
    {"testSupervisorAndRingBuffer", testSupervisorAndRingBuffer},
    {"testDataFrameModule", testDataFrameModule},
    {"testJsEngineAndJsx", testJsEngineAndJsx},
    {"testFlutterBridge", testFlutterBridge},
    {"testReactNativeBridge", testReactNativeBridge},
    {"testHttpServerSubsystem", testHttpServerSubsystem},
    {"testProtobufAndGrpcSubsystem", testProtobufAndGrpcSubsystem},
    {"testVectorDbSubsystem", testVectorDbSubsystem},
    {"testOnnxEngineSubsystem", testOnnxEngineSubsystem},
    {"testHermesAndHotReloadSubsystem", testHermesAndHotReloadSubsystem},
    {"testPolyglotExecution", testPolyglotExecution},
    {"testJsSsrAndRenderToString", testJsSsrAndRenderToString},
    {"testWebSocketServer", testWebSocketServer},
    {"testWebSocketRoutingAndDbTransactionSuite", testWebSocketRoutingAndDbTransactionSuite},
    {"testNativeGuiWindow", testNativeGuiWindow},
    {"testPkgScaffolding", testPkgScaffolding},
    {"testFullstackIntegration", testFullstackIntegration},
    {"testNativeAsyncDefAndAwait", testNativeAsyncDefAndAwait},
    {"testAsyncCoroutineChaining", testAsyncCoroutineChaining},
    {"testMonomorphicInlineCaching", testMonomorphicInlineCaching},
    {"testNurseryArenaBumpAllocator", testNurseryArenaBumpAllocator},
    {"testDeepPerformanceIntegration", testDeepPerformanceIntegration},
    {"testSimdVectorEngine", testSimdVectorEngine},
    {"testCryptoModule", testCryptoModule},
    {"testJwtEncodeDecode", testJwtEncodeDecode},
    {"testInteractiveGuiMethods", testInteractiveGuiMethods},
    {"testPolymorphicInlineCache", testPolymorphicInlineCache},
    {"testServerMicroframework", testServerMicroframework},
    {"testKvStore", testKvStore},
    {"testExtendedCryptoSuite", testExtendedCryptoSuite},
    {"testBenchmarkingHarness", testBenchmarkingHarness},
    {"testEnterpriseIntegration", testEnterpriseIntegration},
    {"testNativeSetDataStructure", testNativeSetDataStructure},
    {"testSubprocessModule", testSubprocessModule},
    {"testZlibCompression", testZlibCompression},
    {"testPathlibModule", testPathlibModule},
    {"testTypeScriptAndNodeShims", testTypeScriptAndNodeShims},
    {"testUrlParsingModule", testUrlParsingModule},
    {"testUrlQueryEncodingDecoding", testUrlQueryEncodingDecoding},
    {"testDecimalFinancialMath", testDecimalFinancialMath},
    {"testFifoQueueDataStructure", testFifoQueueDataStructure},
    {"testLifoQueueDataStructure", testLifoQueueDataStructure},
    {"testLoggingModule", testLoggingModule},
    {"testPlatformModule", testPlatformModule},
    {"testBisectModule", testBisectModule},
    {"testTempfileModule", testTempfileModule},
    {"testIntrospectionBuiltins", testIntrospectionBuiltins},
    {"testGlobModule", testGlobModule},
    {"testHttpMethodsAndClient", testHttpMethodsAndClient},
    {"testSecretsModule", testSecretsModule},
    {"testZipfileModule", testZipfileModule},
    {"testDifflibModule", testDifflibModule},
    {"testSocketServerModule", testSocketServerModule},
    {"testCalendarModule", testCalendarModule},
    {"testInPlaceSliceMutation", testInPlaceSliceMutation},
    {"testLspServerProtocol", testLspServerProtocol},
    {"testStaticTypeChecker", testStaticTypeChecker},
    {"testNanBoxingAndLosAllocation", testNanBoxingAndLosAllocation},
    {"testFnmatchModule", testFnmatchModule},
    {"testStatisticsModule", testStatisticsModule},
    {"testColorsysModule", testColorsysModule},
    {"testTarfileModule", testTarfileModule},
    {"testGraphlibModule", testGraphlibModule},
    {"testHeapqModule", testHeapqModule},
    {"testIpAddressModule", testIpAddressModule},
    {"testBz2AndLzmaModules", testBz2AndLzmaModules},
    {"testDataclassesModule", testDataclassesModule},
    {"testTypingModule", testTypingModule},
    {"testItertoolsPermutationsAndCombinations", testItertoolsPermutationsAndCombinations},
    {"testItertoolsAccumulateAndChain", testItertoolsAccumulateAndChain},
    {"testCollectionsCounter", testCollectionsCounter},
    {"testMathGcdAndLcm", testMathGcdAndLcm},
    {"testMathFactorialAndCombinatorics", testMathFactorialAndCombinatorics},
    {"testTomlCodec", testTomlCodec},
    {"testYamlCodec", testYamlCodec},
    {"testMsgpackCodec", testMsgpackCodec},
    {"testShlexModule", testShlexModule},
    {"testMimetypesAndCookies", testMimetypesAndCookies},
    {"testAuditRemediation", testAuditRemediation},
    {"testV8EngineInitAndEval", testV8EngineInitAndEval},
    {"testV8ValueBridge", testV8ValueBridge},
    {"testV8FunctionCalling", testV8FunctionCalling},
    {"testNodeProcessConsoleBuffer", testNodeProcessConsoleBuffer},
    {"testNodeFsAndPath", testNodeFsAndPath},
    {"testNodeEventsAndStream", testNodeEventsAndStream},
    {"testNodeHttpNetAndDns", testNodeHttpNetAndDns},
    {"testNodeCrypto", testNodeCrypto},
    {"testCommonJsModuleLoader", testCommonJsModuleLoader},
    {"testPkgManagerExtended", testPkgManagerExtended},
    {"testQuickJSEvalAndIntrinsics", testQuickJSEvalAndIntrinsics},
    {"testQuickJSFunctionAndInterop", testQuickJSFunctionAndInterop},
    {"testQuickJSNodeGlobalsAndRequire", testQuickJSNodeGlobalsAndRequire},
    {"testQuickJSPolyglotCallbacksAndJson", testQuickJSPolyglotCallbacksAndJson},
    {"testQuickJSIsolatedRuntimeAndNodeModules", testQuickJSIsolatedRuntimeAndNodeModules},
    {"testAsyncJsPromiseBridge", testAsyncJsPromiseBridge},
    {"testBunBridgeIntegration", testBunBridgeIntegration},
    {"testWasmEngineAndModule", testWasmEngineAndModule},
    {"testOrmAndQueryBuilder", testOrmAndQueryBuilder},
    {"testAutogradAndNeuralNetwork", testAutogradAndNeuralNetwork},
    {"testGGUFInferenceEngine", testGGUFInferenceEngine},
    {"testMobileCBridgeAndEmbedding", testMobileCBridgeAndEmbedding},
    {"testWebGPUComputeEngine", testWebGPUComputeEngine},
    {"testPyTorchEcosystem", testPyTorchEcosystem},
    {"testQwenLoRAIntegration", testQwenLoRAIntegration},
    {"testLargeScale100kDataset", testLargeScale100kDataset},
    {"testQwenMultiTaskInferenceBenchmark", testQwenMultiTaskInferenceBenchmark},
    {"testPolyglotLanguageSuite", testPolyglotLanguageSuite},
    {"testExpandedPolyglotSuite", testExpandedPolyglotSuite},
    {"testPolyglotMultiLanguageBenchmark", testPolyglotMultiLanguageBenchmark},
    {"testPythonCliFlags", testPythonCliFlags},
    {"testDatabaseSuite", testDatabaseSuite},
    {"testLlmAndRagSuite", testLlmAndRagSuite},
    {"testMustHaveEcosystemSuite", testMustHaveEcosystemSuite},
    {"testWasmCompilerAndPlayground", testWasmCompilerAndPlayground},
    {"testJitOptimizerAndSIMD", testJitOptimizerAndSIMD},
    {"testPackageManagerAndPubGrub", testPackageManagerAndPubGrub},
    {"testAsyncWebFrameworkAndORM", testAsyncWebFrameworkAndORM},
    {"testMobileToolchainSuite", testMobileToolchainSuite},
    {"testEnterpriseTelemetryAndPrometheus", testEnterpriseTelemetryAndPrometheus},
    {"testEnterpriseSecurityAndJWT", testEnterpriseSecurityAndJWT},
    {"testEnterpriseMessageQueueAndDLQ", testEnterpriseMessageQueueAndDLQ},
    {"testEnterpriseResilienceAndCircuitBreaker", testEnterpriseResilienceAndCircuitBreaker},
    {"testEnterpriseCacheAndRedlock", testEnterpriseCacheAndRedlock},
    {"testAdvancedWebFrameworkSuite", testAdvancedWebFrameworkSuite},
    {"testHonoExpressParitySuite", testHonoExpressParitySuite},
    {"testLlamaCppIntegration", testLlamaCppIntegration},
    {"testPythonSyntaxParity", testPythonSyntaxParity},
    {"testPythonAdvancedFeatures", testPythonAdvancedFeatures},
    {"testAiSkillsCliSuite", testAiSkillsCliSuite},
    {"testDoctorDiagnostics", testDoctorDiagnostics},
    {"testIsinstanceNestedLists", testIsinstanceNestedLists},
    {"testPythonBlockersSuite", testPythonBlockersSuite},
    {"testEnterpriseWebGuardsSuite", testEnterpriseWebGuardsSuite},
    {"testWebBackendSuite", testWebBackendSuite},
    {"testSuperagentBlockersRemediationSuite", testSuperagentBlockersRemediationSuite},
    {"testSyntaxFundamentalsAndStdlibExtSuite", testSyntaxFundamentalsAndStdlibExtSuite},
    {"testTraceJitSuite", testTraceJitSuite},
    {"testOopProtocolsAndDxSuite", testOopProtocolsAndDxSuite},
    {"testKwargsAndLargeParamClassSuite", testKwargsAndLargeParamClassSuite},
    {"testAiErrorDiagnosticsSuite", testAiErrorDiagnosticsSuite},
    {"testUnittestAndCliRunnerSuite", testUnittestAndCliRunnerSuite},
    {"testModernErrorHandlingSuite", testModernErrorHandlingSuite},
    {"testAiTrainingAndHardwareSuite", testAiTrainingAndHardwareSuite},
    {"testModelExportAndInferenceSuite", testModelExportAndInferenceSuite},
    {"testAdvancedAiArchitecturesSuite", testAdvancedAiArchitecturesSuite},
    {"testFrontierAiArchitecturesSuite", testFrontierAiArchitecturesSuite},
    {"testAiProductionSuite", testAiProductionSuite},
    {"testReactEngineAndAiExportSuite", testReactEngineAndAiExportSuite},
    {"testFullstackReactCompleteSuite", testFullstackReactCompleteSuite},
    {"testFullstackReactAdvancedSuite", testFullstackReactAdvancedSuite},
    {"testFullstackReactExtremeSuite", testFullstackReactExtremeSuite},
    {"testFullstackReactUltimateSuite", testFullstackReactUltimateSuite},
    {"testAiAutohealFrameworkSuite", testAiAutohealFrameworkSuite},
    {"testAiE2eSemanticSuite", testAiE2eSemanticSuite},
    {"testNeuralAssemblySuite", testNeuralAssemblySuite},
    {"testLoraResidualAndQ3BlockSuite", testLoraResidualAndQ3BlockSuite},
    {"testDistillRetrainSuite", testDistillRetrainSuite},
    {"testAiBpeMergesSuite", testAiBpeMergesSuite},
    {"testCudaNeuralAutogradSuite", testCudaNeuralAutogradSuite},
    {"testDeepSeekNativeArchSuite", testDeepSeekNativeArchSuite},
    {"testLanguageCoreFeaturesSuite", testLanguageCoreFeaturesSuite},
    {"testIterableBuiltinsSuite", testIterableBuiltinsSuite},
    {"testLanguageProtocolsAndItertoolsSuite", testLanguageProtocolsAndItertoolsSuite},
    {"testCliInitRuntimeSuite", testCliInitRuntimeSuite},
    {"testRealPythonLibrarySyntaxSuite", testRealPythonLibrarySyntaxSuite},
    {"testAiTopicIndexSuite", testAiTopicIndexSuite},
    {"testAiRmdlMmapSuite", testAiRmdlMmapSuite},
    {"testRmdlNoExecSuite", testRmdlNoExecSuite}, /* P4-3 (Task 38) */
    {"testAiRsiFrameworkSuite", testAiRsiFrameworkSuite},
    {"testDendriticArchSuite", testDendriticArchSuite},
    {"testDendriticEcosystemSuite", testDendriticEcosystemSuite},
    {"testGgufDendriticSuite", testGgufDendriticSuite},
    {"testModelCompressionSuite", testModelCompressionSuite},
    {"testPkgRegistrySuite", testPkgRegistrySuite},
    {"testVmRegistryLifecycleSuite", testVmRegistryLifecycleSuite},
    {"testNativeInferenceSuite", testNativeInferenceSuite},
    {"testNativeLFM3Suite", testNativeLFM3Suite},
    {"testNativeLFM3TokenizerSuite", testNativeLFM3TokenizerSuite},
    {"testNativeLFM3ShortConvSuite", testNativeLFM3ShortConvSuite},
    {"testNativeLFM3ForwardSuite", testNativeLFM3ForwardSuite},
    {"testNativeLFM3SamplingSuite", testNativeLFM3SamplingSuite},
    {"testNativeLFM3GenerateSuite", testNativeLFM3GenerateSuite},
    {"testNativeLFM3ChatSuite", testNativeLFM3ChatSuite},
    {"testNativeLFM3OfficialTraceSuite", testNativeLFM3OfficialTraceSuite},
    {"testSecurityP0SafeArith", testSecurityP0SafeArith},
    {"testSecurityP0ServingPrompt", testSecurityP0ServingPrompt},
    {"testSecurityP0DynamicLoading", testSecurityP0DynamicLoading},
    {"testSecurityP0TempFiles", testSecurityP0TempFiles},
    {"testVersionSync", testVersionSync},
};

#define TEST_COUNT ((int)(sizeof(testCases) / sizeof(testCases[0])))

typedef struct {
    int index;
    const char* name;
    double ms;
    bool passed;
} SuiteRecord;

static void printUsage(void) {
    printf("Usage: rudy_test [options] [range or pattern]\n\n");
    printf("Options:\n");
    printf("  --list, -l           List all registered test suites and exit\n");
    printf("  --filter=<pattern>   Run suites whose names match pattern\n");
    printf("  --json[=<file>]      Export test execution results to JSON\n");
    printf("  --junit=<file>       Export test execution results to JUnit XML\n");
    printf("  -h, --help           Show this help message\n\n");
    printf("Positional:\n");
    printf("  <start> <end>        Run test suites by 1-based index range\n");
    printf("  <name or index>      Run specific suite by name substring or index\n");
}

/* Tests reference repo-relative paths such as examples/ and build/,
 * so make the suite independent of the directory it was launched from
 * by walking up to the repository root (marked by include/rudy/common.h). */
static void ensureRepoRoot(void) {
    const char* candidates[] = {
        ".", "..", "../..", "../../..", "../../../..", "../../../../..", NULL
    };
    char marker[1024];
    for (int i = 0; candidates[i] != NULL; i++) {
        snprintf(marker, sizeof(marker), "%s/include/rudy/common.h", candidates[i]);
        FILE* f = fopen(marker, "r");
        if (f != NULL) {
            fclose(f);
#ifdef _WIN32
            if (_chdir(candidates[i]) != 0) continue;   /* keep looking for the root */
#else
            if (chdir(candidates[i]) != 0) continue;
#endif
            /* Tests write artifacts into build/ (torch.save, model exports, dashboards).
             * Sanitizer CI jobs build into build-asan/ or build-coverage/, so plain build/
             * may not exist yet - create it so artifact saves never fail on dir absence. */
#ifdef _WIN32
            (void)_mkdir("build");
#else
            (void)mkdir("build", 0777);
#endif
            return;
        }
    }
}

int main(int argc, char* argv[]) {
    setvbuf(stdout, NULL, _IONBF, 0);
    ensureRepoRoot();

    // 1. Check for --list or -l
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--list") == 0 || strcmp(argv[i], "-l") == 0) {
            printf("Registered Rudy Test Suites (%d total, Rudy v%s):\n", TEST_COUNT, RUDY_VERSION);
            for (int j = 0; j < TEST_COUNT; j++) {
                printf("  [%3d] %s\n", j + 1, testCases[j].name);
            }
            return 0;
        }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printUsage();
            return 0;
        }
    }

    printf("=== RUDY LANG v%s TEST SUITE (%d Suites Registered) ===\n\n", RUDY_VERSION, TEST_COUNT);

    const char* filter = NULL;
    const char* jsonFile = NULL;
    const char* junitFile = NULL;
    bool jsonStdout = false;
    int rangeStart = -1;
    int rangeEnd = -1;
    const char* singleQuery = NULL;

    for (int i = 1; i < argc; i++) {
        const char* arg = argv[i];
        if (strncmp(arg, "--filter=", 9) == 0) {
            filter = arg + 9;
        } else if (strcmp(arg, "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (strncmp(arg, "--json=", 7) == 0) {
            jsonFile = arg + 7;
        } else if (strcmp(arg, "--json") == 0) {
            jsonStdout = true;
        } else if (strncmp(arg, "--junit=", 8) == 0) {
            junitFile = arg + 8;
        } else if (arg[0] != '-') {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                char* ep1 = NULL;
                char* ep2 = NULL;
                long s = strtol(arg, &ep1, 10);
                long e = strtol(argv[i + 1], &ep2, 10);
                if (*ep1 == '\0' && *ep2 == '\0' && s >= 1 && e >= s) {
                    rangeStart = (int)(s - 1);
                    rangeEnd = (int)e;
                    i++;
                    continue;
                }
            }
            if (singleQuery == NULL) {
                singleQuery = arg;
            }
        }
    }

    // Determine suites to run
    int suiteIndices[TEST_COUNT];
    int runCount = 0;

    if (rangeStart >= 0 && rangeEnd >= 0) {
        if (rangeStart >= TEST_COUNT) rangeStart = TEST_COUNT - 1;
        if (rangeEnd > TEST_COUNT) rangeEnd = TEST_COUNT;
        for (int j = rangeStart; j < rangeEnd; j++) {
            suiteIndices[runCount++] = j;
        }
    } else if (filter != NULL) {
        for (int j = 0; j < TEST_COUNT; j++) {
            if (strstr(testCases[j].name, filter) != NULL) {
                suiteIndices[runCount++] = j;
            }
        }
        if (runCount == 0) {
            fprintf(stderr, "No test suites match filter: %s\n", filter);
            return 1;
        }
    } else if (singleQuery != NULL) {
        char* ep = NULL;
        long idx = strtol(singleQuery, &ep, 10);
        int targetIdx = -1;
        if (*ep == '\0' && idx >= 1 && idx <= TEST_COUNT) {
            targetIdx = (int)(idx - 1);
        } else {
            for (int j = 0; j < TEST_COUNT; j++) {
                if (strstr(testCases[j].name, singleQuery) != NULL) {
                    targetIdx = j;
                    break;
                }
            }
        }
        if (targetIdx < 0) {
            fprintf(stderr, "Unknown test suite query: %s\n", singleQuery);
            return 1;
        }
        suiteIndices[runCount++] = targetIdx;
    } else {
        // Run all suites
        for (int j = 0; j < TEST_COUNT; j++) {
            suiteIndices[runCount++] = j;
        }
    }

    SuiteRecord records[TEST_COUNT];
    clock_t totalT0 = clock();

    printf("Executing %d test suites...\n\n", runCount);
    for (int k = 0; k < runCount; k++) {
        int idx = suiteIndices[k];
        printf(">>> [%d/%d] RUNNING %s...\n", k + 1, runCount, testCases[idx].name);
        fflush(stdout);

        clock_t t0 = clock();
        testCases[idx].fn();
        clock_t t1 = clock();
        double ms = (double)(t1 - t0) * 1000.0 / CLOCKS_PER_SEC;

        records[k].index = idx + 1;
        records[k].name = testCases[idx].name;
        records[k].ms = ms;
        records[k].passed = true;

        printf("<<< [%d/%d] PASSED %s (%.1f ms)\n\n", k + 1, runCount, testCases[idx].name, ms);
        fflush(stdout);
    }

    clock_t totalT1 = clock();
    double totalSec = (double)(totalT1 - totalT0) / CLOCKS_PER_SEC;

    // Structured Summary
    printf("======================================================================\n");
    printf("RUDY TEST SUITE EXECUTION SUMMARY (v%s)\n", RUDY_VERSION);
    printf("======================================================================\n");
    printf("  Registered Suites : %d\n", TEST_COUNT);
    printf("  Executed Suites   : %d\n", runCount);
    printf("  Passed Suites     : %d\n", runCount);
    printf("  Failed Suites     : 0\n");
    printf("  Total Duration    : %.2f seconds\n", totalSec);
    printf("  Overall Result    : ALL %d TEST SUITES PASSED SUCCESSFULLY (100%% OK)\n", runCount);
    printf("======================================================================\n");

    // Output JSON if requested
    if (jsonStdout || jsonFile != NULL) {
        FILE* out = jsonFile ? fopen(jsonFile, "w") : stdout;
        if (out != NULL) {
            fprintf(out, "{\n");
            fprintf(out, "  \"version\": \"%s\",\n", RUDY_VERSION);
            fprintf(out, "  \"total_registered\": %d,\n", TEST_COUNT);
            fprintf(out, "  \"executed\": %d,\n", runCount);
            fprintf(out, "  \"passed\": %d,\n", runCount);
            fprintf(out, "  \"failed\": 0,\n");
            fprintf(out, "  \"duration_sec\": %.3f,\n", totalSec);
            fprintf(out, "  \"suites\": [\n");
            for (int k = 0; k < runCount; k++) {
                fprintf(out, "    {\"index\": %d, \"name\": \"%s\", \"duration_ms\": %.2f, \"status\": \"PASSED\"}%s\n",
                        records[k].index, records[k].name, records[k].ms, (k + 1 < runCount ? "," : ""));
            }
            fprintf(out, "  ]\n");
            fprintf(out, "}\n");
            if (jsonFile) fclose(out);
        }
    }

    // Output JUnit XML if requested
    if (junitFile != NULL) {
        FILE* jf = fopen(junitFile, "w");
        if (jf != NULL) {
            fprintf(jf, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
            fprintf(jf, "<testsuites name=\"RudyTestSuite\" tests=\"%d\" failures=\"0\" time=\"%.3f\">\n", runCount, totalSec);
            fprintf(jf, "  <testsuite name=\"RudyCore\" tests=\"%d\" failures=\"0\" time=\"%.3f\">\n", runCount, totalSec);
            for (int k = 0; k < runCount; k++) {
                fprintf(jf, "    <testcase name=\"%s\" classname=\"RudySuite\" time=\"%.3f\"/>\n",
                        records[k].name, records[k].ms / 1000.0);
            }
            fprintf(jf, "  </testsuite>\n");
            fprintf(jf, "</testsuites>\n");
            fclose(jf);
        }
    }

    return 0;
}

/* KI-27 (T25): CPython runtime caches (interned strings, module dicts)
 * are immortal by design; when the python bridge loads libpython, LSan
 * reports them as leaks and drowns rudy-side findings. Suppress the
 * libpython module so real leaks stay visible. No-op without ASan. */
#if defined(__SANITIZE_ADDRESS__)
#define RUDY_T25_LSAN 1
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RUDY_T25_LSAN 1
#endif
#endif
#ifdef RUDY_T25_LSAN
const char* __lsan_default_suppressions(void) {
    return "leak:libpython3\n";
}
#endif
