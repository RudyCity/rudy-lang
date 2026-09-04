#include "rudy/common.h"
#include "rudy/cli.h"
#include "rudy/compiler.h"
#include "rudy/format.h"
#include "rudy/memory.h"
#include "rudy/vm.h"
#include "rudy/jit.h"
#include "rudy/object.h"
#include "rudy/repl.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#endif

typedef struct {
    const char* name;
    void (*fn)(void);
} TestCase;

static const TestCase testCases[] = {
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
    {"testSuperagentBlockersRemediationSuite", testSuperagentBlockersRemediationSuite},
    {"testSyntaxFundamentalsAndStdlibExtSuite", testSyntaxFundamentalsAndStdlibExtSuite},
    {"testOopProtocolsAndDxSuite", testOopProtocolsAndDxSuite},
    {"testKwargsAndLargeParamClassSuite", testKwargsAndLargeParamClassSuite},
    {"testAiErrorDiagnosticsSuite", testAiErrorDiagnosticsSuite},
    {"testVersionSync", testVersionSync},
};

#define TEST_COUNT ((int)(sizeof(testCases) / sizeof(testCases[0])))

int main(int argc, char* argv[]) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== RUDY LANG v%s TEST SUITE (%d Suites Registered) ===\n\n", RUDY_VERSION, TEST_COUNT);

    if (argc == 1) {
        printf("Executing all %d suites...\n\n", TEST_COUNT);
        for (int i = 0; i < TEST_COUNT; i++) {
            printf(">>> [%d/%d] RUNNING %s...\n", i + 1, TEST_COUNT, testCases[i].name);
            fflush(stdout);
            testCases[i].fn();
            printf("<<< [%d/%d] PASSED %s\n\n", i + 1, TEST_COUNT, testCases[i].name);
            fflush(stdout);
        }
        printf("ALL %d TEST SUITES PASSED SUCCESSFULLY!\n", TEST_COUNT);
        return 0;
    }

    // Check if 2 numeric args specifying a range: <start> <end>
    if (argc == 3) {
        char* ep1 = NULL;
        char* ep2 = NULL;
        long s = strtol(argv[1], &ep1, 10);
        long e = strtol(argv[2], &ep2, 10);
        if (*ep1 == '\0' && *ep2 == '\0' && s >= 1 && e >= s) {
            int start = (int)(s - 1);
            int end = (int)e;
            if (start >= TEST_COUNT) start = TEST_COUNT - 1;
            if (end > TEST_COUNT) end = TEST_COUNT;
            printf("Executing suites %d to %d (of %d)...\n\n", start + 1, end, TEST_COUNT);
            for (int i = start; i < end; i++) {
                printf(">>> [%d/%d] RUNNING %s...\n", i + 1, TEST_COUNT, testCases[i].name);
                fflush(stdout);
                testCases[i].fn();
                printf("<<< [%d/%d] PASSED %s\n\n", i + 1, TEST_COUNT, testCases[i].name);
                fflush(stdout);
            }
            printf("ALL %d SELECTED TEST SUITES PASSED SUCCESSFULLY!\n", end - start);
            return 0;
        }
    }

    // Otherwise run each arg in sequence
    int passed = 0;
    for (int a = 1; a < argc; a++) {
        char* ep = NULL;
        long idx = strtol(argv[a], &ep, 10);
        int targetIdx = -1;
        if (*ep == '\0' && idx >= 1 && idx <= TEST_COUNT) {
            targetIdx = (int)(idx - 1);
        } else {
            for (int i = 0; i < TEST_COUNT; i++) {
                if (strstr(testCases[i].name, argv[a]) != NULL) {
                    targetIdx = i;
                    break;
                }
            }
        }

        if (targetIdx < 0) {
            fprintf(stderr, "Unknown test suite query: %s\n", argv[a]);
            return 1;
        }

        printf(">>> [%d/%d] RUNNING %s...\n", targetIdx + 1, TEST_COUNT, testCases[targetIdx].name);
        fflush(stdout);
        testCases[targetIdx].fn();
        printf("<<< [%d/%d] PASSED %s\n\n", targetIdx + 1, TEST_COUNT, testCases[targetIdx].name);
        fflush(stdout);
        passed++;
    }

    printf("ALL %d SELECTED TEST SUITES PASSED SUCCESSFULLY!\n", passed);
    return 0;
}
