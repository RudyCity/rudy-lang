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

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== RUDY LANG v%s TEST SUITE ===\n\n", RUDY_VERSION);
    testBasic();
    testIsNotAndNotIn();
    testPythonPortingBugFixes();
    testChainedComparisons();
    testFunctionsAndRecursion();
    testListsAndDicts();
    testForLoop();
    testOOP();
    testFStringsAndComprehensions();
    testExceptions();
    testStandardModules();
    testTensorEngine();
    testGenerators();
    testPatternMatching();
    testFromImport();
    testBytecodeSerialization();
    testContextManagersWith();
    testLambdasAndDecorators();
    testRandomAndHashlib();
    testMultiAssignment();
    testSqliteDatabase();
    testRegexEngine();
    testBase64AndCsv();
    testMultithreading();
    testJitAndSuperInstructions();
    testJitPageLeak();
    testJitAcrossVmLifetimes();
    testGpuAcceleration();
    testGenerationalGc();
    testGcWriteBarrier();
    testPropertyWriteBarrier();
    testDictWriteBarrier();
    testListIndexWriteBarrier();
    testClosedUpvalueWriteBarrier();
    testRememberedSetReset();
    testFreadShortRead();
    testGcGenerationalOldKeepsYoung();
    testAsyncIoAndActorModel();
    testV724Hardening();
    testStandaloneBundler();
    testFormat();
    testActorPoolAndChannel();
    testCompactRecords();
    testTypeAnnotations();
    testSafeNavigationAndCoalescing();
    testPipelineOperator();
    testNativeEnums();
    testSupervisorAndRingBuffer();
    testDataFrameModule();
    testJsEngineAndJsx();
    testFlutterBridge();
    testReactNativeBridge();
    testHttpServerSubsystem();
    testProtobufAndGrpcSubsystem();
    testVectorDbSubsystem();
    testOnnxEngineSubsystem();
    testHermesAndHotReloadSubsystem();
    testPolyglotExecution();
    testJsSsrAndRenderToString();
    testWebSocketServer();
    testNativeGuiWindow();
    testPkgScaffolding();
    testFullstackIntegration();
    testNativeAsyncDefAndAwait();
    testAsyncCoroutineChaining();
    testMonomorphicInlineCaching();
    testNurseryArenaBumpAllocator();
    testDeepPerformanceIntegration();
    testSimdVectorEngine();
    testCryptoModule();
    testJwtEncodeDecode();
    testInteractiveGuiMethods();
    testPolymorphicInlineCache();
    testServerMicroframework();
    testKvStore();
    testExtendedCryptoSuite();
    testBenchmarkingHarness();
    testEnterpriseIntegration();
    testNativeSetDataStructure();
    testSubprocessModule();
    testZlibCompression();
    testPathlibModule();
    testTypeScriptAndNodeShims();
    testUrlParsingModule();
    testUrlQueryEncodingDecoding();
    testDecimalFinancialMath();
    testFifoQueueDataStructure();
    testLifoQueueDataStructure();
    testLoggingModule();
    testPlatformModule();
    testBisectModule();
    testTempfileModule();
    testIntrospectionBuiltins();
    testGlobModule();
    testSecretsModule();
    testZipfileModule();
    testDifflibModule();
    testSocketServerModule();
    testCalendarModule();
    testInPlaceSliceMutation();
    testLspServerProtocol();
    testStaticTypeChecker();
    testNanBoxingAndLosAllocation();
    testFnmatchModule();
    testStatisticsModule();
    testColorsysModule();
    testTarfileModule();
    testGraphlibModule();
    testHeapqModule();
    testIpAddressModule();
    testBz2AndLzmaModules();
    testDataclassesModule();
    testTypingModule();
    testItertoolsPermutationsAndCombinations();
    testItertoolsAccumulateAndChain();
    testCollectionsCounter();
    testMathGcdAndLcm();
    testMathFactorialAndCombinatorics();
    testTomlCodec();
    testYamlCodec();
    testMsgpackCodec();
    testShlexModule();
    testMimetypesAndCookies();
    testAuditRemediation();
    testV8EngineInitAndEval();
    testV8ValueBridge();
    testV8FunctionCalling();
    testNodeProcessConsoleBuffer();
    testNodeFsAndPath();
    testNodeEventsAndStream();
    testNodeHttpNetAndDns();
    testNodeCrypto();
    testCommonJsModuleLoader();
    testPkgManagerExtended();
    testQuickJSEvalAndIntrinsics();
    testQuickJSFunctionAndInterop();
    testQuickJSNodeGlobalsAndRequire();
    testQuickJSPolyglotCallbacksAndJson();
    testQuickJSIsolatedRuntimeAndNodeModules();
    testAsyncJsPromiseBridge();
    testBunBridgeIntegration();
    testWasmEngineAndModule();
    testOrmAndQueryBuilder();
    testAutogradAndNeuralNetwork();
    testGGUFInferenceEngine();
    testMobileCBridgeAndEmbedding();
    testWebGPUComputeEngine();
    testPyTorchEcosystem();
    testQwenLoRAIntegration();
    testLargeScale100kDataset();
    testQwenMultiTaskInferenceBenchmark();
    testPolyglotLanguageSuite();
    testExpandedPolyglotSuite();
    testPolyglotMultiLanguageBenchmark();
    testPythonCliFlags();
    testDatabaseSuite();
    testLlmAndRagSuite();
    testMustHaveEcosystemSuite();
    testWasmCompilerAndPlayground();
    testJitOptimizerAndSIMD();
    testPackageManagerAndPubGrub();
    testAsyncWebFrameworkAndORM();
    testMobileToolchainSuite();
    testEnterpriseTelemetryAndPrometheus();
    testEnterpriseSecurityAndJWT();
    testEnterpriseMessageQueueAndDLQ();
    testEnterpriseResilienceAndCircuitBreaker();
    testEnterpriseCacheAndRedlock();
    testAdvancedWebFrameworkSuite();
    testHonoExpressParitySuite();
    testLlamaCppIntegration();
    testPythonSyntaxParity();
    testPythonAdvancedFeatures();
    testAiSkillsCliSuite();
    testDoctorDiagnostics();
    testIsinstanceNestedLists();
    testPythonBlockersSuite();
    testEnterpriseWebGuardsSuite();
    testSuperagentBlockersRemediationSuite();
    testSyntaxFundamentalsAndStdlibExtSuite();
    testVersionSync();
    printf("ALL 176 TEST SUITES PASSED SUCCESSFULLY!\n");
    return 0;
}
