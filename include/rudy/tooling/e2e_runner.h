// include/rudy/e2e_runner.h
// Rudy Autonomous In-Memory AI E2E Test Runner Subsystem
#ifndef RUDY_E2E_RUNNER_H
#define RUDY_E2E_RUNNER_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char name[128];
    char component[128];
    char method[16];
    char path[128];
    char payload[512];
    int expectedStatus;
    char expectedFields[256];
    int actualStatus;
    double latencyMs;
    bool passed;
    char failureReason[256];
} E2EStep;

typedef struct {
    char id[64];
    char title[128];
    char description[256];
    E2EStep steps[16];
    int stepCount;
    bool passed;
} E2EJourney;

typedef struct {
    int totalJourneys;
    int passedJourneys;
    int failedJourneys;
    int totalSteps;
    int passedSteps;
    int failedSteps;
    double avgLatencyMs;
    double successRate;
} E2EReport;

// C API Core Functions
int e2eDiscoverJourneys(const char* dirPath, E2EJourney* outJourneys, int maxJourneys);
E2EReport e2eExecuteJourneys(E2EJourney* journeys, int journeyCount, bool verbose);
void e2ePrintSummary(const E2EReport* report);

// Builtin Rudy Language Module: e2e
Value e2eDiscoverNative(int argCount, Value* args);
Value e2eRunNative(int argCount, Value* args);
Value e2eReportNative(int argCount, Value* args);
Value e2eVersionNative(int argCount, Value* args);

void registerBuiltinE2ERunner(void);

// CLI Command handler
int handleE2ECommand(int argc, const char* argv[]);

#ifdef __cplusplus
}
#endif

#endif // RUDY_E2E_RUNNER_H
