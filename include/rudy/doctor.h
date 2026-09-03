#ifndef RUDY_DOCTOR_H
#define RUDY_DOCTOR_H

#include "rudy/common.h"
#include <stdbool.h>

#define MAX_DOCTOR_ITEMS 16
#define MAX_DOCTOR_CATEGORIES 8

typedef struct {
    bool verbose;
    bool projectAudit;
    bool autoFix;
    const char* projectDir;
} RudyDoctorOptions;

typedef struct {
    char name[64];
    bool installed;
    char version[128];
    char path[256];
    char details[256];
    bool optional;
} RudyDoctorItem;

typedef struct {
    char categoryName[64];
    int itemCount;
    RudyDoctorItem items[MAX_DOCTOR_ITEMS];
    bool hasFailure;
    bool hasWarning;
} RudyDoctorCategory;

typedef struct {
    int totalCategories;
    int passedCategories;
    int warningCount;
    int errorCount;
    int scriptsScanned;
    int scriptErrors;
} RudyDoctorReport;

/* Initialize doctor options */
void initDoctorOptions(RudyDoctorOptions* opts);

/* Parse doctor arguments */
int parseDoctorOptions(int argc, const char* argv[], RudyDoctorOptions* opts);

/* Run all diagnostics and print formatted report */
int runDoctorDiagnostics(const RudyDoctorOptions* opts, RudyDoctorReport* report);

/* Subcommand entry point called from main.c */
int handleDoctorCommand(int argc, const char* argv[]);

#endif /* RUDY_DOCTOR_H */
