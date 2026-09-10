#ifndef RUDY_AUDIT_HTML_REPORT_H
#define RUDY_AUDIT_HTML_REPORT_H

#include "rudy/common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Forward declaration of AuditContext
struct AuditContext;

// Generates an interactive standalone HTML audit report
bool auditGenerateHtmlReport(const struct AuditContext* ctx, const char* targetDir, const char* outputPath);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AUDIT_HTML_REPORT_H
