// =============================================================================
// audit_html_report.c — Interactive HTML Dashboard Generator for Rudy Audit
// =============================================================================
// Generates a responsive, standalone, dark-themed HTML report visualizing
// connected routes, 404 missing endpoints, 405 method mismatches, 422 payload
// schema violations, and 401/403 security guard gaps with an SVG health score.
// =============================================================================

#include "rudy/tooling/audit_html_report.h"
#include "rudy/tooling/audit_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool auditGenerateHtmlReport(const AuditContext* ctx, const char* targetDir, const char* outputPath) {
    if (!ctx || !outputPath) return false;

    FILE* f = fopen(outputPath, "w");
    if (!f) return false;

    int totalItems = ctx->actionCount + ctx->routeCount;
    int totalIssues = ctx->missingCount + ctx->methodMismatchCount + ctx->payloadMismatchCount + ctx->securityGapCount;
    int score = 100;
    if (totalItems > 0) {
        score = (int)((1.0 - (double)totalIssues / (double)totalItems) * 100.0);
        if (score < 0) score = 0;
    }

    const char* strokeColor = score >= 90 ? "#10b981" : (score >= 70 ? "#f59e0b" : "#ef4444");

    fprintf(f,
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"UTF-8\" />\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
        "  <title>Rudy Codebase Health & Integrity Report</title>\n"
        "  <style>\n"
        "    :root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8; --border: #334155; }\n"
        "    body { margin: 0; padding: 24px; font-family: ui-sans-serif, system-ui, sans-serif; background: var(--bg); color: var(--text); }\n"
        "    .container { max-width: 1200px; margin: 0 auto; }\n"
        "    header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 20px; }\n"
        "    h1 { margin: 0; font-size: 24px; display: flex; align-items: center; gap: 10px; }\n"
        "    .badge { padding: 4px 10px; border-radius: 9999px; font-size: 12px; font-weight: 600; background: #3b82f6; }\n"
        "    .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin: 24px 0; }\n"
        "    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }\n"
        "    .card-num { font-size: 32px; font-weight: 700; margin-top: 6px; }\n"
        "    .score-container { display: flex; align-items: center; gap: 20px; }\n"
        "    .table-container { background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; margin-top: 24px; }\n"
        "    table { width: 100%%; border-collapse: collapse; text-align: left; font-size: 14px; }\n"
        "    th, td { padding: 12px 16px; border-bottom: 1px solid var(--border); }\n"
        "    th { background: #0f172a; color: var(--muted); text-transform: uppercase; font-size: 11px; letter-spacing: 0.05em; }\n"
        "    tr:hover { background: rgba(255,255,255,0.02); }\n"
        "    .tag { display: inline-block; padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; font-family: monospace; }\n"
        "    .tag-ok { background: rgba(16,185,129,0.15); color: #10b981; }\n"
        "    .tag-err { background: rgba(239,68,68,0.15); color: #ef4444; }\n"
        "    .tag-warn { background: rgba(245,158,11,0.15); color: #f59e0b; }\n"
        "    .tag-sec { background: rgba(168,85,247,0.15); color: #c084fc; }\n"
        "    .tag-ghost { background: rgba(148,163,184,0.15); color: #94a3b8; }\n"
        "    .search-box { width: 100%%; box-sizing: border-box; background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 12px 16px; border-radius: 8px; margin-top: 20px; font-size: 14px; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "<div class=\"container\">\n"
        "  <header>\n"
        "    <div>\n"
        "      <h1>Rudy Codebase Integrity & Route Auditor <span class=\"badge\">v%s</span></h1>\n"
        "      <p style=\"color: var(--muted); margin: 6px 0 0 0;\">Target Directory: <code>%s</code> &bull; Files Scanned: <strong>%d</strong></p>\n"
        "    </div>\n"
        "    <div class=\"score-container\">\n"
        "      <svg width=\"80\" height=\"80\" viewBox=\"0 0 36 36\">\n"
        "        <path d=\"M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831\" fill=\"none\" stroke=\"#334155\" stroke-width=\"3.8\" />\n"
        "        <path d=\"M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831\" fill=\"none\" stroke=\"%s\" stroke-dasharray=\"%d, 100\" stroke-width=\"3.8\" />\n"
        "        <text x=\"18\" y=\"21\" fill=\"#fff\" font-size=\"9\" font-weight=\"bold\" text-anchor=\"middle\">%d%%</text>\n"
        "      </svg>\n"
        "    </div>\n"
        "  </header>\n\n"
        "  <div class=\"stats-grid\">\n"
        "    <div class=\"card\"><div style=\"color:var(--muted); font-size:12px;\">BACKEND ROUTES</div><div class=\"card-num\">%d</div></div>\n"
        "    <div class=\"card\"><div style=\"color:var(--muted); font-size:12px;\">FRONTEND ACTIONS</div><div class=\"card-num\">%d</div></div>\n"
        "    <div class=\"card\"><div style=\"color:#ef4444; font-size:12px;\">MISSING 404</div><div class=\"card-num\" style=\"color:#ef4444;\">%d</div></div>\n"
        "    <div class=\"card\"><div style=\"color:#f59e0b; font-size:12px;\">METHOD MISMATCH 405</div><div class=\"card-num\" style=\"color:#f59e0b;\">%d</div></div>\n"
        "    <div class=\"card\"><div style=\"color:#f59e0b; font-size:12px;\">PAYLOAD 422</div><div class=\"card-num\" style=\"color:#f59e0b;\">%d</div></div>\n"
        "    <div class=\"card\"><div style=\"color:#c084fc; font-size:12px;\">SECURITY GAPS</div><div class=\"card-num\" style=\"color:#c084fc;\">%d</div></div>\n"
        "  </div>\n\n"
        "  <input type=\"text\" id=\"search\" class=\"search-box\" placeholder=\"Filter routes, components, or statuses...\" onkeyup=\"filterTable()\" />\n\n"
        "  <div class=\"table-container\">\n"
        "    <table id=\"reportTable\">\n"
        "      <thead>\n"
        "        <tr><th>Status</th><th>Method</th><th>Endpoint / Path</th><th>Source Component / File</th><th>Diagnostics & AI Suggestion</th></tr>\n"
        "      </thead>\n"
        "      <tbody>\n",
        RUDY_VERSION, targetDir, ctx->filesScanned, strokeColor, score, score,
        ctx->routeCount, ctx->actionCount, ctx->missingCount, ctx->methodMismatchCount,
        ctx->payloadMismatchCount, ctx->securityGapCount);

    // Render Frontend Actions
    for (int a = 0; a < ctx->actionCount; a++) {
        const AuditAction* act = &ctx->actions[a];
        const char* tagClass = act->matched ? "tag-ok" : (act->methodMismatch ? "tag-warn" : "tag-err");
        const char* statusText = act->matched ? (act->payloadMismatch ? "PAYLOAD_422" : "CONNECTED_200") :
                                 (act->methodMismatch ? "MISMATCH_405" : "MISSING_404");

        fprintf(f, "        <tr>\n");
        fprintf(f, "          <td><span class=\"tag %s\">%s</span></td>\n", tagClass, statusText);
        fprintf(f, "          <td><code>%s</code></td>\n", act->method);
        fprintf(f, "          <td><strong>%s</strong></td>\n", act->action);
        fprintf(f, "          <td>%s <span style=\"color:var(--muted); font-size:12px;\">(%s:%d)</span></td>\n",
                act->component, act->file, act->line);
        if (act->payloadMismatch) {
            fprintf(f, "          <td style=\"color:#f59e0b;\">Payload missing expected field: <code>%s</code></td>\n", act->missingField);
        } else if (act->methodMismatch) {
            fprintf(f, "          <td style=\"color:#f59e0b;\">Backend expects <code>%s</code> instead of <code>%s</code></td>\n",
                    act->expectedMethod, act->method);
        } else if (!act->matched) {
            fprintf(f, "          <td style=\"color:#ef4444;\">Unimplemented endpoint. Synthesize via <code>rudy audit --fix</code></td>\n");
        } else {
            fprintf(f, "          <td style=\"color:#10b981;\">Fully connected and validated.</td>\n");
        }
        fprintf(f, "        </tr>\n");
    }

    // Render Backend Routes
    for (int r = 0; r < ctx->routeCount; r++) {
        const AuditRoute* route = &ctx->routes[r];
        if (route->isSensitive && !route->hasGuard) {
            fprintf(f, "        <tr>\n");
            fprintf(f, "          <td><span class=\"tag tag-sec\">SECURITY_401</span></td>\n");
            fprintf(f, "          <td><code>%s</code></td>\n", route->method);
            fprintf(f, "          <td><strong>%s</strong></td>\n", route->path);
            fprintf(f, "          <td>%s:%d</td>\n", route->file, route->line);
            fprintf(f, "          <td style=\"color:#c084fc;\">Sensitive route missing @guard or @jwt_required decorator.</td>\n");
            fprintf(f, "        </tr>\n");
        }
        if (!route->called) {
            fprintf(f, "        <tr>\n");
            fprintf(f, "          <td><span class=\"tag tag-ghost\">GHOST_ROUTE</span></td>\n");
            fprintf(f, "          <td><code>%s</code></td>\n", route->method);
            fprintf(f, "          <td><strong>%s</strong></td>\n", route->path);
            fprintf(f, "          <td>%s:%d</td>\n", route->file, route->line);
            fprintf(f, "          <td style=\"color:var(--muted);\">Dead endpoint unconsumed by any frontend component.</td>\n");
            fprintf(f, "        </tr>\n");
        }
    }

    fprintf(f,
        "      </tbody>\n"
        "    </table>\n"
        "  </div>\n"
        "</div>\n"
        "<script>\n"
        "function filterTable() {\n"
        "  var q = document.getElementById('search').value.toLowerCase();\n"
        "  var rows = document.querySelectorAll('#reportTable tbody tr');\n"
        "  rows.forEach(function(r) {\n"
        "    r.style.display = r.textContent.toLowerCase().includes(q) ? '' : 'none';\n"
        "  });\n"
        "}\n"
        "</script>\n"
        "</body>\n"
        "</html>\n");

    fclose(f);
    return true;
}
