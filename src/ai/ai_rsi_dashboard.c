// src/ai/ai_rsi_dashboard.c
// Rudy Dedicated AI Recursive Self-Improvement (RSI) — Interactive HTML & SVG Dashboard Exporter
#include "rudy/ai/ai_rsi_engine.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/common.h"

#include "rudy/core/path_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define rStr copyCString

static bool dictGetStr(ObjDict* dict, const char* key, Value* out) {
    return dictGet(dict, OBJ_VAL(rStr(key)), out);
}

Value rsiExportDashboardNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("rsi.export_dashboard(session, out_html_path) requires session dict and output path string.");
        return BOOL_VAL(false);
    }

    ObjDict* session = AS_DICT(args[0]);
    const char* outPath = AS_CSTRING(args[1]);

    Value vModel = NONE_VAL, vGen = NONE_VAL, vCurr = NONE_VAL, vBest = NONE_VAL;
    Value vProm = NONE_VAL, vRoll = NONE_VAL, vHist = NONE_VAL;
    dictGetStr(session, "model_path", &vModel);
    dictGetStr(session, "generation", &vGen);
    dictGetStr(session, "current_score", &vCurr);
    dictGetStr(session, "best_score", &vBest);
    dictGetStr(session, "promotions", &vProm);
    dictGetStr(session, "rollbacks", &vRoll);
    dictGetStr(session, "history", &vHist);

    const char* modelName = IS_STRING(vModel) ? AS_CSTRING(vModel) : "base_model.rmdl";
    int genCount = (int)(IS_NUMBER(vGen) ? AS_NUMBER(vGen) : 0);
    double currScore = IS_NUMBER(vCurr) ? AS_NUMBER(vCurr) : 0.0;
    double bestScore = IS_NUMBER(vBest) ? AS_NUMBER(vBest) : 0.0;
    int promotions = (int)(IS_NUMBER(vProm) ? AS_NUMBER(vProm) : 0);
    int rollbacks = (int)(IS_NUMBER(vRoll) ? AS_NUMBER(vRoll) : 0);

    ensureParentDir(outPath);
    FILE* fp = fopen(outPath, "w");
    if (!fp) {
        runtimeError("Failed to open file '%s' for dashboard export.", outPath);
        return BOOL_VAL(false);
    }

    fprintf(fp, "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n");
    fprintf(fp, "<meta charset=\"UTF-8\">\n<title>Rudy AI RSI Telemetry Dashboard</title>\n");
    fprintf(fp, "<style>\n");
    fprintf(fp, "  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }\n");
    fprintf(fp, "  .container { max-width: 1080px; margin: 0 auto; }\n");
    fprintf(fp, "  .header { border-bottom: 2px solid #334155; padding-bottom: 16px; margin-bottom: 24px; }\n");
    fprintf(fp, "  .header h1 { margin: 0; color: #38bdf8; font-size: 28px; }\n");
    fprintf(fp, "  .header p { margin: 4px 0 0 0; color: #94a3b8; font-size: 14px; }\n");
    fprintf(fp, "  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }\n");
    fprintf(fp, "  .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 16px; }\n");
    fprintf(fp, "  .card-label { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }\n");
    fprintf(fp, "  .card-val { font-size: 24px; font-weight: bold; margin-top: 8px; color: #38bdf8; }\n");
    fprintf(fp, "  .chart-box { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 20px; margin-bottom: 24px; }\n");
    fprintf(fp, "  .chart-title { font-size: 16px; font-weight: 600; margin-bottom: 12px; color: #e2e8f0; }\n");
    fprintf(fp, "  table { width: 100%%; border-collapse: collapse; font-size: 14px; }\n");
    fprintf(fp, "  th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid #334155; }\n");
    fprintf(fp, "  th { background: #0f172a; color: #94a3b8; }\n");
    fprintf(fp, "  .badge-promote { background: #065f46; color: #34d399; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; }\n");
    fprintf(fp, "  .badge-rollback { background: #7f1d1d; color: #f87171; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; }\n");
    fprintf(fp, "</style>\n</head>\n<body>\n");
    fprintf(fp, "<div class=\"container\">\n");
    fprintf(fp, "  <div class=\"header\">\n");
    fprintf(fp, "    <h1>Rudy AI Recursive Self-Improvement Dashboard</h1>\n");
    fprintf(fp, "    <p>Target Model: <strong>%s</strong> | Rudy Engine v%s (Closed-Loop Autonomous Learning)</p>\n", modelName, RUDY_VERSION);
    fprintf(fp, "  </div>\n");

    fprintf(fp, "  <div class=\"cards\">\n");
    fprintf(fp, "    <div class=\"card\"><div class=\"card-label\">Active Generation</div><div class=\"card-val\">%d</div></div>\n", genCount);
    fprintf(fp, "    <div class=\"card\"><div class=\"card-label\">Current Capability</div><div class=\"card-val\">%.1f%%</div></div>\n", currScore * 100.0);
    fprintf(fp, "    <div class=\"card\"><div class=\"card-label\">Peak Capability</div><div class=\"card-val\">%.1f%%</div></div>\n", bestScore * 100.0);
    fprintf(fp, "    <div class=\"card\"><div class=\"card-label\">Total Promotions</div><div class=\"card-val\" style=\"color:#34d399\">%d</div></div>\n", promotions);
    fprintf(fp, "    <div class=\"card\"><div class=\"card-label\">Guarded Rollbacks</div><div class=\"card-val\" style=\"color:#f87171\">%d</div></div>\n", rollbacks);
    fprintf(fp, "  </div>\n");

    // Interactive SVG Chart for Score and Loss Trajectory
    fprintf(fp, "  <div class=\"chart-box\">\n");
    fprintf(fp, "    <div class=\"chart-title\">Capability Progression & Loss Curve Across Generations</div>\n");
    fprintf(fp, "    <svg viewBox=\"0 0 800 240\" style=\"width:100%%; height:auto; background:#0f172a; border-radius:6px;\">\n");
    fprintf(fp, "      <line x1=\"60\" y1=\"20\" x2=\"60\" y2=\"200\" stroke=\"#334155\" stroke-width=\"1\"/>\n");
    fprintf(fp, "      <line x1=\"60\" y1=\"200\" x2=\"760\" y2=\"200\" stroke=\"#334155\" stroke-width=\"1\"/>\n");
    fprintf(fp, "      <text x=\"20\" y=\"25\" fill=\"#94a3b8\" font-size=\"11\">100%%</text>\n");
    fprintf(fp, "      <text x=\"20\" y=\"110\" fill=\"#94a3b8\" font-size=\"11\">50%%</text>\n");
    fprintf(fp, "      <text x=\"25\" y=\"200\" fill=\"#94a3b8\" font-size=\"11\">0%%</text>\n");

    if (IS_LIST(vHist)) {
        ObjList* hist = AS_LIST(vHist);
        int n = hist->items.count;
        if (n > 0) {
            fprintf(fp, "      <polyline fill=\"none\" stroke=\"#38bdf8\" stroke-width=\"3\" points=\"");
            for (int i = 0; i < n; i++) {
                Value entry = hist->items.values[i];
                double score = 0.5;
                if (IS_DICT(entry)) {
                    Value vs;
                    if (dictGetStr(AS_DICT(entry), "score", &vs) && IS_NUMBER(vs)) score = AS_NUMBER(vs);
                }
                double x = 80.0 + (n > 1 ? ((double)i / (double)(n - 1) * 660.0) : 330.0);
                double y = 200.0 - (score * 175.0);
                fprintf(fp, "%.1f,%.1f ", x, y);
            }
            fprintf(fp, "\"/>\n");

            for (int i = 0; i < n; i++) {
                Value entry = hist->items.values[i];
                double score = 0.5;
                bool prom = true;
                if (IS_DICT(entry)) {
                    Value vs, vp;
                    if (dictGetStr(AS_DICT(entry), "score", &vs) && IS_NUMBER(vs)) score = AS_NUMBER(vs);
                    if (dictGetStr(AS_DICT(entry), "promoted", &vp) && IS_BOOL(vp)) prom = AS_BOOL(vp);
                }
                double x = 80.0 + (n > 1 ? ((double)i / (double)(n - 1) * 660.0) : 330.0);
                double y = 200.0 - (score * 175.0);
                fprintf(fp, "      <circle cx=\"%.1f\" cy=\"%.1f\" r=\"5\" fill=\"%s\" stroke=\"#0f172a\" stroke-width=\"2\"/>\n",
                        x, y, prom ? "#34d399" : "#f87171");
                fprintf(fp, "      <text x=\"%.1f\" y=\"220\" fill=\"#94a3b8\" font-size=\"11\" text-anchor=\"middle\">G%d</text>\n", x, i + 1);
            }
        }
    }
    fprintf(fp, "    </svg>\n");
    fprintf(fp, "  </div>\n");

    // History Table
    fprintf(fp, "  <div class=\"chart-box\">\n");
    fprintf(fp, "    <div class=\"chart-title\">Generation Telemetry Audit Log</div>\n");
    fprintf(fp, "    <table>\n");
    fprintf(fp, "      <thead><tr><th>Gen</th><th>Status</th><th>Score</th><th>NLL Loss</th><th>Curated Samples</th><th>Action Guardrail</th></tr></thead>\n");
    fprintf(fp, "      <tbody>\n");

    if (IS_LIST(vHist)) {
        ObjList* hist = AS_LIST(vHist);
        for (int i = 0; i < hist->items.count; i++) {
            Value entry = hist->items.values[i];
            if (!IS_DICT(entry)) continue;
            ObjDict* ed = AS_DICT(entry);
            Value vg = NONE_VAL, vs = NONE_VAL, vl = NONE_VAL, vc = NONE_VAL, vp = NONE_VAL, va = NONE_VAL;
            dictGetStr(ed, "generation", &vg);
            dictGetStr(ed, "score", &vs);
            dictGetStr(ed, "loss", &vl);
            dictGetStr(ed, "curated_samples", &vc);
            dictGetStr(ed, "promoted", &vp);
            dictGetStr(ed, "action", &va);

            int g = (int)(IS_NUMBER(vg) ? AS_NUMBER(vg) : (i + 1));
            double s = IS_NUMBER(vs) ? AS_NUMBER(vs) : 0.0;
            double l = IS_NUMBER(vl) ? AS_NUMBER(vl) : 0.0;
            int c = (int)(IS_NUMBER(vc) ? AS_NUMBER(vc) : 0);
            bool promoted = IS_BOOL(vp) ? AS_BOOL(vp) : false;
            const char* act = IS_STRING(va) ? AS_CSTRING(va) : (promoted ? "PROMOTE" : "ROLLBACK");

            fprintf(fp, "        <tr>\n");
            fprintf(fp, "          <td>Generation %d</td>\n", g);
            fprintf(fp, "          <td><span class=\"%s\">%s</span></td>\n",
                    promoted ? "badge-promote" : "badge-rollback", promoted ? "PROMOTED" : "ROLLBACK");
            fprintf(fp, "          <td><strong>%.2f%%</strong></td>\n", s * 100.0);
            fprintf(fp, "          <td>%.4f</td>\n", l);
            fprintf(fp, "          <td>%d verified pairs</td>\n", c);
            fprintf(fp, "          <td>%s</td>\n", act);
            fprintf(fp, "        </tr>\n");
        }
    }
    fprintf(fp, "      </tbody>\n    </table>\n  </div>\n");
    fprintf(fp, "</div>\n</body>\n</html>\n");
    fclose(fp);

    printf("[RSI Dashboard] Exported interactive dashboard HTML to '%s'\n", outPath);
    return BOOL_VAL(true);
}
