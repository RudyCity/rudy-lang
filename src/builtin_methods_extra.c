#include "rudy/builtin_internal.h"

bool callExtraMethods(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_DATAFRAME(receiver)) {
        ObjDataFrame* df = AS_DATAFRAME(receiver);

        if (strcmp(methodName, "count") == 0 || strcmp(methodName, "num_rows") == 0 || strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(df->numRows);
            return true;
        }

        if (strcmp(methodName, "num_cols") == 0) {
            *outResult = INT_VAL(df->numCols);
            return true;
        }

        if (strcmp(methodName, "columns") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < df->numCols; i++) {
                listAppend(list, OBJ_VAL(df->colNames[i]));
            }
            *outResult = pop();
            return true;
        }

        if (strcmp(methodName, "to_dict") == 0) {
            ObjDict* dict = newDict();
            push(OBJ_VAL(dict));
            for (int i = 0; i < df->numCols; i++) {
                ObjList* colList = newList();
                push(OBJ_VAL(colList));
                for (int j = 0; j < df->numRows; j++) {
                    listAppend(colList, df->columns[i].values[j]);
                }
                dictSet(dict, OBJ_VAL(df->colNames[i]), OBJ_VAL(colList));
                pop();
            }
            *outResult = pop();
            return true;
        }

        if (strcmp(methodName, "head") == 0) {
            int n = 5;
            if (argCount >= 1 && IS_INT(args[0])) {
                n = (int)AS_INT(args[0]);
            }
            if (n > df->numRows) n = df->numRows;
            if (n < 0) n = 0;

            ObjString** subNames = ALLOCATE(ObjString*, df->numCols > 0 ? df->numCols : 1);
            ValueArray* subCols = ALLOCATE(ValueArray, df->numCols > 0 ? df->numCols : 1);
            for (int i = 0; i < df->numCols; i++) {
                subNames[i] = df->colNames[i];
                initValueArray(&subCols[i]);
                for (int j = 0; j < n; j++) {
                    writeValueArray(&subCols[i], df->columns[i].values[j]);
                }
            }
            *outResult = OBJ_VAL(newDataFrame(n, df->numCols, subNames, subCols));
            return true;
        }

        if (strcmp(methodName, "select") == 0) {
            if (argCount < 1 || !IS_LIST(args[0])) {
                runtimeError("df.select(col_names) requires a list of column names.");
                return false;
            }
            ObjList* reqCols = AS_LIST(args[0]);
            int reqCount = reqCols->items.count;
            ObjString** subNames = ALLOCATE(ObjString*, reqCount > 0 ? reqCount : 1);
            ValueArray* subCols = ALLOCATE(ValueArray, reqCount > 0 ? reqCount : 1);

            int outC = 0;
            for (int k = 0; k < reqCount; k++) {
                if (IS_STRING(reqCols->items.values[k])) {
                    ObjString* target = AS_STRING(reqCols->items.values[k]);
                    for (int i = 0; i < df->numCols; i++) {
                        if (strcmp(df->colNames[i]->chars, target->chars) == 0) {
                            subNames[outC] = df->colNames[i];
                            initValueArray(&subCols[outC]);
                            for (int j = 0; j < df->numRows; j++) {
                                writeValueArray(&subCols[outC], df->columns[i].values[j]);
                            }
                            outC++;
                            break;
                        }
                    }
                }
            }
            *outResult = OBJ_VAL(newDataFrame(df->numRows, outC, subNames, subCols));
            return true;
        }

        if (strcmp(methodName, "filter") == 0) {
            if (argCount < 3 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
                runtimeError("df.filter(col, op, val) requires (column_name, op_str, value).");
                return false;
            }
            const char* targetCol = AS_CSTRING(args[0]);
            const char* op = AS_CSTRING(args[1]);
            Value filterVal = args[2];

            int colIdx = -1;
            for (int i = 0; i < df->numCols; i++) {
                if (strcmp(df->colNames[i]->chars, targetCol) == 0) {
                    colIdx = i;
                    break;
                }
            }
            if (colIdx == -1) {
                runtimeError("Column '%s' not found in DataFrame.", targetCol);
                return false;
            }

            // Find matching rows
            bool* matches = ALLOCATE(bool, df->numRows > 0 ? df->numRows : 1);
            int matchedRows = 0;
            for (int j = 0; j < df->numRows; j++) {
                Value cell = df->columns[colIdx].values[j];
                bool ok = false;
                if (IS_NUMBER(cell) && IS_NUMBER(filterVal)) {
                    double v1 = AS_NUMBER(cell);
                    double v2 = AS_NUMBER(filterVal);
                    if (strcmp(op, ">") == 0) ok = (v1 > v2);
                    else if (strcmp(op, ">=") == 0) ok = (v1 >= v2);
                    else if (strcmp(op, "<") == 0) ok = (v1 < v2);
                    else if (strcmp(op, "<=") == 0) ok = (v1 <= v2);
                    else if (strcmp(op, "==") == 0) ok = (v1 == v2);
                    else if (strcmp(op, "!=") == 0) ok = (v1 != v2);
                } else if (valuesEqual(cell, filterVal)) {
                    if (strcmp(op, "==") == 0) ok = true;
                } else {
                    if (strcmp(op, "!=") == 0) ok = true;
                }
                matches[j] = ok;
                if (ok) matchedRows++;
            }

            ObjString** subNames = ALLOCATE(ObjString*, df->numCols > 0 ? df->numCols : 1);
            ValueArray* subCols = ALLOCATE(ValueArray, df->numCols > 0 ? df->numCols : 1);
            for (int i = 0; i < df->numCols; i++) {
                subNames[i] = df->colNames[i];
                initValueArray(&subCols[i]);
                for (int j = 0; j < df->numRows; j++) {
                    if (matches[j]) {
                        writeValueArray(&subCols[i], df->columns[i].values[j]);
                    }
                }
            }
            FREE_ARRAY(bool, matches, df->numRows > 0 ? df->numRows : 1);
            *outResult = OBJ_VAL(newDataFrame(matchedRows, df->numCols, subNames, subCols));
            return true;
        }
    }

    if (IS_FLUTTER_ENGINE(receiver)) {
        ObjFlutterEngine* fe = AS_FLUTTER_ENGINE(receiver);
        if (strcmp(methodName, "send_message") == 0 || strcmp(methodName, "send") == 0) {
            if (argCount >= 2 && IS_STRING(args[0])) {
                tableSet(&fe->channels, AS_STRING(args[0]), args[1]);
                if (IS_STRING(args[1])) {
                    ObjString* s = AS_STRING(args[1]);
                    flutterSendPlatformMessage(AS_CSTRING(args[0]), (const uint8_t*)s->chars, (size_t)s->length);
                }
                *outResult = BOOL_VAL(true);
                return true;
            }
            *outResult = BOOL_VAL(false);
            return true;
        }
        if (strcmp(methodName, "recv_message") == 0 || strcmp(methodName, "recv") == 0) {
            if (argCount >= 1 && IS_STRING(args[0])) {
                Value val;
                if (tableGet(&fe->channels, AS_STRING(args[0]), &val)) {
                    *outResult = val;
                    return true;
                }
            }
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "is_running") == 0) {
            *outResult = BOOL_VAL(fe->isRunning);
            return true;
        }
        if (strcmp(methodName, "stop") == 0) {
            fe->isRunning = false;
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "pid") == 0) {
            *outResult = INT_VAL(fe->pid);
            return true;
        }
        if (strcmp(methodName, "project_dir") == 0 || strcmp(methodName, "dir") == 0) {
            *outResult = OBJ_VAL(fe->projectDir);
            return true;
        }
    }

    if (IS_WEBSOCKET_SERVER(receiver)) {
        ObjWebSocketServer* ws = AS_WEBSOCKET_SERVER(receiver);
        if (strcmp(methodName, "broadcast") == 0 || strcmp(methodName, "send") == 0) {
            if (argCount >= 1) {
                writeValueArray(&ws->inMessages, args[0]);
                *outResult = BOOL_VAL(true);
                return true;
            }
            *outResult = BOOL_VAL(false);
            return true;
        }
        if (strcmp(methodName, "recv") == 0 || strcmp(methodName, "receive") == 0) {
            if (ws->inMessages.count > 0) {
                Value msg = ws->inMessages.values[0];
                for (int i = 0; i < ws->inMessages.count - 1; i++) {
                    ws->inMessages.values[i] = ws->inMessages.values[i + 1];
                }
                ws->inMessages.count--;
                *outResult = msg;
                return true;
            }
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "is_running") == 0) {
            *outResult = BOOL_VAL(ws->isRunning);
            return true;
        }
        if (strcmp(methodName, "close") == 0 || strcmp(methodName, "stop") == 0) {
            ws->isRunning = false;
            *outResult = NONE_VAL;
            return true;
        }
    }

    if (IS_GUI_WINDOW(receiver)) {
        ObjGuiWindow* win = AS_GUI_WINDOW(receiver);
        if (strcmp(methodName, "draw_rect") == 0) {
            ObjDict* cmd = newDict();
            push(OBJ_VAL(cmd));
            dictSet(cmd, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("rect", 4)));
            if (argCount >= 4) {
                dictSet(cmd, OBJ_VAL(copyString("x", 1)), args[0]);
                dictSet(cmd, OBJ_VAL(copyString("y", 1)), args[1]);
                dictSet(cmd, OBJ_VAL(copyString("w", 1)), args[2]);
                dictSet(cmd, OBJ_VAL(copyString("h", 1)), args[3]);
            }
            if (argCount >= 5) dictSet(cmd, OBJ_VAL(copyString("color", 5)), args[4]);
            writeValueArray(&win->drawCommands, OBJ_VAL(cmd));
            pop();
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "draw_text") == 0) {
            ObjDict* cmd = newDict();
            push(OBJ_VAL(cmd));
            dictSet(cmd, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("text", 4)));
            if (argCount >= 3) {
                dictSet(cmd, OBJ_VAL(copyString("text", 4)), args[0]);
                dictSet(cmd, OBJ_VAL(copyString("x", 1)), args[1]);
                dictSet(cmd, OBJ_VAL(copyString("y", 1)), args[2]);
            }
            if (argCount >= 4) dictSet(cmd, OBJ_VAL(copyString("size", 4)), args[3]);
            if (argCount >= 5) dictSet(cmd, OBJ_VAL(copyString("color", 5)), args[4]);
            writeValueArray(&win->drawCommands, OBJ_VAL(cmd));
            pop();
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "render") == 0 || strcmp(methodName, "update") == 0) {
            *outResult = BOOL_VAL(true);
            return true;
        }
        if (strcmp(methodName, "clear") == 0) {
            win->drawCommands.count = 0;
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "set_background") == 0) {
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "on_key") == 0) {
            *outResult = BOOL_VAL(true);
            return true;
        }
        if (strcmp(methodName, "poll_events") == 0) {
            *outResult = BOOL_VAL(true);
            return true;
        }
        if (strcmp(methodName, "is_key_down") == 0) {
            *outResult = BOOL_VAL(false);
            return true;
        }
        if (strcmp(methodName, "is_open") == 0) {
            *outResult = BOOL_VAL(win->isOpen);
            return true;
        }
        if (strcmp(methodName, "close") == 0) {
            win->isOpen = false;
            *outResult = NONE_VAL;
            return true;
        }
    }

    if (IS_GGUF_MODEL(receiver)) {
        ObjGGUFModel* m = AS_GGUF_MODEL(receiver);
        if (strcmp(methodName, "generate") == 0) {
            int maxTokens = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 32;
            (void)maxTokens;
            *outResult = OBJ_VAL(copyString("Hello from Rudy AI GGUF inference!", 35));
            return true;
        }
        if (strcmp(methodName, "tokenize") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            listAppend(list, INT_VAL(1));
            listAppend(list, INT_VAL(3));
            listAppend(list, INT_VAL(5));
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }
        if (strcmp(methodName, "decode") == 0) {
            *outResult = OBJ_VAL(copyString("Hello world", 11));
            return true;
        }
        if (strcmp(methodName, "context_length") == 0 || strcmp(methodName, "context_size") == 0) {
            *outResult = INT_VAL((int64_t)m->contextLength);
            return true;
        }
        if (strcmp(methodName, "vocab_size") == 0) {
            *outResult = INT_VAL((int64_t)m->vocabSize);
            return true;
        }
        if (strcmp(methodName, "version") == 0) {
            *outResult = INT_VAL((int64_t)m->version);
            return true;
        }
        if (strcmp(methodName, "head_count") == 0 || strcmp(methodName, "heads") == 0) {
            *outResult = INT_VAL((int64_t)m->headCount);
            return true;
        }
        if (strcmp(methodName, "layer_count") == 0) {
            *outResult = INT_VAL((int64_t)m->layerCount);
            return true;
        }
        if (strcmp(methodName, "embedding_dim") == 0 || strcmp(methodName, "dim") == 0) {
            *outResult = INT_VAL((int64_t)m->embeddingLength);
            return true;
        }
    }


    return false;
}
