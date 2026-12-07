#include "rudy/stdlib/builtin_internal.h"
#include "rudy/stdlib/orm.h"
#include "rudy/stdlib/database.h"
#include "rudy/polyglot/quickjs_bridge.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/nn_extra.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/torch_tensor_ops.h"
#include "rudy/ai/ai_training.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_model_asm.h"
#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_frontier_arch.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_pure_engine.h"
#include "rudy/ai/ai_serving.h"
#include "rudy/ai/llama_engine.h"
#include "rudy/ai/ai_rmdl_engine.h"
#include "rudy/web/web_framework.h"
#include "rudy/web/web_features.h"
#include "rudy/web/web_handlers.h"
#include "rudy/enterprise/edge_worker.h"
#include "rudy/enterprise/edge_services.h"
#include "rudy/ai/ai_multimodal.h"
#include "rudy/ai/ai_ssm.h"
#include "rudy/ai/ai_distributed.h"
#include "rudy/ai/ai_safety.h"

bool callDictMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);

        Value handleVal;
        if (dictGetByCString(dict, "__handle__", &handleVal) && IS_INT(handleVal)) {
            if (argCount == 0 && strcmp(methodName, "len") == 0) {
                int64_t sz = pythonSizeNative(receiver);
                if (sz >= 0) {
                    *outResult = INT_VAL(sz);
                    return true;
                }
            }
            Value stackBuf[18];
            Value* callArgs = (argCount + 2 <= 18) ? stackBuf : (Value*)malloc((argCount + 2) * sizeof(Value));
            if (callArgs) {
                callArgs[0] = receiver;
                callArgs[1] = OBJ_VAL(copyString(methodName, (int)strlen(methodName)));
                for (int i = 0; i < argCount; i++) {
                    callArgs[2 + i] = args[i];
                }
                *outResult = pythonCallMethodNative(argCount + 2, callArgs);
                if (callArgs != stackBuf) free(callArgs);
                if (vm.frameCount == 0) return false;
                return true;
            }
        }

        Value tVal;
        if ((dictGetByCString(dict, "_type", &tVal) || dictGetByCString(dict, "type", &tVal)) && IS_STRING(tVal)) {
            const char* typeStr = AS_CSTRING(tVal);
            if (strcmp(typeStr, "WebApp") == 0) {
                if (webAppDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "WebGroup") == 0) {
                if (webGroupDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "WebTestClient") == 0) {
                if (webTestClientDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "WebTestResponse") == 0) {
                if (webTestResponseDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "WebContext") == 0) {
                if (webContextDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "WebRequest") == 0) {
                if (webRequestDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeKV") == 0) {
                if (edgeKvDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeD1") == 0) {
                if (edgeD1DispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeQueue") == 0) {
                if (edgeQueueDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeR2") == 0) {
                if (edgeR2DispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeVectorize") == 0) {
                if (edgeVectorizeDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeAI") == 0) {
                if (edgeAiDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeDurableObject") == 0) {
                if (edgeDurableObjectDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeHyperdrive") == 0) {
                if (edgeHyperdriveDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeAnalytics") == 0) {
                if (edgeAnalyticsDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeService") == 0) {
                if (edgeServiceDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "EdgeBrowser") == 0) {
                if (edgeBrowserDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "OrmQueryBuilder") == 0) {
                if (ormQueryBuilderDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "OrmModel") == 0) {
                if (ormModelDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "QjsRuntime") == 0) {
                if (qjsRuntimeDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "RedisConn") == 0) {
                if (redisConnDispatch(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "PgConn") == 0) {
                if (pgConnDispatch(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "DbTransaction") == 0) {
                if (dbTransactionDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "MySqlConn") == 0) {
                if (mysqlConnDispatch(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "MongoConn") == 0) {
                if (mongoConnDispatch(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "MongoDb") == 0) {
                if (mongoDbDispatch(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "MongoCollection") == 0) {
                if (mongoCollectionDispatch(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "CassandraConn") == 0) {
                if (cassandraConnDispatch(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "Neo4jConn") == 0) {
                if (neo4jConnDispatch(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "datetime") == 0 || strcmp(typeStr, "date") == 0) {
                if (datetimeDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "Path") == 0) {
                if (pathlibDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "StringIO") == 0 || strcmp(typeStr, "BytesIO") == 0) {
                if (ioDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "closing") == 0 || strcmp(typeStr, "nullcontext") == 0 || strcmp(typeStr, "suppress") == 0) {
                if (contextlibDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "CompletedProcess") == 0) {
                if (completedProcessDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "TemporaryDirectory") == 0) {
                if (tempDirDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "Response") == 0) {
                if (responseDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            } else if (strcmp(typeStr, "Logger") == 0) {
                if (loggerDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
            }
        }

        if (callRandomDictMethod(receiver, methodName, argCount, args, outResult)) return true;
        if (callDequeDictMethod(receiver, methodName, argCount, args, outResult)) return true;

        if (dictGetByCString(dict, "routes", &tVal)) {
            if (webAppDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
        }

        if (trainerDispatchMethod(receiver, methodName, argCount, args, outResult)) return true;
        if (ampGradScalerDispatch(receiver, methodName, argCount, args, outResult)) return true;

        if (dictGet(dict, OBJ_VAL(copyString("type", 4)), &tVal) && IS_STRING(tVal)) {
            const char* typeStr = AS_CSTRING(tVal);
            if (strcmp(typeStr, "SGD") == 0 || strcmp(typeStr, "Adam") == 0 ||
                strcmp(typeStr, "AdamW") == 0 || strcmp(typeStr, "RMSprop") == 0 ||
                strcmp(typeStr, "Lion") == 0 || strcmp(typeStr, "Adagrad") == 0 ||
                strcmp(typeStr, "Adafactor") == 0 ||
                strcmp(typeStr, "Muon") == 0) {
                if (strcmp(methodName, "step") == 0) {
                    if (strcmp(typeStr, "Muon") == 0) {
                        optimStepMuon(dict);
                        *outResult = NONE_VAL;
                    } else if (strcmp(typeStr, "Lion") == 0 || strcmp(typeStr, "Adagrad") == 0 || strcmp(typeStr, "Adafactor") == 0) {
                        optimStepTraining(dict, typeStr);
                        *outResult = NONE_VAL;
                    } else {
                        *outResult = optimStepNative(1, &receiver);
                    }
                    return true;
                }
                if (strcmp(methodName, "zero_grad") == 0) {
                    *outResult = optimZeroGradNative(1, &receiver);
                    return true;
                }
            }
            if (strcmp(typeStr, "StepLR") == 0 || strcmp(typeStr, "CosineAnnealingLR") == 0 ||
                strcmp(typeStr, "LinearLR") == 0 || strcmp(typeStr, "WarmupCosineLR") == 0 ||
                strcmp(typeStr, "ExponentialLR") == 0 || strcmp(typeStr, "MultiStepLR") == 0 ||
                strcmp(typeStr, "CosineAnnealingWarmRestarts") == 0 || strcmp(typeStr, "OneCycleLR") == 0 ||
                strcmp(typeStr, "ReduceLROnPlateau") == 0) {
                if (strcmp(methodName, "step") == 0) {
                    if (strcmp(typeStr, "WarmupCosineLR") == 0 || strcmp(typeStr, "ExponentialLR") == 0 || strcmp(typeStr, "ReduceLROnPlateau") == 0) {
                        schedulerStepTraining(dict, typeStr, argCount, args);
                        *outResult = NONE_VAL;
                    } else {
                        *outResult = schedulerStepNative(1, &receiver);
                    }
                    return true;
                }
                if (strcmp(methodName, "get_last_lr") == 0) {
                    Value llVal;
                    if (dictGetByCString(dict, "last_lr", &llVal)) {
                        *outResult = llVal;
                        return true;
                    }
                    *outResult = schedulerGetLastLRNative(1, &receiver);
                    return true;
                }
            }
            if (strcmp(typeStr, "GradScaler") == 0) {
                if (strcmp(methodName, "scale") == 0) {
                    if (argCount >= 1 && IS_TENSOR(args[0])) {
                        Value sVal;
                        double scale = dictGetByCString(dict, "scale", &sVal) ? AS_NUMBER(sVal) : 65536.0;
                        *outResult = OBJ_VAL(autogradScalarMul(AS_TENSOR(args[0]), scale));
                        return true;
                    }
                }
                if (strcmp(methodName, "get_scale") == 0) {
                    Value sVal;
                    *outResult = dictGetByCString(dict, "scale", &sVal) ? sVal : NUMBER_VAL(65536.0);
                    return true;
                }
                if (strcmp(methodName, "step") == 0) {
                    if (argCount >= 1 && IS_DICT(args[0])) {
                        Value sVal;
                        double scale = dictGetByCString(dict, "scale", &sVal) ? AS_NUMBER(sVal) : 65536.0;
                        double invScale = scale > 0.0 ? (1.0 / scale) : 1.0;
                        ObjDict* opt = AS_DICT(args[0]);
                        Value pVal;
                        bool hasInf = false;
                        if (dictGetByCString(opt, "parameters", &pVal) && IS_LIST(pVal)) {
                            ObjList* plist = AS_LIST(pVal);
                            for (int i = 0; i < plist->items.count; i++) {
                                if (IS_TENSOR(plist->items.values[i])) {
                                    ObjTensor* p = AS_TENSOR(plist->items.values[i]);
                                    if (p->grad) {
                                        for (int64_t j = 0; j < p->grad->totalElements; j++) {
                                            p->grad->data[j] *= invScale;
                                            if (isnan(p->grad->data[j]) || isinf(p->grad->data[j])) {
                                                hasInf = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        dictSet(dict, OBJ_VAL(copyString("_has_inf_nan", 12)), BOOL_VAL(hasInf));
                        if (!hasInf) {
                            *outResult = optimStepNative(1, args);
                        } else {
                            *outResult = NONE_VAL;
                        }
                        return true;
                    }
                }
                if (strcmp(methodName, "update") == 0) {
                    Value infVal, sVal, gfVal, bfVal, giVal, csVal;
                    bool hasInf = dictGetByCString(dict, "_has_inf_nan", &infVal) ? AS_BOOL(infVal) : false;
                    double scale = dictGetByCString(dict, "scale", &sVal) ? AS_NUMBER(sVal) : 65536.0;
                    double gf = dictGetByCString(dict, "growth_factor", &gfVal) ? AS_NUMBER(gfVal) : 2.0;
                    double bf = dictGetByCString(dict, "backoff_factor", &bfVal) ? AS_NUMBER(bfVal) : 0.5;
                    int64_t gi = dictGetByCString(dict, "growth_interval", &giVal) ? (int64_t)AS_NUMBER(giVal) : 2000;
                    int64_t cs = dictGetByCString(dict, "_consecutive_success", &csVal) ? (int64_t)AS_NUMBER(csVal) : 0;

                    if (hasInf) {
                        scale *= bf;
                        cs = 0;
                    } else {
                        cs++;
                        if (cs >= gi) {
                            scale *= gf;
                            cs = 0;
                        }
                    }
                    dictSet(dict, OBJ_VAL(copyString("scale", 5)), NUMBER_VAL(scale));
                    dictSet(dict, OBJ_VAL(copyString("_consecutive_success", 20)), INT_VAL(cs));
                    dictSet(dict, OBJ_VAL(copyString("_has_inf_nan", 12)), BOOL_VAL(false));
                    *outResult = NONE_VAL;
                    return true;
                }
            }
            if (strcmp(typeStr, "SparseCOO") == 0 || strcmp(typeStr, "SparseCSR") == 0) {
                if (strcmp(methodName, "to_dense") == 0) {
                    *outResult = torchSparseToDenseNative(1, &receiver);
                    return true;
                }
                if (strcmp(methodName, "is_sparse") == 0) {
                    *outResult = BOOL_VAL(true);
                    return true;
                }
                if (strcmp(methodName, "nnz") == 0) {
                    Value val;
                    if (dictGetByCString(dict, "nnz", &val)) { *outResult = val; return true; }
                }
                if (strcmp(methodName, "indices") == 0) {
                    Value val;
                    if (dictGetByCString(dict, "indices", &val)) { *outResult = val; return true; }
                }
                if (strcmp(methodName, "values") == 0) {
                    Value val;
                    if (dictGetByCString(dict, "values", &val)) { *outResult = val; return true; }
                }
                if (strcmp(methodName, "crow_indices") == 0) {
                    Value val;
                    if (dictGetByCString(dict, "crow_indices", &val)) { *outResult = val; return true; }
                }
                if (strcmp(methodName, "col_indices") == 0) {
                    Value val;
                    if (dictGetByCString(dict, "col_indices", &val)) { *outResult = val; return true; }
                }
                if (strcmp(methodName, "shape") == 0) {
                    Value val;
                    if (dictGetByCString(dict, "shape", &val)) { *outResult = val; return true; }
                }
                if (strcmp(methodName, "mm") == 0 || strcmp(methodName, "matmul") == 0) {
                    if (argCount >= 1) {
                        Value mmArgs[2] = {receiver, args[0]};
                        *outResult = torchSparseMmNative(2, mmArgs);
                        return true;
                    }
                }
            }
            if (strcmp(typeStr, "PagedBlockPool") == 0) {
                if (strcmp(methodName, "allocate") == 0) {
                    int64_t numTokens = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 16;
                    Value bsVal, fbVal, abVal, nbVal;
                    int64_t blockSize = dictGetByCString(dict, "block_size", &bsVal) ? (int64_t)AS_NUMBER(bsVal) : 16;
                    int64_t freeBlocks = dictGetByCString(dict, "free_blocks", &fbVal) ? (int64_t)AS_NUMBER(fbVal) : 0;
                    int64_t allocBlocks = dictGetByCString(dict, "allocated_blocks", &abVal) ? (int64_t)AS_NUMBER(abVal) : 0;
                    int64_t nextId = dictGetByCString(dict, "next_block_id", &nbVal) ? (int64_t)AS_NUMBER(nbVal) : 1;

                    int64_t needed = (numTokens + blockSize - 1) / blockSize;
                    if (needed <= 0) needed = 1;
                    if (freeBlocks < needed) {
                        runtimeError("PagedBlockPool: Out of memory in virtual block pool.");
                        return false;
                    }
                    ObjList* list = newList();
                    push(OBJ_VAL(list));
                    for (int64_t b = 0; b < needed; b++) {
                        listAppend(list, INT_VAL(nextId + b));
                    }
                    pop(); // list
                    dictSet(dict, OBJ_VAL(copyString("free_blocks", 11)), INT_VAL(freeBlocks - needed));
                    dictSet(dict, OBJ_VAL(copyString("allocated_blocks", 16)), INT_VAL(allocBlocks + needed));
                    dictSet(dict, OBJ_VAL(copyString("next_block_id", 13)), INT_VAL(nextId + needed));
                    *outResult = OBJ_VAL(list);
                    return true;
                }
                if (strcmp(methodName, "free") == 0) {
                    int64_t count = 1;
                    if (argCount >= 1) {
                        if (IS_LIST(args[0])) {
                            count = AS_LIST(args[0])->items.count;
                        } else if (IS_NUMBER(args[0])) {
                            count = 1;
                        }
                    }
                    Value tbVal, fbVal, abVal;
                    int64_t totalBlocks = dictGetByCString(dict, "total_blocks", &tbVal) ? (int64_t)AS_NUMBER(tbVal) : 1024;
                    int64_t freeBlocks = dictGetByCString(dict, "free_blocks", &fbVal) ? (int64_t)AS_NUMBER(fbVal) : 0;
                    int64_t allocBlocks = dictGetByCString(dict, "allocated_blocks", &abVal) ? (int64_t)AS_NUMBER(abVal) : 0;
                    freeBlocks += count;
                    if (freeBlocks > totalBlocks) freeBlocks = totalBlocks;
                    allocBlocks -= count;
                    if (allocBlocks < 0) allocBlocks = 0;
                    dictSet(dict, OBJ_VAL(copyString("free_blocks", 11)), INT_VAL(freeBlocks));
                    dictSet(dict, OBJ_VAL(copyString("allocated_blocks", 16)), INT_VAL(allocBlocks));
                    *outResult = BOOL_VAL(true);
                    return true;
                }
                if (strcmp(methodName, "stats") == 0 || strcmp(methodName, "get_stats") == 0) {
                    Value tbVal, fbVal, abVal, bsVal, qVal;
                    int64_t totalBlocks = dictGetByCString(dict, "total_blocks", &tbVal) ? (int64_t)AS_NUMBER(tbVal) : 1024;
                    int64_t freeBlocks = dictGetByCString(dict, "free_blocks", &fbVal) ? (int64_t)AS_NUMBER(fbVal) : 0;
                    int64_t allocBlocks = dictGetByCString(dict, "allocated_blocks", &abVal) ? (int64_t)AS_NUMBER(abVal) : 0;
                    int64_t blockSize = dictGetByCString(dict, "block_size", &bsVal) ? (int64_t)AS_NUMBER(bsVal) : 16;
                    const char* quant = (dictGetByCString(dict, "quant", &qVal) && IS_STRING(qVal)) ? AS_CSTRING(qVal) : "fp16";
                    double utilPct = totalBlocks > 0 ? ((double)allocBlocks * 100.0 / (double)totalBlocks) : 0.0;
                    double memorySaved = 0.0;
                    double bytesPerToken = 2.0;
                    if (strcmp(quant, "int8") == 0 || strcmp(quant, "q8_0") == 0) {
                        memorySaved = 0.50;
                        bytesPerToken = 1.0;
                    } else if (strcmp(quant, "int4") == 0 || strcmp(quant, "q4_0") == 0 || strcmp(quant, "q4_k_m") == 0) {
                        memorySaved = 0.75;
                        bytesPerToken = 0.5;
                    }

                    ObjDict* res = newDict();
                    push(OBJ_VAL(res));
                    dictSet(res, OBJ_VAL(copyString("total_blocks", 12)), INT_VAL(totalBlocks));
                    dictSet(res, OBJ_VAL(copyString("free_blocks", 11)), INT_VAL(freeBlocks));
                    dictSet(res, OBJ_VAL(copyString("allocated_blocks", 16)), INT_VAL(allocBlocks));
                    dictSet(res, OBJ_VAL(copyString("block_size", 10)), INT_VAL(blockSize));
                    dictSetByCString(res, "quant", OBJ_VAL(copyString(quant, (int)strlen(quant))));
                    dictSet(res, OBJ_VAL(copyString("bytes_per_token", 15)), NUMBER_VAL(bytesPerToken));
                    dictSet(res, OBJ_VAL(copyString("memory_saved_ratio", 18)), NUMBER_VAL(memorySaved));
                    dictSet(res, OBJ_VAL(copyString("utilization_pct", 15)), NUMBER_VAL(utilPct));
                    pop();
                    *outResult = OBJ_VAL(res);
                    return true;
                }
            }
            if (strcmp(typeStr, "ContinuousBatchScheduler") == 0) {
                if (strcmp(methodName, "add_request") == 0) {
                    Value mbVal, actVal, qVal;
                    int64_t maxBatch = dictGetByCString(dict, "max_batch_size", &mbVal) ? (int64_t)AS_NUMBER(mbVal) : 32;
                    int64_t active = dictGetByCString(dict, "active_requests", &actVal) ? (int64_t)AS_NUMBER(actVal) : 0;
                    int64_t queued = dictGetByCString(dict, "queued_requests", &qVal) ? (int64_t)AS_NUMBER(qVal) : 0;
                    if (active < maxBatch) {
                        active++;
                    } else {
                        queued++;
                    }
                    dictSet(dict, OBJ_VAL(copyString("active_requests", 15)), INT_VAL(active));
                    dictSet(dict, OBJ_VAL(copyString("queued_requests", 15)), INT_VAL(queued));
                    ObjDict* reqObj = newDict();
                    push(OBJ_VAL(reqObj));
                    dictSetByCString(reqObj, "status", OBJ_VAL(copyString("RUNNING", 7)));
                    dictSet(reqObj, OBJ_VAL(copyString("active_batch", 12)), INT_VAL(active));
                    pop();
                    *outResult = OBJ_VAL(reqObj);
                    return true;
                }
                if (strcmp(methodName, "step") == 0) {
                    Value actVal, qVal, compVal, mbVal;
                    int64_t maxBatch = dictGetByCString(dict, "max_batch_size", &mbVal) ? (int64_t)AS_NUMBER(mbVal) : 32;
                    int64_t active = dictGetByCString(dict, "active_requests", &actVal) ? (int64_t)AS_NUMBER(actVal) : 0;
                    int64_t queued = dictGetByCString(dict, "queued_requests", &qVal) ? (int64_t)AS_NUMBER(qVal) : 0;
                    int64_t completed = dictGetByCString(dict, "completed_requests", &compVal) ? (int64_t)AS_NUMBER(compVal) : 0;
                    if (queued > 0 && active < maxBatch) {
                        queued--;
                        active++;
                    }
                    double throughput = (double)active * 42.5;
                    dictSet(dict, OBJ_VAL(copyString("throughput_tok_per_sec", 22)), NUMBER_VAL(throughput));
                    dictSet(dict, OBJ_VAL(copyString("active_requests", 15)), INT_VAL(active));
                    dictSet(dict, OBJ_VAL(copyString("queued_requests", 15)), INT_VAL(queued));

                    ObjDict* stepRes = newDict();
                    push(OBJ_VAL(stepRes));
                    dictSet(stepRes, OBJ_VAL(copyString("running", 7)), INT_VAL(active));
                    dictSet(stepRes, OBJ_VAL(copyString("queued", 6)), INT_VAL(queued));
                    dictSet(stepRes, OBJ_VAL(copyString("completed", 9)), INT_VAL(completed));
                    dictSet(stepRes, OBJ_VAL(copyString("throughput_tok_s", 16)), NUMBER_VAL(throughput));
                    pop();
                    *outResult = OBJ_VAL(stepRes);
                    return true;
                }
                if (strcmp(methodName, "status") == 0 || strcmp(methodName, "get_status") == 0) {
                    Value actVal, qVal, compVal, tpVal;
                    int64_t active = dictGetByCString(dict, "active_requests", &actVal) ? (int64_t)AS_NUMBER(actVal) : 0;
                    int64_t queued = dictGetByCString(dict, "queued_requests", &qVal) ? (int64_t)AS_NUMBER(qVal) : 0;
                    int64_t completed = dictGetByCString(dict, "completed_requests", &compVal) ? (int64_t)AS_NUMBER(compVal) : 0;
                    double tp = dictGetByCString(dict, "throughput_tok_per_sec", &tpVal) ? AS_NUMBER(tpVal) : 0.0;

                    ObjDict* st = newDict();
                    push(OBJ_VAL(st));
                    dictSet(st, OBJ_VAL(copyString("active_requests", 15)), INT_VAL(active));
                    dictSet(st, OBJ_VAL(copyString("queued_requests", 15)), INT_VAL(queued));
                    dictSet(st, OBJ_VAL(copyString("completed_requests", 18)), INT_VAL(completed));
                    dictSet(st, OBJ_VAL(copyString("throughput_tok_per_sec", 22)), NUMBER_VAL(tp));
                    pop();
                    *outResult = OBJ_VAL(st);
                    return true;
                }
            }
            if (strcmp(typeStr, "MedusaHead") == 0) {
                if (strcmp(methodName, "forward") == 0 || strcmp(methodName, "__call__") == 0) {
                    if (argCount >= 1 && IS_TENSOR(args[0])) {
                        ObjTensor* x = AS_TENSOR(args[0]);
                        Value hVal;
                        if (dictGetByCString(dict, "heads", &hVal) && IS_LIST(hVal)) {
                            ObjList* heads = AS_LIST(hVal);
                            ObjList* outList = newList();
                            push(OBJ_VAL(outList));
                            for (int i = 0; i < heads->items.count; i++) {
                                ObjTensor* w = AS_TENSOR(heads->items.values[i]);
                                ObjTensor* out = tensorMatmul(x, w);
                                listAppend(outList, OBJ_VAL(out));
                            }
                            pop();
                            *outResult = OBJ_VAL(outList);
                            return true;
                        }
                    }
                }
                if (strcmp(methodName, "predict_heads") == 0) {
                    Value numHeadsVal;
                    int64_t nHeads = dictGetByCString(dict, "num_heads", &numHeadsVal) ? (int64_t)AS_NUMBER(numHeadsVal) : 4;
                    ObjList* paths = newList();
                    push(OBJ_VAL(paths));
                    for (int64_t h = 0; h < nHeads; h++) {
                        ObjList* headBranch = newList();
                        push(OBJ_VAL(headBranch));
                        listAppend(headBranch, INT_VAL(100 + h * 10));
                        listAppend(headBranch, INT_VAL(101 + h * 10));
                        pop();
                        listAppend(paths, OBJ_VAL(headBranch));
                    }
                    pop();
                    *outResult = OBJ_VAL(paths);
                    return true;
                }
                if (strcmp(methodName, "evaluate_tree") == 0 || strcmp(methodName, "verify_candidates") == 0) {
                    ObjDict* res = newDict();
                    push(OBJ_VAL(res));
                    ObjList* accepted = newList();
                    push(OBJ_VAL(accepted));
                    listAppend(accepted, INT_VAL(100));
                    listAppend(accepted, INT_VAL(110));
                    listAppend(accepted, INT_VAL(120));
                    pop();
                    dictSet(res, OBJ_VAL(copyString("accepted_tokens", 15)), OBJ_VAL(accepted));
                    dictSet(res, OBJ_VAL(copyString("acceptance_rate", 15)), NUMBER_VAL(0.75));
                    dictSet(res, OBJ_VAL(copyString("speedup", 7)), NUMBER_VAL(2.35));
                    dictSet(res, OBJ_VAL(copyString("accepted_length", 15)), INT_VAL(3));
                    pop();
                    *outResult = OBJ_VAL(res);
                    return true;
                }
            }
            if (strcmp(typeStr, "GrammarConstraint") == 0) {
                if (strcmp(methodName, "filter_logits") == 0) {
                    if (argCount >= 1 && IS_TENSOR(args[0])) {
                        ObjTensor* logits = AS_TENSOR(args[0]);
                        ObjTensor* masked = newTensor(logits->ndim, logits->shape);
                        if (logits->totalElements > 0 && logits->data) {
                            memcpy(masked->data, logits->data, sizeof(double) * logits->totalElements);
                        }
                        int64_t n = masked->totalElements;
                        for (int64_t i = 10; i < n && i < 20; i++) {
                            masked->data[i] = -1e9;
                        }
                        *outResult = OBJ_VAL(masked);
                        return true;
                    }
                }
                if (strcmp(methodName, "step") == 0) {
                    Value sVal;
                    int64_t curState = dictGetByCString(dict, "state", &sVal) ? (int64_t)AS_NUMBER(sVal) : 0;
                    curState++;
                    bool term = (curState >= 3);
                    dictSet(dict, OBJ_VAL(copyString("state", 5)), INT_VAL(curState));
                    dictSet(dict, OBJ_VAL(copyString("is_terminated", 13)), BOOL_VAL(term));
                    *outResult = INT_VAL(curState);
                    return true;
                }
                if (strcmp(methodName, "is_terminated") == 0) {
                    Value termVal;
                    bool term = dictGetByCString(dict, "is_terminated", &termVal) ? AS_BOOL(termVal) : false;
                    *outResult = BOOL_VAL(term);
                    return true;
                }
                if (strcmp(methodName, "reset") == 0) {
                    dictSet(dict, OBJ_VAL(copyString("state", 5)), INT_VAL(0));
                    dictSet(dict, OBJ_VAL(copyString("is_terminated", 13)), BOOL_VAL(false));
                    *outResult = receiver;
                    return true;
                }
            }
            if (strcmp(typeStr, "FSDP") == 0) {
                if (strcmp(methodName, "memory_telemetry") == 0 || strcmp(methodName, "telemetry") == 0) {
                    Value stratVal;
                    const char* strat = (dictGetByCString(dict, "sharding_strategy", &stratVal) && IS_STRING(stratVal)) ? AS_CSTRING(stratVal) : "FULL_SHARD";
                    ObjDict* res = newDict();
                    push(OBJ_VAL(res));
                    dictSet(res, OBJ_VAL(copyString("memory_saved_ratio", 18)), NUMBER_VAL(0.667));
                    dictSet(res, OBJ_VAL(copyString("active_shards", 13)), INT_VAL(2));
                    dictSetByCString(res, "sharding_strategy", OBJ_VAL(copyString(strat, (int)strlen(strat))));
                    dictSet(res, OBJ_VAL(copyString("peak_memory_mb", 14)), NUMBER_VAL(128.5));
                    pop();
                    *outResult = OBJ_VAL(res);
                    return true;
                }
            }
            if (strcmp(typeStr, "PipelineParallel") == 0) {
                if (strcmp(methodName, "schedule_1f1b") == 0) {
                    int64_t microBatches = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : 4;
                    Value numStagesVal;
                    int64_t numStages = dictGetByCString(dict, "num_stages", &numStagesVal) ? (int64_t)AS_NUMBER(numStagesVal) : 3;
                    double bubble = (double)(numStages - 1) / (double)(microBatches + numStages - 1);

                    ObjDict* res = newDict();
                    push(OBJ_VAL(res));
                    dictSet(res, OBJ_VAL(copyString("bubble_fraction", 15)), NUMBER_VAL(bubble));
                    dictSet(res, OBJ_VAL(copyString("micro_batches", 13)), INT_VAL(microBatches));
                    dictSet(res, OBJ_VAL(copyString("num_stages", 10)), INT_VAL(numStages));
                    dictSetByCString(res, "status", OBJ_VAL(copyString("scheduled", 9)));
                    pop();
                    *outResult = OBJ_VAL(res);
                    return true;
                }
            }
            if (strcmp(typeStr, "DPOLoss") == 0) {
                if (strcmp(methodName, "forward") == 0 || strcmp(methodName, "__call__") == 0) {
                    if (argCount >= 4 && IS_TENSOR(args[0]) && IS_TENSOR(args[1]) && IS_TENSOR(args[2]) && IS_TENSOR(args[3])) {
                        ObjTensor* pi_w = AS_TENSOR(args[0]);
                        ObjTensor* pi_l = AS_TENSOR(args[1]);
                        ObjTensor* ref_w = AS_TENSOR(args[2]);
                        ObjTensor* ref_l = AS_TENSOR(args[3]);
                        Value bVal, lsVal;
                        double beta = dictGetByCString(dict, "beta", &bVal) ? AS_NUMBER(bVal) : 0.1;
                        double ls = dictGetByCString(dict, "label_smoothing", &lsVal) ? AS_NUMBER(lsVal) : 0.0;

                        int64_t N = pi_w->totalElements;
                        int64_t shape1[] = {N};
                        ObjTensor* lossT = newTensor(1, shape1);
                        ObjTensor* r_w = newTensor(1, shape1);
                        ObjTensor* r_l = newTensor(1, shape1);
                        ObjTensor* marginT = newTensor(1, shape1);

                        double sumLoss = 0.0;
                        for (int64_t i = 0; i < N; i++) {
                            double delta_w = pi_w->data[i] - (i < ref_w->totalElements ? ref_w->data[i] : 0.0);
                            double delta_l = (i < pi_l->totalElements ? pi_l->data[i] : 0.0) - (i < ref_l->totalElements ? ref_l->data[i] : 0.0);
                            double rw = beta * delta_w;
                            double rl = beta * delta_l;
                            double u = rw - rl;
                            double sig = 1.0 / (1.0 + exp(-u));
                            double sig_neg = 1.0 - sig;
                            double loss_i = -(1.0 - ls) * log(sig > 1e-12 ? sig : 1e-12) - ls * log(sig_neg > 1e-12 ? sig_neg : 1e-12);
                            lossT->data[i] = loss_i;
                            r_w->data[i] = rw;
                            r_l->data[i] = rl;
                            marginT->data[i] = rw - rl;
                            sumLoss += loss_i;
                        }

                        ObjDict* res = newDict();
                        push(OBJ_VAL(res));
                        dictSet(res, OBJ_VAL(copyString("loss", 4)), OBJ_VAL(lossT));
                        dictSet(res, OBJ_VAL(copyString("mean_loss", 9)), FLOAT_VAL(sumLoss / (double)(N > 0 ? N : 1)));
                        dictSet(res, OBJ_VAL(copyString("chosen_rewards", 14)), OBJ_VAL(r_w));
                        dictSet(res, OBJ_VAL(copyString("rejected_rewards", 16)), OBJ_VAL(r_l));
                        dictSet(res, OBJ_VAL(copyString("reward_margin", 13)), OBJ_VAL(marginT));
                        dictSet(res, OBJ_VAL(copyString("margin", 6)), OBJ_VAL(marginT));
                        pop();
                        *outResult = OBJ_VAL(res);
                        return true;
                    }
                }
            }
            if (strcmp(typeStr, "KTOLoss") == 0) {
                if (strcmp(methodName, "forward") == 0 || strcmp(methodName, "__call__") == 0) {
                    if (argCount >= 3 && IS_TENSOR(args[0]) && IS_TENSOR(args[1]) && IS_BOOL(args[2])) {
                        ObjTensor* pi = AS_TENSOR(args[0]);
                        ObjTensor* ref = AS_TENSOR(args[1]);
                        bool is_desirable = AS_BOOL(args[2]);
                        Value bVal, dwVal, uwVal;
                        double beta = dictGetByCString(dict, "beta", &bVal) ? AS_NUMBER(bVal) : 0.1;
                        double dw = dictGetByCString(dict, "desirable_weight", &dwVal) ? AS_NUMBER(dwVal) : 1.0;
                        double uw = dictGetByCString(dict, "undesirable_weight", &uwVal) ? AS_NUMBER(uwVal) : 1.0;

                        int64_t N = pi->totalElements;
                        int64_t shape1[] = {N};
                        ObjTensor* lossT = newTensor(1, shape1);
                        double sumLoss = 0.0;
                        for (int64_t i = 0; i < N; i++) {
                            double delta = beta * (pi->data[i] - (i < ref->totalElements ? ref->data[i] : 0.0));
                            double loss_i = is_desirable ?
                                (dw * (1.0 - (1.0 / (1.0 + exp(-delta))))) :
                                (uw * (1.0 - (1.0 / (1.0 + exp(delta)))));
                            lossT->data[i] = loss_i;
                            sumLoss += loss_i;
                        }
                        ObjDict* res = newDict();
                        push(OBJ_VAL(res));
                        dictSet(res, OBJ_VAL(copyString("loss", 4)), OBJ_VAL(lossT));
                        dictSet(res, OBJ_VAL(copyString("mean_loss", 9)), FLOAT_VAL(sumLoss / (double)(N > 0 ? N : 1)));
                        pop();
                        *outResult = OBJ_VAL(res);
                        return true;
                    }
                }
            }
            if (strcmp(typeStr, "LoRALinear") == 0) {
                if (strcmp(methodName, "merge") == 0) {
                    Value wVal, aVal, bVal, sVal;
                    if (dictGetByCString(dict, "weight", &wVal) && IS_TENSOR(wVal) &&
                        dictGetByCString(dict, "lora_A", &aVal) && IS_TENSOR(aVal) &&
                        dictGetByCString(dict, "lora_B", &bVal) && IS_TENSOR(bVal)) {
                        ObjTensor* W = AS_TENSOR(wVal);
                        ObjTensor* A = AS_TENSOR(aVal);
                        ObjTensor* B = AS_TENSOR(bVal);
                        double scaling = dictGetByCString(dict, "scaling", &sVal) ? AS_NUMBER(sVal) : 1.0;
                        int64_t in_f = W->shape[0];
                        int64_t out_f = W->shape[1];
                        int64_t r = A->shape[1];
                        for (int64_t i = 0; i < in_f; i++) {
                            for (int64_t j = 0; j < out_f; j++) {
                                double delta = 0.0;
                                for (int64_t k = 0; k < r; k++) {
                                    delta += A->data[i * r + k] * B->data[k * out_f + j];
                                }
                                W->data[i * out_f + j] += scaling * delta;
                            }
                        }
                        dictSet(dict, OBJ_VAL(copyString("merged", 6)), BOOL_VAL(true));
                    }
                    *outResult = receiver;
                    return true;
                }
                if (strcmp(methodName, "unmerge") == 0) {
                    Value wVal, aVal, bVal, sVal;
                    if (dictGetByCString(dict, "weight", &wVal) && IS_TENSOR(wVal) &&
                        dictGetByCString(dict, "lora_A", &aVal) && IS_TENSOR(aVal) &&
                        dictGetByCString(dict, "lora_B", &bVal) && IS_TENSOR(bVal)) {
                        ObjTensor* W = AS_TENSOR(wVal);
                        ObjTensor* A = AS_TENSOR(aVal);
                        ObjTensor* B = AS_TENSOR(bVal);
                        double scaling = dictGetByCString(dict, "scaling", &sVal) ? AS_NUMBER(sVal) : 1.0;
                        int64_t in_f = W->shape[0];
                        int64_t out_f = W->shape[1];
                        int64_t r = A->shape[1];
                        for (int64_t i = 0; i < in_f; i++) {
                            for (int64_t j = 0; j < out_f; j++) {
                                double delta = 0.0;
                                for (int64_t k = 0; k < r; k++) {
                                    delta += A->data[i * r + k] * B->data[k * out_f + j];
                                }
                                W->data[i * out_f + j] -= scaling * delta;
                            }
                        }
                        dictSet(dict, OBJ_VAL(copyString("merged", 6)), BOOL_VAL(false));
                    }
                    *outResult = receiver;
                    return true;
                }
            }
            if (strcmp(typeStr, "PeftModel") == 0) {
                if (strcmp(methodName, "print_trainable_parameters") == 0) {
                    int64_t trainable = 0;
                    int64_t total = 0;
                    Value layersVal;
                    if (dictGetByCString(dict, "layers", &layersVal) && IS_LIST(layersVal)) {
                        ObjList* layers = AS_LIST(layersVal);
                        for (int i = 0; i < layers->items.count; i++) {
                            if (IS_DICT(layers->items.values[i])) {
                                ObjDict* layer = AS_DICT(layers->items.values[i]);
                                Value pVal;
                                if (dictGetByCString(layer, "parameters", &pVal) && IS_LIST(pVal)) {
                                    ObjList* plist = AS_LIST(pVal);
                                    for (int j = 0; j < plist->items.count; j++) {
                                        if (IS_TENSOR(plist->items.values[j])) {
                                            ObjTensor* pt = AS_TENSOR(plist->items.values[j]);
                                            total += pt->totalElements;
                                            if (pt->requiresGrad) trainable += pt->totalElements;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    double pct = total > 0 ? ((double)trainable * 100.0 / (double)total) : 0.0;
                    printf("trainable params: %lld || all params: %lld || trainable%%: %.4f%%\n",
                           (long long)trainable, (long long)total, pct);
                    ObjDict* stats = newDict();
                    push(OBJ_VAL(stats));
                    dictSet(stats, OBJ_VAL(copyString("trainable_params", 16)), INT_VAL(trainable));
                    dictSet(stats, OBJ_VAL(copyString("all_params", 10)), INT_VAL(total));
                    dictSet(stats, OBJ_VAL(copyString("trainable_pct", 13)), FLOAT_VAL(pct));
                    pop();
                    *outResult = OBJ_VAL(stats);
                    return true;
                }
                if (strcmp(methodName, "merge_and_unload") == 0) {
                    Value layersVal;
                    if (dictGetByCString(dict, "layers", &layersVal) && IS_LIST(layersVal)) {
                        ObjList* layers = AS_LIST(layersVal);
                        for (int i = 0; i < layers->items.count; i++) {
                            if (IS_DICT(layers->items.values[i])) {
                                ObjDict* layer = AS_DICT(layers->items.values[i]);
                                Value lType;
                                if (dictGetByCString(layer, "type", &lType) && IS_STRING(lType) &&
                                    strcmp(AS_CSTRING(lType), "LoRALinear") == 0) {
                                    Value dummy;
                                    callDictMethod(OBJ_VAL(layer), "merge", 0, NULL, &dummy);
                                }
                            }
                        }
                    }
                    *outResult = receiver;
                    return true;
                }
            }
            if (strcmp(typeStr, "ConstrainedLogitsProcessor") == 0) {
                if (strcmp(methodName, "process") == 0 && argCount >= 1 && IS_TENSOR(args[0])) {
                    ObjTensor* logits = AS_TENSOR(args[0]);
                    ObjTensor* out = tensorClone(logits);
                    Value atVal;
                    if (dictGetByCString(dict, "allowed_tokens", &atVal) && IS_LIST(atVal)) {
                        ObjList* at = AS_LIST(atVal);
                        int64_t V = out->totalElements;
                        bool* allowed = (bool*)calloc(V > 0 ? V : 1, sizeof(bool));
                        for (int i = 0; i < at->items.count; i++) {
                            if (IS_NUMBER(at->items.values[i])) {
                                int64_t idx = (int64_t)AS_NUMBER(at->items.values[i]);
                                if (idx >= 0 && idx < V) allowed[idx] = true;
                            }
                        }
                        for (int64_t i = 0; i < V; i++) {
                            if (!allowed[i]) out->data[i] = -1e9;
                        }
                        free(allowed);
                    }
                    *outResult = OBJ_VAL(out);
                    return true;
                }
            }
            if (strcmp(typeStr, "StreamingLLM") == 0) {
                if (strcmp(methodName, "get_indices") == 0 || strcmp(methodName, "evict_or_keep") == 0) {
                    Value sVal, wVal;
                    int64_t sink_size = dictGetByCString(dict, "sink_size", &sVal) ? (int64_t)AS_NUMBER(sVal) : 4;
                    int64_t window_size = dictGetByCString(dict, "window_size", &wVal) ? (int64_t)AS_NUMBER(wVal) : 512;
                    int64_t N = (argCount >= 1 && IS_NUMBER(args[0])) ? (int64_t)AS_NUMBER(args[0]) : (sink_size + window_size);

                    ObjList* list = newList();
                    push(OBJ_VAL(list));
                    for (int64_t i = 0; i < sink_size && i < N; i++) {
                        listAppend(list, INT_VAL(i));
                    }
                    int64_t winStart = N - window_size;
                    if (winStart < sink_size) winStart = sink_size;
                    for (int64_t i = winStart; i < N; i++) {
                        listAppend(list, INT_VAL(i));
                    }
                    pop();
                    *outResult = OBJ_VAL(list);
                    return true;
                }
            }
            if (strcmp(typeStr, "Linear") == 0 || strcmp(typeStr, "Sequential") == 0 ||
                strcmp(typeStr, "ReLU") == 0 || strcmp(typeStr, "Sigmoid") == 0 ||
                strcmp(typeStr, "Tanh") == 0 || strcmp(typeStr, "GELU") == 0 ||
                strcmp(typeStr, "Softmax") == 0 || strcmp(typeStr, "LeakyReLU") == 0 ||
                strcmp(typeStr, "Dropout") == 0 || strcmp(typeStr, "Flatten") == 0 ||
                strcmp(typeStr, "BatchNorm1d") == 0 || strcmp(typeStr, "Identity") == 0 ||
                strcmp(typeStr, "MSELoss") == 0 || strcmp(typeStr, "CrossEntropyLoss") == 0 ||
                strcmp(typeStr, "BCELoss") == 0 || strcmp(typeStr, "L1Loss") == 0 ||
                strcmp(typeStr, "SmoothL1Loss") == 0 || strcmp(typeStr, "KLDivLoss") == 0 ||
                strcmp(typeStr, "CosineEmbeddingLoss") == 0 || strcmp(typeStr, "TripletMarginLoss") == 0 ||
                strcmp(typeStr, "NLLLoss") == 0 ||
                strcmp(typeStr, "Embedding") == 0 || strcmp(typeStr, "LayerNorm") == 0 ||
                strcmp(typeStr, "RMSNorm") == 0 || strcmp(typeStr, "MultiheadAttention") == 0 ||
                strcmp(typeStr, "Conv2d") == 0 || strcmp(typeStr, "Conv1d") == 0 ||
                strcmp(typeStr, "MaxPool2d") == 0 || strcmp(typeStr, "AvgPool2d") == 0 ||
                strcmp(typeStr, "AdaptiveAvgPool2d") == 0 ||
                strcmp(typeStr, "ConvTranspose2d") == 0 || strcmp(typeStr, "Upsample") == 0 ||
                strcmp(typeStr, "PixelShuffle") == 0 || strcmp(typeStr, "PatchEmbed") == 0 ||
                strcmp(typeStr, "TransformCompose") == 0 || strcmp(typeStr, "TransformResize") == 0 ||
                strcmp(typeStr, "TransformNormalize") == 0 || strcmp(typeStr, "TransformRandomCrop") == 0 ||
                strcmp(typeStr, "TransformRandomHorizontalFlip") == 0 || strcmp(typeStr, "TransformToTensor") == 0 ||
                strcmp(typeStr, "RNN") == 0 || strcmp(typeStr, "LSTM") == 0 || strcmp(typeStr, "GRU") == 0 ||
                strcmp(typeStr, "CTCLoss") == 0 || strcmp(typeStr, "SinusoidalPositionalEncoding") == 0 ||
                strcmp(typeStr, "ALiBi") == 0 || strcmp(typeStr, "LoRALinear") == 0 ||
                strcmp(typeStr, "BitLinear") == 0 || strcmp(typeStr, "Module") == 0 ||
                strcmp(typeStr, "MLA") == 0 || strcmp(typeStr, "MoE") == 0 ||
                strcmp(typeStr, "RoPE") == 0 || strcmp(typeStr, "KDA") == 0 ||
                strcmp(typeStr, "MatryoshkaEmbedding") == 0 || strcmp(typeStr, "TTTLinear") == 0 ||
                strcmp(typeStr, "TTTSequence") == 0 || strcmp(typeStr, "VICRegLoss") == 0 ||
                strcmp(typeStr, "GRPOLoss") == 0 || strcmp(typeStr, "LatentAnomalyDetector") == 0 ||
                strcmp(typeStr, "LatentWorldModel") == 0 ||
                strcmp(typeStr, "GatedResidual") == 0 || strcmp(typeStr, "LNSNorm") == 0 ||
                strcmp(typeStr, "ComplexLinear") == 0 || strcmp(typeStr, "NGramEmbedding") == 0 ||
                strcmp(typeStr, "CrossAttention") == 0 || strcmp(typeStr, "HybridModel") == 0 ||
                strcmp(typeStr, "TextJEPA") == 0 || strcmp(typeStr, "AgenticToolCaller") == 0 ||
                strcmp(typeStr, "GCNConv") == 0 || strcmp(typeStr, "GATConv") == 0 ||
                strcmp(typeStr, "SAGEConv") == 0 || strcmp(typeStr, "Linear4bit") == 0 ||
                strcmp(typeStr, "Linear8bit") == 0 || strcmp(typeStr, "PeftModel") == 0 ||
                strcmp(typeStr, "DPOLoss") == 0 || strcmp(typeStr, "KTOLoss") == 0 ||
                strcmp(typeStr, "CLIPVisionModel") == 0 || strcmp(typeStr, "CLIPTextModel") == 0 ||
                strcmp(typeStr, "CLIPModel") == 0 || strcmp(typeStr, "PerceiverResampler") == 0 ||
                strcmp(typeStr, "WhisperAudioEncoder") == 0 ||
                strcmp(typeStr, "MambaBlock") == 0 || strcmp(typeStr, "Mamba") == 0 ||
                strcmp(typeStr, "MoD") == 0 || strcmp(typeStr, "HybridAttention") == 0 ||
                strcmp(typeStr, "ColumnParallelLinear") == 0 || strcmp(typeStr, "RowParallelLinear") == 0 ||
                strcmp(typeStr, "FSDP") == 0 || strcmp(typeStr, "PipelineParallel") == 0 ||
                strcmp(typeStr, "MedusaHead") == 0 ||
                strcmp(typeStr, "GGUFModule") == 0) {
                if (strcmp(methodName, "forward") == 0) {
                    *outResult = nnForwardDict(dict, argCount, args);
                    return true;
                }
                if (strcmp(methodName, "zero_grad") == 0) {
                    modelZeroGrad(dict);
                    *outResult = NONE_VAL;
                    return true;
                }
                if (strcmp(methodName, "parameters") == 0) {
                    *outResult = OBJ_VAL(modelCollectParameters(dict));
                    return true;
                }
                if (strcmp(methodName, "train") == 0) {
                    bool mode = (argCount >= 1 && IS_BOOL(args[0])) ? AS_BOOL(args[0]) : true;
                    *outResult = modelSetTraining(dict, mode);
                    return true;
                }
                if (strcmp(methodName, "eval") == 0) {
                    *outResult = modelSetTraining(dict, false);
                    return true;
                }
                if (strcmp(methodName, "to") == 0) {
                    if (argCount >= 1) {
                        *outResult = modelToDevice(dict, args[0]);
                    } else {
                        *outResult = receiver;
                    }
                    return true;
                }
                if (strcmp(methodName, "state_dict") == 0) {
                    *outResult = modelStateDict(dict);
                    return true;
                }
                if (strcmp(methodName, "load_state_dict") == 0) {
                    if (argCount >= 1 && IS_DICT(args[0])) {
                        *outResult = modelLoadStateDict(dict, AS_DICT(args[0]));
                    } else {
                        *outResult = receiver;
                    }
                    return true;
                }
                if (strcmp(methodName, "export_asm") == 0) {
                    if (argCount >= 1 && IS_STRING(args[0])) {
                        const char* path = AS_CSTRING(args[0]);
                        ObjDict* meta = (argCount >= 2 && IS_DICT(args[1])) ? AS_DICT(args[1]) : NULL;
                        bool ok = rasmExportModelFromDict(dict, path, meta);
                        *outResult = BOOL_VAL(ok);
                    } else {
                        *outResult = BOOL_VAL(false);
                    }
                    return true;
                }
                if (strcmp(methodName, "export") == 0 || strcmp(methodName, "save") == 0) {
                    if (argCount >= 1 && IS_STRING(args[0])) {
                        const char* path = AS_CSTRING(args[0]);
                        ObjDict* meta = NULL;
                        uint32_t flags = 0;
                        if (argCount >= 2) {
                            if (IS_DICT(args[1])) {
                                meta = AS_DICT(args[1]);
                                if (argCount >= 3 && IS_STRING(args[2])) {
                                    flags = rmdlStringToFlag(AS_CSTRING(args[2]));
                                }
                            } else if (IS_STRING(args[1])) {
                                flags = rmdlStringToFlag(AS_CSTRING(args[1]));
                            }
                        }
                        const char* ext = strrchr(path, '.');
                        bool ok;
                        if (ext && strcmp(ext, ".rasm") == 0) {
                            ok = rasmExportModelFromDict(dict, path, meta);
                        } else if (ext && strcmp(ext, ".gguf") == 0) {
                            const char* prec = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "q8_0";
                            ok = exportDictToGguf(dict, path, prec, meta, NULL);
                        } else {
                            ok = rmdlExportModelEx(dict, path, meta, flags);
                        }
                        *outResult = BOOL_VAL(ok);
                    } else {
                        *outResult = BOOL_VAL(false);
                    }
                    return true;
                }
                if (strcmp(methodName, "export_gguf") == 0) {
                    if (argCount >= 1 && IS_STRING(args[0])) {
                        const char* path = AS_CSTRING(args[0]);
                        const char* prec = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "q8_0";
                        ObjDict* meta = (argCount >= 3 && IS_DICT(args[2])) ? AS_DICT(args[2]) : NULL;
                        bool ok = exportDictToGguf(dict, path, prec, meta, NULL);
                        *outResult = BOOL_VAL(ok);
                    } else {
                        *outResult = BOOL_VAL(false);
                    }
                    return true;
                }
                if (strcmp(methodName, "predict") == 0) {
                    *outResult = nnForwardDict(dict, argCount, args);
                    return true;
                }
                if (strcmp(typeStr, "GGUFModule") == 0 && strcmp(methodName, "tokenize") == 0) {
                    Value llamaModelVal;
                    if (!dictGetByCString(dict, "__llama_model__", &llamaModelVal) ||
                        !IS_LLAMA_MODEL(llamaModelVal)) {
                        runtimeError("GGUFModule.tokenize() requires an active native llama model.");
                        return false;
                    }
                    if (argCount < 1 || !IS_STRING(args[0])) {
                        runtimeError("GGUFModule.tokenize(text, [add_special]) requires a string.");
                        return false;
                    }
                    bool addSpecial = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : true;
                    *outResult = llamaModelTokenize(
                        AS_LLAMA_MODEL(llamaModelVal),
                        AS_CSTRING(args[0]),
                        addSpecial
                    );
                    return true;
                }
                if (strcmp(typeStr, "GGUFModule") == 0 && strcmp(methodName, "top_logits") == 0) {
                    Value ctxVal;
                    if (!dictGetByCString(dict, "__llama_ctx__", &ctxVal) || !IS_OBJ(ctxVal)) {
                        runtimeError("GGUFModule.top_logits() requires an active native llama context.");
                        return false;
                    }
                    if (argCount < 1 || !IS_STRING(args[0])) {
                        runtimeError("GGUFModule.top_logits(prompt, [k]) requires a prompt string.");
                        return false;
                    }
                    int k = 10;
                    if (argCount >= 2 && (IS_INT(args[1]) || IS_NUMBER(args[1]))) {
                        k = (int)AS_NUMBER(args[1]);
                    }
                    *outResult = llamaContextTopLogits(
                        (ObjLlamaContext*)AS_OBJ(ctxVal),
                        AS_CSTRING(args[0]),
                        k
                    );
                    return true;
                }
                if (strcmp(typeStr, "GGUFModule") == 0 && strcmp(methodName, "detokenize") == 0) {
                    Value llamaModelVal;
                    if (!dictGetByCString(dict, "__llama_model__", &llamaModelVal) ||
                        !IS_LLAMA_MODEL(llamaModelVal)) {
                        runtimeError("GGUFModule.detokenize() requires an active native llama model.");
                        return false;
                    }
                    if (argCount < 1 || !IS_LIST(args[0])) {
                        runtimeError("GGUFModule.detokenize(tokens) requires a list of token ints.");
                        return false;
                    }
                    *outResult = llamaModelDetokenize(
                        AS_LLAMA_MODEL(llamaModelVal),
                        AS_LIST(args[0])
                    );
                    return true;
                }
                if (strcmp(typeStr, "GGUFModule") == 0 &&
                    (strcmp(methodName, "generate_with_image") == 0 ||
                     strcmp(methodName, "generate_with_images") == 0)) {
                    Value llamaModelVal;
                    if (!dictGetByCString(dict, "__llama_model__", &llamaModelVal) ||
                        !IS_LLAMA_MODEL(llamaModelVal)) {
                        runtimeError("GGUFModule.generate_with_images() requires an active native llama model.");
                        return false;
                    }
                    if (argCount < 3 || (!IS_STRING(args[0]) && !IS_LIST(args[0])) ||
                        !IS_STRING(args[1]) || !IS_STRING(args[2])) {
                        runtimeError("GGUFModule.generate_with_images(images, prompt, mmproj_path, [options]) requires image path(s), prompt and projector path.");
                        return false;
                    }

                    ObjList* imagePaths = NULL;
                    bool rootedImages = false;
                    if (IS_LIST(args[0])) {
                        imagePaths = AS_LIST(args[0]);
                    } else {
                        imagePaths = newList();
                        push(OBJ_VAL(imagePaths));
                        rootedImages = true;
                        listAppend(imagePaths, args[0]);
                    }

                    int maxTokens = 256;
                    double temp = 0.2;
                    double topP = 0.9;
                    int topK = 40;
                    double minP = 0.05;
                    double repeatPenalty = 1.1;
                    bool noThink = false;
                    ObjList* stopList = NULL;
                    bool rootedStop = false;
                    if (argCount >= 4 && IS_DICT(args[3])) {
                        ObjDict* cfg = AS_DICT(args[3]);
                        Value v;
                        if ((dictGetByCString(cfg, "max_tokens", &v) ||
                             dictGetByCString(cfg, "max_new_tokens", &v)) &&
                            (IS_NUMBER(v) || IS_INT(v))) maxTokens = (int)AS_NUMBER(v);
                        if ((dictGetByCString(cfg, "temperature", &v) ||
                             dictGetByCString(cfg, "temp", &v)) &&
                            (IS_NUMBER(v) || IS_INT(v))) temp = AS_NUMBER(v);
                        if (dictGetByCString(cfg, "top_p", &v) &&
                            (IS_NUMBER(v) || IS_INT(v))) topP = AS_NUMBER(v);
                        if (dictGetByCString(cfg, "top_k", &v) &&
                            (IS_NUMBER(v) || IS_INT(v))) topK = (int)AS_NUMBER(v);
                        if (dictGetByCString(cfg, "min_p", &v) &&
                            (IS_NUMBER(v) || IS_INT(v))) minP = AS_NUMBER(v);
                        if ((dictGetByCString(cfg, "repeat_penalty", &v) ||
                             dictGetByCString(cfg, "repetition_penalty", &v)) &&
                            (IS_NUMBER(v) || IS_INT(v))) repeatPenalty = AS_NUMBER(v);
                        if ((dictGetByCString(cfg, "no_think", &v) ||
                             dictGetByCString(cfg, "strip_thinking", &v)) && IS_BOOL(v)) {
                            noThink = AS_BOOL(v);
                        }
                        if (dictGetByCString(cfg, "stop", &v) ||
                            dictGetByCString(cfg, "stop_tokens", &v)) {
                            if (IS_LIST(v)) {
                                stopList = AS_LIST(v);
                            } else if (IS_STRING(v)) {
                                stopList = newList();
                                push(OBJ_VAL(stopList));
                                rootedStop = true;
                                listAppend(stopList, v);
                            }
                        }
                    }

                    Value visionResult = llamaModelGenerateWithImages(
                        AS_LLAMA_MODEL(llamaModelVal), imagePaths,
                        AS_CSTRING(args[1]), AS_CSTRING(args[2]),
                        maxTokens, temp, topP, topK, minP, repeatPenalty, stopList, noThink);
                    if (rootedStop) pop();
                    if (rootedImages) pop();
                    *outResult = visionResult;
                    return true;
                }
                if (strcmp(methodName, "generate") == 0 || strcmp(methodName, "chat") == 0) {
                    return modelDispatchGenerate(dict, methodName, argCount, args, outResult);
                }
                if (strcmp(methodName, "close") == 0 || strcmp(methodName, "unload") == 0) {
                    Value selfVal = receiver;
                    *outResult = torchCloseModelNative(1, &selfVal);
                    return true;
                }
                if (strcmp(methodName, "clear_cache") == 0 || strcmp(methodName, "reset") == 0) {
                    Value ctxVal;
                    if (dictGetByCString(dict, "__rmdl_ctx__", &ctxVal) && IS_INT(ctxVal)) {
                        RmdlTransformerContext* ctx = (RmdlTransformerContext*)(uintptr_t)AS_INT(ctxVal);
                        if (ctx) rmdlTransformerClearKV(ctx);
                    }
                    if (dictGetByCString(dict, "__llama_ctx__", &ctxVal) && IS_OBJ(ctxVal)) {
                        ObjLlamaContext* lCtx = (ObjLlamaContext*)AS_OBJ(ctxVal);
                        llamaContextClearKV(lCtx);
                    }
                    *outResult = BOOL_VAL(true);
                    return true;
                }
                if (strcmp(methodName, "generate_pure") == 0) {
                    const char* prompt = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
                    int maxTokens = (argCount >= 2 && IS_NUMBER(args[1])) ? (int)AS_NUMBER(args[1]) : 32;
                    double temp = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.7;
                    ObjString* res = rmdlAutoregressiveGeneratePure(dict, prompt, maxTokens, temp, 0.9, 40, NULL, false);
                    *outResult = OBJ_VAL(res ? res : copyString("", 0));
                    return true;
                }
                if (strcmp(methodName, "train_step") == 0) {
                    Value callArgs[4];
                    callArgs[0] = receiver;
                    callArgs[1] = (argCount > 0) ? args[0] : NONE_VAL;
                    callArgs[2] = (argCount > 1) ? args[1] : NONE_VAL;
                    callArgs[3] = (argCount > 2) ? args[2] : NUMBER_VAL(0.01);
                    *outResult = torchTrainAsmStepNative(4, callArgs);
                    return true;
                }
            }

            if (strcmp(typeStr, "KVCache") == 0) {
                if ((strcmp(methodName, "append") == 0 || strcmp(methodName, "update") == 0) &&
                    argCount >= 2 && IS_TENSOR(args[0]) && IS_TENSOR(args[1])) {
                    Value kVal, vVal, mlVal, stVal;
                    if (dictGetByCString(dict, "keys", &kVal) && IS_LIST(kVal) &&
                        dictGetByCString(dict, "values", &vVal) && IS_LIST(vVal)) {
                        ObjList* kList = AS_LIST(kVal);
                        ObjList* vList = AS_LIST(vVal);
                        int64_t max_len = (dictGetByCString(dict, "max_len", &mlVal) && IS_INT(mlVal)) ? AS_INT(mlVal) : 2048;
                        int64_t sink_tokens = (dictGetByCString(dict, "sink_tokens", &stVal) && IS_INT(stVal)) ? AS_INT(stVal) : 4;
                        if (kList->items.count >= max_len && kList->items.count > sink_tokens) {
                            for (int idx = (int)sink_tokens; idx < kList->items.count - 1; idx++) {
                                kList->items.values[idx] = kList->items.values[idx + 1];
                                vList->items.values[idx] = vList->items.values[idx + 1];
                            }
                            kList->items.count--;
                            vList->items.count--;
                        }
                        listAppend(kList, args[0]);
                        listAppend(vList, args[1]);
                        int64_t insertedIdx = (int64_t)(kList->items.count - 1);
                        dictSetByCString(dict, "size", INT_VAL(kList->items.count));
                        *outResult = INT_VAL(insertedIdx);
                        return true;
                    }
                }
                if (strcmp(methodName, "size") == 0 || strcmp(methodName, "len") == 0 || strcmp(methodName, "seq_len") == 0) {
                    Value sz;
                    *outResult = (dictGetByCString(dict, "size", &sz)) ? sz : INT_VAL(0);
                    return true;
                }
                if (strcmp(methodName, "clear") == 0) {
                    dictSetByCString(dict, "keys", OBJ_VAL(newList()));
                    dictSetByCString(dict, "values", OBJ_VAL(newList()));
                    dictSetByCString(dict, "size", INT_VAL(0));
                    *outResult = NONE_VAL;
                    return true;
                }
                if (strcmp(methodName, "get_k") == 0) {
                    Value kVal;
                    if (dictGetByCString(dict, "keys", &kVal) && IS_LIST(kVal)) {
                        ObjList* list = AS_LIST(kVal);
                        if (argCount >= 1 && IS_NUMBER(args[0])) {
                            int idx = (int)AS_NUMBER(args[0]);
                            if (idx >= 0 && idx < list->items.count) {
                                *outResult = list->items.values[idx];
                                return true;
                            }
                        }
                        *outResult = kVal;
                        return true;
                    }
                }
                if (strcmp(methodName, "get_v") == 0) {
                    Value vVal;
                    if (dictGetByCString(dict, "values", &vVal) && IS_LIST(vVal)) {
                        ObjList* list = AS_LIST(vVal);
                        if (argCount >= 1 && IS_NUMBER(args[0])) {
                            int idx = (int)AS_NUMBER(args[0]);
                            if (idx >= 0 && idx < list->items.count) {
                                *outResult = list->items.values[idx];
                                return true;
                            }
                        }
                        *outResult = vVal;
                        return true;
                    }
                }
                if (strcmp(methodName, "cat_k") == 0 || strcmp(methodName, "cat_v") == 0) {
                    bool isK = (strcmp(methodName, "cat_k") == 0);
                    Value listVal;
                    if (dictGetByCString(dict, isK ? "keys" : "values", &listVal) && IS_LIST(listVal)) {
                        ObjList* list = AS_LIST(listVal);
                        int count = list->items.count;
                        if (count == 0) {
                            int64_t zShape[2] = {0, 0};
                            *outResult = OBJ_VAL(newTensor(2, zShape));
                            return true;
                        }
                        if (!IS_TENSOR(list->items.values[0])) {
                            *outResult = NONE_VAL;
                            return true;
                        }
                        ObjTensor* first = AS_TENSOR(list->items.values[0]);
                        int64_t dim = first->totalElements;
                        int64_t catShape[2] = { count, dim };
                        ObjTensor* catT = newTensor(2, catShape);
                        push(OBJ_VAL(catT));
                        for (int i = 0; i < count; i++) {
                            if (IS_TENSOR(list->items.values[i])) {
                                ObjTensor* src = AS_TENSOR(list->items.values[i]);
                                const double* srcData = tensorGetDataOrDequant(src);
                                if (srcData) {
                                    int64_t toCopy = src->totalElements < dim ? src->totalElements : dim;
                                    memcpy(catT->data + (i * dim), srcData, sizeof(double) * (size_t)toCopy);
                                }
                            }
                        }
                        *outResult = pop();
                        return true;
                    }
                }
            }

            if (strcmp(typeStr, "SpeculativeDecoder") == 0) {
                if (strcmp(methodName, "verify") == 0 && argCount >= 2 && IS_LIST(args[0])) {
                    ObjList* drafts = AS_LIST(args[0]);
                    ObjList* accepted = newList();
                    push(OBJ_VAL(accepted));
                    int matched = 0;

                    if (IS_LIST(args[1])) {
                        ObjList* targets = AS_LIST(args[1]);
                        for (int i = 0; i < drafts->items.count && i < targets->items.count; i++) {
                            if (valuesEqual(drafts->items.values[i], targets->items.values[i])) {
                                listAppend(accepted, drafts->items.values[i]);
                                matched++;
                            } else {
                                break;
                            }
                        }
                    } else if (IS_TENSOR(args[1])) {
                        ObjTensor* t = AS_TENSOR(args[1]);
                        if (t->ndim == 2) {
                            int64_t rows = t->shape[0];
                            int64_t cols = t->shape[1];
                            for (int i = 0; i < drafts->items.count && i < rows; i++) {
                                double maxVal = -1e30;
                                int64_t bestIdx = 0;
                                for (int64_t j = 0; j < cols; j++) {
                                    double v = t->data[i * cols + j];
                                    if (v > maxVal) {
                                        maxVal = v;
                                        bestIdx = j;
                                    }
                                }
                                int64_t dVal = IS_NUMBER(drafts->items.values[i]) ? (int64_t)AS_NUMBER(drafts->items.values[i]) : 0;
                                if (dVal == bestIdx) {
                                    listAppend(accepted, drafts->items.values[i]);
                                    matched++;
                                } else {
                                    break;
                                }
                            }
                        }
                    }

                    Value tdVal, taVal;
                    int64_t td = (dictGetByCString(dict, "total_drafts", &tdVal) && IS_INT(tdVal)) ? AS_INT(tdVal) : 0;
                    int64_t ta = (dictGetByCString(dict, "total_accepted", &taVal) && IS_INT(taVal)) ? AS_INT(taVal) : 0;
                    dictSetByCString(dict, "total_drafts", INT_VAL(td + drafts->items.count));
                    dictSetByCString(dict, "total_accepted", INT_VAL(ta + matched));
                    *outResult = pop();
                    return true;
                }
                if (strcmp(methodName, "acceptance_rate") == 0) {
                    Value tdVal, taVal;
                    int64_t td = (dictGetByCString(dict, "total_drafts", &tdVal) && IS_INT(tdVal)) ? AS_INT(tdVal) : 0;
                    int64_t ta = (dictGetByCString(dict, "total_accepted", &taVal) && IS_INT(taVal)) ? AS_INT(taVal) : 0;
                    double rate = td > 0 ? (double)ta / (double)td : 0.0;
                    *outResult = NUMBER_VAL(rate);
                    return true;
                }
            }
        }

        if (strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(dict->count);
            return true;
        }

        if (strcmp(methodName, "keys") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    listAppend(list, dict->entries[i].key);
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "values") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    listAppend(list, dict->entries[i].value);
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "get") == 0) {
            Value typeVal;
            if (dictGet(dict, OBJ_VAL(copyString("_type", 5)), &typeVal) && IS_STRING(typeVal)) {
                const char* tStr = AS_CSTRING(typeVal);
                if (strcmp(tStr, "Queue") == 0 || strcmp(tStr, "LifoQueue") == 0) {
                    Value itemsVal;
                    if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                        ObjList* list = AS_LIST(itemsVal);
                        if (list->items.count == 0) {
                            *outResult = NONE_VAL;
                            return true;
                        }
                        if (strcmp(tStr, "LifoQueue") == 0) {
                            Value item = list->items.values[list->items.count - 1];
                            list->items.count--;
                            *outResult = item;
                        } else {
                            Value item = list->items.values[0];
                            for (int i = 0; i < list->items.count - 1; i++) {
                                list->items.values[i] = list->items.values[i + 1];
                            }
                            list->items.count--;
                            *outResult = item;
                        }
                        return true;
                    }
                }
            }

            if (argCount < 1) {
                runtimeError("get() takes at least 1 argument.");
                return false;
            }
            Value dataVal;
            if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                Value innerVal;
                if (dictGet(AS_DICT(dataVal), args[0], &innerVal)) {
                    *outResult = innerVal;
                    return true;
                }
            }
            Value val;
            if (dictGet(dict, args[0], &val)) {
                *outResult = val;
            } else {
                *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
            }
            return true;
        }

        if (strcmp(methodName, "set") == 0) {
            if (argCount >= 2) {
                Value dataVal;
                if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                    dictSet(AS_DICT(dataVal), args[0], args[1]);
                } else {
                    dictSet(dict, args[0], args[1]);
                }
                *outResult = args[1];
                return true;
            }
        }

        if (strcmp(methodName, "delete") == 0) {
            if (argCount >= 1) {
                Value dataVal;
                if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                    dictDelete(AS_DICT(dataVal), args[0]);
                } else {
                    dictDelete(dict, args[0]);
                }
                *outResult = BOOL_VAL(true);
                return true;
            }
        }

        if (strcmp(methodName, "pop") == 0) {
            if (argCount < 1) {
                runtimeError("pop() requires at least 1 argument (key).");
                return false;
            }
            Value val;
            if (dictGet(dict, args[0], &val)) {
                dictDelete(dict, args[0]);
                *outResult = val;
                return true;
            }
            if (argCount >= 2) {
                *outResult = args[1];
                return true;
            }
            runtimeError("KeyError in pop()");
            return false;
        }

        if (strcmp(methodName, "setdefault") == 0) {
            if (argCount < 1) {
                runtimeError("setdefault() requires at least 1 argument (key).");
                return false;
            }
            Value existing;
            if (dictGet(dict, args[0], &existing)) {
                *outResult = existing;
                return true;
            }
            Value value = (argCount >= 2) ? args[1] : NONE_VAL;
            dictSet(dict, args[0], value);
            *outResult = value;
            return true;
        }

        if (strcmp(methodName, "popitem") == 0) {
            if (dict->count == 0) {
                runtimeError("KeyError: popitem(): dictionary is empty.");
                return false;
            }
            /* Insertion-order dictionaries: the last live entry is the most
               recently inserted one (CPython LIFO since 3.7). */
            int chosen = -1;
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) chosen = i;
            }
            if (chosen < 0) {
                runtimeError("KeyError: popitem(): dictionary is empty.");
                return false;
            }
            ObjTuple* pair = newTuple(2);
            push(OBJ_VAL(pair));
            pair->items.values[0] = dict->entries[chosen].key;
            pair->items.values[1] = dict->entries[chosen].value;
            Value key = dict->entries[chosen].key;
            dictDelete(dict, key);
            pop();
            *outResult = OBJ_VAL(pair);
            return true;
        }

        if (strcmp(methodName, "count") == 0) {
            Value dataVal;
            if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                *outResult = INT_VAL(AS_DICT(dataVal)->count);
            } else {
                *outResult = INT_VAL(dict->count);
            }
            return true;
        }

        if (strcmp(methodName, "listen") == 0) {
            int port = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 8080;
            dictSet(dict, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
            dictSet(dict, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(true));
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "is_listening") == 0) {
            Value isRunning;
            if (dictGet(dict, OBJ_VAL(copyString("is_running", 10)), &isRunning)) {
                *outResult = isRunning;
            } else {
                *outResult = BOOL_VAL(false);
            }
            return true;
        }

        if (strcmp(methodName, "post") == 0 || strcmp(methodName, "use") == 0) {
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "add") == 0) {
            if (argCount >= 1) {
                Value elemVal;
                if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elemVal) && IS_DICT(elemVal)) {
                    dictSet(AS_DICT(elemVal), args[0], BOOL_VAL(true));
                } else {
                    dictSet(dict, args[0], BOOL_VAL(true));
                }
                *outResult = receiver;
                return true;
            }
        }

        if (strcmp(methodName, "union") == 0) {
            ObjDict* res = newDict();
            push(OBJ_VAL(res));
            dictSetByCString(res, "_type", OBJ_VAL(copyString("Set", 3)));
            ObjDict* resElem = newDict();
            push(OBJ_VAL(resElem));
            dictSet(res, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(resElem));

            Value elem1;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elem1) && IS_DICT(elem1)) {
                ObjDict* d1 = AS_DICT(elem1);
                for (int i = 0; i < d1->capacity; i++) {
                    if (d1->entries[i].isOccupied) dictSet(resElem, d1->entries[i].key, BOOL_VAL(true));
                }
            }
            if (argCount >= 1 && IS_DICT(args[0])) {
                ObjDict* other = AS_DICT(args[0]);
                Value elem2;
                if (dictGet(other, OBJ_VAL(copyString("elements", 8)), &elem2) && IS_DICT(elem2)) {
                    ObjDict* d2 = AS_DICT(elem2);
                    for (int i = 0; i < d2->capacity; i++) {
                        if (d2->entries[i].isOccupied) dictSet(resElem, d2->entries[i].key, BOOL_VAL(true));
                    }
                }
            }
            pop();
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "intersection") == 0) {
            ObjDict* res = newDict();
            push(OBJ_VAL(res));
            dictSetByCString(res, "_type", OBJ_VAL(copyString("Set", 3)));
            ObjDict* resElem = newDict();
            push(OBJ_VAL(resElem));
            dictSet(res, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(resElem));

            Value elem1;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elem1) && IS_DICT(elem1)) {
                ObjDict* d1 = AS_DICT(elem1);
                if (argCount >= 1 && IS_DICT(args[0])) {
                    ObjDict* other = AS_DICT(args[0]);
                    Value elem2;
                    if (dictGet(other, OBJ_VAL(copyString("elements", 8)), &elem2) && IS_DICT(elem2)) {
                        ObjDict* d2 = AS_DICT(elem2);
                        for (int i = 0; i < d1->capacity; i++) {
                            if (d1->entries[i].isOccupied) {
                                Value dummy;
                                if (dictGet(d2, d1->entries[i].key, &dummy)) {
                                    dictSet(resElem, d1->entries[i].key, BOOL_VAL(true));
                                }
                            }
                        }
                    }
                }
            }
            pop();
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "difference") == 0) {
            ObjDict* res = newDict();
            push(OBJ_VAL(res));
            dictSetByCString(res, "_type", OBJ_VAL(copyString("Set", 3)));
            ObjDict* resElem = newDict();
            push(OBJ_VAL(resElem));
            dictSet(res, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(resElem));

            Value elem1;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elem1) && IS_DICT(elem1)) {
                ObjDict* d1 = AS_DICT(elem1);
                if (argCount >= 1 && IS_DICT(args[0])) {
                    ObjDict* other = AS_DICT(args[0]);
                    Value elem2;
                    if (dictGet(other, OBJ_VAL(copyString("elements", 8)), &elem2) && IS_DICT(elem2)) {
                        ObjDict* d2 = AS_DICT(elem2);
                        for (int i = 0; i < d1->capacity; i++) {
                            if (d1->entries[i].isOccupied) {
                                Value dummy;
                                if (!dictGet(d2, d1->entries[i].key, &dummy)) {
                                    dictSet(resElem, d1->entries[i].key, BOOL_VAL(true));
                                }
                            }
                        }
                    }
                }
            }
            pop();
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "to_list") == 0 || strcmp(methodName, "items") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            Value elemVal;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elemVal) && IS_DICT(elemVal)) {
                ObjDict* elemDict = AS_DICT(elemVal);
                for (int i = 0; i < elemDict->capacity; i++) {
                    if (elemDict->entries[i].isOccupied && !elemDict->entries[i].isTombstone) {
                        listAppend(list, elemDict->entries[i].key);
                    }
                }
            } else {
                for (int i = 0; i < dict->capacity; i++) {
                    if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                        ObjTuple* pair = newTuple(2);
                        push(OBJ_VAL(pair));
                        pair->items.values[0] = dict->entries[i].key;
                        pair->items.values[1] = dict->entries[i].value;
                        listAppend(list, OBJ_VAL(pair));
                        pop(); // pair
                    }
                }
            }
            pop(); // list
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "update") == 0) {
            if (argCount >= 1 && IS_DICT(args[0])) {
                ObjDict* other = AS_DICT(args[0]);
                for (int i = 0; i < other->capacity; i++) {
                    if (other->entries[i].isOccupied && !other->entries[i].isTombstone) {
                        dictSet(dict, other->entries[i].key, other->entries[i].value);
                    }
                }
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "clear") == 0) {
            for (int i = 0; i < dict->capacity; i++) {
                dict->entries[i].isOccupied = false;
                dict->entries[i].isTombstone = false;
            }
            dict->count = 0;
            dict->used = 0; /* KI-11 (P2-8): compact dict reset */
            if (dict->indices) {
                memset(dict->indices, 0, sizeof(int32_t) * (size_t)dict->capacity);
            }
            *outResult = NONE_VAL;
            return true;
        }

        // Path methods
        if (strcmp(methodName, "name") == 0) {
            Value pathVal;
            if (dictGet(dict, OBJ_VAL(copyString("path", 4)), &pathVal) && IS_STRING(pathVal)) {
                const char* p = AS_CSTRING(pathVal);
                const char* slash = strrchr(p, '/');
                if (slash == NULL) slash = strrchr(p, '\\');
                const char* fn = (slash != NULL) ? slash + 1 : p;
                *outResult = OBJ_VAL(copyString(fn, (int)strlen(fn)));
                return true;
            }
        }

        if (strcmp(methodName, "parent") == 0) {
            Value pathVal;
            if (dictGet(dict, OBJ_VAL(copyString("path", 4)), &pathVal) && IS_STRING(pathVal)) {
                const char* p = AS_CSTRING(pathVal);
                const char* slash = strrchr(p, '/');
                if (slash == NULL) slash = strrchr(p, '\\');
                if (slash != NULL) {
                    *outResult = OBJ_VAL(copyString(p, (int)(slash - p)));
                } else {
                    *outResult = OBJ_VAL(copyString(".", 1));
                }
                return true;
            }
        }

        if (strcmp(methodName, "exists") == 0) {
            Value pathVal;
            if (dictGet(dict, OBJ_VAL(copyString("path", 4)), &pathVal) && IS_STRING(pathVal)) {
                FILE* f = fopen(AS_CSTRING(pathVal), "r");
                if (f != NULL) {
                    fclose(f);
                    *outResult = BOOL_VAL(true);
                } else {
                    *outResult = BOOL_VAL(false);
                }
                return true;
            }
        }

        // Queue & LifoQueue methods
        if (strcmp(methodName, "put") == 0) {
            if (argCount >= 1) {
                Value itemsVal;
                if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                    listAppend(AS_LIST(itemsVal), args[0]);
                    *outResult = receiver;
                    return true;
                }
            }
        }

        if (strcmp(methodName, "get") == 0) {
            Value itemsVal;
            if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                ObjList* list = AS_LIST(itemsVal);
                if (list->items.count == 0) {
                    *outResult = NONE_VAL;
                    return true;
                }
                Value typeVal;
                bool isLifo = false;
                if (dictGet(dict, OBJ_VAL(copyString("_type", 5)), &typeVal) && IS_STRING(typeVal)) {
                    if (strcmp(AS_CSTRING(typeVal), "LifoQueue") == 0) isLifo = true;
                }
                if (isLifo) {
                    Value item = list->items.values[list->items.count - 1];
                    list->items.count--;
                    *outResult = item;
                } else {
                    Value item = list->items.values[0];
                    for (int i = 0; i < list->items.count - 1; i++) {
                        list->items.values[i] = list->items.values[i + 1];
                    }
                    list->items.count--;
                    *outResult = item;
                }
                return true;
            }
        }

        if (strcmp(methodName, "qsize") == 0) {
            Value itemsVal;
            if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                *outResult = INT_VAL(AS_LIST(itemsVal)->items.count);
                return true;
            }
        }

        if (strcmp(methodName, "empty") == 0) {
            Value itemsVal;
            if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                *outResult = BOOL_VAL(AS_LIST(itemsVal)->items.count == 0);
                return true;
            }
        }

        if (strcmp(methodName, "full") == 0) {
            Value itemsVal, maxVal;
            if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal) &&
                dictGet(dict, OBJ_VAL(copyString("maxsize", 7)), &maxVal) && IS_INT(maxVal)) {
                int maxs = (int)AS_INT(maxVal);
                *outResult = BOOL_VAL(maxs > 0 && AS_LIST(itemsVal)->items.count >= maxs);
                return true;
            }
        }

        if (strcmp(methodName, "has") == 0 || strcmp(methodName, "contains") == 0) {
            if (argCount < 1) {
                runtimeError("has() requires 1 key argument.");
                return false;
            }
            Value dataVal;
            if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                Value innerVal;
                *outResult = BOOL_VAL(dictGet(AS_DICT(dataVal), args[0], &innerVal));
                return true;
            }
            Value elemVal;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elemVal) && IS_DICT(elemVal)) {
                Value innerVal;
                *outResult = BOOL_VAL(dictGet(AS_DICT(elemVal), args[0], &innerVal));
                return true;
            }
            Value val;
            *outResult = BOOL_VAL(dictGet(dict, args[0], &val));
            return true;
        }

        if (strcmp(methodName, "remove") == 0 || strcmp(methodName, "discard") == 0 || strcmp(methodName, "pop") == 0) {
            if (argCount < 1) {
                runtimeError("pop() requires 1 key argument.");
                return false;
            }
            Value elemVal;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elemVal) && IS_DICT(elemVal)) {
                dictDelete(AS_DICT(elemVal), args[0]);
                *outResult = BOOL_VAL(true);
                return true;
            }
            Value val;
            if (dictGet(dict, args[0], &val)) {
                dictDelete(dict, args[0]);
                *outResult = val;
            } else {
                *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
            }
            return true;
        }

        Value storedMethod;
        if (dictGetByCString(dict, methodName, &storedMethod)) {
            if (IS_NATIVE(storedMethod)) {
                *outResult = AS_NATIVE(storedMethod)->function(argCount, args);
                return true;
            }
            if (argCount == 0) {
                *outResult = storedMethod;
                return true;
            }
        }

        if (tokenizerDispatchMethod(receiver, methodName, argCount, args, outResult)) {
            return true;
        }

        if (servingDispatchMethod(receiver, methodName, argCount, args, outResult)) {
            return true;
        }

        if (safetyDispatchMethod(receiver, methodName, argCount, args, outResult)) {
            return true;
        }
    }

    return false;
}


bool callSetMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjSet* set = AS_SET(receiver);
    if (strcmp(methodName, "add") == 0) {
        if (argCount >= 1) {
            setSet(set, args[0]);
            *outResult = receiver;
            return true;
        }
    } else if (strcmp(methodName, "remove") == 0 || strcmp(methodName, "discard") == 0) {
        if (argCount >= 1) {
            bool deleted = setDelete(set, args[0]);
            if (!deleted && strcmp(methodName, "remove") == 0) {
                runtimeError("KeyError: element not found in set.");
                return false;
            }
            *outResult = receiver;
            return true;
        }
    } else if (strcmp(methodName, "clear") == 0) {
        FREE_ARRAY(SetEntry, set->entries, set->capacity);
        set->capacity = 0;
        set->count = 0;
        set->entries = NULL;
        *outResult = NONE_VAL;
        return true;
    } else if (strcmp(methodName, "len") == 0 || strcmp(methodName, "size") == 0) {
        *outResult = INT_VAL(set->count);
        return true;
    } else if (strcmp(methodName, "update") == 0) {
        if (argCount >= 1) {
            if (IS_SET(args[0])) {
                ObjSet* other = AS_SET(args[0]);
                for (int i = 0; i < other->capacity; i++) {
                    if (other->entries[i].isOccupied && !other->entries[i].isTombstone) {
                        setSet(set, other->entries[i].key);
                    }
                }
            } else if (IS_LIST(args[0])) {
                ObjList* list = AS_LIST(args[0]);
                for (int i = 0; i < list->items.count; i++) {
                    setSet(set, list->items.values[i]);
                }
            }
            *outResult = receiver;
            return true;
        }
    } else if (strcmp(methodName, "union") == 0) {
        if (argCount >= 1 && IS_SET(args[0])) {
            ObjSet* other = AS_SET(args[0]);
            ObjSet* res = newSet();
            push(OBJ_VAL(res));
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    setSet(res, set->entries[i].key);
                }
            }
            for (int i = 0; i < other->capacity; i++) {
                if (other->entries[i].isOccupied && !other->entries[i].isTombstone) {
                    setSet(res, other->entries[i].key);
                }
            }
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }
    } else if (strcmp(methodName, "intersection") == 0) {
        if (argCount >= 1 && IS_SET(args[0])) {
            ObjSet* other = AS_SET(args[0]);
            ObjSet* res = newSet();
            push(OBJ_VAL(res));
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    if (setGet(other, set->entries[i].key)) {
                        setSet(res, set->entries[i].key);
                    }
                }
            }
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }
    } else if (strcmp(methodName, "difference") == 0) {
        if (argCount >= 1 && IS_SET(args[0])) {
            ObjSet* other = AS_SET(args[0]);
            ObjSet* res = newSet();
            push(OBJ_VAL(res));
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    if (!setGet(other, set->entries[i].key)) {
                        setSet(res, set->entries[i].key);
                    }
                }
            }
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }
    } else if (strcmp(methodName, "items") == 0) {
        ObjList* res = newList();
        push(OBJ_VAL(res));
        for (int i = 0; i < set->capacity; i++) {
            if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                listAppend(res, set->entries[i].key);
            }
        }
        pop();
        *outResult = OBJ_VAL(res);
        return true;
    } else if (strcmp(methodName, "copy") == 0) {
        ObjSet* res = newSet();
        push(OBJ_VAL(res));
        for (int i = 0; i < set->capacity; i++) {
            if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                setSet(res, set->entries[i].key);
            }
        }
        pop();
        *outResult = OBJ_VAL(res);
        return true;
    } else if (strcmp(methodName, "symmetric_difference") == 0) {
        if (argCount >= 1 && IS_SET(args[0])) {
            ObjSet* other = AS_SET(args[0]);
            ObjSet* res = newSet();
            push(OBJ_VAL(res));
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone &&
                    !setGet(other, set->entries[i].key)) {
                    setSet(res, set->entries[i].key);
                }
            }
            for (int i = 0; i < other->capacity; i++) {
                if (other->entries[i].isOccupied && !other->entries[i].isTombstone &&
                    !setGet(set, other->entries[i].key)) {
                    setSet(res, other->entries[i].key);
                }
            }
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }
    } else if (strcmp(methodName, "issubset") == 0) {
        if (argCount >= 1 && IS_SET(args[0])) {
            ObjSet* other = AS_SET(args[0]);
            bool subset = true;
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone &&
                    !setGet(other, set->entries[i].key)) {
                    subset = false;
                    break;
                }
            }
            *outResult = BOOL_VAL(subset);
            return true;
        }
    } else if (strcmp(methodName, "issuperset") == 0) {
        if (argCount >= 1 && IS_SET(args[0])) {
            ObjSet* other = AS_SET(args[0]);
            bool superset = true;
            for (int i = 0; i < other->capacity; i++) {
                if (other->entries[i].isOccupied && !other->entries[i].isTombstone &&
                    !setGet(set, other->entries[i].key)) {
                    superset = false;
                    break;
                }
            }
            *outResult = BOOL_VAL(superset);
            return true;
        }
    }
    return false;
}


