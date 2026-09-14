#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_retrain_distill.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

void testDistillRetrainSuite(void) {
    printf("Running Model Distillation & Calibration Retrain Suite...\n");
    initVM();

    /* ========================================================================
     * 1. Argument Validation Test for torchRetrainModelNative
     * ======================================================================== */
    {
        /* Calling with zero args */
        Value r0 = torchRetrainModelNative(0, NULL);
        (void)r0;
        assert(IS_BOOL(r0) && AS_BOOL(r0) == false && "0 args must fail validation");

        /* Calling with 1 arg */
        Value oneArg[1] = { OBJ_VAL(copyString("test.rmdl", 9)) };
        push(oneArg[0]);
        Value r1 = torchRetrainModelNative(1, oneArg);
        pop();
        (void)r1;
        assert(IS_BOOL(r1) && AS_BOOL(r1) == false && "1 arg must fail validation");
        printf("  [PASS] torchRetrainModelNative parameter contract verified.\n");
    }

    /* ========================================================================
     * 2. rmdlRetrainModel Null & Boundary Checks
     * ======================================================================== */
    {
        bool rNull = rmdlRetrainModel(NULL, NULL, NULL, 1, 0.001f, 1.0f, NULL, 1, 16, NULL);
        (void)rNull;
        assert(rNull == false && "NULL input/output must safely return false");
        printf("  [PASS] rmdlRetrainModel NULL safety verified.\n");
    }

    /* ========================================================================
     * 3. End-to-End Retrain Model Calibration & Export Test
     * ======================================================================== */
    {
        const char* teacherPath = "build/test_teacher_baseline.rmdl";
        const char* outputPath = "build/test_calibrated_student.rmdl";

        /* Construct minimal sequential model to act as teacher baseline */
        ObjDict* linear = newDict();
        push(OBJ_VAL(linear));
        dictSetByCString(linear, "type", OBJ_VAL(copyString("Linear", 6)));
        dictSetByCString(linear, "in_features", INT_VAL(16));
        dictSetByCString(linear, "out_features", INT_VAL(16));

        int64_t shapeW[2] = {16, 16};
        ObjTensor* w = newTensor(2, shapeW);
        push(OBJ_VAL(w));
        for (int i = 0; i < 256; i++) w->data[i] = 0.05f * (float)(i % 5);
        dictSetByCString(linear, "weight", OBJ_VAL(w));

        int64_t shapeB[1] = {16};
        ObjTensor* b = newTensor(1, shapeB);
        push(OBJ_VAL(b));
        for (int i = 0; i < 16; i++) b->data[i] = 0.01f;
        dictSetByCString(linear, "bias", OBJ_VAL(b));

        ObjDict* seq = newDict();
        push(OBJ_VAL(seq));
        dictSetByCString(seq, "type", OBJ_VAL(copyString("Sequential", 10)));
        ObjList* layers = newList();
        push(OBJ_VAL(layers));
        listAppend(layers, OBJ_VAL(linear));
        dictSetByCString(seq, "layers", OBJ_VAL(layers));

        /* Export baseline teacher model */
        bool exportTeacherOk = rmdlExportModelEx(seq, teacherPath, NULL, RMDL_FLAG_FP32);
        (void)exportTeacherOk;
        assert(exportTeacherOk && "Teacher baseline export must succeed");

        pop(); // layers
        pop(); // seq
        pop(); // b
        pop(); // w
        pop(); // linear

        /* Run honest distillation & calibration pipeline */
        RmdlRetrainStats stats;
        memset(&stats, 0, sizeof(stats));
        bool retrainOk = rmdlRetrainModel(teacherPath, outputPath, "fp32",
                                          1, 0.001f, 1.0f, NULL, 1, 8, &stats);
        (void)retrainOk;
        assert(retrainOk && "rmdlRetrainModel must succeed on valid model");
        assert(stats.initialLoss > 0.0 && "Initial loss must be computed honestly (> 0)");
        assert(stats.finalLoss > 0.0 && "Final loss must be computed honestly (> 0)");
        assert(stats.durationMs >= 0.0 && "Duration must be non-negative");
        assert(strcmp(stats.outputModel, outputPath) == 0 && "Output model path must match");

        /* Verify output model exists and loads back into memory */
        Value loadedOut = rmdlLoadModel(outputPath);
        (void)loadedOut;
        assert(!IS_NONE(loadedOut) && IS_DICT(loadedOut) && "Calibrated output model must load successfully");

        printf("  [PASS] End-to-end retraining calibration verified. (Loss: %.4f, Dur: %.2f ms)\n",
               stats.finalLoss, stats.durationMs);
    }

    /* ========================================================================
     * 4. Token-level Soft Distillation (torch.distill_step & computeTokenKlDivergence)
     * ======================================================================== */
    {
        double teacherLogits[4] = { 2.0, 1.0, 0.1, -1.0 };
        double studentLogits[4] = { 1.8, 0.9, 0.2, -0.8 };
        double kl = computeTokenKlDivergence(teacherLogits, studentLogits, 4, 2.0);
        assert(kl >= 0.0 && "KL divergence must be non-negative");

        int64_t shape[2] = { 2, 4 };
        ObjTensor* tL = newTensor(2, shape);
        push(OBJ_VAL(tL));
        ObjTensor* sL = newTensor(2, shape);
        push(OBJ_VAL(sL));
        for (int i = 0; i < 8; i++) {
            tL->data[i] = 1.0 + 0.1 * i;
            sL->data[i] = 0.9 + 0.1 * i;
        }
        sL->requiresGrad = true;

        Value args[3] = { OBJ_VAL(sL), OBJ_VAL(tL), FLOAT_VAL(2.0) };
        Value stepLoss = torchDistillStepNative(3, args);
        assert(IS_TENSOR(stepLoss) && "torchDistillStepNative must return tensor");
        ObjTensor* lossT = AS_TENSOR(stepLoss);
        assert(lossT->data[0] >= 0.0 && "Distill step loss must be non-negative");

        pop(); // sL
        pop(); // tL
        printf("  [PASS] Token-level soft distillation verified (KL: %.6f, Loss: %.6f).\n", kl, lossT->data[0]);
    }
}
