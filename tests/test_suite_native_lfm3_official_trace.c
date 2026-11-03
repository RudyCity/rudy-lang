#include "rudy/ai/native/lfm3_chat.h"
#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_ffn.h"
#include "rudy/ai/native/lfm3_attention_model.h"
#include "test_suites.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define access _access
#else
#include <unistd.h>
#endif

/* Research-only source parity fixture. No hard-coded expected response:
 * official BF16 and native quantized traces are compared independently.
 * Do not install in shipping model runtime. */
void testNativeLFM3OfficialTraceSuite(void) {
    const char* model_path=getenv("RUDY_LFM3_GGUF_PATH");
    if (!model_path || !model_path[0]) model_path=getenv("LFM3_GGUF_PATH");
    if (!model_path || !model_path[0]) {
#ifdef _WIN32
        model_path="G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf";
#else
        model_path="/mnt/g/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf";
#endif
    }
    const char* output=getenv("RUDY_LFM3_OFFICIAL_TRACE_FILE");
    if (!output || !output[0])
        output="build/lfm3_r8e8_native_trace.json";

    const char* case_name=getenv("RUDY_LFM3_OFFICIAL_TRACE_CASE");
    if (!case_name || !case_name[0]) case_name="hi";
    const char* system_text=NULL;
    const char* user_text="Hi";
    bool thinking=false;
    if(strcmp(case_name,"math_id")==0)
        user_text="Berapa hasil 12 dikali 7?";
    else if(strcmp(case_name,"utf8_system")==0) {
        system_text="Jawab singkat, gunakan bahasa Indonesia.";
        user_text="Apa kabar? 😊";
    } else if(strcmp(case_name,"system_halo")==0) {
        system_text="You are helpful.";
        user_text="Halo!";
        thinking=true;
    } else
        assert(strcmp(case_name,"hi")==0 && "Unknown reference Jinja case");
    const char* count_env=getenv("RUDY_LFM3_OFFICIAL_TRACE_TOKENS");
    const uint32_t max_new=count_env && strcmp(count_env,"32")==0 ? 32u :
        count_env && strcmp(count_env,"1")==0 ? 1u : 8u;
    const char* eos_env=getenv("RUDY_LFM3_OFFICIAL_TRACE_STOP_ON_EOS");
    const bool stop_eos=eos_env && strcmp(eos_env,"1")==0;
    if (count_env && strcmp(count_env,"1")!=0 &&
        strcmp(count_env,"8")!=0 && strcmp(count_env,"32")!=0) {
        fprintf(stderr,"invalid token-count (1, 8 or 32 only)\n");
        assert(0);
    }
    if (access(model_path,0)!=0) {
        const char* required=getenv("RUDY_LFM3_OFFICIAL_TRACE_REQUIRED");
        const bool must_run=required &&
            (strcmp(required,"1")==0 || strcmp(required,"true")==0 || strcmp(required,"TRUE")==0);
        if (must_run) {
            fprintf(stderr,"[FAIL] official LFM3 trace requires GGUF at: %s
",model_path);
            assert(0 && "True source GGUF required for parity");
        }
        printf("[SKIP] official LFM3 trace GGUF unavailable at: %s "
               "(set RUDY_LFM3_GGUF_PATH and RUDY_LFM3_OFFICIAL_TRACE_REQUIRED=1 to gate parity)
",
               model_path);
        return;
    }
    RudyNativeTokenizer* tokenizer=calloc(1,sizeof(*tokenizer));
    RudyLFM3ModelDescriptor* model=calloc(1,sizeof(*model));
    RudyLFM3ForwardSession* session=calloc(1,sizeof(*session));
    assert(tokenizer && model && session);
    rudy_lfm3_descriptor_init(model);
    assert(rudy_lfm3_tokenizer_load(model_path,tokenizer));
    assert(rudy_lfm3_descriptor_load(model_path,model));
    assert(rudy_lfm3_forward_session_init(session,model,64u,32u*1024u*1024u));

    uint64_t prompt[512]={0};
    size_t prompt_count=0;
    assert(rudy_lfm3_chat_encode_user_prompt(
        tokenizer,system_text,user_text,thinking,prompt,512,&prompt_count));
    assert(prompt_count>0 && prompt_count<64);
    if(strcmp(case_name,"hi")==0) assert(prompt_count==12);
    uint64_t token_ids[32]={0};
    float logits[32]={0};
    size_t count=0;
    assert(rudy_lfm3_generate_greedy_ids(
        session,prompt,prompt_count,max_new,stop_eos,
        token_ids,logits,32,&count));
    assert(count>=1 && count<=max_new);
    if(!stop_eos) assert(count==max_new);
    if(stop_eos && count<max_new) assert(token_ids[count-1]==124900);
    /* Optional exact same-prefix logit comparison to upstream BF16:
     * re-evaluate prompt without generated tokens. Quantization may change
     * argmax, but candidate scores must refer to the identical context. */
    const char* diagnostic=getenv("RUDY_LFM3_OFFICIAL_TRACE_DIAGNOSE");
    const bool diagnose=diagnostic && strcmp(diagnostic,"1")==0;
    float native_probes[3]={0};
    float native_layer_norms[RUDY_LFM3_LAYER_COUNT]={0};
    float native_diag_last_hidden[RUDY_LFM3_EMBEDDING_DIM]={0};
    if(diagnose) {
        assert(rudy_lfm3_forward_session_reset(session));
        float hidden[RUDY_LFM3_EMBEDDING_DIM];
        float normed[RUDY_LFM3_EMBEDDING_DIM];
        float layer_norms[RUDY_LFM3_LAYER_COUNT]={0};
        for(size_t i=0;i<prompt_count;++i)
            assert(rudy_lfm3_forward_token(
                session,prompt[i],hidden,normed,
                i+1==prompt_count?layer_norms:NULL));
        assert(rudy_native_compute_logit(&model->base,normed,873,&native_probes[0]));
        assert(rudy_native_compute_logit(&model->base,normed,24359,&native_probes[1]));
        assert(rudy_native_compute_logit(&model->base,normed,124900,&native_probes[2]));
        memcpy(native_layer_norms,layer_norms,sizeof(native_layer_norms));
        memcpy(native_diag_last_hidden,hidden,sizeof(native_diag_last_hidden));
    }
    /* R8-E11 test-only full-vector trace: replay the original 21-token prefix
     * using the same individually validated native operators, without
     * changing production forward.c or leaking buffers into Git. */
    const char* vectors_file=getenv("RUDY_LFM3_OFFICIAL_TRACE_VECTORS_FILE");
    if(vectors_file && vectors_file[0]) {
        assert(diagnose && "full vectors require opt-in diagnostics");
        assert(rudy_lfm3_forward_session_reset(session));
        FILE* raw=fopen(vectors_file,"wb");
        assert(raw);
        float current[RUDY_LFM3_EMBEDDING_DIM];
        float after_op[RUDY_LFM3_EMBEDDING_DIM];
        float next[RUDY_LFM3_EMBEDDING_DIM];

        for(size_t step=0;step<prompt_count;++step) {
            assert(rudy_native_lookup_embedding(&model->base,prompt[step],
                current,RUDY_LFM3_EMBEDDING_DIM));
            for(uint32_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i) {
                const RudyLFM3LayerDescriptor* layer=&model->layers[i];
                if(layer->type==RUDY_LFM3_LAYER_CONV)
                    assert(rudy_lfm3_shortconv_block_step(
                        &layer->conv,session->conv_state,i,
                        model->layer_norm_rms_epsilon,current,after_op));
                else
                    assert(rudy_lfm3_attention_block_step(
                        &layer->attn,&session->attention_states[i],i,
                        model->layer_norm_rms_epsilon,current,after_op));
                assert(rudy_lfm3_ffn_block_step(layer,
                    model->layer_norm_rms_epsilon,after_op,next));
                if(step+1==prompt_count) {
                    for(uint32_t j=0;j<RUDY_LFM3_EMBEDDING_DIM;++j)
                        assert(isfinite(next[j]));
                    assert(fwrite(next,sizeof(float),
                        RUDY_LFM3_EMBEDDING_DIM,raw)==RUDY_LFM3_EMBEDDING_DIM);
                }
                memcpy(current,next,sizeof(current));
            }
            assert(session->next_token==step);
            session->next_token++;
        }
        assert(fclose(raw)==0);
        double max_delta=0.;
        for(size_t j=0;j<RUDY_LFM3_EMBEDDING_DIM;++j) {
            double delta=fabs((double)current[j]-native_diag_last_hidden[j]);
            if(delta>max_delta)max_delta=delta;
            assert(delta<=2e-5*(1.+fabs(native_diag_last_hidden[j])));
        }
        printf("[PASS] R8-E11 operator replay exactly matches native full forward (max F32 component error %.8g)\\n",max_delta);
        /* The saved diagnostic forward and the explicit operator replay must
         * agree: numeric drift here would invalidate the reference export. */
        printf("[PASS] R8-E11 24 x 2048 native layer vector trace: %s\\n",vectors_file);
    }
    FILE* f=fopen(output,"wb");
    assert(f && "Cannot write private research output");
    const char* quant_variant =
        model->q8_0_tensor_count ? "Q8_0" :
        model->q6_k_tensor_count == 154 ? "Q6_K" : "Q4_K_M";
    fprintf(f,"{\n  \"engine\":\"Rudy native GGUF %s\",\n",quant_variant);
    fprintf(f,"  \"quant_variant\":\"%s\",\n",quant_variant);
    fprintf(f,"  \"case\":\"%s\",\n  \"thinking\":%s,\n  \"stop_on_eos\":%s,\n  \"prompt_token_ids\":[",
            case_name,thinking?"true":"false",stop_eos?"true":"false");
    for(size_t i=0;i<prompt_count;++i)
        fprintf(f,"%s%llu",i?",":"",(unsigned long long)prompt[i]);
    fprintf(f,"],\n  \"generated_token_ids\":[");
    for(size_t i=0;i<count;++i)
        fprintf(f,"%s%llu",i?",":"",(unsigned long long)token_ids[i]);
    fprintf(f,"],\n  \"greedy_best_logits\":[");
    for(size_t i=0;i<count;++i) {
        assert(isfinite(logits[i]));
        fprintf(f,"%s%.9g",i?",":"",(double)logits[i]);
    }
    fprintf(f,"],\n  \"num_generated\":%zu",count);
    if(diagnose) {
        fprintf(f,
            ",\n  \"native_first_step_probe\":{\"873\":%.9g,\"24359\":%.9g,\"124900\":%.9g}",
            (double)native_probes[0],(double)native_probes[1],(double)native_probes[2]);
        fprintf(f,",\n  \"native_last_prompt_layer_l2\":[");
        for(size_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i)
            fprintf(f,"%s%.9g",i?",":"",(double)native_layer_norms[i]);
        fprintf(f,"]");
    }
    fprintf(f,"\n}\n");
    assert(!ferror(f));
    assert(fclose(f)==0);
    printf("[PASS] native GGUF full 24-layer %zu-token trace saved: %s\n",count,output);

    rudy_lfm3_forward_session_free(session);
    rudy_lfm3_descriptor_free(model);
    rudy_native_tokenizer_free(tokenizer);
    free(session); free(model); free(tokenizer);
}
