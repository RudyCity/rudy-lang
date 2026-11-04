#include "rudy/ai/native/lfm3_chat.h"
#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_ffn.h"
#include "rudy/ai/native/lfm3_attention_model.h"
#include "rudy/ai/native/lfm3_sampling.h"
#include "test_suites.h"

#include <assert.h>
#include <float.h>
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

enum { RUDY_LFM3_DIAGNOSTIC_TOPK = 5, RUDY_LFM3_DIAGNOSTIC_MAX_PROBES = 16 };

static void diagnostic_top5(const RudyLFM3ModelDescriptor* model,
                            const float* normed,
                            uint64_t out_ids[RUDY_LFM3_DIAGNOSTIC_TOPK],
                            float out_logits[RUDY_LFM3_DIAGNOSTIC_TOPK]) {
    assert(model && normed && out_ids && out_logits);
    assert(rudy_lfm3_top5_workers(model,normed,out_ids,out_logits,4u));
}

/* Research-only source parity fixture. No hard-coded expected response:
 * official BF16 and native quantized traces are compared independently.
 * Do not install in shipping model runtime. */
void testNativeLFM3OfficialTraceSuite(void) {
    const char* model_path=getenv("RUDY_LFM3_GGUF_PATH");
    if (!model_path || !model_path[0]) model_path=getenv("LFM3_GGUF_PATH");
    if (!model_path || !model_path[0]) {
#ifdef _WIN32
        model_path="G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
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
    } else if(strcmp(case_name,"multiline")==0) {
        system_text="Keep answers concise.";
        user_text="Line one.\nLine two.";
        thinking=true;
    } else if(strcmp(case_name,"empty_system")==0) {
        system_text="";
        user_text="Testing 123";
    } else if(strcmp(case_name,"id_shipping")==0) {
        user_text="Apakah paket saya sudah dikirim? Nomor resi belum muncul.";
    } else if(strcmp(case_name,"id_refund")==0) {
        user_text="Barang yang datang rusak. Bagaimana cara minta pengembalian dana?";
    } else if(strcmp(case_name,"id_stock")==0) {
        user_text="Apakah ukuran M warna hitam masih tersedia?";
    } else if(strcmp(case_name,"id_checkout")==0) {
        user_text="Saya ingin beli dua botol, berapa totalnya termasuk ongkir?";
    } else if(strcmp(case_name,"id_cancel")==0) {
        user_text="Saya salah alamat, apakah pesanan bisa dibatalkan?";
    } else if(strcmp(case_name,"id_payment")==0) {
        user_text="Pembayaran saya sudah berhasil, tetapi status pesanan masih menunggu.";
    } else if(strcmp(case_name,"en_shipping")==0) {
        user_text="My parcel is delayed. Can you explain what I should check first?";
    } else if(strcmp(case_name,"en_refund")==0) {
        user_text="The item arrived broken. What is the return process?";
    } else if(strcmp(case_name,"en_stock")==0) {
        user_text="Is the medium black jacket available today?";
    } else if(strcmp(case_name,"en_checkout")==0) {
        user_text="How can I estimate shipping before I pay?";
    } else if(strcmp(case_name,"en_cancel")==0) {
        user_text="I entered the wrong address. Can I update it?";
    } else if(strcmp(case_name,"en_payment")==0) {
        user_text="My card was charged, but the order still says pending.";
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
    const char* repeat_env=getenv("RUDY_LFM3_OFFICIAL_TRACE_REPEAT");
    unsigned repeat_count=1u;
    uint64_t teacher_ids[256]={0};
    size_t teacher_count=0;
    const char* teacher_env=getenv("RUDY_LFM3_OFFICIAL_TRACE_TEACHER_IDS");
    if(teacher_env && teacher_env[0]) {
        const char* cursor=teacher_env;
        while(*cursor) {
            assert(teacher_count<256u);
            char* end=NULL;
            const unsigned long long parsed=strtoull(cursor,&end,10);
            assert(end && end!=cursor && parsed<RUDY_LFM3_VOCAB_SIZE);
            teacher_ids[teacher_count++]=(uint64_t)parsed;
            if(*end=='\0') break;
            assert(*end==',');
            cursor=end+1;
            assert(*cursor!='\0');
        }
        assert(teacher_count>0u);
    }
    if(repeat_env && repeat_env[0]) {
        char* end=NULL;
        const unsigned long parsed=strtoul(repeat_env,&end,10);
        assert(end && *end=='\0' && parsed>=1u && parsed<=128u &&
               "repeat-count must be an integer in [1,128]");
        repeat_count=(unsigned)parsed;
    }
    if (access(model_path,0)!=0) {
        const char* required=getenv("RUDY_LFM3_OFFICIAL_TRACE_REQUIRED");
        const bool must_run=required &&
            (strcmp(required,"1")==0 || strcmp(required,"true")==0 || strcmp(required,"TRUE")==0);
        if (must_run) {
            fprintf(stderr,"[FAIL] official LFM3 trace requires GGUF at: %s\n",model_path);
            assert(0 && "True source GGUF required for parity");
        }
        printf("[SKIP] official LFM3 trace GGUF unavailable at: %s "
               "(set RUDY_LFM3_GGUF_PATH and RUDY_LFM3_OFFICIAL_TRACE_REQUIRED=1 to gate parity)\n",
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
    /* E33-D teacher-forced quality diagnostics may replay up to 256
     * reference tokens after the prompt. This only expands the research
     * fixture context; production runtime defaults are unchanged. */
    assert(rudy_lfm3_forward_session_init(session,model,512u,32u*1024u*1024u));

    uint64_t prompt[512]={0};
    size_t prompt_count=0;
    assert(rudy_lfm3_chat_encode_user_prompt(
        tokenizer,system_text,user_text,thinking,prompt,512,&prompt_count));
    assert(prompt_count>0 && prompt_count<64);
    if(strcmp(case_name,"hi")==0) assert(prompt_count==12);
    uint64_t token_ids[32]={0};
    uint64_t reference_ids[32]={0};
    float logits[32]={0};
    size_t count=0;
    size_t reference_count=0;
    for(unsigned run=0;run<repeat_count;++run) {
        if(run>0) {
            assert(rudy_lfm3_forward_session_reset(session));
            memset(token_ids,0,sizeof(token_ids));
            memset(logits,0,sizeof(logits));
            count=0;
        }
        assert(rudy_lfm3_generate_greedy_ids(
            session,prompt,prompt_count,max_new,stop_eos,
            token_ids,logits,32,&count));
        assert(count>=1 && count<=max_new);
        if(!stop_eos) assert(count==max_new);
        if(stop_eos && count<max_new) assert(token_ids[count-1]==124900);
        if(run==0) {
            reference_count=count;
            memcpy(reference_ids,token_ids,count*sizeof(token_ids[0]));
        } else {
            assert(count==reference_count &&
                   memcmp(reference_ids,token_ids,count*sizeof(token_ids[0]))==0 &&
                   "warm repeated inference changed generated token IDs");
        }
    }
    uint64_t teacher_best_ids[256]={0};
    float teacher_best_logits[256]={0};
    uint64_t teacher_top5_ids[256][RUDY_LFM3_DIAGNOSTIC_TOPK]={0};
    float teacher_top5_logits[256][RUDY_LFM3_DIAGNOSTIC_TOPK]={0};
    const char* teacher_top5_env=getenv("RUDY_LFM3_OFFICIAL_TRACE_TEACHER_TOP5");
    const bool teacher_top5_enabled=!(teacher_top5_env && strcmp(teacher_top5_env,"0")==0);
    if(teacher_count>0u) {
        assert(repeat_count==1u && "teacher-forced trace does not support repeat mode");
        assert(rudy_lfm3_forward_session_reset(session));
        float teacher_hidden[RUDY_LFM3_EMBEDDING_DIM];
        float teacher_normed[RUDY_LFM3_EMBEDDING_DIM];
        for(size_t i=0;i<prompt_count;++i) {
            if(i+1u<prompt_count)
                assert(rudy_lfm3_forward_token_prefill(session,prompt[i]));
            else
                assert(rudy_lfm3_forward_token(session,prompt[i],
                    teacher_hidden,teacher_normed,NULL));
        }
        for(size_t step=0;step<teacher_count;++step) {
            assert(rudy_lfm3_greedy_top1_workers(model,teacher_normed,
                &teacher_best_ids[step],&teacher_best_logits[step],4u));
            if(teacher_top5_enabled)
                diagnostic_top5(model,teacher_normed,
                    teacher_top5_ids[step],teacher_top5_logits[step]);
            if(step+1u<teacher_count)
                assert(rudy_lfm3_forward_token(session,teacher_ids[step],
                    teacher_hidden,teacher_normed,NULL));
        }
    }
    /* Optional exact same-prefix logit comparison to upstream BF16:
     * re-evaluate prompt without generated tokens. Quantization may change
     * argmax, but candidate scores must refer to the identical context. */
    const char* diagnostic=getenv("RUDY_LFM3_OFFICIAL_TRACE_DIAGNOSE");
    const bool diagnose=diagnostic && strcmp(diagnostic,"1")==0;
    float native_probes[3]={0};
    float native_layer_norms[RUDY_LFM3_LAYER_COUNT]={0};
    float native_diag_last_hidden[RUDY_LFM3_EMBEDDING_DIM]={0};
    uint64_t native_top5_ids[RUDY_LFM3_DIAGNOSTIC_TOPK]={0};
    float native_top5_logits[RUDY_LFM3_DIAGNOSTIC_TOPK]={0};
    uint64_t native_probe_ids[RUDY_LFM3_DIAGNOSTIC_MAX_PROBES]={0};
    float native_probe_logits[RUDY_LFM3_DIAGNOSTIC_MAX_PROBES]={0};
    size_t native_probe_count=0;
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
        diagnostic_top5(model,normed,native_top5_ids,native_top5_logits);
        const char* probe_env=getenv("RUDY_LFM3_OFFICIAL_TRACE_PROBE_IDS");
        if(probe_env && probe_env[0]) {
            const char* cursor=probe_env;
            while(*cursor) {
                assert(native_probe_count<RUDY_LFM3_DIAGNOSTIC_MAX_PROBES);
                char* end=NULL;
                const unsigned long long parsed=strtoull(cursor,&end,10);
                assert(end && end!=cursor && parsed<RUDY_LFM3_VOCAB_SIZE);
                native_probe_ids[native_probe_count]=(uint64_t)parsed;
                assert(rudy_native_compute_logit(&model->base,normed,
                    native_probe_ids[native_probe_count],
                    &native_probe_logits[native_probe_count]));
                ++native_probe_count;
                if(*end=='\0') break;
                assert(*end==',');
                cursor=end+1;
                assert(*cursor!='\0');
            }
        }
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
    fprintf(f,"],\n  \"num_generated\":%zu,\n  \"repeat_count\":%u",
            count,repeat_count);
    if(teacher_count>0u) {
        fprintf(f,",\n  \"teacher_forced\":{\n    \"teacher_ids\":[");
        for(size_t i=0;i<teacher_count;++i)
            fprintf(f,"%s%llu",i?",":"",(unsigned long long)teacher_ids[i]);
        fprintf(f,"],\n    \"native_best_ids\":[");
        for(size_t i=0;i<teacher_count;++i)
            fprintf(f,"%s%llu",i?",":"",(unsigned long long)teacher_best_ids[i]);
        fprintf(f,"],\n    \"native_best_logits\":[");
        for(size_t i=0;i<teacher_count;++i)
            fprintf(f,"%s%.9g",i?",":"",(double)teacher_best_logits[i]);
        fprintf(f,"],\n    \"top5_enabled\":%s",teacher_top5_enabled?"true":"false");
        if(teacher_top5_enabled) {
            fprintf(f,",\n    \"native_top5_ids\":[");
            for(size_t step=0;step<teacher_count;++step) {
                fprintf(f,"%s[",step?",":"");
                for(size_t i=0;i<RUDY_LFM3_DIAGNOSTIC_TOPK;++i)
                    fprintf(f,"%s%llu",i?",":"",(unsigned long long)teacher_top5_ids[step][i]);
                fprintf(f,"]");
            }
            fprintf(f,"],\n    \"native_top5_logits\":[");
            for(size_t step=0;step<teacher_count;++step) {
                fprintf(f,"%s[",step?",":"");
                for(size_t i=0;i<RUDY_LFM3_DIAGNOSTIC_TOPK;++i)
                    fprintf(f,"%s%.9g",i?",":"",(double)teacher_top5_logits[step][i]);
                fprintf(f,"]");
            }
            fprintf(f,"]");
        }
        fprintf(f,"\n  }");
    }
    if(diagnose) {
        fprintf(f,
            ",\n  \"native_first_step_probe\":{\"873\":%.9g,\"24359\":%.9g,\"124900\":%.9g}",
            (double)native_probes[0],(double)native_probes[1],(double)native_probes[2]);
        fprintf(f,",\n  \"native_last_prompt_layer_l2\":[");
        for(size_t i=0;i<RUDY_LFM3_LAYER_COUNT;++i)
            fprintf(f,"%s%.9g",i?",":"",(double)native_layer_norms[i]);
        fprintf(f,"],\n  \"native_first_step_top5_ids\":[");
        for(size_t i=0;i<RUDY_LFM3_DIAGNOSTIC_TOPK;++i)
            fprintf(f,"%s%llu",i?",":"",(unsigned long long)native_top5_ids[i]);
        fprintf(f,"],\n  \"native_first_step_top5_logits\":[");
        for(size_t i=0;i<RUDY_LFM3_DIAGNOSTIC_TOPK;++i)
            fprintf(f,"%s%.9g",i?",":"",(double)native_top5_logits[i]);
        fprintf(f,"],\n  \"native_probe_ids\":[");
        for(size_t i=0;i<native_probe_count;++i)
            fprintf(f,"%s%llu",i?",":"",(unsigned long long)native_probe_ids[i]);
        fprintf(f,"],\n  \"native_probe_logits\":[");
        for(size_t i=0;i<native_probe_count;++i)
            fprintf(f,"%s%.9g",i?",":"",(double)native_probe_logits[i]);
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
