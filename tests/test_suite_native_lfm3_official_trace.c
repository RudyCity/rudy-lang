#include "rudy/ai/native/lfm3_chat.h"
#include "rudy/ai/native/lfm3.h"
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
    if (!model_path || !model_path[0])
        model_path="G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
    const char* output=getenv("RUDY_LFM3_OFFICIAL_TRACE_FILE");
    if (!output || !output[0])
        output="build/lfm3_r8e8_native_trace.json";

    const char* count_env=getenv("RUDY_LFM3_OFFICIAL_TRACE_TOKENS");
    const uint32_t max_new=count_env && strcmp(count_env,"32")==0 ? 32u : 8u;
    const char* eos_env=getenv("RUDY_LFM3_OFFICIAL_TRACE_STOP_ON_EOS");
    const bool stop_eos=eos_env && strcmp(eos_env,"1")==0;
    if (count_env && strcmp(count_env,"8")!=0 && strcmp(count_env,"32")!=0) {
        fprintf(stderr,"invalid token-count (8 or 32 only)\n");
        assert(0);
    }
    assert(access(model_path,0)==0 && "True source GGUF required for parity");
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
        tokenizer,NULL,"Hi",false,prompt,512,&prompt_count));
    assert(prompt_count==12);
    uint64_t token_ids[32]={0};
    float logits[32]={0};
    size_t count=0;
    assert(rudy_lfm3_generate_greedy_ids(
        session,prompt,prompt_count,max_new,stop_eos,
        token_ids,logits,32,&count));
    assert(count>=1 && count<=max_new);
    if(!stop_eos) assert(count==max_new);
    if(stop_eos && count<max_new) assert(token_ids[count-1]==124900);
    FILE* f=fopen(output,"wb");
    assert(f && "Cannot write private research output");
    fprintf(f,"{\n  \"engine\":\"Rudy native GGUF Q4_K_M\",\n");
    fprintf(f,"  \"case\":\"hi\",\n  \"thinking\":false,\n  \"stop_on_eos\":%s,\n  \"prompt_token_ids\":[",
            stop_eos?"true":"false");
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
    fprintf(f,"],\n  \"num_generated\":%zu\n}\n",count);
    assert(!ferror(f));
    assert(fclose(f)==0);
    printf("[PASS] native GGUF full 24-layer %zu-token trace saved: %s\n",count,output);

    rudy_lfm3_forward_session_free(session);
    rudy_lfm3_descriptor_free(model);
    rudy_native_tokenizer_free(tokenizer);
    free(session); free(model); free(tokenizer);
}
