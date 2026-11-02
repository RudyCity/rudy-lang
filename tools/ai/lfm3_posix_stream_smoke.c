/* R8-E19: original Q6_K GGUF native LFM3 raw-token streaming smoke,
 * POSIX Linux only, 21-token official Indonesian math prompt.
 * No network or service, does not create/alter persistent state.
 */
#define _POSIX_C_SOURCE 200809L
#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/lfm3_generate.h"
#include "rudy/ai/native/lfm3_chat.h"
#include "rudy/ai/native/tokenizer.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct Events {
    unsigned tokens, commits, aborts;
    bool reject;
} Events;

static bool stream(RudyLFM3StreamEvent event, uint64_t id, float score,
                   size_t index, void* user_data) {
    Events* e=(Events*)user_data;
    if (event==RUDY_LFM3_STREAM_TOKEN) {
        if (index!=e->tokens || id!=24359u || !isfinite(score)) return false;
        e->tokens++;
        return !e->reject;
    }
    if (event==RUDY_LFM3_STREAM_COMMIT) {
        if (index!=e->tokens) return false;
        e->commits++;
    } else if (event==RUDY_LFM3_STREAM_ABORT) {
        if (index!=e->tokens) return false;
        e->aborts++;
    } else return false;
    return true;
}
int main(int argc,char**argv) {
    if (argc!=2) return 2;
    RudyLFM3ModelDescriptor*m=calloc(1,sizeof(*m));
    RudyNativeTokenizer*t=calloc(1,sizeof(*t));
    RudyLFM3ForwardSession*s=calloc(1,sizeof(*s));
    if(!m||!t||!s)return 3;
    rudy_lfm3_descriptor_init(m);
    if(!rudy_lfm3_descriptor_load(argv[1],m))return 4;
    if(m->q6_k_tensor_count!=154||m->q8_0_tensor_count!=0)return 5;
    if(!rudy_lfm3_tokenizer_load_descriptor(m,t))return 6;
    uint64_t prompt[64]={0};size_t n=0;
    if(!rudy_lfm3_chat_encode_user_prompt(
           t,NULL,"Berapa hasil 12 dikali 7?",false,prompt,64,&n)||n!=21)return 7;
    size_t bytes=0;
    if(!rudy_lfm3_forward_required_cache_bytes(24,&bytes) ||
       !rudy_lfm3_forward_session_init(s,m,24,bytes))return 8;
    uint64_t ids[2]={UINT64_MAX,UINT64_MAX};float scores[2]={-999.f,-999.f};
    size_t produced=999;
    Events e={0};
    if(!rudy_lfm3_generate_greedy_ids_stream(
         s,prompt,n,1,true,ids,scores,2,&produced,NULL,NULL,stream,&e))return 9;
    if(produced!=1||ids[0]!=24359u||e.tokens!=1||e.commits!=1||e.aborts!=0)
        return 10;
    const float official= scores[0];
    if(!rudy_lfm3_forward_session_reset(s))return 11;
    ids[0]=UINT64_MAX;scores[0]=-999.f;produced=999;
    e=(Events){0};e.reject=true;
    if(rudy_lfm3_generate_greedy_ids_stream(
         s,prompt,n,1,true,ids,scores,2,&produced,NULL,NULL,stream,&e))return 12;
    if(ids[0]!=UINT64_MAX||scores[0]!=-999.f||produced!=999 ||
       s->next_token!=0 || e.tokens!=1||e.aborts!=1||e.commits!=0)return 13;
    if(!rudy_lfm3_generate_greedy_ids(
           s,prompt,n,1,true,ids,scores,2,&produced))return 14;
    if(ids[0]!=24359u||produced!=1 ||
       fabs((double)scores[0]-(double)official)>0.000002)return 15;
    puts("PASS LFM3 Q6_K Linux streaming TOKEN/COMMIT/ABORT and legacy parity");
    rudy_lfm3_forward_session_free(s);
    rudy_native_tokenizer_free(t);
    rudy_lfm3_descriptor_free(m);
    free(s);free(t);free(m);
    return 0;
}
