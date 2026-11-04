/* Scoped Linux/POSIX native LFM3 queue pilot. No HTTP, no external shell,
 * no model provider, no weights in source. This is NOT a production server.
 * stdin protocol: tenant-id TAB user UTF8 LF, "FLUSH" LF, "QUIT" LF.
 * Bounded: 12 queued requests, 4 tenants, 4 queued requests per tenant,
 * max 256 user bytes, max 8 greedy output tokens, one live model/one session.
 * Model loaded/tokenizer initialized only once; isolated KV reset per job.
 */
#define _POSIX_C_SOURCE 200809L
#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/lfm3_chat.h"
#include "rudy/ai/native/lfm3_generate.h"
#include "rudy/ai/native/tokenizer.h"
#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

enum { MAX_QUEUE=12, MAX_TENANTS=4, MAX_PER_TENANT=4,
       MAX_TENANT_LEN=24, MAX_USER=256, MAX_LINE=320,
       PROMPT_CAPACITY=256, MAX_OUT=8 };
typedef struct Job {
    char tenant[MAX_TENANT_LEN+1];
    char user[MAX_USER+1];
    unsigned tenant_idx, ordinal;
    int done;
} Job;
static Job jobs[MAX_QUEUE];
static char tenants[MAX_TENANTS][MAX_TENANT_LEN+1];
static unsigned counts[MAX_TENANTS];
static size_t tenant_count, count, pending;
static unsigned next_tenant, next_ordinal, served, canceled;
/* Optional cooperative per-job deadline; a single full 24-layer token
 * cannot be interrupted mid-forward. Never claim hard preemption. */
static unsigned deadline_ms=0u;
static double clock_s(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t))return 0.;
    return (double)t.tv_sec+1e-9*(double)t.tv_nsec;
}
static bool deadline_cancel(void* user) {
    const double* stop=(const double*)user;
    return stop && clock_s()>=*stop;
}
static int valid_tenant(const char*str,size_t n) {
    if(n==0||n>MAX_TENANT_LEN)return 0;
    for(size_t i=0;i<n;i++) {
        unsigned char c=(unsigned char)str[i];
        if(!( (c>='a'&&c<='z') || (c>='A'&&c<='Z') ||
              (c>='0'&&c<='9') || c=='_' || c=='-'))return 0;
    }
    return 1;
}
static int enqueue(const char* line,size_t n) {
    if(pending>=MAX_QUEUE || n<3 || n>MAX_LINE)return 0;
    const char*sep=memchr(line,'\t',n);
    if(!sep)return 0;
    size_t tn=(size_t)(sep-line), len=n-tn-1u;
    if(!valid_tenant(line,tn)||!len||len>MAX_USER)return 0;
    for(size_t i=0;i<len;i++) {
        unsigned char c=(unsigned char)sep[1+i];
        if(c<32 || c==127)return 0;
    }
    unsigned which=MAX_TENANTS;
    for(unsigned i=0;i<tenant_count;i++)
        if(strlen(tenants[i])==tn && !memcmp(tenants[i],line,tn)){
            which=i;break;
        }
    if(which==MAX_TENANTS) {
        if(tenant_count<MAX_TENANTS) {
            which=(unsigned)tenant_count++;
        } else {
            /* Reclaim an empty tenant lane after its final pending request
             * has been canceled. Live tenants keep their stable lane IDs. */
            for(unsigned i=0;i<MAX_TENANTS;i++)
                if(counts[i]==0u) {which=i;break;}
            if(which==MAX_TENANTS)return 0;
        }
        memset(tenants[which],0,sizeof(tenants[which]));
        memcpy(tenants[which],line,tn);
        tenants[which][tn]='\0';
    }
    if(counts[which]>=MAX_PER_TENANT)return 0;
    /* Reuse a canceled slot without reusing its immutable ordinal.
     * MAX_QUEUE limits live pending jobs, not the number ever canceled. */
    size_t slot=count;
    for(size_t i=0;i<count;i++)if(jobs[i].done) {
        slot=i;break;
    }
    if(slot==count) {
        if(count>=MAX_QUEUE)return 0;
        ++count;
    }
    Job*j=&jobs[slot];
    memset(j,0,sizeof(*j));
    memcpy(j->tenant,line,tn);j->tenant[tn]='\0';
    memcpy(j->user,sep+1,len);j->user[len]='\0';
    j->tenant_idx=which;j->ordinal=next_ordinal++;
    counts[which]++;pending++;
    return 1;
}
/* Only not-yet-dispatched jobs can be canceled. No callback or thread may
 * observe their output; generation already in progress is canceled via the
 * separate cooperative deadline/cancellation API, not stdin. */
static int cancel_pending(unsigned ordinal) {
    for(size_t i=0;i<count;i++) {
        Job*j=&jobs[i];
        if(j->ordinal!=ordinal)continue;
        if(j->done)return 0;
        j->done=1;
        counts[j->tenant_idx]--;
        pending--;
        canceled++;
        printf("CANCEL_OK ordinal=%u tenant=%s\n",ordinal,j->tenant);
        fflush(stdout);
        memset(j->user,0,sizeof(j->user));
        return 1;
    }
    return 0;
}
static void clear_batch(void) {
    memset(jobs,0,sizeof(jobs));
    memset(tenants,0,sizeof(tenants));
    memset(counts,0,sizeof(counts));
    count=tenant_count=next_tenant=next_ordinal=pending=0;
}
static Job*pick_next(void) {
    if(!tenant_count)return NULL;
    for(unsigned i=0;i<tenant_count;i++) {
        unsigned ti=(unsigned)((next_tenant+i)%tenant_count);
        for(size_t j=0;j<count;j++)if(!jobs[j].done && jobs[j].tenant_idx==ti){
            next_tenant=(ti+1u)%(unsigned)tenant_count;
            jobs[j].done=1;
            pending--;
            counts[ti]--;
            return &jobs[j];
        }
    }
    return NULL;
}
static int batch(RudyNativeTokenizer*t,RudyLFM3ForwardSession*s,
                 unsigned max_new,int dry) {
    if(!pending) {
        puts("EMPTY_BATCH");fflush(stdout);
        clear_batch();return 1;
    }
    size_t processed=0;
    while(pending) {
        Job*j=pick_next();if(!j)return 0;
        processed++;
        if(dry) {
            printf("DRY_RESULT ordinal=%u tenant=%s\n",j->ordinal,j->tenant);
            served++;
            continue;
        }
        if(!rudy_lfm3_forward_session_reset(s) || s->next_token!=0) {
            fprintf(stderr,"SESSION_RESET_FAILED\n");return 0;
        }
        uint64_t prompt[PROMPT_CAPACITY];
        size_t n=0;
        if(!rudy_lfm3_chat_encode_user_prompt(t,NULL,j->user,false,
                                               prompt,PROMPT_CAPACITY,&n) ||
            n==0 || n> s->global_capacity-max_new) {
            fprintf(stderr,"PROMPT_ADMISSION_FAILED tenant=%s\n",j->tenant);return 0;
        }
        /* Research-only: optional exact native prompt token-ID evidence.
         * Disabled by default to avoid leaking user prompt tokens in logs.
         * Never enable on personal/customer production workloads. */
        const char* trace_prompt=getenv("RUDY_LFM3_RESEARCH_TRACE_PROMPT_IDS");
        if(trace_prompt && strcmp(trace_prompt,"1")==0) {
            printf("PROMPT_IDS ordinal=%u ids=",j->ordinal);
            for(size_t id_i=0;id_i<n;id_i++)
                printf("%s%" PRIu64,id_i?",":"",prompt[id_i]);
            putchar('\n');
            fflush(stdout);
        }
        uint64_t output[MAX_OUT]={0};
        float scores[MAX_OUT]={0};
        size_t produced=0;
        const double started=clock_s();
        const double stop_at=started+(double)deadline_ms/1000.0;
        if(!rudy_lfm3_generate_greedy_ids_cancellable(
             s,prompt,n,max_new,true,output,scores,MAX_OUT,&produced,
             deadline_ms?deadline_cancel:NULL,
             deadline_ms?(void*)&stop_at:NULL)) {
            fprintf(stderr,"INFERENCE_FAILED_OR_DEADLINE tenant=%s\n",
                    j->tenant);
            if(s->next_token!=0u) {
                fprintf(stderr,"DEADLINE_RESET_FAILED\n");
            }
            return 0;
        }
        const double seconds=clock_s()-started;
        printf("RESULT ordinal=%u tenant=%s input_tokens=%zu output_tokens=%zu first_id=%" PRIu64 " seconds=%.3f\n",
               j->ordinal,j->tenant,n,produced,produced?output[0]:0,seconds);
        fflush(stdout);
        served++;
    }
    if(!dry && !rudy_lfm3_forward_session_reset(s)) {
        fprintf(stderr,"POST_BATCH_SESSION_RESET_FAILED\n");return 0;
    }
    printf("BATCH_OK jobs=%zu model_reloads=0\n",processed);
    fflush(stdout);
    clear_batch();return 1;
}
int main(int argc,char**argv) {
    const int dry=argc==2 && strcmp(argv[1],"--dry-run")==0;
    if(!dry && (argc<2||argc>3)) {
        fprintf(stderr,"usage: %s GGUF [MAX_NEW_1_TO_8] | --dry-run\n",argv[0]);return 2;
    }
    const char* deadline_env=getenv("RUDY_LFM3_JOB_DEADLINE_MS");
    if(deadline_env && *deadline_env) {
        char* end=NULL;
        const unsigned long ms=strtoul(deadline_env,&end,10);
        if(end==deadline_env || *end || ms<1ul || ms>600000ul) {
            fprintf(stderr,"INVALID_JOB_DEADLINE_MS\n");
            return 13;
        }
        deadline_ms=(unsigned)ms;
    }
    unsigned max_new=1;
    if(!dry && argc==3) {
        char*end=NULL;
        unsigned long v=strtoul(argv[2],&end,10);
        if(!end||*end||v<1||v>MAX_OUT)return 2;
        max_new=(unsigned)v;
    }
    RudyLFM3ModelDescriptor*m=NULL;
    RudyNativeTokenizer*t=NULL;
    RudyLFM3ForwardSession*s=NULL;
    int model_initialized=0;
    int rc=0;
    if(!dry) {
        m=calloc(1,sizeof(*m));t=calloc(1,sizeof(*t));s=calloc(1,sizeof(*s));
        if(!m||!t||!s){rc=3;goto cleanup;}
        rudy_lfm3_descriptor_init(m);
        model_initialized=1;
        const double start=clock_s();
        if(!rudy_lfm3_descriptor_load(argv[1],m)){rc=4;goto cleanup;}
        if(!rudy_lfm3_tokenizer_load_descriptor(m,t)){rc=5;goto cleanup;}
        size_t bytes=0;
        if(!rudy_lfm3_forward_required_cache_bytes(PROMPT_CAPACITY,&bytes)||
           bytes>64u*1024u*1024u||
           !rudy_lfm3_forward_session_init(s,m,PROMPT_CAPACITY,bytes)){
            rc=6;goto cleanup;
        }
        printf("READY model_load_seconds=%.3f cache_budget_bytes=%zu worker_env=%s\n",
                clock_s()-start,bytes,
                getenv("RUDY_LFM3_MATVEC_WORKERS")?
                    getenv("RUDY_LFM3_MATVEC_WORKERS"):"auto");
        fflush(stdout);
    } else {puts("DRY_READY");fflush(stdout);}
    char line[MAX_LINE+3];
    while(fgets(line,sizeof(line),stdin)) {
        size_t n=strlen(line);
        if(!n){rc=7;break;}
        if(line[n-1]!='\n' && !feof(stdin)){
            fprintf(stderr,"LINE_OVERFLOW_REJECTED\n");rc=7;break;
        }
        if(n && line[n-1]=='\n')--n;
        if(n && line[n-1]=='\r')--n;
        if(n==4 && !memcmp(line,"QUIT",4)){
            if(pending){fprintf(stderr,"QUIT_WITH_PENDING_REJECTED\n");rc=8;}
            break;
        }
        if(n==5 && !memcmp(line,"FLUSH",5)) {
            if(!batch(t,s,max_new,dry)){rc=9;break;}
            continue;
        }
        if(n>=7 && !memcmp(line,"CANCEL ",7)) {
            const char*digits=line+7;
            if(*digits=='\0' || *digits=='+' || *digits=='-' ||
               (n>8 && digits[0]=='0')) {
                fprintf(stderr,"CANCEL_REJECTED\n");rc=14;break;
            }
            char*end=NULL;
            unsigned long number=strtoul(digits,&end,10);
            if(end!=line+n || number>UINT32_MAX ||
               !cancel_pending((unsigned)number)) {
                fprintf(stderr,"CANCEL_REJECTED\n");rc=14;break;
            }
            continue;
        }
        if(!enqueue(line,n)) {
            fprintf(stderr,"QUEUE_ADMISSION_REJECTED\n");rc=10;break;
        }
    }
    if(!rc && ferror(stdin))rc=11;
    if(!rc && pending){fprintf(stderr,"UNFLUSHED_BATCH_REJECTED\n");rc=12;}
    if(!rc){
        struct rusage usage;
        if(!dry && !getrusage(RUSAGE_SELF,&usage))
            printf("PEAK_RSS_MiB %.2f\n",usage.ru_maxrss/1024.);
        printf("EXIT_OK served=%u model_loads=%u canceled=%u\n",
               served,dry?0u:1u,canceled);
    }
cleanup:
    if(s)rudy_lfm3_forward_session_free(s);
    if(t)rudy_native_tokenizer_free(t);
    if(m && model_initialized)rudy_lfm3_descriptor_free(m);
    free(s);free(t);free(m);
    return rc;
}
