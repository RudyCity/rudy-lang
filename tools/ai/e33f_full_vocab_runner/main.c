/* R8-E33-F2 test-only: same-prefix native full-vocabulary F32 logit dump.
 * Protocol: CASE<TAB>decimal,token,IDs ; QUIT. No production sampler changes. */
#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/model.h"
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CAP 512u
int main(int argc,char**argv){
  if(argc!=3 || sizeof(float)!=4 || FLT_RADIX!=2){fprintf(stderr,"usage: full_vocab MODEL.gguf OUTPUT_DIR\n");return 2;}
  RudyLFM3ModelDescriptor*m=calloc(1,sizeof(*m));
  RudyLFM3ForwardSession*s=calloc(1,sizeof(*s));
  float*logits=malloc((size_t)RUDY_LFM3_VOCAB_SIZE*sizeof(float));
  if(!m||!s||!logits)return 3;
  int rc=4;size_t cb=0;unsigned served=0;
  rudy_lfm3_descriptor_init(m);
  if(!rudy_lfm3_descriptor_load(argv[1],m) ||
     !rudy_lfm3_forward_required_cache_bytes(CAP,&cb) ||
     !rudy_lfm3_forward_session_init(s,m,CAP,cb))goto done;
  rc=0;
  printf("READY\tvocab=%u\tcache_bytes=%zu\n",(unsigned)RUDY_LFM3_VOCAB_SIZE,cb);fflush(stdout);
  char line[16384];
  while(fgets(line,sizeof(line),stdin)){
    size_t len=strlen(line);
    if(len>=sizeof(line)-1&&line[len-1]!='\n'){rc=5;break;}
    while(len&&(line[len-1]=='\r'||line[len-1]=='\n'))line[--len]='\0';
    if(!strcmp(line,"QUIT"))break;
    char*ids=strchr(line,'\t');
    if(!ids||ids==line){rc=6;break;}
    *ids++='\0';
    if(strlen(line)>75){rc=6;break;}
    for(char*p=line;*p;p++)if(!( (*p>='a'&&*p<='z')||(*p>='A'&&*p<='Z')||(*p>='0'&&*p<='9')||*p=='_'||*p=='-')){rc=6;break;}
    if(rc)break;
    uint64_t tok[CAP];size_t n=0;char*cur=ids;
    while(*cur){
      if(n>=CAP){rc=7;break;}
      char*end=NULL;unsigned long long x=strtoull(cur,&end,10);
      if(end==cur||x>=RUDY_LFM3_VOCAB_SIZE){rc=7;break;}
      tok[n++]=(uint64_t)x;
      if(!*end)break;
      if(*end!=','||!end[1]){rc=7;break;}
      cur=end+1;
    }
    if(rc||!n){rc=7;break;}
    if(!rudy_lfm3_forward_session_reset(s)||s->next_token!=0){rc=8;break;}
    float hidden[RUDY_LFM3_EMBEDDING_DIM],normed[RUDY_LFM3_EMBEDDING_DIM];
    for(size_t i=0;i<n;i++){
      if(i+1<n){if(!rudy_lfm3_forward_token_prefill(s,tok[i])){rc=9;break;}}
      else if(!rudy_lfm3_forward_token(s,tok[i],hidden,normed,NULL)){rc=9;break;}
    }
    if(rc)break;
    uint64_t best_id=0;float best=-INFINITY;
    for(uint64_t i=0;i<RUDY_LFM3_VOCAB_SIZE;i++){
      if(!rudy_native_compute_logit(&m->base,normed,i,&logits[i])||!isfinite(logits[i])){rc=10;break;}
      if(logits[i]>best){best=logits[i];best_id=i;}
    }
    if(rc)break;
    char path[1024],tmp[1050];
    if(snprintf(path,sizeof(path),"%s/%s.f32",argv[2],line)>=(int)sizeof(path)){rc=11;break;}
    if(snprintf(tmp,sizeof(tmp),"%s.partial",path)>=(int)sizeof(tmp)){rc=11;break;}
    FILE*f=fopen(tmp,"wb");if(!f){rc=12;break;}
    size_t written=fwrite(logits,sizeof(float),RUDY_LFM3_VOCAB_SIZE,f);
    int closed=fclose(f);
    if(written!=RUDY_LFM3_VOCAB_SIZE||closed||rename(tmp,path)){remove(tmp);rc=13;break;}
    /* E33-F3 opt-in experiment: last normalized native hidden state (2048 F32)
     * for a separate first-party C full-head precision experiment.
     * No production interface or persisted customer content changes. */
    const char* dump_norm=getenv("RUDY_E33F3_DUMP_NORM");
    if(dump_norm && !strcmp(dump_norm,"1")){
      if(snprintf(path,sizeof(path),"%s/%s.norm.f32",argv[2],line)>=(int)sizeof(path)){rc=14;break;}
      if(snprintf(tmp,sizeof(tmp),"%s.partial",path)>=(int)sizeof(tmp)){rc=14;break;}
      FILE*g=fopen(tmp,"wb");if(!g){rc=15;break;}
      size_t nwrite=fwrite(normed,sizeof(float),RUDY_LFM3_EMBEDDING_DIM,g);
      int nclose=fclose(g);
      if(nwrite!=RUDY_LFM3_EMBEDDING_DIM||nclose||rename(tmp,path)){remove(tmp);rc=16;break;}
    }
    printf("RESULT\t%s\ttokens=%zu\ttop1=%" PRIu64 "\tmax=%.9g\n",line,n,best_id,(double)best);fflush(stdout);served++;
  }
  if(!rc){printf("EXIT_OK\tserved=%u\n",served);fflush(stdout);}
  else fprintf(stderr,"FAIL code=%d served=%u\n",rc,served);
done:
  if(s)rudy_lfm3_forward_session_free(s);
  if(m)rudy_lfm3_descriptor_free(m);
  free(s);free(m);free(logits);
  return rc;
}
