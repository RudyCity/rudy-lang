#include "rudy/ai/native/mmbert_pipeline.h"
#include "rudy/ai/native/tokenizer_metaspace_bpe.h"
#include "rudy/ai/native/mmbert_encoder.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define RUDY_MM_BERT_MAX_LEN 96u
#define RUDY_MM_BERT_HIDDEN 384u

struct RudyMmBertPipeline {
 RudyMmBertTokenizerOpaque *tok;
 RudyMmBertModelOpaque *model;
};
RudyMmBertPipeline* rudy_mmbert_pipeline_load(const char* tokenizer_json,
 const char* tokenizer_sha256,const char* model_safetensors,const char* model_sha256){
 if(!tokenizer_json || !tokenizer_sha256 || !model_safetensors || !model_sha256)
   return NULL;
 RudyMmBertPipeline* p=(RudyMmBertPipeline*)calloc(1,sizeof(*p));
 if(!p)return NULL;
 p->tok=rudy_mmbert_tokenizer_load(tokenizer_json,tokenizer_sha256);
 if(!p->tok){free(p);return NULL;}
 p->model=rudy_mmbert_model_load(model_safetensors,model_sha256);
 if(!p->model){
  rudy_mmbert_tokenizer_free(p->tok);
  free(p);return NULL;
 }
 return p;
}
void rudy_mmbert_pipeline_free(RudyMmBertPipeline* p){
 if(!p)return;
 if(p->model)rudy_mmbert_model_free(p->model);
 if(p->tok)rudy_mmbert_tokenizer_free(p->tok);
 free(p);
}
int32_t rudy_mmbert_pipeline_predict(RudyMmBertPipeline* p,
 const uint8_t* utf8,size_t bytes,const char* head,float* output,
 size_t output_capacity,size_t* token_count,size_t* logits_count){
 if(!p||!p->tok||!p->model||!utf8||!head||!output||
    !token_count||!logits_count||!bytes||bytes>262144u||
    output_capacity==0||output_capacity>64u)return -1;
 uint32_t ids[RUDY_MM_BERT_MAX_LEN];
 uint32_t mask[RUDY_MM_BERT_MAX_LEN];
 float* hidden=(float*)malloc(RUDY_MM_BERT_MAX_LEN*RUDY_MM_BERT_HIDDEN*sizeof(float));
 if(!hidden)return -2;
 size_t n=0,logits=0;
 int32_t rc=rudy_mmbert_tokenizer_encode(p->tok,utf8,bytes,ids,
                                        RUDY_MM_BERT_MAX_LEN,&n,true);
 if(rc!=0 || n==0 || n>RUDY_MM_BERT_MAX_LEN){free(hidden);return -3;}
 for(size_t i=0;i<n;i++)mask[i]=1;
 rc=rudy_mmbert_encoder_forward_cpu_f32(p->model,ids,mask,n,hidden,
                                       n*RUDY_MM_BERT_HIDDEN,NULL,0);
 if(rc){free(hidden);return -4;}
 rc=rudy_mmbert_head_logits_cpu_f32(p->model,head,hidden,mask,n,
                                   output,output_capacity,&logits);
 free(hidden);
 if(rc || logits==0 || logits>output_capacity)return -5;
 for(size_t i=0;i<logits;i++) if(!isfinite(output[i]))return -6;
 *token_count=n;
 *logits_count=logits;
 return 0;
}
