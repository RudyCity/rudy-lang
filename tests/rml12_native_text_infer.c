#include "rudy/ai/native/tokenizer_metaspace_bpe.h"
#include "rudy/ai/native/mmbert_encoder.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* TOKEN_SHA="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a";
static const char* MODEL_SHA="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6";
static const char* HEADS[]={
 "heads.guardian__escalation_needed","heads.guardian__fraud_label",
 "heads.guardian__frustration","heads.reflex__action",
 "heads.reflex__approval_required","heads.reflex__domain",
 "heads.reflex__intent","heads.reflex__urgency",
 "heads.sunguard__severity","heads.sunguard__threat",
 "heads.sunguard__verdict"
};
int main(int argc,char**argv){
 if(argc!=3){fputs("usage: rml12_native_text_infer <tokenizer_json> <model_safetensors>\n",stderr);return 1;}
 RudyMmBertTokenizerOpaque* tokenizer=rudy_mmbert_tokenizer_load(argv[1],TOKEN_SHA);
 if(!tokenizer){fputs("tokenizer SHA/schema rejected\n",stderr);return 2;}
 RudyMmBertModelOpaque* model=rudy_mmbert_model_load(argv[2],MODEL_SHA);
 if(!model){rudy_mmbert_tokenizer_free(tokenizer);fputs("model SHA/schema rejected\n",stderr);return 3;}
 /* Deliberately synthetic benign multilingual text, never Q15 DEV/TEST or PII. */
 const char* input="Halo, can you please explain the shipping status? Terima kasih!";
 uint32_t ids[96]={0},mask[96]={0};
 size_t n=0;
 int rc=rudy_mmbert_tokenizer_encode(tokenizer,(const uint8_t*)input,strlen(input),
                                  ids,96,&n,true);
 if(rc||n<3||n>96||ids[0]!=2||ids[n-1]!=1) {
   fprintf(stderr,"native tokenization failed: %d %zu\n",rc,n);return 4;
 }
 for(size_t i=0;i<n;i++)mask[i]=1;
 float* hidden=(float*)calloc(n*384,sizeof(float));
 if(!hidden){fputs("host allocation failure\n",stderr);return 5;}
 rc=rudy_mmbert_encoder_forward_cpu_f32(model,ids,mask,n,hidden,n*384,NULL,0);
 if(rc){fprintf(stderr,"22-layer full-native inference failed: %d\n",rc);return 6;}
 for(size_t i=0;i<n*384;i++)if(!isfinite(hidden[i])) {
   fprintf(stderr,"nonfinite hidden value at %zu\n",i);return 7;
 }
 size_t head_count=0;double checksum=0.0;
 for(size_t head=0;head<sizeof(HEADS)/sizeof(HEADS[0]);head++){
    float logits[64]={0};size_t count=0;
    rc=rudy_mmbert_head_logits_cpu_f32(model,HEADS[head],hidden,mask,n,logits,64,&count);
    if(rc || count<2 || count>64){
      fprintf(stderr,"head inference failed: %s, rc=%d, classes=%zu\n",HEADS[head],rc,count);
      return 8;
    }
    for(size_t j=0;j<count;j++){
      if(!isfinite(logits[j]))return 9;
      checksum+=(double)logits[j]*(double)(head+1)*(double)(j+1);
    }
    head_count++;
 }
 /* Check negative paths and make sure an invalid ID cannot be silently accepted. */
 ids[0]=256000;
 if(rudy_mmbert_encoder_forward_cpu_f32(model,ids,mask,n,hidden,n*384,NULL,0)!=-2){
    fputs("invalid token ID not rejected\n",stderr);return 10;
 }
 free(hidden);
 rudy_mmbert_model_free(model);
 rudy_mmbert_tokenizer_free(tokenizer);
 printf("RML12_NATIVE_TEXT_TO_22L_11HEADS_PASS tokens=%zu heads=%zu checksum=%.9g\n",
        n,head_count,checksum);
 return 0;
}
