#include "rudy/ai/native/mmbert_pipeline.h"
#include <stdio.h>
#include <math.h>
#include <string.h>
int main(int argc,char**argv){
 if(argc!=3){fprintf(stderr,"usage: test <tokenizer.json> <model.safetensors>\n");return 2;}
 const char* toksha="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a";
 const char* modsha="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6";
 RudyMmBertPipeline *p=rudy_mmbert_pipeline_load(argv[1],toksha,argv[2],modsha);
 if(!p){fprintf(stderr,"pipeline_load failed\n");return 3;}
 const char *text="hello world";
 float out[64]={0},repeat[64]={0};
 size_t tokcount=0,n=0,tokrepeat=0,nrepeat=0;
 int rc=rudy_mmbert_pipeline_predict(p,(const unsigned char*)text,strlen(text),
     "heads.sunguard__verdict",out,64,&tokcount,&n);
 if(rc!=0 || tokcount!=4 || n==0){fprintf(stderr,"inference rc=%d tokens=%zu logits=%zu\n",rc,tokcount,n);return 4;}
 rc=rudy_mmbert_pipeline_predict(p,(const unsigned char*)text,strlen(text),
     "heads.sunguard__verdict",repeat,64,&tokrepeat,&nrepeat);
 if(rc!=0 || tokrepeat!=tokcount || nrepeat!=n)return 5;
 for(size_t i=0;i<n;i++){
  if(!isfinite(out[i])||out[i]!=repeat[i])return 6;
 }
 const char* names[]={"heads.reflex__domain","heads.reflex__intent","heads.reflex__action",
 "heads.reflex__urgency","heads.reflex__approval_required","heads.guardian__frustration",
 "heads.guardian__fraud_label","heads.guardian__escalation_needed",
 "heads.sunguard__threat","heads.sunguard__severity","heads.sunguard__verdict"};
 for(size_t i=0;i<11;i++){
  rc=rudy_mmbert_pipeline_predict(p,(const unsigned char*)text,strlen(text),
      names[i],out,64,&tokcount,&n);
  if(rc!=0 || n==0){fprintf(stderr,"head %s rc %d\n",names[i],rc);return 7;}
 }
 unsigned char bad_utf8[]={0xff,0xfe};
 if(rudy_mmbert_pipeline_predict(p,bad_utf8,2,names[0],out,64,&tokcount,&n)!=-3)return 8;
 if(rudy_mmbert_pipeline_predict(p,(const unsigned char*)text,strlen(text),
       "heads.nonexistent",out,64,&tokcount,&n)!=-5)return 9;
 rudy_mmbert_pipeline_free(p);
 printf("RML12_NATIVE_TEXT_TO_22LAYER_TO_11HEADS_PASS\\n");
 return 0;
}
