/* RML12 native stream inference, length-delimited UTF-8 data from stdin.
 * Each sample: 4-byte unsigned little-endian size then raw bytes; zero length EOF.
 * Output one JSON line per sample. No training and no source data is written.
 */
#include "rudy/ai/native/mmbert_pipeline.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define MAX_TEXT 262144u
int main(int argc,char **argv){
 if(argc!=3){fputs("usage: rml12_stream <tokenizer.json> <model.safetensors>\n",stderr);return 2;}
 RudyMmBertPipeline* p=rudy_mmbert_pipeline_load(argv[1],
   "1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a",
   argv[2],
   "cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6");
 if(!p){fputs("RML12_PINNED_PIPELINE_LOAD_FAIL\n",stderr);return 3;}
 unsigned char *buffer=(unsigned char*)malloc(MAX_TEXT);
 if(!buffer){rudy_mmbert_pipeline_free(p);return 4;}
 size_t cases=0;
 for(;;){
  unsigned char sz[4]={0};
  size_t got=fread(sz,1,4,stdin);
  if(got==0)break;
  if(got!=4){fputs("PARTIAL_LENGTH\n",stderr);return 5;}
  uint32_t length=((uint32_t)sz[0])|((uint32_t)sz[1]<<8)|
                  ((uint32_t)sz[2]<<16)|((uint32_t)sz[3]<<24);
  if(length==0)break;
  if(length>MAX_TEXT){fputs("INVALID_LENGTH\n",stderr);return 6;}
  if(fread(buffer,1,length,stdin)!=length){fputs("PARTIAL_SAMPLE\n",stderr);return 7;}
  float logits[64]={0};
  size_t tokens=0,classes=0;
  int rc=rudy_mmbert_pipeline_predict(p,buffer,length,"heads.sunguard__verdict",
                                       logits,64,&tokens,&classes);
  if(rc!=0){fprintf(stderr,"RML12_SAMPLE_INFERENCE_FAIL sample=%zu rc=%d\n",cases,rc);return 8;}
  printf("{\"sample\":%zu,\"token_count\":%zu,\"logits\":[",cases,tokens);
  for(size_t i=0;i<classes;i++){
   if(!isfinite(logits[i]))return 9;
   printf(i==0?"%.9g":",%.9g",logits[i]);
  }
  puts("]}");
  cases++;
 }
 fflush(stdout);
 free(buffer);
 rudy_mmbert_pipeline_free(p);
 return 0;
}
