/* Rudy E33-F3 one-factor precision ablation, test-only native C head.
 * Frozen native Rudy final hidden state; replace quantized tied LM-head
 * weight with the original BF16 tied head, convert BF16 to F32 and accumulate
 * in F32. No torch/llama/Ollama inference, no production changes.
 * Do not promote based on the development cases used for selection. */
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define V 128000u
#define H 2048u
static float read_bf16(uint16_t word){
 uint32_t bits=((uint32_t)word)<<16;
 float v=0;memcpy(&v,&bits,4);return v;
}
int main(int argc,char**argv){
 if(argc!=4||sizeof(float)!=4||sizeof(uint16_t)!=2||FLT_RADIX!=2){
  fprintf(stderr,"usage: e33f3_head HEAD_BF16_RAW INPUT_NORM_F32 OUTPUT_LOGITS_F32\n");return 2;
 }
 FILE*head=fopen(argv[1],"rb");FILE*norm=fopen(argv[2],"rb");
 if(!head||!norm){fprintf(stderr,"missing head/norm\n");return 3;}
 if(fseek(head,0,SEEK_END)||ftell(head)!=(long)((size_t)V*H*2u)||fseek(head,0,SEEK_SET)){
  fprintf(stderr,"invalid head byte count\n");return 4;
 }
 if(fseek(norm,0,SEEK_END)||ftell(norm)!=(long)(H*4u)||fseek(norm,0,SEEK_SET)){
  fprintf(stderr,"invalid norm byte count\n");return 5;
 }
 float vector[H];uint16_t weights[H];
 if(fread(vector,sizeof(float),H,norm)!=H){return 6;}
 fclose(norm);
 for(unsigned j=0;j<H;j++)if(!isfinite(vector[j])){return 7;}
 float*out=(float*)malloc(V*sizeof(float));if(!out)return 8;
 double started=(double)clock()/CLOCKS_PER_SEC;
 float maximum=-INFINITY;unsigned maxid=0;
 for(unsigned token=0;token<V;token++){
   if(fread(weights,sizeof(uint16_t),H,head)!=H){fprintf(stderr,"truncated head\n");return 9;}
   float sum=0.f;
   for(unsigned j=0;j<H;j++){
      float w=read_bf16(weights[j]);if(!isfinite(w))return 10;
      sum+=w*vector[j];
   }
   float value=sum;if(!isfinite(value))return 11;
   out[token]=value;
   if(value>maximum){maximum=value;maxid=token;}
 }
 fclose(head);
 char tmp[1024];if(snprintf(tmp,sizeof(tmp),"%s.partial",argv[3])>=(int)sizeof(tmp))return 12;
 FILE*f=fopen(tmp,"wb");if(!f)return 13;
 size_t written=fwrite(out,sizeof(float),V,f);int closed=fclose(f);free(out);
 if(written!=V||closed||rename(tmp,argv[3])){remove(tmp);return 14;}
 printf("HEAD_ABLATION_PASS\tvocab=%u\ttop1=%u\tmax=%g\tcpu_seconds=%.3f\n",
    V,maxid,(double)maximum,((double)clock()/CLOCKS_PER_SEC)-started);
 return 0;
}
