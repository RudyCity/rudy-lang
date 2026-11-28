#include "rudy/ai/native/tokenizer_metaspace_bpe.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>

static const char* PIN="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a";
int main(int argc,char**argv) {
    if(argc!=2) return 1;
    RudyMmBertTokenizerOpaque* tok=rudy_mmbert_tokenizer_load(argv[1],PIN);
    if(!tok) {fputs("pinned native Rust tokenizer failed to load\n",stderr);return 2;}
    const char* text="hello world";
    uint32_t ids[32]={0};
    size_t count=0;
    int code=rudy_mmbert_tokenizer_encode(tok,(const uint8_t*)text,strlen(text),
                                        ids,32,&count,true);
    if(code!=0 || count!=4 || ids[0]!=2 || ids[1]!=25612 || ids[2]!=2134 || ids[3]!=1) {
        fprintf(stderr,"C ABI ID parity failed code=%d count=%zu\n",code,count);
        rudy_mmbert_tokenizer_free(tok);
        return 3;
    }
    uint8_t invalid[]={0xff,0xfe};
    if(rudy_mmbert_tokenizer_encode(tok,invalid,2,ids,32,&count,true)!=-2) {
        rudy_mmbert_tokenizer_free(tok);return 4;
    }
    if(rudy_mmbert_tokenizer_encode(tok,(const uint8_t*)text,strlen(text),
                                   ids,1,&count,true)!=-4 || count!=4) {
        rudy_mmbert_tokenizer_free(tok);return 5;
    }
    if(rudy_mmbert_tokenizer_encode(tok,(const uint8_t*)text,strlen(text),
                                   ids,32,NULL,true)!=-1) {
        rudy_mmbert_tokenizer_free(tok);return 6;
    }
    rudy_mmbert_tokenizer_free(tok);
    if(rudy_mmbert_tokenizer_load(argv[1],"0000000000000000000000000000000000000000000000000000000000000000"))return 7;
    puts("Rudy native C/Rust mmBERT tokenizer FFI: pinned model, exact IDs, invalid UTF-8, capacity and hash drift PASS");
    return 0;
}
