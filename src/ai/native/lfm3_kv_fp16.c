#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void erase_bytes(void* data,size_t len) {
    volatile unsigned char* p=(volatile unsigned char*)data;
    while(len--) *p++=0;
}

/* IEEE binary16; round-to-nearest ties-even, portable C11, no CPU F16 ISA.
 * Reject finite FP32 values which round to FP16 infinity. */
bool rudy_lfm3_fp16_from_f32(float x,uint16_t* result) {
    if (!result || !isfinite(x) || sizeof(float)!=4u) return false;
    uint32_t bits=0;
    memcpy(&bits,&x,4u);
    const uint32_t sign=(bits>>16u)&0x8000u;
    const uint32_t exp=(bits>>23u)&0xffu;
    const uint32_t mant=bits&0x7fffffu;
    const int32_t e=(int32_t)exp-127+15;
    uint32_t half=0;
    if (e>=31) return false;
    if (e<=0) {
        if (e < -10) {
            half=sign;
        } else {
            const uint32_t m=mant|0x800000u;
            const uint32_t shift=(uint32_t)(14-e);
            const uint32_t trunc=m>>shift;
            const uint32_t lost=m&((UINT32_C(1)<<shift)-1u);
            const uint32_t halfway=UINT32_C(1)<<(shift-1u);
            const uint32_t rounded=trunc+(
                lost>halfway || (lost==halfway && (trunc&1u)) ? 1u:0u);
            half=sign|rounded;
        }
    } else {
        const uint32_t trunc=mant>>13u;
        const uint32_t lost=mant&0x1fffu;
        const uint32_t rounded=trunc+(
            lost>0x1000u || (lost==0x1000u && (trunc&1u)) ? 1u:0u);
        half=sign|((uint32_t)e<<10u)|rounded;
        if ((half&0x7c00u)==0x7c00u) return false;
    }
    *result=(uint16_t)half;
    return true;
}

float rudy_lfm3_fp16_to_f32(uint16_t bits) {
    const uint32_t sign=((uint32_t)bits&0x8000u)<<16u;
    uint32_t exponent=((uint32_t)bits>>10u)&0x1fu;
    uint32_t mantissa=(uint32_t)bits&0x3ffu;
    uint32_t f=sign;
    if (exponent==0u) {
        if (mantissa) {
            int32_t exp=-14;
            while ((mantissa&0x400u)==0u) {mantissa<<=1u;--exp;}
            mantissa&=0x3ffu;
            f|=((uint32_t)(exp+127)<<23u)|(mantissa<<13u);
        }
    } else if (exponent==31u) {
        f|=0x7f800000u|(mantissa<<13u);
    } else {
        f|=((exponent-15u+127u)<<23u)|(mantissa<<13u);
    }
    float result;
    memcpy(&result,&f,4u);
    return result;
}
static bool good_config(const RudyLFM3AttentionConfig* c) {
    if (!c || !c->capacity || c->capacity>262144u ||
        !c->kv_heads || c->kv_heads>4u ||
        !c->query_heads || c->query_heads>16u ||
        c->query_heads % c->kv_heads ||
        !c->head_dim || c->head_dim>128u || c->head_dim%4u ||
        !isfinite(c->rope_theta) || c->rope_theta<=1.0f)
        return false;
    if (c->kind==RUDY_LFM3_ATTENTION_GLOBAL) return c->window==0u;
    if (c->kind==RUDY_LFM3_ATTENTION_SWA)
        return c->window && c->window==c->capacity &&
               c->window<=256u;
    return false;
}
bool rudy_lfm3_fp16_kv_required_bytes(const RudyLFM3AttentionConfig* c,
                                      size_t* bytes) {
    if (!bytes || !good_config(c)) return false;
    const size_t elements=(size_t)c->capacity*c->kv_heads*c->head_dim;
    const size_t position_bytes=(size_t)c->capacity*sizeof(uint64_t);
    if (elements>(SIZE_MAX-position_bytes)/(2u*sizeof(uint16_t)))
        return false;
    *bytes=elements*2u*sizeof(uint16_t)+position_bytes;
    return true;
}
bool rudy_lfm3_fp16_kv_init(RudyLFM3Fp16KVCache* s,
                           const RudyLFM3AttentionConfig* cfg,size_t budget) {
    if (!s || s->magic==RUDY_LFM3_KV_FP16_MAGIC) return false;
    size_t bytes=0;
    if (!rudy_lfm3_fp16_kv_required_bytes(cfg,&bytes) || bytes>budget)
        return false;
    memset(s,0,sizeof(*s));
    const size_t elements=(size_t)cfg->capacity*cfg->kv_heads*cfg->head_dim;
    s->keys=(uint16_t*)calloc(elements,sizeof(uint16_t));
    s->values=(uint16_t*)calloc(elements,sizeof(uint16_t));
    s->positions=(uint64_t*)calloc(cfg->capacity,sizeof(uint64_t));
    if (!s->keys || !s->values || !s->positions) {
        rudy_lfm3_fp16_kv_free(s);
        return false;
    }
    s->config=*cfg;
    s->magic=RUDY_LFM3_KV_FP16_MAGIC;
    return true;
}
/* Store is transactional: encode all values before touching the live ring. */
bool rudy_lfm3_fp16_kv_append(RudyLFM3Fp16KVCache* s,uint64_t position,
                             const float* k,const float* v) {
    if (!s || s->magic!=RUDY_LFM3_KV_FP16_MAGIC ||
        !s->keys || !s->values || !s->positions || !k || !v ||
        position!=s->next_position || position>=262144u ||
        (s->config.kind==RUDY_LFM3_ATTENTION_GLOBAL &&
         position>=s->config.capacity) ||
        s->cached_tokens>s->config.capacity)
        return false;
    const size_t stride=(size_t)s->config.kv_heads*s->config.head_dim;
    uint16_t encoded_k[512],encoded_v[512];
    for(size_t j=0;j<stride;++j) {
        if (!rudy_lfm3_fp16_from_f32(k[j],&encoded_k[j]) ||
            !rudy_lfm3_fp16_from_f32(v[j],&encoded_v[j]))
            return false;
    }
    const size_t slot=(size_t)(position%s->config.capacity);
    memcpy(s->keys+slot*stride,encoded_k,stride*sizeof(uint16_t));
    memcpy(s->values+slot*stride,encoded_v,stride*sizeof(uint16_t));
    s->positions[slot]=position;
    if(s->cached_tokens<s->config.capacity) ++s->cached_tokens;
    ++s->next_position;
    return true;
}
bool rudy_lfm3_fp16_kv_read(const RudyLFM3Fp16KVCache* s,
                           uint64_t position,float* key,float* value,
                           size_t capacity) {
    if (!s || s->magic!=RUDY_LFM3_KV_FP16_MAGIC ||
        !s->keys || !s->values || !s->positions || !key || !value ||
        !s->config.capacity || s->cached_tokens>s->config.capacity ||
        position>=s->next_position ||
        s->next_position-position>s->cached_tokens)
        return false;
    const size_t stride=(size_t)s->config.kv_heads*s->config.head_dim;
    if(capacity<stride) return false;
    const size_t slot=(size_t)(position%s->config.capacity);
    if(s->positions[slot]!=position) return false;
    for(size_t j=0;j<stride;++j) {
        key[j]=rudy_lfm3_fp16_to_f32(s->keys[slot*stride+j]);
        value[j]=rudy_lfm3_fp16_to_f32(s->values[slot*stride+j]);
    }
    return true;
}
static bool scrub_live(RudyLFM3Fp16KVCache* s) {
    if (!s->config.capacity || !s->keys || !s->values || !s->positions ||
        s->cached_tokens>s->config.capacity ||
        s->next_position<s->cached_tokens) return false;
    const size_t used=s->cached_tokens,cap=s->config.capacity;
    const uint64_t first=s->next_position-used;
    const size_t stride=(size_t)s->config.kv_heads*s->config.head_dim;
    for(size_t i=0;i<used;++i) {
        const uint64_t pos=first+i;
        if(s->positions[pos%cap]!=pos) return false;
    }
    for(size_t i=0;i<used;++i) {
        const size_t slot=(size_t)((first+i)%cap);
        erase_bytes(s->keys+slot*stride,stride*sizeof(uint16_t));
        erase_bytes(s->values+slot*stride,stride*sizeof(uint16_t));
        erase_bytes(s->positions+slot,sizeof(uint64_t));
    }
    return true;
}
bool rudy_lfm3_fp16_kv_reset(RudyLFM3Fp16KVCache* s) {
    if (!s || s->magic!=RUDY_LFM3_KV_FP16_MAGIC || !scrub_live(s))
        return false;
    s->cached_tokens=0;
    s->next_position=0;
    return true;
}
void rudy_lfm3_fp16_kv_free(RudyLFM3Fp16KVCache* s) {
    if (!s) return;
    if (s->magic==RUDY_LFM3_KV_FP16_MAGIC && !scrub_live(s)) {
        const size_t n=(size_t)s->config.capacity*s->config.kv_heads*
                       s->config.head_dim;
        if(s->keys) erase_bytes(s->keys,n*sizeof(uint16_t));
        if(s->values) erase_bytes(s->values,n*sizeof(uint16_t));
        if(s->positions)
            erase_bytes(s->positions,s->config.capacity*sizeof(uint64_t));
    }
    free(s->keys);free(s->values);free(s->positions);
    memset(s,0,sizeof(*s));
}

/* -------------------------------------------------------------------------
 * Optional lazy 256-token FP16 pages. On a 256K configured context this
 * allocates only a pointer table until slots are first populated.
 * ------------------------------------------------------------------------- */
struct RudyLFM3Fp16KVPage {
    uint16_t* keys;
    uint16_t* values;
    uint64_t* positions;
    size_t slots;
    size_t bytes;
};
static size_t paged_slot_count(const RudyLFM3PagedFp16KVCache* s,size_t page) {
    const size_t base=page*(size_t)RUDY_LFM3_FP16_PAGE_TOKENS;
    const size_t remaining=s->config.capacity-base;
    return remaining>RUDY_LFM3_FP16_PAGE_TOKENS
        ? RUDY_LFM3_FP16_PAGE_TOKENS:remaining;
}
static size_t page_payload_bytes(size_t count,size_t stride) {
    return sizeof(RudyLFM3Fp16KVPage)+
           count*(stride*2u*sizeof(uint16_t)+sizeof(uint64_t));
}
static void paged_free_page(RudyLFM3Fp16KVPage* page) {
    if(!page) return;
    const size_t each=(page->bytes-sizeof(*page)-
                       page->slots*sizeof(uint64_t))/2u;
    if(page->keys) erase_bytes(page->keys,each);
    if(page->values) erase_bytes(page->values,each);
    if(page->positions) erase_bytes(page->positions,
                                    page->slots*sizeof(uint64_t));
    free(page->keys);free(page->values);free(page->positions);
    erase_bytes(page,sizeof(*page));
    free(page);
}
bool rudy_lfm3_paged_fp16_kv_init(RudyLFM3PagedFp16KVCache* s,
                                  const RudyLFM3AttentionConfig* cfg,
                                  size_t max_bytes) {
    if(!s || s->magic==RUDY_LFM3_PAGED_FP16_MAGIC ||
       !good_config(cfg)) return false;
    const size_t pages=((size_t)cfg->capacity+
                        RUDY_LFM3_FP16_PAGE_TOKENS-1u)/
                        RUDY_LFM3_FP16_PAGE_TOKENS;
    if(pages>SIZE_MAX/sizeof(RudyLFM3Fp16KVPage*)) return false;
    const size_t table=pages*sizeof(RudyLFM3Fp16KVPage*);
    if(table>max_bytes) return false;
    memset(s,0,sizeof(*s));
    s->pages=(RudyLFM3Fp16KVPage**)calloc(
        pages,sizeof(RudyLFM3Fp16KVPage*));
    if(!s->pages) return false;
    s->config=*cfg;
    s->page_count=pages;
    s->allocated_bytes=table;
    s->budget_bytes=max_bytes;
    s->magic=RUDY_LFM3_PAGED_FP16_MAGIC;
    return true;
}
static bool paged_validate_state(const RudyLFM3PagedFp16KVCache* s) {
    return s && s->magic==RUDY_LFM3_PAGED_FP16_MAGIC &&
           s->pages && s->config.capacity && s->page_count &&
           s->cached_tokens<=s->config.capacity &&
           s->next_position>=s->cached_tokens;
}
bool rudy_lfm3_paged_fp16_kv_append(RudyLFM3PagedFp16KVCache* s,
                                    uint64_t pos,const float* k,const float* v) {
    if(!paged_validate_state(s) || !k || !v ||
       pos!=s->next_position || pos>=262144u ||
       (s->config.kind==RUDY_LFM3_ATTENTION_GLOBAL &&
        pos>=s->config.capacity)) return false;
    const size_t stride=(size_t)s->config.kv_heads*s->config.head_dim;
    uint16_t ek[512],ev[512];
    for(size_t j=0;j<stride;++j) {
        if(!rudy_lfm3_fp16_from_f32(k[j],&ek[j]) ||
           !rudy_lfm3_fp16_from_f32(v[j],&ev[j]))
            return false;
    }
    const size_t slot=(size_t)(pos%s->config.capacity);
    const size_t which=slot/RUDY_LFM3_FP16_PAGE_TOKENS;
    const size_t offset=slot%RUDY_LFM3_FP16_PAGE_TOKENS;
    RudyLFM3Fp16KVPage* page=s->pages[which];
    if(!page) {
        const size_t count=paged_slot_count(s,which);
        const size_t bytes=page_payload_bytes(count,stride);
        if(s->allocated_bytes>s->budget_bytes ||
           bytes>s->budget_bytes-s->allocated_bytes) return false;
        RudyLFM3Fp16KVPage* candidate=
            (RudyLFM3Fp16KVPage*)calloc(1,sizeof(*candidate));
        if(!candidate) return false;
        candidate->slots=count;
        candidate->bytes=bytes;
        candidate->keys=(uint16_t*)calloc(count*stride,sizeof(uint16_t));
        candidate->values=(uint16_t*)calloc(count*stride,sizeof(uint16_t));
        candidate->positions=(uint64_t*)calloc(count,sizeof(uint64_t));
        if(!candidate->keys || !candidate->values ||
           !candidate->positions) {
            paged_free_page(candidate);
            return false;
        }
        /* Publication occurs only after every allocation has succeeded. */
        page=candidate;
        s->pages[which]=page;
        s->allocated_bytes+=bytes;
    }
    memcpy(page->keys+offset*stride,ek,stride*sizeof(uint16_t));
    memcpy(page->values+offset*stride,ev,stride*sizeof(uint16_t));
    page->positions[offset]=pos;
    if(s->cached_tokens<s->config.capacity) ++s->cached_tokens;
    ++s->next_position;
    return true;
}
bool rudy_lfm3_paged_fp16_kv_read(
    const RudyLFM3PagedFp16KVCache* s,uint64_t pos,
    float* key,float* value,size_t out_elements) {
    if(!paged_validate_state(s) || !key || !value ||
       pos>=s->next_position ||
       s->next_position-pos>s->cached_tokens) return false;
    const size_t stride=(size_t)s->config.kv_heads*s->config.head_dim;
    if(out_elements<stride) return false;
    const size_t slot=(size_t)(pos%s->config.capacity);
    const size_t which=slot/RUDY_LFM3_FP16_PAGE_TOKENS;
    const size_t offset=slot%RUDY_LFM3_FP16_PAGE_TOKENS;
    const RudyLFM3Fp16KVPage* page=s->pages[which];
    if(!page || offset>=page->slots ||
       page->positions[offset]!=pos) return false;
    for(size_t j=0;j<stride;++j) {
        key[j]=rudy_lfm3_fp16_to_f32(page->keys[offset*stride+j]);
        value[j]=rudy_lfm3_fp16_to_f32(page->values[offset*stride+j]);
    }
    return true;
}
/* Decode just one KV head, and only the requested channel. Validate before
 * writing; the caller can provide an output buffer of head_dim floats. */
bool rudy_lfm3_paged_fp16_kv_read_head(
    const RudyLFM3PagedFp16KVCache* s,uint64_t pos,
    uint32_t kv_head,float* key,float* value,size_t out_elements) {
    if(!paged_validate_state(s) || (!key && !value) ||
       kv_head>=s->config.kv_heads ||
       out_elements<s->config.head_dim ||
       pos>=s->next_position ||
       s->next_position-pos>s->cached_tokens) return false;
    const size_t slot=(size_t)(pos%s->config.capacity);
    const size_t page_idx=slot/RUDY_LFM3_FP16_PAGE_TOKENS;
    const size_t offset=slot%RUDY_LFM3_FP16_PAGE_TOKENS;
    const RudyLFM3Fp16KVPage* page=s->pages[page_idx];
    if(!page || offset>=page->slots ||
       page->positions[offset]!=pos) return false;
    const size_t base=(offset*(size_t)s->config.kv_heads+kv_head)*
                      s->config.head_dim;
    for(size_t j=0;j<s->config.head_dim;++j) {
        if(key) key[j]=rudy_lfm3_fp16_to_f32(page->keys[base+j]);
        if(value) value[j]=rudy_lfm3_fp16_to_f32(page->values[base+j]);
    }
    return true;
}
size_t rudy_lfm3_paged_fp16_kv_allocated_bytes(
    const RudyLFM3PagedFp16KVCache* s) {
    return paged_validate_state(s)?s->allocated_bytes:0u;
}
bool rudy_lfm3_paged_fp16_kv_checkpoint(
    const RudyLFM3PagedFp16KVCache* s,
    RudyLFM3PagedFp16KVSnapshot* snapshot) {
    if(!paged_validate_state(s) || !snapshot ||
       s->next_position>=262144u ||
       (s->config.kind==RUDY_LFM3_ATTENTION_GLOBAL &&
        s->next_position>=s->config.capacity)) return false;
    RudyLFM3PagedFp16KVSnapshot snap={0};
    snap.next_position=s->next_position;
    snap.cached_tokens=s->cached_tokens;
    const size_t slot=(size_t)(s->next_position%s->config.capacity);
    const size_t page_id=slot/RUDY_LFM3_FP16_PAGE_TOKENS;
    const size_t offset=slot%RUDY_LFM3_FP16_PAGE_TOKENS;
    const RudyLFM3Fp16KVPage* page=s->pages[page_id];
    if(page) {
        if(offset>=page->slots) return false;
        snap.had_page=true;
        snap.position_at_slot=page->positions[offset];
        const size_t stride=(size_t)s->config.kv_heads*s->config.head_dim;
        memcpy(snap.key,page->keys+offset*stride,stride*sizeof(uint16_t));
        memcpy(snap.value,page->values+offset*stride,stride*sizeof(uint16_t));
    }
    *snapshot=snap;
    return true;
}
bool rudy_lfm3_paged_fp16_kv_rollback(
    RudyLFM3PagedFp16KVCache* s,
    const RudyLFM3PagedFp16KVSnapshot* snap) {
    if(!paged_validate_state(s) || !snap ||
       s->next_position<snap->next_position ||
       s->next_position-snap->next_position>1u ||
       snap->cached_tokens>s->config.capacity)
        return false;
    if(s->next_position==snap->next_position)
        return s->cached_tokens==snap->cached_tokens;
    const size_t slot=(size_t)(snap->next_position%s->config.capacity);
    const size_t page_id=slot/RUDY_LFM3_FP16_PAGE_TOKENS;
    const size_t offset=slot%RUDY_LFM3_FP16_PAGE_TOKENS;
    RudyLFM3Fp16KVPage* page=s->pages[page_id];
    if(!page) return false;
    if(snap->had_page) {
        const size_t stride=(size_t)s->config.kv_heads*s->config.head_dim;
        if(offset>=page->slots) return false;
        memcpy(page->keys+offset*stride,snap->key,
               stride*sizeof(uint16_t));
        memcpy(page->values+offset*stride,snap->value,
               stride*sizeof(uint16_t));
        page->positions[offset]=snap->position_at_slot;
    } else {
        if(page->bytes>s->allocated_bytes) return false;
        s->allocated_bytes-=page->bytes;
        s->pages[page_id]=NULL;
        paged_free_page(page);
    }
    s->next_position=snap->next_position;
    s->cached_tokens=snap->cached_tokens;
    return true;
}
bool rudy_lfm3_paged_fp16_kv_reset(RudyLFM3PagedFp16KVCache* s) {
    if(!paged_validate_state(s)) return false;
    const size_t used=s->cached_tokens;
    const uint64_t first=s->next_position-used;
    for(size_t i=0;i<used;++i) {
        const uint64_t pos=first+i;
        const size_t slot=(size_t)(pos%s->config.capacity);
        const size_t which=slot/RUDY_LFM3_FP16_PAGE_TOKENS;
        const size_t offset=slot%RUDY_LFM3_FP16_PAGE_TOKENS;
        const RudyLFM3Fp16KVPage* page=s->pages[which];
        if(!page || offset>=page->slots ||
           page->positions[offset]!=pos) return false;
    }
    for(size_t i=0;i<s->page_count;++i) {
        paged_free_page(s->pages[i]);
        s->pages[i]=NULL;
    }
    s->allocated_bytes=s->page_count*sizeof(RudyLFM3Fp16KVPage*);
    s->cached_tokens=0u;
    s->next_position=0u;
    return true;
}
void rudy_lfm3_paged_fp16_kv_free(RudyLFM3PagedFp16KVCache* s) {
    if(!s) return;
    if(s->magic==RUDY_LFM3_PAGED_FP16_MAGIC && s->pages) {
        for(size_t i=0;i<s->page_count;++i)
            paged_free_page(s->pages[i]);
    }
    free(s->pages);
    memset(s,0,sizeof(*s));
}
