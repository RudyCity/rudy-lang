/* Reusable Linux/WSL source-backed LiquidAI text-tool oracle smoke.
 * Uses native GGUF tokenizer, pinned HF/Jinja tokenizer ID fixtures and
 * model read-only; never executes an external tool or model inference.
 */
#include "rudy/ai/native/lfm3_chat.h"
#include "../../tests/fixtures/lfm3_extended_upstream_jinja_reference.inc"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void exact(const RudyNativeTokenizer* t,
                  const char* system, const RudyLFM3ChatTurn* messages,
                  size_t count, const RudyLFM3ChatTool* tools,
                  size_t tool_count, const int32_t* expected, size_t n) {
    uint64_t* out=(uint64_t*)calloc(RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS,sizeof(uint64_t));
    assert(out);
    size_t got=0;
    assert(rudy_lfm3_chat_encode_messages(
        t,system,messages,count,tools,tool_count,false,false,
        out,RUDY_LFM3_CHAT_MAX_PROMPT_TOKENS,&got));
    assert(got==n);
    for (size_t i=0;i<n;++i) assert(out[i]==(uint64_t)expected[i]);
    free(out);
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    RudyNativeTokenizer* tokenizer=(RudyNativeTokenizer*)calloc(1,sizeof(*tokenizer));
    assert(tokenizer && rudy_lfm3_tokenizer_load(argv[1],tokenizer));
    const RudyLFM3ChatTool tools[]={
        {"get_weather",k_lfm3_tool_weather_json,false},
        {"search_tools",k_lfm3_tool_search_json,false}
    };
    const RudyLFM3ChatTypedArgument a[]={
        {"city","Paris",RUDY_LFM3_CHAT_ARG_STRING}
    };
    const RudyLFM3ChatTypedArgument b[]={
        {"query","weather",RUDY_LFM3_CHAT_ARG_STRING}
    };
    const RudyLFM3ChatFunctionCall calls[]={
        {"get_weather",a,1},{"search_tools",b,1}
    };
    const RudyLFM3ChatTurn messages[]={
        {RUDY_LFM3_CHAT_USER,"Check Paris and search",NULL,NULL,NULL,0,NULL,NULL,0},
        {RUDY_LFM3_CHAT_ASSISTANT,"",NULL,NULL,NULL,0,NULL,calls,2},
        {RUDY_LFM3_CHAT_USER,"Summarize",NULL,NULL,NULL,0,NULL,NULL,0}
    };
    exact(tokenizer,"Use the tools.",messages,3,tools,2,
          k_lfm3_extended_multi_tool_calls,
          sizeof(k_lfm3_extended_multi_tool_calls)/sizeof(int32_t));
    const RudyLFM3ChatTool metrics[]={
        {"record_metrics",k_lfm3_tool_metrics_json,false}
    };
    const RudyLFM3ChatTypedArgument typed[]={
        {"temperature","22.5",RUDY_LFM3_CHAT_ARG_JSON},
        {"count","3",RUDY_LFM3_CHAT_ARG_JSON},
        {"active","true",RUDY_LFM3_CHAT_ARG_JSON},
        {"metadata","{\"zone\": \"N\", \"level\": 2}",RUDY_LFM3_CHAT_ARG_JSON},
        {"samples","[1, 2, 3]",RUDY_LFM3_CHAT_ARG_JSON},
        {"none","null",RUDY_LFM3_CHAT_ARG_JSON}
    };
    const RudyLFM3ChatFunctionCall record[]={
        {"record_metrics",typed,6}
    };
    const RudyLFM3ChatTurn messages2[]={
        {RUDY_LFM3_CHAT_USER,"Record measurements",NULL,NULL,NULL,0,NULL,NULL,0},
        {RUDY_LFM3_CHAT_ASSISTANT,"",NULL,NULL,NULL,0,NULL,record,1},
        {RUDY_LFM3_CHAT_USER,"Done?",NULL,NULL,NULL,0,NULL,NULL,0}
    };
    exact(tokenizer,NULL,messages2,3,metrics,1,
          k_lfm3_extended_typed_json_arguments,
          sizeof(k_lfm3_extended_typed_json_arguments)/sizeof(int32_t));
    const RudyLFM3ChatArgument city_args[]={{"city","Paris"}};
    const RudyLFM3ChatTurn merged[]={
        {RUDY_LFM3_CHAT_USER,"Calculate and summarize",NULL,NULL,NULL,0,NULL,NULL,0},
        {RUDY_LFM3_CHAT_ASSISTANT,"",NULL,"get_weather",city_args,1,NULL,NULL,0},
        {RUDY_LFM3_CHAT_TOOL,"Paris: 18C",NULL,NULL,NULL,0,NULL,NULL,0,"call_7",NULL,0},
        {RUDY_LFM3_CHAT_TOOL,"Clear skies",NULL,NULL,NULL,0,NULL,NULL,0,"call_7",NULL,0},
        {RUDY_LFM3_CHAT_USER,"Thanks",NULL,NULL,NULL,0,NULL,NULL,0}
    };
    const RudyLFM3ChatTool weather_only[]={
        {"get_weather",k_lfm3_tool_weather_json,false}
    };
    exact(tokenizer,NULL,merged,5,weather_only,1,
          k_lfm3_extended_merged_tool_results,
          sizeof(k_lfm3_extended_merged_tool_results)/sizeof(int32_t));
    const RudyLFM3ChatArgument query_args[]={{"query","weather"}};
    const RudyLFM3ChatTool deferred[]={
        {"search_tools",k_lfm3_tool_search_json,false},
        {"get_weather",k_lfm3_tool_weather_json,true}
    };
    const RudyLFM3ChatPart parts[]={
        {RUDY_LFM3_CHAT_PART_TEXT,"Found:"},
        {RUDY_LFM3_CHAT_PART_REFERENCE,"get_weather"},
        {RUDY_LFM3_CHAT_PART_REFERENCE,"search_tools"},
        {RUDY_LFM3_CHAT_PART_TEXT,"Ready."}
    };
    const RudyLFM3ChatTurn multi[]={
        {RUDY_LFM3_CHAT_USER,"Find relevant tools",NULL,NULL,NULL,0,NULL,NULL,0},
        {RUDY_LFM3_CHAT_ASSISTANT,"",NULL,"search_tools",query_args,1,NULL,NULL,0},
        {RUDY_LFM3_CHAT_TOOL,"",NULL,NULL,NULL,0,NULL,NULL,0,NULL,parts,4},
        {RUDY_LFM3_CHAT_USER,"Continue",NULL,NULL,NULL,0,NULL,NULL,0}
    };
    exact(tokenizer,NULL,multi,4,deferred,2,
          k_lfm3_extended_multipart_tool_result,
          sizeof(k_lfm3_extended_multipart_tool_result)/sizeof(int32_t));
    const RudyLFM3ChatPart merged_parts[]={
        {RUDY_LFM3_CHAT_PART_TEXT,"Temperature 18C"},
        {RUDY_LFM3_CHAT_PART_REFERENCE,"get_weather"}
    };
    const RudyLFM3ChatTurn multi_merged[]={
        {RUDY_LFM3_CHAT_USER,"Get forecast",NULL,NULL,NULL,0,NULL,NULL,0},
        {RUDY_LFM3_CHAT_TOOL,"",NULL,NULL,NULL,0,NULL,NULL,0,"call_z",merged_parts,2},
        {RUDY_LFM3_CHAT_TOOL,"Clear",NULL,NULL,NULL,0,NULL,NULL,0,"call_z",NULL,0},
        {RUDY_LFM3_CHAT_USER,"Thank you",NULL,NULL,NULL,0,NULL,NULL,0}
    };
    exact(tokenizer,NULL,multi_merged,4,deferred,2,
          k_lfm3_extended_multipart_merged,
          sizeof(k_lfm3_extended_multipart_merged)/sizeof(int32_t));
    assert(rudy_lfm3_chat_validate_json_argument("{\"nested\":[-1,true,null]}"));
    assert(!rudy_lfm3_chat_validate_json_argument("{\"nested\":[-1,true,]}"));
    assert(!rudy_lfm3_chat_validate_json_argument("{\"unsafe\":\"<tool_call>\"}"));
    printf("[PASS] Linux/WSL exact Jinja multi-call, JSON, merged-ID and multipart token IDs\n");
    rudy_native_tokenizer_free(tokenizer);
    free(tokenizer);
    return 0;
}
