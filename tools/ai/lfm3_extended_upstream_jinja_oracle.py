#!/usr/bin/env python3
"""Pinned official LiquidAI Jinja2+HF tokenizer oracle for native multi-turn/tools.
No live network, model weights, native Rudy inference or synthetic reference logic.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

HF = (Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B"
      / "snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7")
OUT = Path("docs/audits/2026-11-02-rudy-lfm3-extended-upstream-jinja-fixtures.json")
INC = Path("tests/fixtures/lfm3_extended_upstream_jinja_reference.inc")
weather = {"name":"get_weather","description":"Get weather","parameters":{
    "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
search = {"name":"search_tools","description":"Find tools","parameters":{
    "type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}
tools = [{"type":"function","function":weather}]
tool_search = [
    {"type":"function","function":search},
    {"type":"function","function":{**weather,"defer_loading":True}},
]
metrics = {"name":"record_metrics","description":"Record metrics","parameters":{
    "type":"object","properties":{"temperature":{"type":"number"},
        "count":{"type":"integer"},"active":{"type":"boolean"},
        "metadata":{"type":"object"},"samples":{"type":"array"},
        "none":{"type":"null"}}}}
cases = [
  dict(name="multiturn", system=None, messages=[
      {"role":"user","content":"Hello"},
      {"role":"assistant","content":"Hi there."},
      {"role":"user","content":"What's next?"},
  ], tools=[], thinking=False, preserve=False),
  dict(name="tool_cycle", system="Be concise.", messages=[
      {"role":"user","content":"Weather in Paris?"},
      {"role":"assistant","content":"","tool_calls":[{
          "type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},
      {"role":"tool","content":"18 C and sunny"},
      {"role":"user","content":"Thanks"},
  ], tools=tools, thinking=False, preserve=False),
  dict(name="deferred_ref", system=None, messages=[
      {"role":"user","content":"Find a weather tool"},
      {"role":"assistant","content":"","tool_calls":[{
          "type":"function","function":{"name":"search_tools","arguments":{"query":"weather"}}}]},
      {"role":"tool","content":[{"type":"tool_reference","name":"get_weather"}]},
      {"role":"user","content":"Check Paris"},
  ], tools=tool_search, thinking=False, preserve=False),
  dict(name="multi_tool_calls", system="Use the tools.", messages=[
      {"role":"user","content":"Check Paris and search"},
      {"role":"assistant","content":"","tool_calls":[
          {"type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}},
          {"type":"function","function":{"name":"search_tools","arguments":{"query":"weather"}}},
      ]},
      {"role":"user","content":"Summarize"},
  ], tools=[{"type":"function","function":weather},
            {"type":"function","function":search}], thinking=False, preserve=False),
  dict(name="typed_json_arguments", system=None, messages=[
      {"role":"user","content":"Record measurements"},
      {"role":"assistant","content":"","tool_calls":[{
          "type":"function","function":{"name":"record_metrics","arguments":{
              "temperature":22.5,"count":3,"active":True,
              "metadata":{"zone":"N","level":2},
              "samples":[1,2,3],"none":None,
          }}}]},
      {"role":"user","content":"Done?"},
  ], tools=[{"type":"function","function":metrics}], thinking=False, preserve=False),
  dict(name="merged_tool_results", system=None, messages=[
      {"role":"user","content":"Calculate and summarize"},
      {"role":"assistant","content":"","tool_calls":[{
          "type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},
      {"role":"tool","tool_call_id":"call_7","content":"Paris: 18C"},
      {"role":"tool","tool_call_id":"call_7","content":"Clear skies"},
      {"role":"user","content":"Thanks"},
  ], tools=tools, thinking=False, preserve=False),
  dict(name="multipart_tool_result", system=None, messages=[
      {"role":"user","content":"Find relevant tools"},
      {"role":"assistant","content":"","tool_calls":[{
          "type":"function","function":{"name":"search_tools","arguments":{"query":"weather"}}}]},
      {"role":"tool","content":[
          {"type":"text","text":"Found:"},
          {"type":"tool_reference","name":"get_weather"},
          {"type":"tool_reference","name":"search_tools"},
          {"type":"text","text":"Ready."},
      ]},
      {"role":"user","content":"Continue"},
  ], tools=tool_search, thinking=False, preserve=False),
  dict(name="multipart_merged", system=None, messages=[
      {"role":"user","content":"Get forecast"},
      {"role":"tool","tool_call_id":"call_z","content":[
          {"type":"text","text":"Temperature 18C"},
          {"type":"tool_reference","name":"get_weather"},
      ]},
      {"role":"tool","tool_call_id":"call_z","content":"Clear"},
      {"role":"user","content":"Thank you"},
  ], tools=tool_search, thinking=False, preserve=False),
  dict(name="reasoning_stripped", system=None, messages=[
      {"role":"user","content":"Two plus two?"},
      {"role":"assistant","thinking":"I add two and two.","content":"4"},
      {"role":"user","content":"And one more?"},
  ], tools=[], thinking=True, preserve=False),
  dict(name="reasoning_preserved", system=None, messages=[
      {"role":"user","content":"Two plus two?"},
      {"role":"assistant","thinking":"I add two and two.","content":"4"},
      {"role":"user","content":"And one more?"},
  ], tools=[], thinking=True, preserve=True),
]

def schema_bytes(obj):
    # Exactly follow template's tool_to_json: source-key order, Jinja tojson
    # with alphabetical keys in nested maps, default comma/colon formatting.
    return "{" + ", ".join(
        json.dumps(k) + ": " + json.dumps(v, sort_keys=False)
        for k, v in obj.items() if k != "defer_loading"
    ) + "}"

def cstr(val):
    return json.dumps(val,ensure_ascii=True).replace("\\u", "\\u")

def main():
    jinja = (HF / "chat_template.jinja").read_bytes()
    token_data = (HF / "tokenizer.json").read_bytes()
    renderer = _compile_jinja_template(jinja.decode("utf-8"))
    tokenizer = Tokenizer.from_file(str(HF/"tokenizer.json"))
    lines = [
        "/* Official pinned LiquidAI/LFM3-1.7B Jinja2 and tokenizer oracle. */",
        "#ifndef LFM3_EXTENDED_UPSTREAM_JINJA_REFERENCE_INC",
        "#define LFM3_EXTENDED_UPSTREAM_JINJA_REFERENCE_INC",
        "static const char k_lfm3_tool_weather_json[] = "+cstr(schema_bytes(weather))+";",
        "static const char k_lfm3_tool_search_json[] = "+cstr(schema_bytes(search))+";",
        "static const char k_lfm3_tool_metrics_json[] = "+cstr(schema_bytes(metrics))+";",
    ]
    for case in cases:
        messages = ([{"role":"system","content":case["system"]}]
                    if case["system"] else []) + case["messages"]
        rendered = renderer.render(
            messages=messages,
            tools=case["tools"] or None,
            add_generation_prompt=True,
            enable_thinking=case["thinking"],
            preserve_thinking=case["preserve"],
            bos_token="<|startoftext|>", eos_token="<|im_end|>",
            raise_exception=lambda msg: (_ for _ in ()).throw(ValueError(msg)),
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        case["rendered"] = rendered
        case["token_ids"] = ids
        lines += [
            f"static const int32_t k_lfm3_extended_{case['name']}[] = {{",
            "    "+", ".join(str(i) for i in ids)+",",
            "};",
        ]
        print(case["name"],len(ids),repr(rendered[:190]),flush=True)
    lines.append("#endif")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    INC.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps({
      "model":"LiquidAI/LFM3-1.7B",
      "revision":HF.name,
      "template_sha256":hashlib.sha256(jinja).hexdigest(),
      "tokenizer_sha256":hashlib.sha256(token_data).hexdigest(),
      "reference":"official template and HF tokenizer; not BF16 checkpoint logits",
      "schema_weather":schema_bytes(weather),
      "schema_search":schema_bytes(search),
      "schema_metrics":schema_bytes(metrics),
      "cases":cases
    },ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    INC.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Wrote", OUT, INC,flush=True)

if __name__ == "__main__":
    main()
