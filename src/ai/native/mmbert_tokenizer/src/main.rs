use std::io::{self, BufRead, Write};
use std::path::Path;
use rudy_mmbert_tokenizer::MmBertTokenizer;

fn main() {
    let args:Vec<String>=std::env::args().collect();
    if args.len()!=3 {
        eprintln!("usage: rudy-mmbert-tokenize <tokenizer.json> <expected-sha256>");
        std::process::exit(2);
    }
    let tok=MmBertTokenizer::load(Path::new(&args[1]), &args[2]).unwrap_or_else(|e|{
        eprintln!("TOKENIZER_LOAD_FAIL: {e}");
        std::process::exit(3);
    });
    let stdin=io::stdin();
    let mut stdout=io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        match line {
            Ok(x)=>{
                let v:serde_json::Value=match serde_json::from_str(&x){
                    Ok(v)=>v,Err(e)=>{eprintln!("INVALID_INPUT_JSON: {e}");std::process::exit(4);}
                };
                if let Some(raw_batch)=v.get("batch"){
                    let items=raw_batch.as_array().unwrap_or_else(||{
                        eprintln!("INVALID_BATCH");std::process::exit(8);
                    });
                    let values=items.iter().map(|x|x.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>()
                        .unwrap_or_else(||{eprintln!("INVALID_BATCH_TEXT");std::process::exit(9);});
                    let padding=v.get("padding").and_then(|v|v.as_bool()).unwrap_or(true);
                    let (ids,masks)=tok.encode_batch(&values,padding).unwrap_or_else(|e|{
                        eprintln!("BATCH_FAIL:{e}");std::process::exit(10);
                    });
                    writeln!(stdout,"{}",serde_json::json!({"ids":ids,"attention_mask":masks})).unwrap();
                    continue;
                }
                if let Some(raw_ids)=v.get("decode"){
                    let ids=serde_json::from_value::<Vec<u32>>(raw_ids.clone()).unwrap_or_else(|e|{
                        eprintln!("INVALID_DECODE_IDS: {e}");std::process::exit(11);
                    });
                    let skip=v.get("skip_special_tokens").and_then(|v|v.as_bool()).unwrap_or(true);
                    let decoded=tok.decode(&ids,skip).unwrap_or_else(|e|{
                        eprintln!("DECODE_FAIL: {e}");std::process::exit(12);
                    });
                    writeln!(stdout,"{}",serde_json::json!({"text":decoded})).unwrap();
                    continue;
                }
                let text=v.get("text").and_then(|t|t.as_str()).unwrap_or_else(||{
                    eprintln!("MISSING_TEXT");std::process::exit(5);
                });
                let pair=v.get("pair").and_then(|t|t.as_str());
                let special=v.get("add_special_tokens").and_then(|v|v.as_bool()).unwrap_or(true);
                let tokens=tok.encode(text,pair,special).unwrap_or_else(|e|{
                    eprintln!("ENCODE_FAIL: {e}");std::process::exit(6);
                });
                writeln!(stdout,"{}",serde_json::json!({"ids":tokens})).unwrap();
            },
            Err(e)=>{eprintln!("INPUT_ERROR: {e}");std::process::exit(7);}
        }
    }
    stdout.flush().unwrap();
}
