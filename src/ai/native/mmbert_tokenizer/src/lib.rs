//! Rudy native mmBERT/Gemma Metaspace BPE tokenizer.
//! No Python, Transformers, or HF tokenizers in the runtime.
//! Model-specific schema is validated; unsupported semantics fail closed.
//! A hash pin is mandatory at load time, provided by model manifest.

use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, CStr};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

const MAX_JSON: usize = 64 * 1024 * 1024;
const MAX_INPUT: usize = 256 * 1024;
const MAX_PIECES: usize = 32768;
const MAX_TOKENS: usize = 65536;
const METASPACE: &str = "▁";

pub struct MmBertTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    added: Vec<(String, u32)>,
    id_to_token: Vec<String>,
    special_ids: HashSet<u32>,
    max_length: usize,
    bos: u32,
    eos: u32,
    pad: u32,
}

impl MmBertTokenizer {
    pub fn load(path: &Path, expected_sha256: &str) -> Result<Self, String> {
        if expected_sha256.len() != 64 || !expected_sha256.bytes().all(|x| x.is_ascii_hexdigit()) {
            return Err("missing/invalid SHA256 pin".into());
        }
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        if bytes.is_empty() || bytes.len() > MAX_JSON {
            return Err("tokenizer.json size outside allowed range".into());
        }
        let hash = format!("{:x}", Sha256::digest(&bytes));
        if !hash.eq_ignore_ascii_case(expected_sha256) {
            return Err("tokenizer SHA256 drift".into());
        }
        let cfg: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let model = &cfg["model"];
        let pretok = &cfg["pre_tokenizer"];
        let norm = &cfg["normalizer"];
        let proc = &cfg["post_processor"];
        if model["type"] != "BPE" || model["byte_fallback"] != true ||
           model["ignore_merges"] != false || !model["dropout"].is_null() ||
           model["unk_token"] != "<unk>" ||
           pretok["type"] != "Metaspace" || pretok["replacement"] != METASPACE ||
           pretok["prepend_scheme"] != "always" || pretok["split"] != true ||
           norm["type"] != "Replace" || norm["content"] != METASPACE ||
           norm["pattern"]["String"] != " " || proc["type"] != "TemplateProcessing" {
            return Err("unsupported mmBERT tokenizer schema".into());
        }
        let single = proc["single"].as_array().ok_or("missing single template")?;
        let pair = proc["pair"].as_array().ok_or("missing pair template")?;
        if single.len() != 3 || pair.len() != 5 ||
           single[0]["SpecialToken"]["id"] != "<bos>" ||
           single[1]["Sequence"]["id"] != "A" ||
           single[2]["SpecialToken"]["id"] != "<eos>" ||
           pair[0]["SpecialToken"]["id"] != "<bos>" ||
           pair[1]["Sequence"]["id"] != "A" ||
           pair[2]["SpecialToken"]["id"] != "<eos>" ||
           pair[3]["Sequence"]["id"] != "B" ||
           pair[4]["SpecialToken"]["id"] != "<eos>" {
            return Err("unsupported BOS/EOS template".into());
        }
        let decoder = &cfg["decoder"];
        if decoder["type"] != "Sequence" ||
           decoder["decoders"].as_array().map_or(true,|d| d.len()!=3) ||
           decoder["decoders"][0]["type"] != "Replace" ||
           decoder["decoders"][0]["pattern"]["String"] != METASPACE ||
           decoder["decoders"][0]["content"] != " " ||
           decoder["decoders"][1]["type"] != "ByteFallback" ||
           decoder["decoders"][2]["type"] != "Fuse" {
            return Err("unsupported mmBERT decoder".into());
        }
        let trunc=&cfg["truncation"];
        let max_length=if trunc.is_null() { MAX_TOKENS } else {
            if trunc["direction"] != "Right" || trunc["strategy"] != "LongestFirst" ||
               trunc["stride"] != 0 {
                return Err("unsupported truncation".into());
            }
            let n=trunc["max_length"].as_u64().ok_or("missing truncation length")? as usize;
            if !(2..=MAX_TOKENS).contains(&n) {return Err("invalid truncation length".into());}
            n
        };
        let padding=&cfg["padding"];
        if !padding.is_null() &&
           (padding["strategy"] != "BatchLongest" || padding["direction"] != "Right" ||
            padding["pad_id"] != 0) {
            return Err("unsupported padding".into());
        }
        let raw_vocab = model["vocab"].as_object().ok_or("missing vocabulary")?;
        if raw_vocab.len() != 256000 {
            return Err("unexpected model vocabulary size".into());
        }
        let mut vocab = HashMap::with_capacity(raw_vocab.len());
        let mut ids_seen = vec![false; raw_vocab.len()];
        let mut id_to_token = vec![String::new();raw_vocab.len()];
        for (word, id) in raw_vocab {
            let n = id.as_u64().ok_or("invalid vocabulary ID")? as usize;
            if n >= ids_seen.len() || ids_seen[n] {
                return Err("duplicate or out-of-range vocabulary ID".into());
            }
            ids_seen[n] = true;
            id_to_token[n] = word.clone();
            vocab.insert(word.clone(), n as u32);
        }
        if ids_seen.iter().any(|x| !*x) {
            return Err("vocabulary ID gap".into());
        }
        let bos = *vocab.get("<bos>").ok_or("missing bos")?;
        let eos = *vocab.get("<eos>").ok_or("missing eos")?;
        let pad = *vocab.get("<pad>").ok_or("missing pad")?;
        if (bos, eos, pad) != (2, 1, 0) {
            return Err("special token IDs changed".into());
        }
        let raw_merges = model["merges"].as_array().ok_or("missing merges")?;
        if raw_merges.len() < 100000 || raw_merges.len() > 1000000 {
            return Err("unsupported merges count".into());
        }
        let mut merges = HashMap::with_capacity(raw_merges.len());
        for (rank, entry) in raw_merges.iter().enumerate() {
            let a = entry.as_array().ok_or("merge entry not pair")?;
            if a.len() != 2 {
                return Err("merge entry length changed".into());
            }
            let l = a[0].as_str().ok_or("invalid merge left")?.to_owned();
            let r = a[1].as_str().ok_or("invalid merge right")?.to_owned();
            if merges.insert((l,r), rank).is_some() {
                return Err("duplicate BPE merge".into());
            }
        }
        let mut added = Vec::new();
        let mut special_ids=HashSet::new();
        for entry in cfg["added_tokens"].as_array().ok_or("missing added tokens")? {
            if entry["lstrip"] != false || entry["rstrip"] != false ||
               entry["single_word"] != false || entry["normalized"] != false {
                return Err("unsupported added token matching".into());
            }
            let word = entry["content"].as_str().ok_or("invalid added token")?;
            let id = entry["id"].as_u64().ok_or("invalid added ID")? as u32;
            if vocab.get(word) != Some(&id) {
                return Err("added token collision".into());
            }
            if entry["special"] == true {special_ids.insert(id);}
            added.push((word.to_owned(),id));
        }
        added.sort_by(|a,b| b.0.len().cmp(&a.0.len()));
        Ok(Self { vocab, merges, added, id_to_token, special_ids, max_length, bos, eos, pad })
    }

    fn pieces(&self, normalized: &str, out: &mut Vec<u32>) -> Result<(),String> {
        // Metaspace: prepend replacement only when no leading Metaspace.
        // Each replacement starts its own pretoken; one or more non-space chars
        // attach to the preceding replacement.
        let mut content = String::with_capacity(normalized.len()+4);
        if !normalized.starts_with(METASPACE) {
            content.push_str(METASPACE);
        }
        content.push_str(normalized);
        let mut parts = Vec::<&str>::new();
        let mut start = 0usize;
        for (i,_) in content.match_indices(METASPACE) {
            if i > start {
                parts.push(&content[start..i]);
                start = i;
            }
        }
        if start < content.len() {
            parts.push(&content[start..]);
        }
        for part in parts {
            self.bpe(part, out)?;
        }
        Ok(())
    }

    fn bpe(&self, chunk: &str, out: &mut Vec<u32>) -> Result<(), String> {
        let mut nodes: Vec<String> = Vec::with_capacity(chunk.chars().count());
        for ch in chunk.chars() {
            let s=ch.to_string();
            if self.vocab.contains_key(&s) {
                nodes.push(s);
            } else {
                for byte in s.as_bytes() {
                    let fallback=format!("<0x{byte:02X}>");
                    if !self.vocab.contains_key(&fallback) {
                        // mmBERT contains most, but not all 256 byte fallback entries:
                        // reject unsupported inputs instead of silently corrupting IDs.
                        return Err(format!("unavailable byte-fallback entry {fallback}"));
                    }
                    nodes.push(fallback);
                }
            }
        }
        if nodes.len() > MAX_PIECES {
            return Err("too many BPE pieces".into());
        }
        // Rank-based adjacent BPE merges. Slow-path is O(n^3), bounded by
        // MAX_PIECES. Typical Metaspace pretoken lengths are short.
        loop {
            let mut best = None;
            for i in 0..nodes.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(nodes[i].clone(),nodes[i+1].clone())) {
                    if best.map_or(true, |(_,old)| rank < old) {
                        best=Some((i,rank));
                    }
                }
            }
            let Some((i,_)) = best else {break};
            let combined = format!("{}{}",nodes[i],nodes[i+1]);
            if !self.vocab.contains_key(&combined) {
                return Err("merge missing vocabulary target".into());
            }
            nodes[i]=combined;
            nodes.remove(i+1);
        }
        for node in nodes {
            let id=*self.vocab.get(&node).ok_or("missing merged token")?;
            if out.len() >= MAX_TOKENS {return Err("token limit exceeded".into());}
            out.push(id);
        }
        Ok(())
    }

    fn body(&self, text: &str, out: &mut Vec<u32>) -> Result<(),String> {
        if text.len() > MAX_INPUT {return Err("text exceeds configured input limit".into());}
        let mut pending = 0usize;
        let mut at=0usize;
        // Added-token matcher sees original text, before space normalization.
        while at < text.len() {
            let found = self.added.iter()
                .find(|(word,_)| text[at..].starts_with(word.as_str()));
            if let Some((word,id))=found {
                if at>pending {
                    self.pieces(&text[pending..at].replace(' ',METASPACE),out)?;
                }
                if out.len()>=MAX_TOKENS {return Err("token limit exceeded".into());}
                out.push(*id);
                at+=word.len();
                pending=at;
            } else {
                let c=text[at..].chars().next().ok_or("invalid UTF-8 boundary")?;
                at+=c.len_utf8();
            }
        }
        if pending<text.len() {
            self.pieces(&text[pending..].replace(' ',METASPACE),out)?;
        }
        Ok(())
    }

    pub fn encode(&self, text:&str, pair:Option<&str>, add_special:bool) -> Result<Vec<u32>,String> {
        let mut a=Vec::new();
        self.body(text,&mut a)?;
        let mut b=Vec::new();
        if let Some(t)=pair {self.body(t,&mut b)?;}
        let specials=if add_special {if pair.is_some(){3}else{2}} else {0};
        if self.max_length<specials {return Err("max_length smaller than special tokens".into());}
        // The HF longest-first tie side depends on the initially shorter sequence.
        let tie_to_a=a.len()<=b.len();
        while a.len()+b.len()+specials>self.max_length {
            if !a.is_empty() && (a.len()>b.len() || (a.len()==b.len() && tie_to_a)) {a.pop();}
            else if !b.is_empty() {b.pop();}
            else if !a.is_empty() {a.pop();}
            else {return Err("truncation failed".into());}
        }
        let mut ids=Vec::with_capacity(a.len()+b.len()+specials);
        if add_special {ids.push(self.bos);}
        ids.extend(a);
        if add_special {ids.push(self.eos);}
        if pair.is_some(){
            ids.extend(b);
            if add_special {ids.push(self.eos);}
        }
        Ok(ids)
    }
    pub fn encode_batch(&self, texts:&[String], padding:bool)
        -> Result<(Vec<Vec<u32>>,Vec<Vec<u32>>),String> {
        if texts.len()>1024 {return Err("batch too large".into());}
        let mut encoded=Vec::with_capacity(texts.len());
        let mut longest=0usize;
        for t in texts {
            let ids=self.encode(t,None,true)?;
            longest=longest.max(ids.len());
            encoded.push(ids);
        }
        let mut masks=Vec::with_capacity(encoded.len());
        for ids in &mut encoded {
            let before=ids.len();
            if padding {ids.resize(longest,self.pad);}
            let mut mask=vec![1u32;before];
            if padding {mask.resize(longest,0);}
            masks.push(mask);
        }
        Ok((encoded,masks))
    }
    pub fn decode(&self, ids:&[u32],skip_special:bool)->Result<String,String>{
        let mut output=String::new();
        let mut pending_bytes=Vec::<u8>::new();
        fn flush(bytes:&mut Vec<u8>,out:&mut String){
            if !bytes.is_empty(){
                out.push_str(&String::from_utf8_lossy(bytes));
                bytes.clear();
            }
        }
        for id in ids {
            let token=self.id_to_token.get(*id as usize).ok_or("unknown token ID")?;
            if skip_special && self.special_ids.contains(id) {continue;}
            let raw=token.as_bytes();
            if raw.len()==6 && raw.starts_with(b"<0x") && raw[5]==b'>' {
                if let Ok(n)=u8::from_str_radix(&token[3..5],16){
                    pending_bytes.push(n);
                    continue;
                }
            }
            flush(&mut pending_bytes,&mut output);
            output.push_str(&token.replace(METASPACE," "));
        }
        flush(&mut pending_bytes,&mut output);
        Ok(output)
    }
    pub fn pad_id(&self)->u32 {self.pad}
}

#[no_mangle]
pub extern "C" fn rudy_mmbert_tokenizer_load(path:*const c_char,sha:*const c_char)->*mut MmBertTokenizer{
    let res=catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() || sha.is_null() {return None;}
        let p=unsafe{CStr::from_ptr(path)}.to_str().ok()?;
        let expected=unsafe{CStr::from_ptr(sha)}.to_str().ok()?;
        MmBertTokenizer::load(Path::new(p),expected).ok().map(Box::new)
    }));
    match res {Ok(Some(tok))=>Box::into_raw(tok),_=>std::ptr::null_mut()}
}
#[no_mangle]
pub extern "C" fn rudy_mmbert_tokenizer_free(tok:*mut MmBertTokenizer){
    if !tok.is_null(){let _=catch_unwind(AssertUnwindSafe(|| unsafe{drop(Box::from_raw(tok))}));}
}
#[no_mangle]
pub extern "C" fn rudy_mmbert_tokenizer_encode(
    tok:*const MmBertTokenizer, bytes:*const u8, byte_len:usize,
    out:*mut u32, capacity:usize,out_count:*mut usize,add_special:bool
)->i32 {
    let result=catch_unwind(AssertUnwindSafe(|| {
        if tok.is_null() || bytes.is_null() || out_count.is_null() ||
           byte_len>MAX_INPUT || (capacity>0&&out.is_null()) {return -1;}
        let str_bytes=unsafe{std::slice::from_raw_parts(bytes,byte_len)};
        let Ok(text)=std::str::from_utf8(str_bytes) else{return -2;};
        let Ok(ids)= (unsafe{&*tok}).encode(text,None,add_special) else{return -3;};
        unsafe{*out_count=ids.len();}
        if ids.len()>capacity {return -4;}
        if !ids.is_empty(){unsafe{std::ptr::copy_nonoverlapping(ids.as_ptr(),out,ids.len());}}
        0
    }));
    result.unwrap_or(-5)
}

#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn bad_hash_rejected() {
    assert!(MmBertTokenizer::load(Path::new("missing.json"),"invalid").is_err());
 }
}
