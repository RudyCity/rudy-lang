//! Pinned mmBERT safetensors memory-map loader. Read-only: never writes model.
//! Native tensor lookup, 22-layer architecture contract and embedding gather.
mod forward;
use memmap2::{Mmap,MmapOptions};
use sha2::{Digest,Sha256};
use std::collections::{HashMap,HashSet};
use std::ffi::{c_char,CStr};
use std::fs::File;
use std::io::Read;
use std::panic::{catch_unwind,AssertUnwindSafe};
use std::path::Path;

const MAX_HEADER:u64=32*1024*1024;
const HIDDEN:usize=384;
const VOCAB:usize=256000;

struct Tensor {
    dtype:u32,
    shape:Vec<usize>,
    start:usize,
    end:usize,
}
pub struct MmBertModel {
    mmap:Mmap,
    tensors:HashMap<String,Tensor>,
}
fn expected_layers()->HashMap<String,Vec<usize>>{
    let mut out=HashMap::new();
    out.insert("encoder.embeddings.tok_embeddings.weight".into(),vec![VOCAB,HIDDEN]);
    out.insert("encoder.embeddings.norm.weight".into(),vec![HIDDEN]);
    out.insert("encoder.final_norm.weight".into(),vec![HIDDEN]);
    for layer in 0..22 {
        let p=format!("encoder.layers.{layer}.");
        out.insert(format!("{p}attn.Wqkv.weight"),vec![1152,HIDDEN]);
        out.insert(format!("{p}attn.Wo.weight"),vec![HIDDEN,HIDDEN]);
        out.insert(format!("{p}mlp.Wi.weight"),vec![2304,HIDDEN]);
        out.insert(format!("{p}mlp.Wo.weight"),vec![HIDDEN,1152]);
        out.insert(format!("{p}mlp_norm.weight"),vec![HIDDEN]);
        if layer>0 {out.insert(format!("{p}attn_norm.weight"),vec![HIDDEN]);}
    }
    out
}
impl MmBertModel {
    pub fn open(path:&Path,sha_pin:&str)->Result<Self,String>{
        if sha_pin.len()!=64 || !sha_pin.bytes().all(|c|c.is_ascii_hexdigit()){
            return Err("missing model hash pin".into());
        }
        let mut file=File::open(path).map_err(|e|e.to_string())?;
        let size=file.metadata().map_err(|e|e.to_string())?.len();
        if size<16 || size>10*1024*1024*1024{return Err("model byte size out of range".into());}
        let mut digest=Sha256::new();
        let mut buf=vec![0u8;4*1024*1024];
        loop {
            let read=file.read(&mut buf).map_err(|e|e.to_string())?;
            if read==0 {break;}
            digest.update(&buf[..read]);
        }
        if !format!("{:x}",digest.finalize()).eq_ignore_ascii_case(sha_pin){
            return Err("model hash changed".into());
        }
        // SAFETY: mapped file remains owned by MmBertModel, is read-only,
        // and every tensor offset is bounds-checked before access.
        let mmap=unsafe{MmapOptions::new().map(&file)}.map_err(|e|e.to_string())?;
        let hdrlen=u64::from_le_bytes(mmap[0..8].try_into().unwrap());
        if hdrlen==0 || hdrlen>MAX_HEADER || hdrlen>size-8{
            return Err("invalid safetensors header bound".into());
        }
        let base=8+hdrlen as usize;
        let raw:serde_json::Value=serde_json::from_slice(&mmap[8..base])
            .map_err(|e|format!("bad safetensors JSON: {e}"))?;
        let rows=raw.as_object().ok_or("safetensors root not object")?;
        let mut tensors=HashMap::new();
        let mut intervals=Vec::new();
        for (name,item) in rows {
            if name=="__metadata__" {continue;}
            let info=item.as_object().ok_or("invalid tensor record")?;
            if info.len()!=3 || !info.contains_key("dtype") ||
               !info.contains_key("shape") || !info.contains_key("data_offsets"){
                return Err("unsupported tensor record".into());
            }
            let d=match item["dtype"].as_str().ok_or("bad dtype")? {
                "F32"=>1,"BF16"=>2,"F16"=>3,_=>return Err("unsupported tensor dtype".into())
            };
            let shape=item["shape"].as_array().ok_or("bad shape")?
                .iter().map(|v|v.as_u64().filter(|x| *x>0).ok_or("invalid shape dim"))
                .collect::<Result<Vec<_>,_>>()?;
            let mut elems=1u64;
            for &n in &shape {elems=elems.checked_mul(n).ok_or("tensor shape overflow")?;}
            let off=item["data_offsets"].as_array().ok_or("offsets not array")?;
            if off.len()!=2{return Err("wrong offset arity".into());}
            let begin=off[0].as_u64().ok_or("invalid offset start")?;
            let end=off[1].as_u64().ok_or("invalid offset end")?;
            let bytes=elems.checked_mul(if d==1 {4}else{2}).ok_or("tensor byte overflow")?;
            if begin>=end || end-begin!=bytes ||
               end>size-(base as u64) {
                return Err(format!("tensor offsets out of bounds: {name}"));
            }
            intervals.push((begin,end));
            tensors.insert(name.clone(),Tensor{
                dtype:d,shape:shape.into_iter().map(|x|x as usize).collect(),
                start:base+begin as usize,end:base+end as usize});
        }
        intervals.sort_unstable();
        for pair in intervals.windows(2){
            if pair[0].1>pair[1].0{return Err("overlapping tensors".into());}
        }
        let expected=expected_layers();
        for (name,shape) in &expected{
            let actual=tensors.get(name).ok_or_else(||format!("missing encoder tensor: {name}"))?;
            if &actual.shape!=shape{return Err(format!("bad encoder shape: {name}"));}
        }
        let all_encoder:HashSet<_>=tensors.keys().filter(|n|n.starts_with("encoder.")).collect();
        if all_encoder.len()!=expected.len() || tensors.len()!=expected.len()+22 {
            return Err("unexpected encoder/heads tensor count".into());
        }
        let mut names=HashSet::new();
        for (name,tensor) in &tensors {
            if !name.starts_with("heads."){continue;}
            let Some(base)=name.strip_suffix(".weight").or_else(||name.strip_suffix(".bias"))
            else {return Err("unknown head suffix".into())};
            names.insert(base.to_owned());
            if name.ends_with(".weight") {
                if tensor.shape.len()!=2 || tensor.shape[1]!=HIDDEN {
                    return Err("head weight shape mismatch".into());
                }
            }
        }
        if names.len()!=11 {return Err("expected 11 heads".into());}
        for base in names {
            let w=tensors.get(&format!("{base}.weight")).ok_or("missing head weight")?;
            let bias=tensors.get(&format!("{base}.bias")).ok_or("missing head bias")?;
            if bias.shape!=vec![w.shape[0]] {return Err("head bias shape mismatch".into());}
        }
        Ok(Self{mmap,tensors})
    }
    pub fn tensor(&self,name:&str)->Option<(&[u8],u32,&[usize])>{
        self.tensors.get(name).map(|t|(&self.mmap[t.start..t.end],t.dtype,t.shape.as_slice()))
    }
    pub fn gather_embeddings(&self,ids:&[u32],out:&mut [f32])->Result<(),String>{
        if ids.len()>8192 || out.len()!=ids.len()*HIDDEN{
            return Err("embedding batch exceeds caller capacity".into());
        }
        if ids.iter().any(|id|*id as usize>=VOCAB){
            return Err("embedding input token ID out of range".into());
        }
        let (bytes,dtype,shape)=self.tensor("encoder.embeddings.tok_embeddings.weight")
            .ok_or("missing embedding table")?;
        if dtype!=1 || shape!=[VOCAB,HIDDEN] {
            return Err("embedding requires F32 model weights".into());
        }
        for (i,id) in ids.iter().enumerate(){
            let base=*id as usize*HIDDEN*4;
            for col in 0..HIDDEN{
                let at=base+col*4;
                out[i*HIDDEN+col]=f32::from_le_bytes(bytes[at..at+4].try_into().unwrap());
            }
        }
        Ok(())
    }
}
#[no_mangle]
pub extern "C" fn rudy_mmbert_model_load(path:*const c_char,sha:*const c_char)->*mut MmBertModel{
    catch_unwind(AssertUnwindSafe(||{
        if path.is_null()||sha.is_null(){return std::ptr::null_mut();}
        let Ok(p)=unsafe{CStr::from_ptr(path)}.to_str() else {return std::ptr::null_mut()};
        let Ok(h)=unsafe{CStr::from_ptr(sha)}.to_str() else {return std::ptr::null_mut()};
        match MmBertModel::open(Path::new(p),h){
            Ok(v)=>Box::into_raw(Box::new(v)),
            Err(e)=>{eprintln!("RUDY_MMBERT_LOADER_FAIL: {e}");std::ptr::null_mut()}
        }
    })).unwrap_or(std::ptr::null_mut())
}
#[no_mangle]
pub extern "C" fn rudy_mmbert_model_free(ptr:*mut MmBertModel){
    if !ptr.is_null(){let _=catch_unwind(AssertUnwindSafe(||unsafe{drop(Box::from_raw(ptr))}));}
}
#[no_mangle]
pub extern "C" fn rudy_mmbert_model_tensor(
    ptr:*const MmBertModel,name:*const c_char,bytes:*mut *const u8,len:*mut usize,
    shape:*mut usize,rank_capacity:usize,rank:*mut usize,dtype:*mut u32
)->i32{
    catch_unwind(AssertUnwindSafe(||{
        if ptr.is_null()||name.is_null()||bytes.is_null()||len.is_null()||
           rank.is_null()||dtype.is_null(){return -1;}
        let Ok(name)=unsafe{CStr::from_ptr(name)}.to_str() else{return -2};
        let Some((data,dt,dims))=(unsafe{&*ptr}).tensor(name) else{return -3};
        unsafe{*rank=dims.len();}
        if dims.len()>rank_capacity || (dims.len()>0 && shape.is_null()){return -4;}
        for (i,x) in dims.iter().enumerate(){unsafe{*shape.add(i)=*x;}}
        unsafe{*bytes=data.as_ptr();*len=data.len();*dtype=dt;}
        0
    })).unwrap_or(-5)
}
#[no_mangle]
pub extern "C" fn rudy_mmbert_embedding_gather(
    model:*const MmBertModel,ids:*const u32,len:usize,
    out:*mut f32,out_capacity:usize
)->i32 {
    catch_unwind(AssertUnwindSafe(||{
        if model.is_null()||ids.is_null()||out.is_null() ||
           len>8192 || out_capacity!=len*HIDDEN{return -1;}
        let input=unsafe{std::slice::from_raw_parts(ids,len)};
        let target=unsafe{std::slice::from_raw_parts_mut(out,out_capacity)};
        if (unsafe{&*model}).gather_embeddings(input,target).is_err(){return -2;}
        0
    })).unwrap_or(-5)
}
#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn no_pin_is_rejected(){
  assert!(MmBertModel::open(Path::new("none"),"no-pin").is_err());
 }
 #[test] fn expected_encoder_count(){
  assert_eq!(expected_layers().len(),134);
 }
}


// F32 native 22-layer reference forward, with optional 24-frame hidden trace.
// input_ids/attention_mask are raw native arrays; no Python preprocessing.
#[no_mangle]
pub extern "C" fn rudy_mmbert_encoder_forward_cpu_f32(
 model:*const MmBertModel,ids:*const u32,mask:*const u32,len:usize,
 out:*mut f32,out_capacity:usize,trace:*mut f32,trace_capacity:usize
)->i32 {
 catch_unwind(AssertUnwindSafe(||{
    if model.is_null()||ids.is_null()||mask.is_null()||out.is_null()||
       len==0||len>512||out_capacity!=len*384{return -1;}
    let ids=unsafe{std::slice::from_raw_parts(ids,len)};
    let mask=unsafe{std::slice::from_raw_parts(mask,len)};
    let Ok((hidden,frames))=(unsafe{&*model}).encoder_forward_f32(ids,mask) else{return -2;};
    if !trace.is_null() && trace_capacity!=frames.len(){return -3;}
    unsafe{std::ptr::copy_nonoverlapping(hidden.as_ptr(),out,hidden.len());}
    if !trace.is_null(){
        unsafe{std::ptr::copy_nonoverlapping(frames.as_ptr(),trace,frames.len());}
    }
    0
 })).unwrap_or(-5)
}
#[no_mangle]
pub extern "C" fn rudy_mmbert_head_logits_cpu_f32(
 model:*const MmBertModel,head:*const c_char,hidden:*const f32,
 mask:*const u32,len:usize,out:*mut f32,capacity:usize,count:*mut usize
)->i32 {
 catch_unwind(AssertUnwindSafe(||{
    if model.is_null()||head.is_null()||hidden.is_null()||mask.is_null()||
       out.is_null()||count.is_null()||len==0||len>512{return -1;}
    let Ok(name)=unsafe{CStr::from_ptr(head)}.to_str() else{return -2;};
    let hidden=unsafe{std::slice::from_raw_parts(hidden,len*384)};
    let mask=unsafe{std::slice::from_raw_parts(mask,len)};
    let Ok(logits)=(unsafe{&*model}).head_logits_f32(name,hidden,mask) else{return -3;};
    unsafe{*count=logits.len();}
    if logits.len()>capacity{return -4;}
    unsafe{std::ptr::copy_nonoverlapping(logits.as_ptr(),out,logits.len());}
    0
 })).unwrap_or(-5)
}
