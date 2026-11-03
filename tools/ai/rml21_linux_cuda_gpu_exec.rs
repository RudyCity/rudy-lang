//! RML21 real WSL GPU kernel smoke via Rudy's native Rust Linux loader.
#[path="../../src/ai/native/mmbert_lora_train/src/cuda_sdpa.rs"]
mod cuda_sdpa;
use std::{env,fs,path::PathBuf};
fn read_f32(path:PathBuf)->Vec<f32>{
    let data=fs::read(path).expect("missing f32 input");
    assert_eq!(data.len()%4,0);
    data.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn write_f32(path:PathBuf,arr:&[f32]){
    let mut bytes=Vec::with_capacity(arr.len()*4);
    for x in arr{bytes.extend_from_slice(&x.to_le_bytes());}
    fs::write(path,bytes).unwrap();
}
fn main(){
    let base=PathBuf::from(env::args().nth(1).expect("case basename"));
    let layer:usize=env::args().nth(2).expect("layer").parse().unwrap();
    let qkv=read_f32(base.with_extension("qkv.bin"));
    let dout=read_f32(base.with_extension("dout.bin"));
    let rawmask=fs::read(base.with_extension("mask.bin")).unwrap();
    let mask:Vec<u32>=rawmask.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(rawmask.len()%4,0);
    assert_eq!(qkv.len(),mask.len()*1152);
    assert_eq!(dout.len(),mask.len()*384);
    let f=cuda_sdpa::forward(&qkv,&mask,layer).expect("real Linux CUDA SDPA forward");
    let b=cuda_sdpa::backward(&qkv,&mask,layer,&dout).expect("real Linux CUDA SDPA backward");
    let (owned,delta)=cuda_sdpa::metrics();
    write_f32(base.with_extension("out.bin"),&f);
    write_f32(base.with_extension("grad.bin"),&b);
    println!("RML21_LINUX_REAL_GPU_OK n={} layer={} alloc_peak={} gpu_free_delta={}",
             mask.len(),layer,owned,delta);
}
