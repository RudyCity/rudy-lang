//! Standalone RML19 Linux FFI proof only; no actual CUDA kernel.
#[path = "../../src/ai/native/mmbert_lora_train/src/cuda_sdpa.rs"]
mod cuda_sdpa;
use std::env;
fn main(){
    let qkv=vec![0.25f32;17*1152];
    let mask=vec![1u32;17];
    let dout=vec![0.5f32;17*384];
    let mode=env::args().nth(1).unwrap_or_else(||"ok".into());
    if mode=="recover" {
        let good=env::var("RUDY_MMBERT_CUDA_DLL").expect("shim path required");
        env::set_var("RUDY_MMBERT_CUDA_DLL","/tmp/rml19-linux-cuda-ffi/DOES_NOT_EXIST.so");
        let error=cuda_sdpa::forward(&qkv,&mask,18).unwrap_err();
        assert_eq!(error,"RML19_CUDA_SO_LOAD_FAILED");
        env::set_var("RUDY_MMBERT_CUDA_DLL",good);
        let forward=cuda_sdpa::forward(&qkv,&mask,18).unwrap();
        assert!(forward.iter().all(|&x|x==1.25));
        let backward=cuda_sdpa::backward(&qkv,&mask,18,&dout).unwrap();
        assert!(backward.iter().all(|&x|x==2.0));
        println!("RML22_LINUX_MISSING_THEN_RECOVER_SAME_PROCESS_PASS");
        return;
    }
    #[cfg(windows)]
    if mode=="windows-recover" {
        let good=env::var("RUDY_MMBERT_CUDA_DLL").expect("real Windows CUDA DLL required");
        env::set_var("RUDY_MMBERT_CUDA_DLL",r"C:\Windows\RudyMissingCudaDll.dll");
        let error=cuda_sdpa::forward(&qkv,&mask,18).unwrap_err();
        assert_eq!(error,"RML15_CUDA_DLL_LOAD_FAILED");
        env::set_var("RUDY_MMBERT_CUDA_DLL",good);
        let forward=cuda_sdpa::forward(&qkv,&mask,18).unwrap();
        assert!(forward.iter().all(|x|x.is_finite()));
        let backward=cuda_sdpa::backward(&qkv,&mask,18,&dout).unwrap();
        assert!(backward.iter().all(|x|x.is_finite()));
        let (peak,_)=cuda_sdpa::metrics();
        assert!(peak>0);
        println!("RML22_WINDOWS_MISSING_THEN_RECOVER_SAME_PROCESS_PASS");
        return;
    }
    let forward=cuda_sdpa::forward(&qkv,&mask,18);
    match mode.as_str(){
      "missing"=>{
        let err=forward.unwrap_err();
        assert!(err=="RML19_CUDA_SO_LOAD_FAILED"
                  ||err=="RML19_CUDA_LIBRARY_NOT_SPECIFIED", "{err}");
        println!("RML19_LINUX_DL_FAILCLOSED_PASS {err}");
      }
      "relative"=>{
        let err=forward.unwrap_err();
        assert_eq!(err,"RML19_CUDA_LIBRARY_MUST_BE_ABSOLUTE");
        println!("RML19_LINUX_RELATIVE_PATH_REJECTED");
      }
      "nan"=>{
        let err=forward.unwrap_err();
        assert_eq!(err,"RML19_CUDA_FORWARD_NONFINITE");
        println!("RML19_LINUX_NONFINITE_SHIM_OUTPUT_REJECTED");
      }
      "ok"=>{
        let f=forward.unwrap();
        assert!(f.len()==17*384&&f.iter().all(|&x|x==1.25));
        let b=cuda_sdpa::backward(&qkv,&mask,18,&dout).unwrap();
        assert!(b.len()==qkv.len()&&b.iter().all(|&x|x==2.));
        let (peak,delta)=cuda_sdpa::metrics();
        assert_eq!(peak,16384);
        assert_eq!(delta,2048);
        println!("RML19_LINUX_DYNAMIC_ABI_FORWARD_BACKWARD_PASS");
      }
      _=>panic!("unknown test"),
    }
}
