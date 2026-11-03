//! Opt-in RML15 CUDA FP32 SDPA bridge for the native Rust LoRA training graph.
//! Explicit hybrid host↔device bridge: not whole-graph GPU residency.
//! Defaults OFF; no silent CUDA→CPU fallback on errors.
#[cfg(windows)]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize,Ordering};

static OWNED_PEAK:AtomicUsize=AtomicUsize::new(0);
static DEVICE_DELTA:AtomicUsize=AtomicUsize::new(0);

pub fn enabled()->bool {
    std::env::var("RUDY_EXPERIMENTAL_MMBERT_CUDA_SDPA").ok().as_deref()==Some("1")
}
pub fn metrics()->(usize,usize) {
    (OWNED_PEAK.load(Ordering::Relaxed), DEVICE_DELTA.load(Ordering::Relaxed))
}
fn publish(owned:usize,delta:usize) {
    OWNED_PEAK.fetch_max(owned,Ordering::Relaxed);
    DEVICE_DELTA.fetch_max(delta,Ordering::Relaxed);
}
#[cfg(windows)]
mod host {
    use super::*;
    use std::{env,ffi::{c_char,c_void,CString},path::Path};
    #[link(name="kernel32")]
    extern "system" {
        fn LoadLibraryA(path:*const c_char)->*mut c_void;
        fn GetProcAddress(module:*mut c_void,name:*const c_char)->*mut c_void;
    }
    type Forward=unsafe extern "C" fn(*const f32,*const u32,usize,i32,*mut f32,*mut usize,*mut usize)->i32;
    type Backward=unsafe extern "C" fn(*const f32,*const u32,*const f32,usize,i32,*mut f32,*mut usize,*mut usize)->i32;
    // Cache successful loads only. A missing/invalid path must not poison
    // the process; once the operator is loaded it remains immutable.
    static LIBRARY:OnceLock<std::sync::Mutex<Option<usize>>>=OnceLock::new();
    fn symbol(name:&[u8])->Result<usize,String>{
        let slot=LIBRARY.get_or_init(||std::sync::Mutex::new(None));
        let mut guard=slot.lock().map_err(|_|"RML22_CUDA_LIBRARY_LOCK_POISONED".to_string())?;
        let handle=if let Some(handle)=*guard{handle}else{
            let path=env::var("RUDY_MMBERT_CUDA_DLL")
                .map_err(|_|"RML15_CUDA_DLL_NOT_SPECIFIED".to_string())?;
            if !Path::new(&path).is_absolute(){
                return Err("RML15_CUDA_DLL_MUST_BE_ABSOLUTE".into());
            }
            let c=CString::new(path).map_err(|_|"RML15_CUDA_DLL_INVALID_PATH".to_string())?;
            let ptr=unsafe{LoadLibraryA(c.as_ptr())};
            if ptr.is_null(){return Err("RML15_CUDA_DLL_LOAD_FAILED".into());}
            let handle=ptr as usize;
            *guard=Some(handle);
            handle
        };
        drop(guard);
        let fnptr=unsafe{GetProcAddress(handle as *mut c_void,name.as_ptr() as *const c_char)};
        if fnptr.is_null(){return Err("RML15_CUDA_DLL_SYMBOL_MISSING".into());}
        Ok(fnptr as usize)
    }
    pub fn forward(qkv:&[f32],mask:&[u32],layer:usize)->Result<Vec<f32>,String>{
        let f:Forward=unsafe{std::mem::transmute(symbol(b"rudy_mmbert_cuda_attn_forward_host_f32\0")?)};
        let mut out=vec![0f32;mask.len()*384];let mut peak=0usize;let mut delta=0usize;
        let rc=unsafe{f(qkv.as_ptr(),mask.as_ptr(),mask.len(),layer as i32,
            out.as_mut_ptr(),&mut peak,&mut delta)};
        if rc!=0{return Err(format!("RML15_CUDA_FORWARD_ERROR_{rc}"));}
        if out.iter().any(|x|!x.is_finite()){return Err("RML15_CUDA_FORWARD_NONFINITE".into());}
        publish(peak,delta);
        Ok(out)
    }
    pub fn backward(qkv:&[f32],mask:&[u32],layer:usize,dout:&[f32])->Result<Vec<f32>,String>{
        let f:Backward=unsafe{std::mem::transmute(symbol(b"rudy_mmbert_cuda_attn_backward_host_f32\0")?)};
        let mut grad=vec![0f32;qkv.len()];let mut peak=0usize;let mut delta=0usize;
        let rc=unsafe{f(qkv.as_ptr(),mask.as_ptr(),dout.as_ptr(),mask.len(),
            layer as i32,grad.as_mut_ptr(),&mut peak,&mut delta)};
        if rc!=0{return Err(format!("RML15_CUDA_BACKWARD_ERROR_{rc}"));}
        if grad.iter().any(|x|!x.is_finite()){return Err("RML15_CUDA_BACKWARD_NONFINITE".into());}
        publish(peak,delta);
        Ok(grad)
    }
}
#[cfg(target_os="linux")]
mod host {
    use super::*;
    use std::{env,ffi::{c_char,c_void,CString},path::Path,sync::OnceLock};
    #[link(name="dl")]
    unsafe extern "C" {
        fn dlopen(path:*const c_char,flags:i32)->*mut c_void;
        fn dlsym(module:*mut c_void,name:*const c_char)->*mut c_void;
    }
    const RTLD_NOW:i32=2;
    type Forward=unsafe extern "C" fn(*const f32,*const u32,usize,i32,*mut f32,*mut usize,*mut usize)->i32;
    type Backward=unsafe extern "C" fn(*const f32,*const u32,*const f32,usize,i32,*mut f32,*mut usize,*mut usize)->i32;
    // Same failure-retry semantics as Windows, with dlopen+RTLD_NOW.
    static LIBRARY:OnceLock<std::sync::Mutex<Option<usize>>>=OnceLock::new();

    fn symbol(name:&[u8])->Result<usize,String> {
        let slot=LIBRARY.get_or_init(||std::sync::Mutex::new(None));
        let mut guard=slot.lock().map_err(|_|"RML22_CUDA_LIBRARY_LOCK_POISONED".to_string())?;
        let handle=if let Some(handle)=*guard{handle}else{
            let path=env::var("RUDY_MMBERT_CUDA_DLL")
                .map_err(|_|"RML19_CUDA_LIBRARY_NOT_SPECIFIED".to_string())?;
            if !Path::new(&path).is_absolute(){
                return Err("RML19_CUDA_LIBRARY_MUST_BE_ABSOLUTE".into());
            }
            let c=CString::new(path).map_err(|_|"RML19_CUDA_LIBRARY_INVALID_PATH".to_string())?;
            let ptr=unsafe{dlopen(c.as_ptr(),RTLD_NOW)};
            if ptr.is_null(){return Err("RML19_CUDA_SO_LOAD_FAILED".into());}
            let handle=ptr as usize;
            *guard=Some(handle);
            handle
        };
        drop(guard);
        let ptr=unsafe{dlsym(handle as *mut c_void,name.as_ptr() as *const c_char)};
        if ptr.is_null(){return Err("RML19_CUDA_SO_SYMBOL_MISSING".into());}
        Ok(ptr as usize)
    }

    pub fn forward(qkv:&[f32],mask:&[u32],layer:usize)->Result<Vec<f32>,String>{
        let f:Forward=unsafe{std::mem::transmute(symbol(b"rudy_mmbert_cuda_attn_forward_host_f32\0")?)};
        let mut out=vec![0f32;mask.len()*384];
        let mut peak=0usize;let mut delta=0usize;
        let rc=unsafe{f(qkv.as_ptr(),mask.as_ptr(),mask.len(),layer as i32,
                       out.as_mut_ptr(),&mut peak,&mut delta)};
        if rc!=0{return Err(format!("RML19_CUDA_FORWARD_ERROR_{rc}"));}
        if out.iter().any(|x|!x.is_finite()){return Err("RML19_CUDA_FORWARD_NONFINITE".into());}
        publish(peak,delta);
        Ok(out)
    }
    pub fn backward(qkv:&[f32],mask:&[u32],layer:usize,dout:&[f32])->Result<Vec<f32>,String>{
        let f:Backward=unsafe{std::mem::transmute(symbol(b"rudy_mmbert_cuda_attn_backward_host_f32\0")?)};
        let mut grad=vec![0f32;qkv.len()];
        let mut peak=0usize;let mut delta=0usize;
        let rc=unsafe{f(qkv.as_ptr(),mask.as_ptr(),dout.as_ptr(),mask.len(),
                       layer as i32,grad.as_mut_ptr(),&mut peak,&mut delta)};
        if rc!=0{return Err(format!("RML19_CUDA_BACKWARD_ERROR_{rc}"));}
        if grad.iter().any(|x|!x.is_finite()){return Err("RML19_CUDA_BACKWARD_NONFINITE".into());}
        publish(peak,delta);
        Ok(grad)
    }
}
#[cfg(not(any(windows,target_os="linux")))]
mod host {
    pub fn forward(_: &[f32],_: &[u32],_: usize)->Result<Vec<f32>,String>{
        Err("RML15_CUDA_BACKEND_NOT_LOADED_ON_THIS_PLATFORM".into())
    }
    pub fn backward(_: &[f32],_: &[u32],_: usize,_: &[f32])->Result<Vec<f32>,String>{
        Err("RML15_CUDA_BACKEND_NOT_LOADED_ON_THIS_PLATFORM".into())
    }
}
pub fn forward(qkv:&[f32],mask:&[u32],layer:usize)->Result<Vec<f32>,String>{
    if mask.is_empty()||mask.len()>512||qkv.len()!=mask.len()*1152||layer>=22
      ||mask.iter().any(|&x|x>1)||mask.iter().all(|&x|x==0)
      ||qkv.iter().any(|x|!x.is_finite()){return Err("RML15_CUDA_INVALID_FORWARD_SHAPE".into());}
    host::forward(qkv,mask,layer)
}
pub fn backward(qkv:&[f32],mask:&[u32],layer:usize,dout:&[f32])->Result<Vec<f32>,String>{
    if dout.len()!=mask.len()*384||qkv.len()!=mask.len()*1152
      ||mask.is_empty()||mask.len()>512||layer>=22||mask.iter().any(|&x|x>1)
      ||mask.iter().all(|&x|x==0)||qkv.iter().any(|x|!x.is_finite())
      ||dout.iter().any(|x|!x.is_finite()) {
        return Err("RML15_CUDA_INVALID_BACKWARD_SHAPE".into());
    }
    host::backward(qkv,mask,layer,dout)
}

#[cfg(test)]
mod validation_tests {
    use super::*;
    #[test]
    fn reject_all_padded_attention_before_backend_load() {
        let qkv=vec![0f32;17*1152];
        let mask=vec![0u32;17];
        let grad=vec![0f32;17*384];
        assert!(forward(&qkv,&mask,18).unwrap_err().contains("INVALID_FORWARD_SHAPE"));
        assert!(backward(&qkv,&mask,18,&grad).unwrap_err().contains("INVALID_BACKWARD_SHAPE"));
    }
    #[test]
    fn reject_nonfinite_tensor_before_backend_load() {
        let mut qkv=vec![0f32;17*1152];
        let mask=vec![1u32;17];
        let mut grad=vec![0f32;17*384];
        qkv[4]=f32::INFINITY;
        assert!(forward(&qkv,&mask,18).unwrap_err().contains("INVALID_FORWARD_SHAPE"));
        assert!(backward(&qkv,&mask,18,&grad).unwrap_err().contains("INVALID_BACKWARD_SHAPE"));
        qkv[4]=0.;
        grad[0]=f32::NAN;
        assert!(backward(&qkv,&mask,18,&grad).unwrap_err().contains("INVALID_BACKWARD_SHAPE"));
    }
}
