from pathlib import Path
p=Path('src/ai/native/mmbert_lora_train/src/cuda_sdpa.rs')
s=p.read_text()
start_marker='    static LIBRARY:OnceLock<Result<usize,String>>=OnceLock::new();'
assert s.count(start_marker)==2
win_start=s.index(start_marker)
win_end=s.index('    pub fn forward(',win_start)
windows=r'''    // Cache successful loads only. A missing/invalid path must not poison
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
'''
s=s[:win_start]+windows+s[win_end:]
linux_start=s.index(start_marker)
linux_end=s.index('    pub fn forward(',linux_start)
linux=r'''    // Same failure-retry semantics as Windows, with dlopen+RTLD_NOW.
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

'''
s=s[:linux_start]+linux+s[linux_end:]
assert s.count('OnceLock<Result<usize,String>>')==0
p.write_text(s)
print('RML22_CUDA_SUCCESS_ONLY_CACHED_RETRYABLE_ON_FAILURE')
