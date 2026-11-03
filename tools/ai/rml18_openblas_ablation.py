"""RML18 independent BLAS numerical ablation, isolated from Rudy source.
Uses a separately installed OpenBLAS library as a diagnostic implementation,
NOT PyTorch runtime and not a production dependency.
"""
from pathlib import Path
import shutil, subprocess,hashlib,sys
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'build/rml17-parity/balanced'
OUT=ROOT/'build/rml18-parity/openblas'
OUT.mkdir(parents=True,exist_ok=True)
for file in ('Cargo.toml','Cargo.lock'):
 if not (OUT/file).exists():shutil.copy2(BASE/file,OUT/file)
SRC=OUT/'src'
if not (SRC/'forward.rs').exists():
 shutil.copytree(BASE/'src',SRC,dirs_exist_ok=True)
 p=SRC/'forward.rs'
 s=p.read_text()
 start=s.index(' fn linear(x:&[f32]')
 end=s.index('\n fn norm(x:&[f32]',start)
 func=r'''
 #[cfg(windows)]
 fn linear(x:&[f32],w:&[f32],input:usize,output:usize)->Result<Vec<f32>,String>{
    use std::ffi::CString;
    use std::sync::OnceLock;
    #[link(name="kernel32")]
    extern "system" {
      fn LoadLibraryA(name:*const i8)->*const std::ffi::c_void;
      fn GetProcAddress(module:*const std::ffi::c_void,name:*const i8)->*const std::ffi::c_void;
    }
    type SGEMM=unsafe extern "C" fn(i32,i32,i32,i32,i32,i32,f32,
             *const f32,i32,*const f32,i32,f32,*mut f32,i32);
    static SGEMM_ADDR:OnceLock<usize>=OnceLock::new();
    if input==0 || output==0 || x.len()%input!=0 || w.len()!=input*output {
        return Err("blas linear shape mismatch".into());
    }
    let rows=x.len()/input;
    if rows>i32::MAX as usize||input>i32::MAX as usize||output>i32::MAX as usize{
        return Err("blas sgemm dimension overflow".into());
    }
    let fun=*SGEMM_ADDR.get_or_init(||{
       let path=std::env::var("RUDY_EXPERIMENTAL_SGEMM_DLL")
         .expect("scratch OpenBLAS library path must be supplied");
       let cpath=CString::new(path).expect("bad library path");
       let name=CString::new("scipy_cblas_sgemm").unwrap();
       unsafe{
          let dll=LoadLibraryA(cpath.as_ptr());
          if dll.is_null(){panic!("OpenBLAS DLL not found");}
          let fun=GetProcAddress(dll,name.as_ptr());
          if fun.is_null(){panic!("OpenBLAS sgemm symbol not exported");}
          fun as usize
       }
    });
    let sgemm:SGEMM=unsafe{std::mem::transmute(fun)};
    let mut out=vec![0f32;rows*output];
    unsafe{sgemm(101,111,112, rows as i32,output as i32,input as i32,
        1.0,x.as_ptr(),input as i32,w.as_ptr(),input as i32,
        0.0,out.as_mut_ptr(),output as i32);}
    Ok(out)
 }
 #[cfg(not(windows))]
 fn linear(x:&[f32],w:&[f32],input:usize,output:usize)->Result<Vec<f32>,String>{
    let _=(x,w,input,output);Err("openblas scratch only supported on Windows".into())
 }
'''
 s=s[:start]+func+s[end:]
 p.write_text(s)
TARGET=ROOT/'build/rml18-parity/target-openblas'
x=subprocess.run(['cargo','build','--offline','--manifest-path',str(OUT/'Cargo.toml'),'--target-dir',str(TARGET),'-q'],capture_output=True,text=True,timeout=120,cwd=ROOT)
if x.returncode:raise RuntimeError('CARGO_BUILD_FAILED '+x.stderr[-3500:])
dll=TARGET/'debug/rudy_mmbert_safetensors.dll'
print('RML18_BLAS_DIAGNOSTIC_BUILT',dll,hashlib.sha256(dll.read_bytes()).hexdigest())
