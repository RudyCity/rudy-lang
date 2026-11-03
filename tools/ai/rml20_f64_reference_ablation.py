"""RML20 isolated FP64 mathematical-reference Rust kernel experiment.
Do NOT merge until all frozen 256 and 512 plus unseen lengths pass.
"""
from pathlib import Path
import shutil,hashlib,subprocess
ROOT=Path('G:/project/rudy-lang')
BASE=ROOT/'build/rml17-parity/balanced'
DST=ROOT/'build/rml20-parity/f64-all'
if (DST/'src/forward.rs').exists():raise RuntimeError('IMMUTABLE_DIAGNOSTIC_SOURCE_ALREADY_EXISTS')
DST.mkdir(parents=True,exist_ok=True)
shutil.copytree(BASE/'src',DST/'src',dirs_exist_ok=False)
for name in ('Cargo.toml','Cargo.lock'):shutil.copy2(BASE/name,DST/name)
p=DST/'src/forward.rs';s=p.read_text()
start=s.index(' fn linear(x:&[f32]')
end=s.index('\n fn norm(x:&[f32]',start)
new=r'''
 fn linear(x:&[f32],w:&[f32],input:usize,output:usize)->Result<Vec<f32>,String>{
    if input==0||output==0||x.len()%input!=0||w.len()!=input*output{
        return Err("linear shape mismatch".into());
    }
    let rows=x.len()/input;
    let mut out=vec![0f32;rows*output];
    out.par_chunks_mut(output).enumerate().for_each(|(row,dest)|{
       let xr=&x[row*input..(row+1)*input];
       for o in 0..output{
          let wr=&w[o*input..(o+1)*input];
          let mut acc=0f64;
          for idx in 0..input{acc+=(xr[idx] as f64)*(wr[idx] as f64);}
          dest[o]=acc as f32;
       }
    });
    Ok(out)
 }
'''
s=s[:start]+new+s[end:]
start=s.index(' fn rope(qkv:&mut [f32]')
end=s.index('\n fn attention(qkv:&[f32]',start)
new=r'''
 fn rope(qkv:&mut [f32],n:usize){
    for pos in 0..n {
       for head in 0..HEADS{
         for kind in 0..2{
           let start=pos*3*H+kind*H+head*D;
           for i in 0..D/2{
             let inv=1.0f64/(ROPE_THETA as f64).powf((2*i) as f64/(D as f64));
             let angle=(pos as f64)*inv;
             let c=angle.cos();let sin=angle.sin();
             let a=qkv[start+i] as f64;let b=qkv[start+i+D/2] as f64;
             qkv[start+i]=(a*c-b*sin) as f32;
             qkv[start+i+D/2]=(b*c+a*sin) as f32;
           }
         }
       }
    }
 }
'''
s=s[:start]+new+s[end:]
start=s.index(' fn attention(qkv:&[f32]')
end=s.index('\n fn encoder_forward_until_f32',start)
new=r'''
 fn attention(qkv:&[f32],mask:&[u32],n:usize,is_global:bool)->Vec<f32>{
     let mut output=vec![0f32;n*H];
     let scale=1.0f64/(D as f64).sqrt();
     for head in 0..HEADS{
       for i in 0..n{
         let qi=&qkv[i*3*H+head*D..i*3*H+head*D+D];
         let mut scores=vec![f64::NEG_INFINITY;n];
         let mut maxs=f64::NEG_INFINITY;
         for j in 0..n{
           if mask[j]==0||(!is_global&&i.abs_diff(j)>64){continue;}
           let kj=&qkv[j*3*H+H+head*D..j*3*H+H+head*D+D];
           let mut dot=0f64;
           for k in 0..D {dot+=(qi[k] as f64)*(kj[k] as f64);}
           scores[j]=dot*scale;
           maxs=maxs.max(scores[j]);
         }
         if maxs==f64::NEG_INFINITY{continue;}
         let mut denom=0f64;
         for s in &mut scores{
            if *s!=f64::NEG_INFINITY{*s=(*s-maxs).exp();denom+=*s;}
         }
         let mut acc=[0f64;D];
         for j in 0..n{
           if scores[j]==f64::NEG_INFINITY{continue;}
           let prob=scores[j]/denom;
           let value=&qkv[j*3*H+2*H+head*D..j*3*H+2*H+head*D+D];
           for d in 0..D {acc[d]+=prob*(value[d] as f64);}
         }
         for d in 0..D{output[i*H+head*D+d]=acc[d] as f32;}
       }
     }
     output
 }
'''
s=s[:start]+new+s[end:]
assert s.count('let gelu=0.5*x*(1.0+erff(x*std::f32::consts::FRAC_1_SQRT_2));')==1
s=s.replace('let gelu=0.5*x*(1.0+erff(x*std::f32::consts::FRAC_1_SQRT_2));',
 '''let gelu=(0.5*(x as f64)*(1.0+libm::erf((x as f64)*std::f64::consts::FRAC_1_SQRT_2))) as f32;''')
s=s.replace('use libm::erff;\n','')
p.write_text(s)
target=ROOT/'build/rml20-parity/target-f64-all'
proc=subprocess.run(['cargo','build','--offline','--manifest-path',str(DST/'Cargo.toml'),
                     '--target-dir',str(target),'-q'],text=True,capture_output=True,timeout=150,cwd=ROOT)
if proc.returncode:raise RuntimeError(proc.stderr[-2200:])
DLL=target/'debug/rudy_mmbert_safetensors.dll'
print('F64_ALL_DLL',DLL,'SOURCE_SHA256',hashlib.sha256(p.read_bytes()).hexdigest(),
      'DLL_SHA256',hashlib.sha256(DLL.read_bytes()).hexdigest())
