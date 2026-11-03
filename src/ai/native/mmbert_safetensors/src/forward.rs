//! Generic ModernBERT/mmBERT 22-layer CPU F32 forward, using ORIGINAL pinned
//! read-only safetensors. Reference correctness path (not an optimized GEMM).
//! No Cika-specific head semantics; classifier heads are selected by string.

use super::MmBertModel;
use libm::erff;
use std::slice;
use rayon::prelude::*;

const H:usize=384;
const D:usize=64;
const HEADS:usize=6;
const FF:usize=1152;
const EPS:f32=1e-5;
const ROPE_THETA:f32=160000.0;

impl MmBertModel {
 fn weights<'a>(&'a self,name:&str,shape:&[usize])->Result<&'a [f32],String>{
    let (raw,dt,real)=self.tensor(name).ok_or_else(||format!("missing {name}"))?;
    if dt!=1 || real!=shape {return Err(format!("wrong F32 tensor shape: {name}"));}
    if (raw.as_ptr() as usize)%4!=0 {return Err("unaligned F32 weight mapping".into());}
    // SAFETY: backed by live mmap, F32 file format, 4-byte alignment and byte length.
    Ok(unsafe{slice::from_raw_parts(raw.as_ptr() as *const f32,raw.len()/4)})
 }
 fn linear(x:&[f32],w:&[f32],input:usize,output:usize)->Result<Vec<f32>,String>{
    if x.len()%input!=0 || w.len()!=input*output {return Err("linear shape mismatch".into());}
    let rows=x.len()/input;
    let mut out=vec![0f32;rows*output];
    out.par_chunks_mut(output).enumerate().for_each(|(row,dest)|{
        let xr=&x[row*input..(row+1)*input];
        for o in 0..output{
            let wr=&w[o*input..(o+1)*input];
            let mut acc=0f32;
            for i in 0..input {acc+=xr[i]*wr[i];}
            dest[o]=acc;
        }
    });
    Ok(out)
 }
 fn norm(x:&[f32],w:&[f32])->Result<Vec<f32>,String>{
    if x.len()%H!=0 || w.len()!=H{return Err("norm shape mismatch".into());}
    let mut out=vec![0f32;x.len()];
    for (row,src) in x.chunks_exact(H).enumerate(){
        let mean=src.iter().copied().sum::<f32>()/(H as f32);
        let var=src.iter().map(|v|(v-mean)*(v-mean)).sum::<f32>()/(H as f32);
        let inv=(var+EPS).sqrt().recip();
        for i in 0..H{out[row*H+i]=(src[i]-mean)*inv*w[i];}
    }
    Ok(out)
 }
 fn rope(qkv:&mut [f32],n:usize){
    for pos in 0..n {
        for head in 0..HEADS {
            for kind in 0..2 {
                let start=pos*(3*H)+kind*H+head*D;
                for i in 0..D/2{
                    let inv=1.0/ROPE_THETA.powf((2*i) as f32/(D as f32));
                    let angle=(pos as f32)*inv;
                    let cosine=angle.cos();
                    let sine=angle.sin();
                    let a=qkv[start+i];
                    let b=qkv[start+i+D/2];
                    qkv[start+i]=a*cosine-b*sine;
                    qkv[start+i+D/2]=b*cosine+a*sine;
                }
            }
        }
    }
 }
 fn attention(qkv:&[f32],mask:&[u32],n:usize,is_global:bool)->Vec<f32>{
    let mut output=vec![0f32;n*H];
    let scale=1.0f32/(D as f32).sqrt();
    for head in 0..HEADS {
        for i in 0..n {
            let qi=&qkv[i*3*H+head*D..i*3*H+head*D+D];
            let mut scores=vec![f32::NEG_INFINITY;n];
            let mut maxs=f32::NEG_INFINITY;
            for j in 0..n {
                if mask[j]==0 || (!is_global && i.abs_diff(j)>64){continue;}
                let kj=&qkv[j*3*H+H+head*D..j*3*H+H+head*D+D];
                let mut dot=0f32;
                for x in 0..D {dot+=qi[x]*kj[x];}
                scores[j]=dot*scale;
                maxs=maxs.max(scores[j]);
            }
            if maxs==f32::NEG_INFINITY {continue;}
            let mut denom=0f32;
            for s in &mut scores{
                if *s!=f32::NEG_INFINITY { *s=(*s-maxs).exp();denom+=*s; }
            }
            for j in 0..n {
                if scores[j]==f32::NEG_INFINITY {continue;}
                let prob=scores[j]/denom;
                let value=&qkv[j*3*H+2*H+head*D..j*3*H+2*H+head*D+D];
                for x in 0..D {output[i*H+head*D+x]+=prob*value[x];}
            }
        }
    }
    output
 }
 fn encoder_forward_until_f32(&self,ids:&[u32],mask:&[u32],until:usize)
    ->Result<(Vec<f32>,Vec<f32>),String> {
    let n=ids.len();
    if n==0 || n>512 || mask.len()!=n ||
       mask.iter().any(|&x|x>1) || mask.iter().all(|&x|x==0) {
        return Err("unsupported encoder mask or sequence length".into());
    }
    let mut hidden=vec![0f32;n*H];
    self.gather_embeddings(ids,&mut hidden)?;
    let emb_norm=self.weights("encoder.embeddings.norm.weight",&[H])?;
    hidden=Self::norm(&hidden,emb_norm)?;
    let mut trace=Vec::with_capacity((22+2)*n*H);
    trace.extend_from_slice(&hidden); // frame 0: embeddings
    if until!=18 && until!=22 {return Err("unsupported prefix length".into());}
    for layer in 0..until{
        let p=format!("encoder.layers.{layer}.");
        let attn_in=if layer==0 {hidden.clone()}else{
            let a=self.weights(&format!("{p}attn_norm.weight"),&[H])?;
            Self::norm(&hidden,a)?
        };
        let wqkv=self.weights(&format!("{p}attn.Wqkv.weight"),&[3*H,H])?;
        let mut qkv=Self::linear(&attn_in,wqkv,H,3*H)?;
        Self::rope(&mut qkv,n);
        let attn_out=Self::attention(&qkv,mask,n,layer%3==0);
        let wo=self.weights(&format!("{p}attn.Wo.weight"),&[H,H])?;
        let proj=Self::linear(&attn_out,wo,H,H)?;
        for (a,b) in hidden.iter_mut().zip(proj){*a+=b;}
        let nm=self.weights(&format!("{p}mlp_norm.weight"),&[H])?;
        let mlp_in=Self::norm(&hidden,nm)?;
        let wi=self.weights(&format!("{p}mlp.Wi.weight"),&[FF*2,H])?;
        let mlpgate=Self::linear(&mlp_in,wi,H,FF*2)?;
        let mut mlp=vec![0f32;n*FF];
        for row in 0..n {
            for j in 0..FF {
                let x=mlpgate[row*FF*2+j];
                let gelu=0.5*x*(1.0+erff(x*std::f32::consts::FRAC_1_SQRT_2));
                mlp[row*FF+j]=gelu*mlpgate[row*FF*2+FF+j];
            }
        }
        let mlpw=self.weights(&format!("{p}mlp.Wo.weight"),&[H,FF])?;
        let mlpout=Self::linear(&mlp,mlpw,FF,H)?;
        for (a,b) in hidden.iter_mut().zip(mlpout){*a+=b;}
        if hidden.iter().any(|x|!x.is_finite()){return Err(format!("nonfinite layer {layer}"));}
        trace.extend_from_slice(&hidden);
    }
    if until==22 {
        let norm=self.weights("encoder.final_norm.weight",&[H])?;
        hidden=Self::norm(&hidden,norm)?;
        trace.extend_from_slice(&hidden); // frame 23: final LayerNorm
    }
    Ok((hidden,trace))
 }
 pub fn encoder_forward_f32(&self,ids:&[u32],mask:&[u32])
    ->Result<(Vec<f32>,Vec<f32>),String>{
    self.encoder_forward_until_f32(ids,mask,22)
 }
 /// Frozen 18-layer prefix from original token IDs, no PyTorch activations.
 pub fn encoder_prefix18_f32(&self,ids:&[u32],mask:&[u32])->Result<Vec<f32>,String>{
    self.encoder_forward_until_f32(ids,mask,18).map(|(h,_)|h)
 }
 pub fn head_logits_f32(&self,name:&str,hidden:&[f32],mask:&[u32])
    ->Result<Vec<f32>,String> {
    if !name.starts_with("heads.") || name.contains(".weight") ||
       name.contains(".bias") || hidden.len()!=mask.len()*H || mask.is_empty(){
       return Err("invalid classifier request".into());
    }
    let count=mask.iter().filter(|&&x|x!=0).count();
    if count==0 {return Err("classifier mask fully padded".into());}
    let mut pooled=vec![0f32;H];
    for (row,x) in hidden.chunks_exact(H).enumerate(){
        if mask[row]!=0 {
            for j in 0..H {pooled[j]+=x[j];}
        }
    }
    for x in &mut pooled{*x/=count as f32;}
    let wname=format!("{name}.weight");
    let (_,dtype,shape)=self.tensor(&wname).ok_or("unknown classifier")?;
    if dtype!=1 || shape.len()!=2 || shape[1]!=H{return Err("invalid classifier weights".into());}
    let classes=shape[0];
    let w=self.weights(&wname,&[classes,H])?;
    let b=self.weights(&format!("{name}.bias"),&[classes])?;
    let mut out=Self::linear(&pooled,w,H,classes)?;
    for (o,bias) in out.iter_mut().zip(b.iter()){*o+=*bias;}
    Ok(out)
 }
}
