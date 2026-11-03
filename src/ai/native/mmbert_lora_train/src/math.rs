//! Experimental frozen-encoder last-four-layer LoRA F32 manual autograd.
//! 22 original layers forward; only attention Wqkv/Wo layers18..21 get gradients.
//! Every weight read from original SHA-pinned read-only mmap, never updated.
use rayon::prelude::*;
use rudy_mmbert_safetensors::MmBertModel;
use std::slice;

pub const H:usize=384;
pub const FF:usize=1152;
const NH:usize=6;
const D:usize=64;
pub const R:usize=8;
const SCALE:f32=2.0;
const EPS:f32=1e-5;
const ROPE_BASE:f32=160000.0;

pub fn weight<'a>(model:&'a MmBertModel,name:&str,shape:&[usize])->Result<&'a [f32],String>{
    let (bytes,dtype,actual)=model.tensor(name)
        .ok_or_else(||format!("RML12_MISSING_WEIGHT:{name}"))?;
    if dtype!=1 || actual!=shape || (bytes.as_ptr() as usize)%4!=0 {
        return Err(format!("RML12_WEIGHT_SHAPE_TYPE_ALIGNMENT:{name}"));
    }
    Ok(unsafe{slice::from_raw_parts(bytes.as_ptr() as *const f32,bytes.len()/4)})
}
pub fn linear(x:&[f32],w:&[f32],ni:usize,no:usize)->Vec<f32>{
    let n=x.len()/ni;
    let mut y=vec![0f32;n*no];
    y.par_chunks_mut(no).enumerate().for_each(|(row,out)|{
        let xr=&x[row*ni..(row+1)*ni];
        for o in 0..no{
            let wr=&w[o*ni..(o+1)*ni];
            let mut acc=0f32;
            for i in 0..ni{acc+=xr[i]*wr[i];}
            out[o]=acc;
        }
    });
    y
}
pub fn linear_dx(dy:&[f32],w:&[f32],ni:usize,no:usize)->Vec<f32>{
    let n=dy.len()/no;
    let mut dx=vec![0f32;n*ni];
    dx.par_chunks_mut(ni).enumerate().for_each(|(row,out)|{
        let grad=&dy[row*no..(row+1)*no];
        for i in 0..ni {
            let mut sum=0f32;
            for o in 0..no{sum+=grad[o]*w[o*ni+i];}
            out[i]=sum;
        }
    });
    dx
}
pub fn norm(x:&[f32],w:&[f32])->Vec<f32>{
    let n=x.len()/H;
    let mut y=vec![0f32;x.len()];
    y.par_chunks_mut(H).enumerate().for_each(|(row,out)|{
        let input=&x[row*H..(row+1)*H];
        let mu=input.iter().sum::<f32>()/H as f32;
        let variance=input.iter().map(|v|(v-mu)*(v-mu)).sum::<f32>()/H as f32;
        let inv=(variance+EPS).sqrt().recip();
        for i in 0..H{out[i]=(input[i]-mu)*inv*w[i];}
    });
    assert_eq!(n*H,y.len());
    y
}
pub fn norm_backward(x:&[f32],w:&[f32],dy:&[f32])->Vec<f32>{
    let mut dx=vec![0f32;x.len()];
    dx.par_chunks_mut(H).enumerate().for_each(|(row,out)|{
        let a=&x[row*H..(row+1)*H];let g=&dy[row*H..(row+1)*H];
        let mu=a.iter().sum::<f32>()/H as f32;
        let var=a.iter().map(|v|(v-mu)*(v-mu)).sum::<f32>()/H as f32;
        let inv=(var+EPS).sqrt().recip();
        let mut sum=0f32;let mut scaled=0f32;
        for i in 0..H{
            sum+=g[i]*w[i];
            scaled+=g[i]*w[i]*(a[i]-mu)*inv;
        }
        sum/=H as f32;scaled/=H as f32;
        for i in 0..H{
            out[i]=(g[i]*w[i]-sum-scaled*(a[i]-mu)*inv)*inv;
        }
    });
    dx
}
pub fn gelu(x:f32)->f32{
    0.5*x*(1.0+libm::erff(x*std::f32::consts::FRAC_1_SQRT_2))
}
pub fn gelu_grad(x:f32)->f32{
    let z=x*std::f32::consts::FRAC_1_SQRT_2;
    0.5*(1.0+libm::erff(z))+
       x*(-0.5*x*x).exp()*0.5*std::f32::consts::FRAC_2_SQRT_PI*
       std::f32::consts::FRAC_1_SQRT_2
}
pub fn rope(qkv:&mut [f32],n:usize,inverse:bool){
    for pos in 0..n {
        for head in 0..NH{
            for kind in 0..2 {
                let base=pos*3*H+kind*H+head*D;
                for k in 0..D/2 {
                    let inv=ROPE_BASE.powf(-((2*k) as f32)/(D as f32));
                    let angle=(pos as f32)*inv;
                    let cos=angle.cos();
                    let sin=if inverse {-angle.sin()} else {angle.sin()};
                    let a=qkv[base+k];let b=qkv[base+D/2+k];
                    qkv[base+k]=a*cos-b*sin;
                    qkv[base+D/2+k]=b*cos+a*sin;
                }
            }
        }
    }
}

pub struct AttentionCache{
    pub qkv:Vec<f32>,
    pub probs:Vec<f32>,
    pub attn_out:Vec<f32>,
    pub cuda:bool,
}
fn prob_index(h:usize,i:usize,j:usize,n:usize)->usize{(h*n+i)*n+j}
pub fn attention_forward(qkv:Vec<f32>,mask:&[u32],layer:usize)->Result<AttentionCache,String>{
    if crate::cuda_sdpa::enabled(){
        let output=crate::cuda_sdpa::forward(&qkv,mask,layer)?;
        return Ok(AttentionCache{qkv,probs:Vec::new(),attn_out:output,cuda:true});
    }
    let n=mask.len();
    let mut probabilities=vec![0f32;NH*n*n];
    let mut output=vec![0f32;n*H];
    let scale=(D as f32).sqrt().recip();
    for head in 0..NH{
      for i in 0..n{
        let q=&qkv[i*3*H+head*D..i*3*H+head*D+D];
        let mut best=f32::NEG_INFINITY;
        for j in 0..n{
            if mask[j]==0 || (layer%3!=0 && i.abs_diff(j)>64){continue;}
            let k=&qkv[j*3*H+H+head*D..j*3*H+H+head*D+D];
            let mut dot=0f32;
            for d in 0..D{dot+=q[d]*k[d];}
            let score=dot*scale;
            probabilities[prob_index(head,i,j,n)]=score;
            best=best.max(score);
        }
        if !best.is_finite(){continue;}
        let mut denom=0f32;
        for j in 0..n{
            if mask[j]==0 || (layer%3!=0 && i.abs_diff(j)>64){continue;}
            let idx=prob_index(head,i,j,n);
            let p=(probabilities[idx]-best).exp();
            probabilities[idx]=p;
            denom+=p;
        }
        for j in 0..n{
            if mask[j]==0 || (layer%3!=0 && i.abs_diff(j)>64){continue;}
            let idx=prob_index(head,i,j,n);
            let p=probabilities[idx]/denom;
            probabilities[idx]=p;
            let v=&qkv[j*3*H+2*H+head*D..j*3*H+2*H+head*D+D];
            for d in 0..D{output[i*H+head*D+d]+=p*v[d];}
        }
      }
    }
    Ok(AttentionCache{qkv,probs:probabilities,attn_out:output,cuda:false})
}
pub fn attention_backward(cache:&AttentionCache,mask:&[u32],
                           layer:usize,dout:&[f32])->Result<Vec<f32>,String>{
    if cache.cuda{
        let mut gradient=crate::cuda_sdpa::backward(&cache.qkv,mask,layer,dout)?;
        rope(&mut gradient,mask.len(),true);
        return Ok(gradient);
    }
    let n=mask.len();
    let mut dqkv=vec![0f32;n*3*H];
    let scale=(D as f32).sqrt().recip();
    for head in 0..NH {
        for i in 0..n{
            let mut expected=0f32;
            let mut dprob=vec![0f32;n];
            for j in 0..n {
                if mask[j]==0 || (layer%3!=0 && i.abs_diff(j)>64){continue;}
                let v=&cache.qkv[j*3*H+2*H+head*D..j*3*H+2*H+head*D+D];
                let mut dp=0f32;
                for d in 0..D{dp+=dout[i*H+head*D+d]*v[d];}
                dprob[j]=dp;
                expected+=dp*cache.probs[prob_index(head,i,j,n)];
            }
            for j in 0..n{
                if mask[j]==0 || (layer%3!=0 && i.abs_diff(j)>64){continue;}
                let p=cache.probs[prob_index(head,i,j,n)];
                let ds=p*(dprob[j]-expected)*scale;
                for d in 0..D {
                    dqkv[j*3*H+2*H+head*D+d]+=p*dout[i*H+head*D+d];
                    dqkv[i*3*H+head*D+d]+=ds*cache.qkv[j*3*H+H+head*D+d];
                    dqkv[j*3*H+H+head*D+d]+=ds*cache.qkv[i*3*H+head*D+d];
                }
            }
        }
    }
    rope(&mut dqkv,n,true);
    Ok(dqkv)
}

#[derive(Clone)]
pub struct Lora {
    pub ni:usize,pub no:usize,
    pub a:Vec<f32>,pub b:Vec<f32>,
    pub ga:Vec<f32>,pub gb:Vec<f32>,
    pub ma:Vec<f32>,pub mb:Vec<f32>,
    pub va:Vec<f32>,pub vb:Vec<f32>
}
impl Lora{
    pub fn new(ni:usize,no:usize,seed:&mut u64)->Self{
       let mut a=vec![0.;ni*R];
       for v in &mut a{
         *seed ^= *seed<<13;*seed ^= *seed>>7;*seed ^= *seed<<17;
         let sample=((*seed>>32) as u32 as f32)/(u32::MAX as f32);
         *v=(sample-0.5)*0.02;
       }
       Self{ni,no, a,b:vec![0.;no*R],ga:vec![0.;ni*R],gb:vec![0.;no*R],
            ma:vec![0.;ni*R],mb:vec![0.;no*R],va:vec![0.;ni*R],vb:vec![0.;no*R]}
    }
    pub fn forward(&self,x:&[f32],base:&[f32])->Vec<f32>{
        let n=x.len()/self.ni;
        let mut out=linear(x,base,self.ni,self.no);
        let aout=linear(x,&self.a,self.ni,R);
        for row in 0..n{
            for o in 0..self.no{
                let mut delta=0f32;
                for r in 0..R{delta+=aout[row*R+r]*self.b[o*R+r];}
                out[row*self.no+o]+=SCALE*delta;
            }
        }
        out
    }
    pub fn backward(&mut self,x:&[f32],base:&[f32],dy:&[f32])->Vec<f32>{
        let n=x.len()/self.ni;
        let aout=linear(x,&self.a,self.ni,R);
        let mut dx=linear_dx(dy,base,self.ni,self.no);
        let mut dz=vec![0f32;n*R];
        for row in 0..n{
            for o in 0..self.no{
                let grad=dy[row*self.no+o]*SCALE;
                for r in 0..R{
                    self.gb[o*R+r]+=grad*aout[row*R+r];
                    dz[row*R+r]+=grad*self.b[o*R+r];
                }
            }
        }
        for row in 0..n{
            for r in 0..R{
                let z=dz[row*R+r];
                for i in 0..self.ni{
                    self.ga[r*self.ni+i]+=z*x[row*self.ni+i];
                    dx[row*self.ni+i]+=z*self.a[r*self.ni+i];
                }
            }
        }
        dx
    }
    pub fn zero_grad(&mut self){self.ga.fill(0.);self.gb.fill(0.);}
    pub fn adamw(&mut self,step:usize,lr:f32)->Result<(),String>{
       fn update(w:&mut [f32],g:&[f32],m:&mut [f32],v:&mut [f32],step:usize,lr:f32)
                  ->Result<(),String>{
         let b1=0.9f32;let b2=0.999f32;
         let corr1=1.-b1.powi(step as i32);let corr2=1.-b2.powi(step as i32);
         for i in 0..w.len(){
            if !g[i].is_finite(){return Err("NONFINITE_LORA_GRAD".into());}
            m[i]=b1*m[i]+(1.-b1)*g[i];v[i]=b2*v[i]+(1.-b2)*g[i]*g[i];
            w[i]-=lr*(m[i]/corr1)/((v[i]/corr2).sqrt()+1e-8);
            if !w[i].is_finite(){return Err("NONFINITE_LORA_WEIGHT".into());}
         }
         Ok(())
       }
       update(&mut self.a,&self.ga,&mut self.ma,&mut self.va,step,lr)?;
       update(&mut self.b,&self.gb,&mut self.mb,&mut self.vb,step,lr)?;
       Ok(())
    }
}

pub struct LayerCache {
    pub input:Vec<f32>,
    pub norm_att:Vec<f32>,
    pub attention:AttentionCache,
    pub after_attention:Vec<f32>,
    pub norm_mlp:Vec<f32>,
    pub wi_output:Vec<f32>,
    pub mlp_hidden:Vec<f32>,
}
pub fn layer_forward(model:&MmBertModel,layer:usize,mask:&[u32],
    qkv_lora:&Lora,wo_lora:&Lora,input:&[f32])->Result<(Vec<f32>,LayerCache),String>{
    let p=format!("encoder.layers.{layer}.");
    let norm_att=norm(input,weight(model,&format!("{p}attn_norm.weight"),&[H])?);
    let qbase=weight(model,&format!("{p}attn.Wqkv.weight"),&[3*H,H])?;
    let mut qkv=qkv_lora.forward(&norm_att,qbase);
    rope(&mut qkv,mask.len(),false);
    let attention=attention_forward(qkv,mask,layer)?;
    let wo_base=weight(model,&format!("{p}attn.Wo.weight"),&[H,H])?;
    let proj=wo_lora.forward(&attention.attn_out,wo_base);
    let mut after_attention=input.to_vec();
    for (x,y) in after_attention.iter_mut().zip(proj){*x+=y;}
    let norm_mlp=norm(&after_attention,weight(model,&format!("{p}mlp_norm.weight"),&[H])?);
    let wi=weight(model,&format!("{p}mlp.Wi.weight"),&[FF*2,H])?;
    let wi_output=linear(&norm_mlp,wi,H,FF*2);
    let mut mlp_hidden=vec![0f32;mask.len()*FF];
    for row in 0..mask.len(){
        for j in 0..FF{
            mlp_hidden[row*FF+j]=gelu(wi_output[row*FF*2+j])*
                               wi_output[row*FF*2+FF+j];
        }
    }
    let mlp_w=weight(model,&format!("{p}mlp.Wo.weight"),&[H,FF])?;
    let mlpout=linear(&mlp_hidden,mlp_w,FF,H);
    let mut output=after_attention.clone();
    for (x,y) in output.iter_mut().zip(mlpout){*x+=y;}
    Ok((output,LayerCache{input:input.to_vec(),norm_att,attention,
                          after_attention,norm_mlp,wi_output,mlp_hidden}))
}
pub fn layer_backward(model:&MmBertModel,layer:usize,mask:&[u32],
    cache:&LayerCache,qkv_lora:&mut Lora,wo_lora:&mut Lora,dy:&[f32])
    ->Result<Vec<f32>,String>{
    let p=format!("encoder.layers.{layer}.");
    let mlp_w=weight(model,&format!("{p}mlp.Wo.weight"),&[H,FF])?;
    let dmlp_hidden=linear_dx(dy,mlp_w,FF,H);
    let mut dwi=vec![0f32;mask.len()*FF*2];
    for row in 0..mask.len(){
        for j in 0..FF{
           let ix=row*FF*2+j;
           let x=cache.wi_output[ix];
           let gate=cache.wi_output[ix+FF];
           let grad=dmlp_hidden[row*FF+j];
           dwi[ix]=grad*gate*gelu_grad(x);
           dwi[ix+FF]=grad*gelu(x);
        }
    }
    let wi=weight(model,&format!("{p}mlp.Wi.weight"),&[FF*2,H])?;
    let dnorm_mlp=linear_dx(&dwi,wi,H,FF*2);
    let nw=weight(model,&format!("{p}mlp_norm.weight"),&[H])?;
    let dnorm_input=norm_backward(&cache.after_attention,nw,&dnorm_mlp);
    let mut dafter=dy.to_vec();
    for (x,y) in dafter.iter_mut().zip(dnorm_input){*x+=y;}
    let wo=weight(model,&format!("{p}attn.Wo.weight"),&[H,H])?;
    let dattn=wo_lora.backward(&cache.attention.attn_out,wo,&dafter);
    let dqkv=attention_backward(&cache.attention,mask,layer,&dattn)?;
    let qbase=weight(model,&format!("{p}attn.Wqkv.weight"),&[3*H,H])?;
    let dnorm_att=qkv_lora.backward(&cache.norm_att,qbase,&dqkv);
    let nw=weight(model,&format!("{p}attn_norm.weight"),&[H])?;
    let datt_input=norm_backward(&cache.input,nw,&dnorm_att);
    let mut dx=dafter;
    for (x,y) in dx.iter_mut().zip(datt_input){*x+=y;}
    Ok(dx)
}
pub fn loss_backward(model:&MmBertModel,hidden:&[f32],mask:&[u32],
    targets:&[usize;3])->Result<(f32,Vec<f32>),String>{
    let n=mask.len();
    if n==0||hidden.len()!=n*H{return Err("INVALID_FINAL_HIDDEN".into());}
    let count=mask.iter().filter(|&&x|x==1).count();
    if count==0{return Err("ALL_PADDED".into());}
    let final_weight=weight(model,"encoder.final_norm.weight",&[H])?;
    let normalized=norm(hidden,final_weight);
    let mut pooled=vec![0f32;H];
    for row in 0..n{
        if mask[row]==0{continue;}
        for j in 0..H{pooled[j]+=normalized[row*H+j];}
    }
    for v in &mut pooled{*v/=count as f32;}
    let mut dpool=vec![0f32;H];
    let mut total_loss=0f32;
    let heads=[
       ("heads.sunguard__verdict",3),
       ("heads.sunguard__threat",11),
       ("heads.sunguard__severity",5),
    ];
    for (h,(name,classes)) in heads.iter().enumerate(){
        let w=weight(model,&format!("{name}.weight"),&[*classes,H])?;
        let b=weight(model,&format!("{name}.bias"),&[*classes])?;
        let mut logits=linear(&pooled,w,H,*classes);
        for (z,bias) in logits.iter_mut().zip(b.iter()){*z+=*bias;}
        let m=logits.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        let mut probs=logits.iter().map(|x|(x-m).exp()).collect::<Vec<_>>();
        let sum=probs.iter().sum::<f32>();
        if sum<=0.||!sum.is_finite(){return Err("NONFINITE_LOGIT_SOFTMAX".into());}
        for x in &mut probs{*x/=sum;}
        let target=targets[h];
        if target>=*classes{return Err("INVALID_LOSS_TARGET".into());}
        total_loss-=probs[target].max(1e-30).ln();
        probs[target]-=1.;
        for c in 0..*classes{
            for j in 0..H{dpool[j]+=probs[c]*w[c*H+j];}
        }
    }
    let mut dnorm=vec![0f32;hidden.len()];
    for i in 0..n{
        if mask[i]==0{continue;}
        for j in 0..H{dnorm[i*H+j]=dpool[j]/count as f32;}
    }
    let grad=norm_backward(hidden,final_weight,&dnorm);
    if !total_loss.is_finite()||grad.iter().any(|x|!x.is_finite()){
        return Err("NONFINITE_LOSS_OR_GRAD".into());
    }
    Ok((total_loss,grad))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn dot(a:&[f32],b:&[f32])->f32{a.iter().zip(b).map(|(x,y)|x*y).sum()}
    #[test]
    fn gelu_derivative_finite_difference(){
        for x in [-2f32,-0.5,0.,0.4,1.,2.]{
            let e=0.001;
            let numeric=(gelu(x+e)-gelu(x-e))/(2.*e);
            assert!((gelu_grad(x)-numeric).abs()<2e-4,"{x} {}",gelu_grad(x)-numeric);
        }
    }
    #[test]
    fn lora_ab_gradient_finite_difference(){
        let mut seed=101u64;let mut l=Lora::new(4,3,&mut seed);
        for (i,v) in l.b.iter_mut().enumerate(){*v=(i as f32%4.0-1.3)*0.03;}
        let base=vec![0.07;4*3];
        let x=vec![0.1,0.2,-0.3,0.4,-0.5,0.6,0.8,0.9];
        let dy=vec![0.7,-0.4,0.1,-0.3,0.2,0.5];
        let _=l.backward(&x,&base,&dy);
        for which in 0..2{
            for j in (0..if which==0 {l.a.len()}else{l.b.len()}).step_by(7){
                let eps=1e-3;
                let before=if which==0 {l.a[j]} else {l.b[j]};
                if which==0 {l.a[j]=before+eps;}else{l.b[j]=before+eps;}
                let hi=dot(&l.forward(&x,&base),&dy);
                if which==0 {l.a[j]=before-eps;}else{l.b[j]=before-eps;}
                let lo=dot(&l.forward(&x,&base),&dy);
                if which==0 {l.a[j]=before;}else{l.b[j]=before;}
                let numeric=(hi-lo)/(2.*eps);
                let analytic=if which==0 {l.ga[j]}else{l.gb[j]};
                assert!((numeric-analytic).abs()<0.0015,
                       "which{which} j{j}: {numeric} != {analytic}");
            }
        }
    }
    #[test]
    fn norm_backward_numeric(){
        let x=(0..H).map(|i| (i as f32%39.)*0.04-0.3).collect::<Vec<_>>();
        let w=(0..H).map(|i|1.+(i as f32%7.)*0.02).collect::<Vec<_>>();
        let dy=(0..H).map(|i|i as f32*0.0004-0.03).collect::<Vec<_>>();
        let dx=norm_backward(&x,&w,&dy);
        for i in (0..H).step_by(57) {
            let mut temp=x.clone();let eps=0.003;
            temp[i]+=eps;let hi=dot(&norm(&temp,&w),&dy);
            temp[i]-=2.*eps;let lo=dot(&norm(&temp,&w),&dy);
            let numeric=(hi-lo)/(2.*eps);
            assert!((numeric-dx[i]).abs()<0.0007,"j{i} {numeric} vs {}",dx[i]);
        }
    }
}
