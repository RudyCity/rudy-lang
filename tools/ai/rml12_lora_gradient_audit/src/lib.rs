// Independent native-Rudy M4 autograd audit. No PyTorch dependency.
// Reuse source math.rs without modifying parallel development files.
#[path = "../../../../src/ai/native/mmbert_lora_train/src/math.rs"]
mod math;

#[cfg(test)]
mod extra {
    use super::math::{attention_forward, attention_backward, rope,H};
    fn loss(pre_rope:&[f32],mask:&[u32],layer:usize,dout:&[f32])->f32{
        let mut qkv=pre_rope.to_vec();
        rope(&mut qkv,mask.len(),false);
        let f=attention_forward(qkv,mask,layer);
        f.attn_out.iter().zip(dout).map(|(x,y)|x*y).sum::<f32>()
    }
    fn check(layer:usize,n:usize,masked:bool){
        let len=n*3*H;
        let input=(0..len).map(|i|((i*37%137) as f32-68.)*0.0009).collect::<Vec<_>>();
        let mut mask=vec![1u32;n];
        if masked{mask[n-1]=0;}
        let dout=(0..n*H).map(|i|((i*23%71) as f32-35.)*0.003).collect::<Vec<_>>();
        let mut rotated=input.clone();rope(&mut rotated,n,false);
        let cache=attention_forward(rotated,&mask,layer);
        let grad=attention_backward(&cache,&mask,layer,&dout);
        assert_eq!(grad.len(),input.len());
        assert!(grad.iter().all(|v|v.is_finite()));
        // Q, K, V for heads near both edges, for valid and padded rows.
        for row in 0..n.min(3){
          for kind in 0..3{
            for channel in [0usize, 31, 63, 160, 383] {
              let idx=row*3*H+kind*H+channel;
              let mut x=input.clone();
              let e=0.002;
              x[idx]+=e;
              let hi=loss(&x,&mask,layer,&dout);
              x[idx]-=2.0*e;
              let lo=loss(&x,&mask,layer,&dout);
              let numerical=(hi-lo)/(2.0*e);
              let analytic=grad[idx];
              let tol=0.0015 + 0.015*numerical.abs();
              assert!((analytic-numerical).abs()<tol,
                 "RML12_SDPA_BACKWARD_DIFF_FAILED layer={layer} n={n} kind={kind} index={idx} got={analytic} expected={numerical} tol={tol}");
            }
          }
        }
    }
    #[test]fn rml12_attention_qkv_grad_global_2(){check(18,2,false);}
    #[test]fn rml12_attention_qkv_grad_local_3_masked(){check(19,3,true);}
    #[test]fn rml12_attention_qkv_grad_global_8_masked(){check(21,8,true);}
    #[test]fn rml12_attention_qkv_grad_window_129_masked(){check(19,129,true);}
}
