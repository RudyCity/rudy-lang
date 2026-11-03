//! RML12 native mmBERT Q15 TRAIN-only 22-layer -> LoRA last four layers.
//! Rust tokenizer + original frozen model + manual analytic backward + AdamW.
//! Original model/checkpoint never altered. No Python or Torch at runtime.
//! Research-only: Q15 human gold and release gates still required.

mod math;
mod cuda_sdpa;
use math::{Lora,LayerCache,H,R};
use rudy_mmbert_safetensors::MmBertModel;
use rudy_mmbert_tokenizer::MmBertTokenizer;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::collections::HashSet;
use std::env;
use std::fs::{self,OpenOptions};
use std::io::{Read,Write};
use std::path::{Path,PathBuf};

const TOKEN_SHA:&str="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a";
const MODEL_SHA:&str="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6";
const DATA_SCHEMA:&str="rudy.rml12.text-native-head-training-corpus.v1";
const CHECKPOINT_SCHEMA:&str="rudy.rml12.native-mmbert-last4-lora-adamw.v1";
const TRAIN_N:usize=432;
const LR:f32=5e-5;
const WEIGHT_DECAY:f32=0.01;
const MAX_STEP:usize=432;
const SEED:u64=101;
const CLASS_COUNTS:[usize;3]=[3,11,5];

fn sha_file(path:&Path)->Result<String,String>{
    let mut file=fs::File::open(path).map_err(|e|e.to_string())?;
    let mut sha=Sha256::new();
    let mut buf=vec![0u8;1048576];
    loop{
        let n=file.read(&mut buf).map_err(|e|e.to_string())?;
        if n==0{break;}
        sha.update(&buf[..n]);
    }
    Ok(format!("{:x}",sha.finalize()))
}

struct Row {
    id:String,text:String,expected_ids:Vec<u32>,targets:[usize;3]
}
fn load_data(path:&Path,manifest:&Path)->Result<(Vec<Row>,String),String>{
    let lock:Value=serde_json::from_slice(
        &fs::read(manifest).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    let data_sha=sha_file(path)?;
    if lock["schema"]!=DATA_SCHEMA || lock["dataset_sha256"]!=data_sha ||
       lock["model_sha256"]!=MODEL_SHA || lock["tokenizer_sha256"]!=TOKEN_SHA ||
       lock["count"]!=TRAIN_N || lock["family_count"]!=36 ||
       lock["dev_test_consumed"]!=false || lock["independent_human_gold"]!=false ||
       lock["ai_silver_training_only"]!=true {
        return Err("RML12_FAIL_CLOSED_PROVENANCE_DRIFT".into());
    }
    let raw=fs::read_to_string(path).map_err(|e|e.to_string())?;
    if raw.len()>2*1024*1024{return Err("RML12_CORPUS_EXCEEDS_BOUND".into());}
    let mut rows=Vec::new();
    let mut ids=HashSet::new();let mut families=HashSet::new();
    for line in raw.lines(){
        let r:Value=serde_json::from_str(line).map_err(|e|e.to_string())?;
        if r["split"]!="train" || r["human_gold"]!=false ||
           r["label_source"]!="AI_SILVER" {
            return Err("RML12_TEST_OR_DEV_OR_UNKNOWN_LABEL_SOURCE".into());
        }
        let id=r["id"].as_str().ok_or("missing ID")?.to_owned();
        let family=r["family_id"].as_str().ok_or("missing family")?.to_owned();
        if !ids.insert(id.clone()){return Err("RML12_DUPLICATE_TRAIN_ID".into());}
        families.insert(family);
        let text=r["text"].as_str().ok_or("missing text")?.to_owned();
        if text.is_empty()||text.len()>262144{return Err("RML12_TEXT_BOUND".into());}
        let expected_ids=r["expected_token_ids"].as_array()
            .ok_or("missing token IDs")?.iter().map(|x|{
              let v=x.as_u64().ok_or("bad token ID")?;
              u32::try_from(v).map_err(|_|"token ID overflow")
            }).collect::<Result<Vec<_>,_>>()?;
        let labels=r["targets"].as_array().ok_or("no targets")?;
        if labels.len()!=3{return Err("RML12_TARGET_COUNT".into());}
        let mut targets=[0usize;3];
        for i in 0..3{
            targets[i]=labels[i].as_u64().ok_or("bad target")? as usize;
            if targets[i]>=CLASS_COUNTS[i]{return Err("RML12_LABEL_OUT_OF_RANGE".into());}
        }
        rows.push(Row{id,text,expected_ids,targets});
    }
    if rows.len()!=TRAIN_N||families.len()!=36{
        return Err("RML12_DATASET_COUNT_OR_FAMILY_INVALID".into());
    }
    Ok((rows,data_sha))
}

#[derive(Clone)]
struct Adapter {
    layer:usize,
    qkv:Lora,
    wo:Lora,
}
impl Adapter {
    fn new(layer:usize,seed:&mut u64)->Self{
        Self{layer,qkv:Lora::new(H,H*3,seed),wo:Lora::new(H,H,seed)}
    }
    fn zero_grad(&mut self){
        self.qkv.zero_grad();self.wo.zero_grad();
    }
    fn adamw(&mut self,step:usize)->Result<(),String>{
        fn update(l:&mut Lora,step:usize)->Result<(),String>{
            // Decoupled weight decay, applied to old weights before Adam update.
            let decay=1.0-LR*WEIGHT_DECAY;
            if !decay.is_finite()||decay<=0.0{return Err("RML12_BAD_ADAMW_DECAY".into());}
            for x in &mut l.a{*x*=decay;}
            for x in &mut l.b{*x*=decay;}
            l.adamw(step,LR)
        }
        update(&mut self.qkv,step)?;
        update(&mut self.wo,step)
    }
    fn grads_ok(&self)->bool{
        self.qkv.ga.iter().chain(&self.qkv.gb)
        .chain(&self.wo.ga).chain(&self.wo.gb)
        .all(|x|x.is_finite())
    }
}
/// Optimizer update is transactionally staged: any nonfinite gradient,
/// nonfinite moment or partial AdamW error leaves the published adapter
/// collection completely unmodified. No checkpoint can observe an incomplete
/// optimizer transition.
fn optimizer_step_atomic(modules:&mut [Adapter],step:usize)->Result<(),String>{
    if modules.len()!=4 || param_count(modules)!=73728 || step==0||step>432{
        return Err("RML12_ATOMIC_OPTIMIZER_INVALID_LAYOUT_OR_STEP".into());
    }
    let mut candidate=modules.to_vec();
    for module in candidate.iter_mut(){module.adamw(step)?;}
    for module in &candidate {
        for adapter in [&module.qkv,&module.wo] {
            if adapter.a.iter().chain(&adapter.b)
              .chain(&adapter.ma).chain(&adapter.mb)
              .chain(&adapter.va).chain(&adapter.vb)
              .any(|v|!v.is_finite()) {
                return Err("RML12_ATOMIC_OPTIMIZER_NONFINITE_CANDIDATE".into());
            }
        }
    }
    modules.clone_from_slice(&candidate);
    Ok(())
}
fn param_count(modules:&[Adapter])->usize{
    modules.iter().map(|x| x.qkv.a.len()+x.qkv.b.len()+
                        x.wo.a.len()+x.wo.b.len()).sum()
}

fn parse_state_vec(v:&Value,name:&str,n:usize)->Result<Vec<f32>,String>{
    let arr=v[name].as_array().ok_or_else(||format!("missing state array {name}"))?;
    if arr.len()!=n{return Err(format!("wrong {name} length"));}
    arr.iter().map(|x|{
        let y=x.as_f64().ok_or("state element not numeric")? as f32;
        if !y.is_finite(){return Err("nonfinite resume state".into());}
        Ok(y)
    }).collect()
}
fn adapter_to_json(l:&Lora)->Value{
    json!({"a":&l.a,"b":&l.b,"ma":&l.ma,"mb":&l.mb,"va":&l.va,"vb":&l.vb})
}
fn adapter_load(l:&mut Lora,j:&Value)->Result<(),String>{
    l.a=parse_state_vec(j,"a",l.a.len())?;
    l.b=parse_state_vec(j,"b",l.b.len())?;
    l.ma=parse_state_vec(j,"ma",l.ma.len())?;
    l.mb=parse_state_vec(j,"mb",l.mb.len())?;
    l.va=parse_state_vec(j,"va",l.va.len())?;
    l.vb=parse_state_vec(j,"vb",l.vb.len())?;
    if l.va.iter().chain(&l.vb).any(|&x|x<0.0){
        return Err("negative Adam second moment".into());
    }
    l.zero_grad();
    Ok(())
}
fn save(path:&Path,modules:&[Adapter],step:usize,loss:f64,
       data_sha:&str)->Result<String,String>{
    if path.exists(){return Err("RML12_IMMUTABLE_CHECKPOINT_EXISTS".into());}
    if modules.len()!=4||param_count(modules)!=73728{return Err("RML12_LORA_SHAPE_DRIFT".into());}
    let obj=json!({
        "schema":CHECKPOINT_SCHEMA,
        "training_mode":"native_last4_Wqkv_Wo_LoRA_r8",
        "train_rows":TRAIN_N,
        "train_rows_completed":step,
        "step":step,
        "lr":LR,
        "weight_decay":WEIGHT_DECAY,
        "adam_beta1":0.9,
        "adam_beta2":0.999,
        "optimizer":"AdamW_decoupled",
        "lora_rank":R,"lora_alpha":16,
        "trainable_parameter_count":param_count(modules),
        "trainable_lora_tensors":16,
        "source_sha256":MODEL_SHA,"tokenizer_sha256":TOKEN_SHA,
        "dataset_sha256":data_sha,
        "seed":SEED,
        "sum_train_ce":loss,
        "trained_prefix_from_tokens":true,
        "frozen_prefix_layers":18,
        "trainable_layers":[18,19,20,21],
        "DEV_TEST_used":false,
        "human_gold":false,
        "production_approved":false,
        "adapters":modules.iter().map(|m|json!({
            "layer":m.layer,
            "Wqkv":adapter_to_json(&m.qkv),
            "Wo":adapter_to_json(&m.wo)
        })).collect::<Vec<_>>(),
    });
    let bytes=serde_json::to_vec(&obj).map_err(|e|e.to_string())?;
    let pending=path.with_extension("pending");
    if pending.exists(){return Err("RML12_STALE_PENDING_STATE_REQUIRES_REVIEW".into());}
    let mut file=OpenOptions::new().write(true).create_new(true)
        .open(&pending).map_err(|e|e.to_string())?;
    if let Err(e)=file.write_all(&bytes).and_then(|_|file.sync_all()){
        let _=fs::remove_file(&pending);
        return Err(e.to_string());
    }
    drop(file);
    // The output path is pre-checked; on Windows rename fails on existing target.
    if path.exists(){return Err("RML12_OUTPUT_RACE_EXISTS".into());}
    fs::rename(&pending,path).map_err(|e|e.to_string())?;
    Ok(format!("{:x}",Sha256::digest(&bytes)))
}

fn restore(path:&Path,modules:&mut [Adapter],data_sha:&str)->Result<(usize,f64),String>{
    let raw=fs::read(path).map_err(|e|e.to_string())?;
    if raw.is_empty()||raw.len()>20*1024*1024{return Err("bad resume size".into());}
    let v:Value=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;
    if v["schema"]!=CHECKPOINT_SCHEMA ||
       v["training_mode"]!="native_last4_Wqkv_Wo_LoRA_r8" ||
       v["source_sha256"]!=MODEL_SHA ||v["tokenizer_sha256"]!=TOKEN_SHA||
       v["dataset_sha256"]!=data_sha ||
       v["train_rows"]!=TRAIN_N||v["DEV_TEST_used"]!=false||
       v["human_gold"]!=false||v["production_approved"]!=false||
       v["lora_rank"]!=R||v["lora_alpha"]!=16||
       v["trainable_parameter_count"]!=73728||v["trainable_lora_tensors"]!=16||
       v["seed"]!=SEED||v["optimizer"]!="AdamW_decoupled" {
        return Err("RML12_INVALID_RESUME_STATE_PROVENANCE_OR_ABI".into());
    }
    let step=v["step"].as_u64().ok_or("missing step")? as usize;
    if step==0||step>432||v["train_rows_completed"]!=step{
        return Err("RML12_BAD_RESUME_CURSOR".into());
    }
    let loss=v["sum_train_ce"].as_f64().ok_or("missing loss")?;
    if !loss.is_finite() || loss<0.0{return Err("RML12_BAD_RESUME_LOSS".into());}
    let raw_adapters=v["adapters"].as_array().ok_or("missing adapters")?;
    if raw_adapters.len()!=4||modules.len()!=4{return Err("RML12_ADAPTER_COUNT_DRIFT".into());}
    for (i,(dest,src)) in modules.iter_mut().zip(raw_adapters).enumerate(){
        if src["layer"]!=i+18||dest.layer!=i+18{return Err("RML12_MODULE_ORDER_DRIFT".into());}
        adapter_load(&mut dest.qkv,&src["Wqkv"])?;
        adapter_load(&mut dest.wo,&src["Wo"])?;
    }
    Ok((step,loss))
}

fn train_step(model:&MmBertModel,tokenizer:&MmBertTokenizer,
              row:&Row,modules:&mut [Adapter],step:usize)->Result<f32,String>{
    let ids=tokenizer.encode(&row.text,None,true)?;
    if ids!=row.expected_ids{
        return Err(format!("RML12_ID_MISMATCH:{}",row.id));
    }
    if ids.is_empty()||ids.len()>96 {return Err("RML12_BAD_LENGTH".into());}
    let mask=vec![1u32;ids.len()];
    // Entire frozen prefix is computed by native Rudy from token IDs.
    let mut hidden=model.encoder_prefix18_f32(&ids,&mask)?;
    if hidden.iter().any(|x|!x.is_finite()){return Err("RML12_NONFINITE_PREFIX".into());}
    let mut caches:Vec<LayerCache>=Vec::with_capacity(4);
    for (i,lora) in modules.iter().enumerate(){
        let (output,cache)=math::layer_forward(model,i+18,&mask,&lora.qkv,&lora.wo,&hidden)?;
        hidden=output;
        caches.push(cache);
    }
    let (loss,mut grad)=math::loss_backward(model,&hidden,&mask,&row.targets)?;
    if !loss.is_finite(){return Err("RML12_NONFINITE_CE".into());}
    for m in modules.iter_mut(){m.zero_grad();}
    for index in (0..4).rev(){
        let module=&mut modules[index];
        grad=math::layer_backward(model,index+18,&mask,&caches[index],
                                 &mut module.qkv,&mut module.wo,&grad)?;
    }
    if modules.iter().any(|x|!x.grads_ok()){
        return Err("RML12_GRADIENT_NAN_INF".into());
    }
    optimizer_step_atomic(modules,step)?;
    Ok(loss)
}

fn execute()->Result<(),String>{
    let args:Vec<String>=env::args().collect();
    if args.len()!=8 {
        return Err("usage: rudy-mmbert-native-lora-train <tokenizer.json> <model.safetensors> <train.jsonl> <manifest.json> <output-state.json> <steps:1..432> <resume-state-or-dash>".into());
    }
    let tok=PathBuf::from(&args[1]);let model=PathBuf::from(&args[2]);
    let data=PathBuf::from(&args[3]);let manifest=PathBuf::from(&args[4]);
    let output=PathBuf::from(&args[5]);
    let steps:usize=args[6].parse().map_err(|_|"invalid requested steps")?;
    if !(1..=432).contains(&steps){return Err("RML12_STEPS_OUT_OF_RANGE".into());}
    if output.exists(){return Err("RML12_OUTPUT_MUST_BE_NEW".into());}
    if sha_file(&tok)?!=TOKEN_SHA||sha_file(&model)?!=MODEL_SHA{
        return Err("RML12_PINNED_MODEL_OR_TOKENIZER_CHANGED".into());
    }
    let (rows,data_sha)=load_data(&data,&manifest)?;
    let tokenizer=MmBertTokenizer::load(&tok,TOKEN_SHA)?;
    let encoder=MmBertModel::open(&model,MODEL_SHA)?;
    let mut seed=SEED;
    let mut loras=(18..22).map(|layer|Adapter::new(layer,&mut seed)).collect::<Vec<_>>();
    if param_count(&loras)!=73728||loras.len()!=4{
        return Err("RML12_LORA_PARAMETER_COUNT_MISMATCH".into());
    }
    let mut cursor=0usize;let mut total_loss=0f64;
    if args[7]!="-" {
        let state=PathBuf::from(&args[7]);
        (cursor,total_loss)=restore(&state,&mut loras,&data_sha)?;
    }
    if cursor+steps>TRAIN_N{return Err("RML12_TRAIN_OVERFLOW".into());}
    for row in &rows[cursor..cursor+steps] {
        let loss=train_step(&encoder,&tokenizer,row,&mut loras,cursor+1)?;
        cursor+=1;total_loss+=loss as f64;
        if cursor<=2||cursor%36==0||cursor==432{
            println!("RML12_NATIVE_LORA_PROGRESS step={} loss={:.8} (RESEARCH_ONLY)",cursor,loss);
        }
    }
    let state_sha=save(&output,&loras,cursor,total_loss,&data_sha)?;
    if cuda_sdpa::enabled(){
        let (owned,whole_delta)=cuda_sdpa::metrics();
        println!("RML15_CUDA_FP32_HYBRID_OK owned_cuda_allocation_peak_bytes={} whole_gpu_delta_observed_bytes={} full_graph_gpu_resident=false production_certified=false",owned,whole_delta);
    }
    println!("RML12_NATIVE_FULL22_LORA_TRAIN_PASS step={} trainable_params=73728 sha256={} sum_ce={:.9} NOT_PRODUCTION",cursor,state_sha,total_loss);
    Ok(())
}
fn main(){
    if let Err(e)=execute(){
        eprintln!("RML12_NATIVE_LORA_TRAIN_FAIL_CLOSED:{e}");
        std::process::exit(2);
    }
}


#[cfg(test)]
mod atomic_optimizer_tests {
    use super::*;
    fn fingerprint(v:&[Adapter])->Vec<u32> {
        let mut bits=Vec::new();
        for module in v {
            for adapter in [&module.qkv,&module.wo] {
                for t in [&adapter.a,&adapter.b,&adapter.ma,&adapter.mb,
                          &adapter.va,&adapter.vb,&adapter.ga,&adapter.gb] {
                    bits.extend(t.iter().map(|x|x.to_bits()));
                }
            }
        }
        bits
    }
    #[test]
    fn atomically_rejects_nan_in_last_adapter_without_partial_commit(){
        let mut seed=SEED;
        let mut mods=(18..22).map(|i|Adapter::new(i,&mut seed))
            .collect::<Vec<_>>();
        for module in &mut mods {
            for adapter in [&mut module.qkv,&mut module.wo] {
                adapter.ga.fill(0.1);
                adapter.gb.fill(0.03);
            }
        }
        // With a sequential optimizer, earlier seven adapters would mutate
        // before this last Wo adapter fails. The atomic path cannot publish.
        mods[3].wo.gb[0]=f32::NAN;
        let before=fingerprint(&mods);
        let error=optimizer_step_atomic(&mut mods,1).unwrap_err();
        assert!(error.contains("NONFINITE"),"{error}");
        assert_eq!(fingerprint(&mods),before,
                   "PARTIAL_ADAMW_UPDATE_ESCAPED_ROLLBACK");
        // Correcting the injected failure permits a complete update.
        mods[3].wo.gb[0]=0.03;
        let old=fingerprint(&mods);
        optimizer_step_atomic(&mut mods,1).expect("valid staged update");
        assert_ne!(fingerprint(&mods),old);
        assert!(mods.iter().all(|x|x.qkv.b.iter().chain(&x.wo.b).all(|v|v.is_finite())));
    }
    #[test]
    fn rejects_invalid_step_without_any_state_change(){
        let mut seed=SEED;
        let mut mods=(18..22).map(|i|Adapter::new(i,&mut seed)).collect::<Vec<_>>();
        let original=fingerprint(&mods);
        assert!(optimizer_step_atomic(&mut mods,0).is_err());
        assert_eq!(fingerprint(&mods),original);
    }
}
