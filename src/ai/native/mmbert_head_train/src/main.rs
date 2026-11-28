//! Experimental native mmBERT 22-layer text-to-head-only SGD proof.
//! This does NOT train the specified LoRA 73,728 params. Explicitly separate
//! from production readiness; Cika assets are read-only, 432 TRAIN-only.
//! Runs tokenizer/encoder/loss/AdamW without Python/Transformers runtime.
use rudy_mmbert_safetensors::MmBertModel;
use rudy_mmbert_tokenizer::MmBertTokenizer;
use serde_json::{json,Value};
use sha2::{Sha256,Digest};
use std::collections::HashSet;
use std::env;
use std::fs::{self,OpenOptions};
use std::io::{Read,Write};
use std::path::{Path,PathBuf};

const H:usize=384;
const MAX_ROWS:usize=432;
const HEADS:[&str;3]=[
    "heads.sunguard__verdict",
    "heads.sunguard__threat",
    "heads.sunguard__severity",
];
const CLASS_COUNT:[usize;3]=[3,11,5];
const LR:f32=1e-5;

fn sha(bytes:&[u8])->String{format!("{:x}",Sha256::digest(bytes))}
fn file_sha(path:&Path)->Result<String,String>{
    let mut d=Sha256::new();
    let mut reader=fs::File::open(path).map_err(|e|e.to_string())?;
    let mut buf=vec![0u8;1<<20];
    loop{
       let n=reader.read(&mut buf).map_err(|e|e.to_string())?;
       if n==0{break;}
       d.update(&buf[..n]);
    }
    Ok(format!("{:x}",d.finalize()))
}
struct Row{id:String, text:String, expected:Vec<u32>, label:[usize;3]}
fn load_train(file:&Path,manifest:&Path,model_sha:&str,token_sha:&str)
    ->Result<(Vec<Row>,String),String>{
    let receipt:Value=serde_json::from_slice(&fs::read(manifest).map_err(|e|e.to_string())?)
        .map_err(|e|e.to_string())?;
    let ds_sha=file_sha(file)?;
    if receipt["schema"]!="rudy.rml12.text-native-head-training-corpus.v1" ||
       receipt["dataset_sha256"]!=ds_sha || receipt["model_sha256"]!=model_sha ||
       receipt["tokenizer_sha256"]!=token_sha ||
       receipt["count"]!=432 || receipt["family_count"]!=36 ||
       receipt["dev_test_consumed"]!=false || receipt["independent_human_gold"]!=false ||
       receipt["ai_silver_training_only"]!=true {
       return Err("TRAIN_PROVENANCE_HASH_OR_SCHEMA_DRIFT".into());
    }
    let raw=fs::read_to_string(file).map_err(|e|e.to_string())?;
    if raw.len()>2*1024*1024{return Err("TRAIN_FILE_TOO_LARGE".into());}
    let mut rows=Vec::new();
    let mut ids=HashSet::new();
    let mut families=HashSet::new();
    for line in raw.lines(){
        let r:Value=serde_json::from_str(line).map_err(|e|e.to_string())?;
        if r["split"]!="train" || r["human_gold"]!=false ||
           r["label_source"]!="AI_SILVER" {return Err("TRAIN_ONLY_GUARD".into());}
        let id=r["id"].as_str().ok_or("MISSING_ROW_ID")?;
        if !ids.insert(id.to_owned()){return Err("DUPLICATE_ROW_ID".into());}
        families.insert(r["family_id"].as_str().ok_or("MISSING_FAMILY")?.to_owned());
        let text=r["text"].as_str().ok_or("MISSING_TEXT")?;
        if text.is_empty()||text.len()>256*1024{return Err("INVALID_TRAIN_TEXT".into());}
        let expected=r["expected_token_ids"].as_array().ok_or("TOKEN_ORACLE_ABSENT")?
            .iter().map(|x|x.as_u64()
              .and_then(|n|u32::try_from(n).ok())
              .ok_or("TOKEN_ORACLE_INVALID"))
            .collect::<Result<Vec<_>,_>>()?;
        let labels=r["targets"].as_array().ok_or("TARGETS_MISSING")?;
        if labels.len()!=3{return Err("BAD_LABEL_COUNT".into());}
        let mut label=[0usize;3];
        for i in 0..3{
           label[i]=labels[i].as_u64().ok_or("BAD_LABEL")? as usize;
           if label[i]>=CLASS_COUNT[i]{return Err("LABEL_OUT_OF_RANGE".into());}
        }
        rows.push(Row{id:id.to_owned(),text:text.to_owned(),expected,label});
    }
    if rows.len()!=MAX_ROWS||families.len()!=36{return Err("DATASET_432_36_REQUIRED".into());}
    Ok((rows,ds_sha))
}
struct AdamState{
    weight:Vec<f32>,m:Vec<f32>,v:Vec<f32>,
}
impl AdamState{
 fn new(count:usize)->Self{
    Self{weight:vec![0.;count],m:vec![0.;count],v:vec![0.;count]}
 }
 fn apply(&mut self,gradient:&[f32],step:u64)->Result<(),String>{
    if gradient.len()!=self.weight.len(){return Err("GRADIENT_SHAPE".into());}
    let beta1=0.9f32;let beta2=0.999f32;
    let denom1=1.-beta1.powf(step as f32);
    let denom2=1.-beta2.powf(step as f32);
    for i in 0..self.weight.len(){
        let g=gradient[i];
        if !g.is_finite(){return Err("NONFINITE_GRADIENT".into());}
        self.m[i]=beta1*self.m[i]+(1.-beta1)*g;
        self.v[i]=beta2*self.v[i]+(1.-beta2)*g*g;
        let mhat=self.m[i]/denom1;
        let vhat=self.v[i]/denom2;
        self.weight[i]-=LR*mhat/(vhat.sqrt()+1e-8);
        if !self.weight[i].is_finite(){return Err("NONFINITE_UPDATE".into());}
    }
    Ok(())
 }
 fn to_json(&self)->Value{json!({"w":self.weight,"m":self.m,"v":self.v})}
 fn from_json(v:&Value,count:usize)->Result<Self,String>{
    fn parse(v:&Value,key:&str,n:usize)->Result<Vec<f32>,String>{
        let data=v[key].as_array().ok_or("MISSING_ADAM_ARRAY")?;
        if data.len()!=n{return Err("ADAM_SHAPE_DRIFT".into());}
        data.iter().map(|x|{
            let f=x.as_f64().ok_or("ADAM_VALUE_BAD")? as f32;
            if !f.is_finite(){return Err("ADAM_VALUE_NONFINITE".into());}
            Ok(f)
        }).collect()
    }
    Ok(Self{weight:parse(v,"w",count)?,m:parse(v,"m",count)?,v:parse(v,"v",count)?})
 }
}
fn pooled(hidden:&[f32],n:usize)->Vec<f32>{
    let mut avg=vec![0f32;H];
    for row in hidden.chunks_exact(H){
        for i in 0..H {avg[i]+=row[i];}
    }
    for v in &mut avg{*v/=n as f32;}
    avg
}
fn train_step(heads:&mut [AdamState],model:&MmBertModel,pool:&[f32],
              labels:&[usize;3],step:u64)->Result<f32,String>{
    let mut total_loss=0f32;
    // Compute/validate ALL head grads before publishing optimizer update.
    let mut gradients=Vec::new();
    for (h,name) in HEADS.iter().enumerate(){
        let base=model.head_logits_f32(name,pool,&[1])?;
        let classes=CLASS_COUNT[h];
        if base.len()!=classes || heads[h].weight.len()!=classes*(H+1){
            return Err("HEAD_MODEL_SHAPE_INVALID".into());
        }
        let mut scores=base;
        for c in 0..classes{
            let off=c*(H+1);
            for j in 0..H {scores[c]+=heads[h].weight[off+j]*pool[j];}
            scores[c]+=heads[h].weight[off+H];
        }
        let max=scores.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        let mut prob=scores.iter().map(|v|(v-max).exp()).collect::<Vec<_>>();
        let norm=prob.iter().copied().sum::<f32>();
        if !norm.is_finite()||norm==0.{return Err("NONFINITE_SOFTMAX".into());}
        for p in &mut prob {*p/=norm;}
        let goal=labels[h];
        total_loss+=-(prob[goal].max(1e-30)).ln();
        prob[goal]-=1.;
        let mut grad=vec![0.;heads[h].weight.len()];
        for c in 0..classes {
            let off=c*(H+1);
            for j in 0..H {grad[off+j]=prob[c]*pool[j];}
            grad[off+H]=prob[c];
        }
        gradients.push(grad);
    }
    if !total_loss.is_finite(){return Err("NONFINITE_LOSS".into());}
    for (h,grad) in heads.iter_mut().zip(gradients) {
        h.apply(&grad,step)?;
    }
    Ok(total_loss)
}
fn save(state_path:&Path,step:usize,ds_sha:&str,model_sha:&str,token_sha:&str,
        heads:&[AdamState],total_loss:f64)->Result<String,String>{
    if state_path.exists(){return Err("CHECKPOINT_ALREADY_EXISTS".into());}
    let value=json!({
      "schema":"rudy.rml12.experimental-frozen-encoder-headonly-adamw.v1",
      "training_mode":"head_only_NOT_LORA",
      "production_approved":false,"human_gold":false,
      "train_rows":432,"step":step,"dataset_sha256":ds_sha,
      "model_sha256":model_sha,"tokenizer_sha256":token_sha,
      "adamw_lr":LR,"beta1":0.9,"beta2":0.999,"eps":1e-8,
      "sum_train_ce":total_loss,
      "head_names":HEADS,
      "heads":heads.iter().map(AdamState::to_json).collect::<Vec<_>>()
    });
    let bytes=serde_json::to_vec(&value).map_err(|e|e.to_string())?;
    let tmp=state_path.with_extension("pending");
    if tmp.exists(){return Err("STALE_PARTIAL_STATE_MUST_BE_REVIEWED".into());}
    let mut file=OpenOptions::new().write(true).create_new(true)
       .open(&tmp).map_err(|e|e.to_string())?;
    if let Err(e)=file.write_all(&bytes).and_then(|_|file.sync_all()){
      let _=fs::remove_file(&tmp);return Err(e.to_string());
    }
    drop(file);
    fs::rename(&tmp,state_path).map_err(|e|e.to_string())?;
    Ok(sha(&bytes))
}
fn execute()->Result<(),String>{
    let args:Vec<String>=env::args().collect();
    if args.len()!=9 {return Err(
      "usage: rudy-mmbert-native-head-train <tokenizer.json> <model.safetensors> <train.jsonl> <manifest.json> <output-state.json> <steps> <resume-or-dash> <source-hash-lock.json>".into());}
    let tokpath=PathBuf::from(&args[1]);let modelpath=PathBuf::from(&args[2]);
    let trainpath=PathBuf::from(&args[3]);let receiptpath=PathBuf::from(&args[4]);
    let outputpath=PathBuf::from(&args[5]);
    let step_count:usize=args[6].parse().map_err(|_|"invalid steps")?;
    if step_count==0 || step_count>432{return Err("STEPS_OUT_OF_RANGE".into());}
    let source:Value=serde_json::from_slice(&fs::read(&args[8]).map_err(|e|e.to_string())?)
       .map_err(|e|e.to_string())?;
    let tok_sha=source["tokenizer_sha256"].as_str().ok_or("TOKEN_SHA_MISSING")?;
    let model_sha=source["model_sha256"].as_str().ok_or("MODEL_SHA_MISSING")?;
    if file_sha(&tokpath)?!=tok_sha||file_sha(&modelpath)?!=model_sha{
       return Err("SOURCE_HASH_DRIFT".into());
    }
    let (rows,ds_sha)=load_train(&trainpath,&receiptpath,model_sha,tok_sha)?;
    let token=MmBertTokenizer::load(&tokpath,tok_sha)?;
    let model=MmBertModel::open(&modelpath,model_sha)?;
    let mut heads=CLASS_COUNT.iter().map(|c|AdamState::new(c*(H+1))).collect::<Vec<_>>();
    let mut cursor=0usize;
    let mut total_loss=0f64;
    if args[7]!="-"{
        let path=Path::new(&args[7]);
        let state:Value=serde_json::from_slice(&fs::read(path).map_err(|e|e.to_string())?)
          .map_err(|e|e.to_string())?;
        if state["schema"]!="rudy.rml12.experimental-frozen-encoder-headonly-adamw.v1" ||
           state["training_mode"]!="head_only_NOT_LORA" ||
           state["dataset_sha256"]!=ds_sha ||
           state["model_sha256"]!=model_sha ||state["tokenizer_sha256"]!=tok_sha ||
           state["train_rows"]!=432 || state["production_approved"]!=false{
           return Err("RESUME_STATE_PROVENANCE_INVALID".into());
        }
        cursor=state["step"].as_u64().ok_or("MISSING_STEP")? as usize;
        total_loss=state["sum_train_ce"].as_f64().ok_or("MISSING_LOSS")?;
        let items=state["heads"].as_array().ok_or("MISSING_HEAD_STATE")?;
        if items.len()!=3{return Err("RESUME_HEAD_COUNT_CHANGED".into());}
        for h in 0..3{
            heads[h]=AdamState::from_json(&items[h],CLASS_COUNT[h]*(H+1))?;
        }
    }
    if cursor+step_count>432{return Err("TRAIN_OVERFLOW".into());}
    for row in &rows[cursor..cursor+step_count] {
        let ids=token.encode(&row.text,None,true)?;
        if ids!=row.expected {return Err(format!("NATIVE_TRAIN_TOKEN_IDS_MISMATCH:{}",row.id));}
        if ids.is_empty()||ids.len()>96{return Err("NATIVE_MAX_LENGTH_DRIFT".into());}
        let mask=vec![1u32;ids.len()];
        let (hidden,_trace)=model.encoder_forward_f32(&ids,&mask)?;
        let avg=pooled(&hidden,ids.len());
        if avg.iter().any(|x|!x.is_finite()){return Err("NONFINITE_ENCODER".into());}
        let loss=train_step(&mut heads,&model,&avg,&row.label,(cursor+1) as u64)?;
        total_loss+=loss as f64;
        cursor+=1;
        if cursor%4==0 || cursor==432{
            println!("RML12_NATIVE_HEAD_TRAIN_PROGRESS rows={} loss={:.8}",cursor,loss);
        }
    }
    let state_sha=save(&outputpath,cursor,&ds_sha,model_sha,tok_sha,&heads,total_loss)?;
    println!("RML12_NATIVE_HEAD_TRAIN_PASS step={} loss_sum={:.9} state_sha256={} (NOT LORA, NOT PRODUCTION)",
             cursor,total_loss,state_sha);
    Ok(())
}
fn main(){if let Err(e)=execute(){eprintln!("RML12_NATIVE_HEAD_TRAIN_NO_GO:{e}");std::process::exit(2);}}
