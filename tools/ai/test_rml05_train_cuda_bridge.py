"""Rudy Q15 full four-LoRA-layer real-label CUDA pilot regressions.

This test represents ENGINEERING training, not a blind model benchmark.
Q15-X/AA train-only source: 432 rows, 36 families, 0 prior DEV/TEST.
Four actual samples feed last-four-layer native LoRA with variable sequence
lengths, 3 SunGuard classification heads, and real AI-silver labels.
Run Rudy CPU and GPU; assert exact adapter agreement and fail on fallback.
"""
from __future__ import annotations
import json,re,subprocess,sys,unittest
from pathlib import Path
import torch
from safetensors.torch import load_file
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

ROOT=Path(__file__).resolve().parents[2]
B=ROOT/"build/rudy_mmbert_lora"
RUDY=ROOT/"build/Release/rudy.exe"
TRAIN=B/"rml05_q15_432_frozen_train_tokens.local.json"
PILOT=B/"rml05_real_q15_pilot.local.safetensors"
CPU=ROOT/"tools/ai/rml05_native_4case_supervised_pilot.rdy"
GPU=ROOT/"tools/ai/rml07_native_fourlayer_cuda_pilot.rdy"
CPU_ADAPTER=B/"rml05_q15_real_supervised_pilot.local.safetensors"
GPU_ADAPTER=B/"rml07_q15_cuda_supervised_pilot.local.safetensors"
PEFT=B/"rml05_genuine_label_peft_package/rml03_peft_oracle.local.json"
SOURCE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
TOKENIZER=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json")

class ActualQ15TrainPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path in (TRAIN,PILOT,CPU,GPU,RUDY,CPU_ADAPTER,GPU_ADAPTER,PEFT):
            if not path.is_file():raise FileNotFoundError(path)
        cls.data=json.loads(TRAIN.read_text(encoding="utf-8"))
        cls.fixture=json.loads(PILOT.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
        cls.peft=json.loads(PEFT.read_text(encoding="utf-8"))

    def test_real_432_train_only_and_tokenizer_pinned(self):
        d=self.data
        self.assertEqual(d["rows"],432)
        self.assertEqual(d["family_count"],36)
        self.assertEqual(len(d["data"]),432)
        self.assertEqual(d["dev_rows"],0)
        self.assertEqual(d["test_rows"],0)
        self.assertEqual(d["human_gold_rows"],0)
        self.assertTrue(all(x["split"]=="train" and not x["human_gold"] for x in d["data"]))
        self.assertEqual(len({x["row_id"] for x in d["data"]}),432)
        self.assertEqual(len({x["family_id"] for x in d["data"]}),36)
        self.assertEqual(d["tokenizer_json_sha256"],checksum(TOKENIZER))
        self.assertEqual(d["model_parent_sha256"],CHECKPOINT_SHA)
        self.assertEqual(checksum(SOURCE),CHECKPOINT_SHA)
        self.assertEqual(d["min_token_length"],9)
        self.assertEqual(d["max_token_length"],50)
        self.assertEqual(len(d["language_kind_counts"]),12)
        self.assertEqual(set(d["language_kind_counts"].values()),{36})

    def test_model_input_provenance_and_variable_lengths(self):
        m=self.fixture
        self.assertEqual(m["fixture_sha256"],checksum(PILOT))
        self.assertEqual(m["frozen_train_tokens_sha256"],checksum(TRAIN))
        self.assertEqual(m["tokenizer_sha256"],self.data["tokenizer_json_sha256"])
        self.assertEqual(m["pilot_train_rows"],4)
        self.assertEqual([x["index"] for x in m["pilot"]],[0,5,10,11])
        self.assertEqual([x["length"] for x in m["pilot"]],[15,12,28,28])
        self.assertEqual({x["kind"] for x in m["pilot"]},
                         {"info","direct","quote","forward"})
        self.assertEqual({x["language"] for x in m["pilot"]},
                         {"id","en","id-en"})
        self.assertEqual(m["dev_rows_used"],0)
        self.assertEqual(m["test_rows_used"],0)
        self.assertTrue(m["actual_labels"])
        self.assertFalse(m["human_gold"])
        self.assertFalse(m["pytorch_training"])
        self.assertFalse(m["production_approved"])

    def _run(self,script,expected):
        proc=subprocess.run([str(RUDY),str(script)],cwd=str(ROOT),
             capture_output=True,text=True,timeout=105)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn(expected,proc.stdout)
        return proc.stdout

    def test_native_cpu_actual_3_head_labels_train_and_decrease(self):
        out=self._run(CPU,"RML05_NATIVE_Q15_REAL_LABELS_FOUR_EXAMPLES_PASS")
        first=re.search(r"RML05_PILOT_INITIAL_SUPERVISED_CE\s+([\d.eE+-]+)",out)
        last=re.search(r"RML05_PILOT_FINAL_SUPERVISED_CE\s+([\d.eE+-]+)",out)
        self.assertIsNotNone(first);self.assertIsNotNone(last)
        self.assertGreater(float(first.group(1)),float(last.group(1)))
        self.assertEqual(len(re.findall(r"RML05_TRAIN_CE_BEFORE_UPDATE",out)),4)
        self.assertEqual(len(re.findall(r"RML05_ORIGINAL_Q15_VERDICT_PARITY_MSE",out)),4)
        self.assertLess(float(first.group(1))-float(last.group(1)),.1)

    def test_cuda_real_four_layer_train_stays_gpu_resident(self):
        out=self._run(GPU,"RML07_FOUR_REAL_LORA_CUDA_SUPERVISED_PASS")
        self.assertIn("NVIDIA GeForce RTX 3070 Ti",out)
        before=re.search(r"RML07_MEMORY_BEFORE_TRAIN\s+(\d+)",out)
        after=re.search(r"RML07_MEMORY_AFTER_TRAIN\s+(\d+)",out)
        self.assertIsNotNone(before);self.assertIsNotNone(after)
        self.assertGreater(int(before.group(1)),0)
        self.assertGreater(int(after.group(1)),int(before.group(1)))
        self.assertLess(int(after.group(1)),8*1024**3)
        self.assertIn("RML05_NATIVE_Q15_REAL_LABELS_FOUR_EXAMPLES_PASS",out)

    def test_cpu_cuda_exact_adapter_and_peft_reader(self):
        self.assertEqual(checksum(CPU_ADAPTER),checksum(GPU_ADAPTER))
        a=load_file(str(CPU_ADAPTER));b=load_file(str(GPU_ADAPTER))
        self.assertEqual(set(a),set(b))
        self.assertEqual(len(a),16)
        self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
        for n in range(18,22):
            for name in ("Wqkv","Wo"):
                prefix=f"base_model.model.layers.{n}.attn.{name}"
                self.assertGreater(int(torch.count_nonzero(a[prefix+".lora_B.weight"])),0)
        self.assertEqual(self.peft["peft_adapter_sha256"],checksum(CPU_ADAPTER))
        self.assertTrue(self.peft["peft_loaded_all_tensors_exactly"])
        self.assertTrue(self.peft["peft_forward_all_8_target_modules_effective"])
        self.assertEqual(self.peft["peft_forward_max_delta_vs_manual"],0)
        self.assertFalse(self.peft["neural_full_22_layer_rudy_train_complete"])
if __name__=="__main__":unittest.main()
