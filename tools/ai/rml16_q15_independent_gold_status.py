"""RML16 Q15 independent human-gold status report: no generated reviewers/gold."""
import hashlib,json
from pathlib import Path
from rml08_independent_gold_gate import validate
ROOT=Path(__file__).resolve().parents[2]
PACKET=ROOT/"build/rudy_mmbert_lora/rml08_external_human_gold_packet.local"
CASES=PACKET/"cases.jsonl"
REVIEWS=PACKET/"signed_reviews.jsonl"
TRUST=PACKET/"trusted_public_reviewers.json"
TRAIN=ROOT/"build/rudy_mmbert_lora/rml05_q15_train_tokens.local.jsonl"
OUT=ROOT/"docs/audits/2026-11-03-rudy-rml16-q15-independent-gold-gate-status.json"
if OUT.exists():raise FileExistsError("IMMUTABLE_Q15_GOLD_STATUS_ALREADY_EXISTS")
source=[json.loads(x) for x in CASES.read_text(encoding="utf8").splitlines() if x.strip()]
reviews=[json.loads(x) for x in REVIEWS.read_text(encoding="utf8").splitlines() if x.strip()]
trust=json.loads(TRUST.read_text(encoding="utf8"))
try:
    r=validate(CASES,REVIEWS,TRUST,TRAIN)
    error=None
except (ValueError,KeyError,FileNotFoundError) as exc:
    error=str(exc);r=None
status={
    "schema":"rudy.rml16.q15-independent-human-gold-status.v1",
    "external_case_count":len(source),
    "independent_signed_review_count":len(reviews),
    "reviewer_public_keys":len(trust.get("reviewers",{})),
    "minimum_external_case_count_required":60,
    "structural_gold_gate_passed":r is not None,
    "structural_gate_failure":error,
    "two_independent_real_human_reviewers_verified":False,
    "independent_adjudicator_verified":False,
    "provenance_licensing_consent_verified":False,
    "independent_blind_model_predictions_verified":False,
    "independent_safety_evaluation_complete":False,
    "q15_model_production_approved":False,
    "release_decision":"NO_GO",
    "note":"AI cannot claim human identity or independent annotation. Blank packet intentionally contains no invented labels."
}
OUT.parent.mkdir(exist_ok=True,parents=True)
with OUT.open("x",encoding="utf8") as f:json.dump(status,f,indent=2);f.write("\n")
print(json.dumps(status,indent=2))
