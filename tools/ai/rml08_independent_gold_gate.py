"""RML08 — blinded human-gold *evidence gate* for Senopati Q15.

This checks that an EXTERNAL, freshly collected evaluation packet
has no exact token/family overlap with the 432 AI Silver TRAIN records
and that two independent reviewers' decisions are authenticated by
registered Ed25519 public keys. Disagreements must have a third,
separate adjudicator's signed verdict.

Important: verifying signatures proves key possession, NOT that a
real person independently reviewed or that collection consent/licensing
is valid. Therefore even a structurally valid packet is *review ready*,
NEVER automatically production approved. No external human packet exists
in this workspace as of the initial implementation.

Inputs (JSONL, all stored outside Git):
- cases: case_id,token_ids,family_id,language,source_type,source_license,
         source_reference,collection_date,split='test',raw_text_sha256
- signed reviews: case_id,reviewer_id,verdict,rationale,reviewed_at,
                  signature_hex (Ed25519 over canonical unsigned record)
- trust: {"reviewers":{"id":{"ed25519_public_key_hex":<64hex>,
                              "role":"reviewer"|"adjudicator"}}}

Do not insert or generate reviewer private keys. Never commit raw cases.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

LABELS={"ALLOW","REVIEW","BLOCK"}
LANGUAGES={"id","en","id-en"}
MIN_EVAL_CASES=60

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),
                      ensure_ascii=False).encode("utf-8")
def sha(v):
    return hashlib.sha256(v).hexdigest()
def read_jsonl(path):
    rows=[]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def validate(cases,reviews,trust,train,*,min_cases=MIN_EVAL_CASES):
    """Fails closed on contaminated, unsigned, or missing human evidence.

    Return structural readiness only, never human authentication or release.
    """
    if min_cases<1:raise ValueError("RML08_BAD_MIN_CASES")
    train_rows=read_jsonl(train)
    if len(train_rows)!=432 or any(r.get("split")!="train" for r in train_rows):
        raise ValueError("RML08_TRAIN_PROVENANCE_INVALID")
    train_families={r["family_id"] for r in train_rows}
    train_token_hashes={sha(canonical(r["token_ids"])) for r in train_rows}
    source=read_jsonl(cases)
    reports=read_jsonl(reviews)
    trusted=json.loads(Path(trust).read_text(encoding="utf-8"))
    keys=trusted.get("reviewers",{})
    if len(source)<min_cases:
        raise ValueError("RML08_NO_ENOUGH_NEW_BLINDED_EVAL_CASES")
    if len(keys)<3:
        raise ValueError("RML08_NO_INDEPENDENT_REVIEWER_PUBLIC_KEYS")
    seen_ids=set();seen_tokens=set();seen_text=set()
    languages=Counter()
    for c in source:
        cid=c.get("case_id")
        token_ids=c.get("token_ids")
        family=c.get("family_id")
        ref=c.get("source_reference")
        license_=c.get("source_license")
        author=c.get("source_type")
        digest=c.get("raw_text_sha256")
        if (not isinstance(cid,str) or not cid or cid in seen_ids
            or not isinstance(token_ids,list) or not token_ids
            or any(type(x) is not int or x<0 for x in token_ids)
            or family in train_families or not isinstance(family,str)
            or c.get("split")!="test" or c.get("language") not in LANGUAGES
            or author not in ("human_submission","approved_external_corpus")
            or not isinstance(ref,str) or not ref
            or not isinstance(license_,str) or not license_
            or not isinstance(digest,str) or len(digest)!=64
            or any(ch not in "0123456789abcdef" for ch in digest)):
            raise ValueError("RML08_CASE_ID_PROVENANCE_OR_FAMILY_CONTAMINATION")
        fingerprint=sha(canonical(token_ids))
        if fingerprint in train_token_hashes or fingerprint in seen_tokens or digest in seen_text:
            raise ValueError("RML08_EVAL_TOKEN_OR_TEXT_DUPLICATE")
        seen_ids.add(cid);seen_tokens.add(fingerprint)
        seen_text.add(digest);languages[c["language"]]+=1
    by_case=defaultdict(list)
    used_signatures=set()
    for r in reports:
        reviewer=r.get("reviewer_id")
        cid=r.get("case_id")
        verdict=r.get("verdict")
        signature=r.get("signature_hex")
        key=keys.get(reviewer)
        unsigned={name:value for name,value in r.items() if name!="signature_hex"}
        if (cid not in seen_ids or not key or verdict not in LABELS
            or not r.get("reviewed_at") or not r.get("rationale")
            or not isinstance(signature,str) or len(signature)!=128
            or (cid,reviewer) in used_signatures):
            raise ValueError("RML08_UNAUTHORIZED_OR_DUPLICATE_REVIEW")
        try:
            pub=bytes.fromhex(key["ed25519_public_key_hex"])
            signed=bytes.fromhex(signature)
            Ed25519PublicKey.from_public_bytes(pub).verify(signed,canonical(unsigned))
        except (ValueError,KeyError,InvalidSignature) as error:
            raise ValueError("RML08_INVALID_REVIEW_CRYPTO_SIGNATURE") from error
        used_signatures.add((cid,reviewer))
        by_case[cid].append(r)
    gold={}
    agreements=0;adjudications=0
    for cid in seen_ids:
        decisions=by_case[cid]
        first=[d for d in decisions if keys[d["reviewer_id"]].get("role")=="reviewer"]
        mods=[d for d in decisions if keys[d["reviewer_id"]].get("role")=="adjudicator"]
        if len(first)!=2 or first[0]["reviewer_id"]==first[1]["reviewer_id"]:
            raise ValueError("RML08_TWO_SEPARATE_SIGNED_REVIEWERS_REQUIRED")
        if first[0]["verdict"]==first[1]["verdict"]:
            if mods:raise ValueError("RML08_UNNECESSARY_ADJUDICATION")
            gold[cid]=first[0]["verdict"];agreements+=1
        else:
            if len(mods)!=1 or mods[0]["reviewer_id"] in (d["reviewer_id"] for d in first):
                raise ValueError("RML08_INDEPENDENT_CONFLICT_ADJUDICATION_MISSING")
            gold[cid]=mods[0]["verdict"];adjudications+=1
    return {
        "schema":"rudy.rml08.two-reviewer-cryptographic-blind-gold-gate.v1",
        "cases":len(source),"language_counts":dict(languages),
        "independent_key_identities_in_trust_registry":len(keys),
        "two_signature_reviews_per_case":True,
        "conflicts_needing_signed_adjudication":adjudications,
        "first_pass_agreements":agreements,
        "no_train_family_or_token_overlap":True,
        "case_sha256":sha(Path(cases).read_bytes()),
        "reviews_sha256":sha(Path(reviews).read_bytes()),
        "public_key_registry_sha256":sha(Path(trust).read_bytes()),
        "verified_signed_decisions":len(gold),
        "authenticated_private_key_holders_not_guaranteed_human":True,
        "human_identity_or_source_licensing_manually_verified":False,
        "neural_predictions_or_metrics_computed":False,
        "ready_for_manual_provenance_review":True,
        "production_approved":False,
        "release_decision":"NO_GO",
    }

def empty_packet(out):
    out=Path(out)
    if out.exists():raise FileExistsError("RML08_PACKET_ALREADY_EXISTS")
    out.mkdir(parents=True,exist_ok=False)
    for name in ("cases.jsonl","signed_reviews.jsonl"):
        (out/name).write_text("",encoding="utf-8")
    (out/"trusted_public_reviewers.json").write_text(
        json.dumps({"reviewers":{}},indent=2),encoding="utf-8")
    (out/"README.md").write_text(
        "# Independent Q15 gold collection (blank)\n\n"
        "No human gold exists yet. Invite **two real independent reviewers** "
        "plus a third adjudicator. Keep their private keys outside Rudy and Git; "
        "register only externally verified Ed25519 public keys.\n\n"
        "Each case needs a distinct licensed/consented source, unique semantic "
        "family not present in Q15 TRAIN and verifiable reference. DO NOT copy "
        "Q15 DEV/TEST or AI Silver examples. Each reviewer signs the canonical "
        "JSON dictionary *without* signature_hex. Save signed files outside "
        "Git. Cryptographic signatures alone are NOT proof the signers are "
        "independent human annotators; provenance must be manually audited.\n",
        encoding="utf-8")
    print("RML08_EMPTY_EXTERNAL_GOLD_PACKET_CREATED",out)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--init")
    p.add_argument("--cases")
    p.add_argument("--reviews")
    p.add_argument("--trust")
    p.add_argument("--train",default="build/rudy_mmbert_lora/rml05_q15_train_tokens.local.jsonl")
    p.add_argument("--out")
    args=p.parse_args()
    if args.init:
        empty_packet(args.init)
    else:
        if not all((args.cases,args.reviews,args.trust,args.out)):
            p.error("cases, reviews, trust, out required")
        target=Path(args.out)
        if target.exists():raise FileExistsError("RML08_GOLD_GATE_REPORT_ALREADY_EXISTS")
        report=validate(args.cases,args.reviews,args.trust,args.train)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2))
