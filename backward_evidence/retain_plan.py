"""Preregister the closed-world conditions before scoring."""
from pathlib import Path
from hashlib import sha256
import json
import datetime
from probe import DEFAULT, REV
from retain_oracle import CATALOGUE
BASE=Path(__file__).resolve().parent
TOKENIZER=DEFAULT/'tokenizer.json'
FROZEN=BASE/'retain_frozen.json'

def fingerprint():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in
            [BASE/'retain_oracle.py',BASE/'retain_text.py',BASE/'retain_plan.py',TOKENIZER]}

def plan():
    return {
      "version":1,
      "sha256":fingerprint(),
      "tokenizer": ["Mapika/decider-0.8b",REV,"no special tokens, full input, verify all sign offsets"],
      "data":{"supported":[0,1,2],"out_of_grammar":[3],"n_per_schema":256,
              "catalogue":list(map(str,CATALOGUE)), "enumeration":"all 8-bit assignments, deterministic",
              "scope":"controlled binary only; decoder prior includes catalogue; one choice among two; no abstention"},
      "oracle":"Independent text renderer and world labels. Exhaustive closure of all compatible worlds over original position-value pairs, treating selection patterns as uninformative except sent values. No labels supplied to method.",
      "requests":{"sizes":[1,4,8,16],"mixed":"first k in catalogue", "repeat":"k copies of root verdict",
                  "single":"all 16 question types independently", "execution":"one immutable shared source per batch, logical requests, single CPU"},
      "certificates":["all varying signs","same-size first atom positions","single-axis changes only","actual path","per-question exact union","exact joint from full worlds","exact joint from per-expression path cubes","exact joint from tabulated truth bitsets"],
      "primary":["agreement on min atom count and every minimal certificate with exhaustive solver","independent answer uniqueness under all joint changes","per-branch and joint counts of candidate checks and bytes, ambiguity, fallback rate"],
      "secondary":["cold parse and tokenization","warm CPU timings of full-world scan, bitsets, path and symbolic methods, repeat medians only; no GPU","root verdict source and full trace ambiguity","blind content-only dropping all signs","dedup agreements","first counterexamples in generator order"],
      "acceptance":"No wrong or ambiguous proof allowed for symbolic, actual path, full signs, or packed baselines in supported catalogue. Reject all unsupported texts without certifying. Joint minimum from exhaustive and symbolic must agree. Report every violation and avoid extrapolation.",
      "channel":"One schema byte + one retained count byte + (one zero-based position byte and one 3-byte UTF-8 sign or 3-byte little-endian native tokenizer ID) per sign. Also report conditional binary bitmask/value code, full text bytes, all variables under shared grammar, and typed full-state code. Queries are common inputs, not encoded. No reread.",
      "timing":"Best-effort representative microbenchmark on schema 0, same fixed 32 dispersed observations, 5 interleaved rounds, median, common parsing excluded. Performance separate from operation counts.",
    }

if __name__=='__main__':
    doc=plan()
    doc['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    with FROZEN.open('x',encoding='utf8') as f: json.dump(doc,f,ensure_ascii=False,indent=2)
    print(sha256(FROZEN.read_bytes()).hexdigest())
