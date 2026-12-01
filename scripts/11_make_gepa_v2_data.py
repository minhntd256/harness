"""Build data/tau2_airline_v2.json for GEPA from data/tau2_airline.json, which train_ratio then splits.

The first 15 train tasks are for reflection, and the next 15 train tasks are for validation. Each val task appears
K times under ids "<id>_r<k>", so the val score averages K rollouts per task (the eval cache is keyed on the whole
example, so the copies are run separately). Test tasks are not used.
Use the output with max_examples = 15 + 15*K and train_ratio = 15/(15+15*K) (+0.001 against rounding).

Usage: python 11_make_gepa_v2_data.py <data/tau2_airline.json> <out json> [K=2]
"""
import json
import sys

src, out = sys.argv[1], sys.argv[2]
k = int(sys.argv[3]) if len(sys.argv) > 3 else 2
train = [e for e in json.load(open(src)) if e["split"] == "train"]
assert len(train) >= 30, len(train)
refl, val = train[:15], train[15:30]
data = refl + [dict(e, id=f"{e['id']}_r{r}") for r in range(k) for e in val]
json.dump(data, open(out, "w"), indent=1)
print(f"{out}: {len(data)} examples = 15 reflection + 15 val x {k}; "
      f"use --max_examples {len(data)} --train_ratio {15 / len(data) + 0.001:.4f}")
