import json, math
from itertools import combinations
P = "/home/th/.gemini/antigravity/brain/2e27a44e-579d-4918-8e33-68f6a7ebeada/scratch/tb_pr11_pr15.json"
d = json.load(open(P))
import yaml
probes = {p["id"]: p for p in yaml.safe_load(open("/home/th/src/polyglot/configs/tiebreaker_probes.yaml"))["probes"]} if True else {}
cks = d["checkpoints"]
for c in cks:
    s = c["summary"]
    print(f"{c['short_label']:55s} overall={s['overall_pct']:.1f} reas={s['reasoning_pct']:.1f} rare={s['oov_pct']:.1f} wins={s['wins']} part={s['partials']} traps={s['traps']}")
print()
# no-rule-hit zero-credit counts
for c in cks:
    nr = [k for k, g in c["grades"].items() if g["credit"] == 0.0 and not any(b[0] == "warn" for b in g["badges"])]
    print(c["short_label"], "zero-credit w/o any warn badge:", len(nr))
print()
# Discordant probes PR-15 vs PR-11@150k with hyps
a = next(c for c in cks if c["short_label"].endswith("step_150000"))
b = next(c for c in cks if "v4_unvitrified" in c["short_label"])
print("=== Discordant probes PR-11@150k (A) vs PR-15@149k (B) ===")
for k in a["grades"]:
    ga, gb = a["grades"][k], b["grades"][k]
    if ga["credit"] != gb["credit"]:
        tier = probes.get(k, {}).get("coverage_tier", "?")
        print(f"[{k}] tier={tier} A={ga['credit']} B={gb['credit']}")
        print("   A:", ga["hyp"][:200], "|", [x[1] for x in ga["badges"]])
        print("   B:", gb["hyp"][:200], "|", [x[1] for x in gb["badges"]])
print()
print("=== Zero-credit, no-warn hyps for PR-15 & PR-11@150k (regex false-negative candidates) ===")
for c in (a, b):
    for k, g in c["grades"].items():
        if g["credit"] == 0.0 and not any(x[0] == "warn" for x in g["badges"]):
            pr = probes.get(k, {})
            print(f"{c['short_label'][:30]} [{k}] SRC: {pr.get('src', '')[:140]}")
            print(f"      HYP: {g['hyp'][:220]}")
