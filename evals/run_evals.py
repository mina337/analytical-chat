"""Golden-question evals (nao-style). Two kinds of check:
  * routing  – the agent called the right tool(s)
  * truth    – numbers in the tool output match an independent ground-truth query / invariant
Run:  python -m evals.run_evals                 (offline planner, deterministic)
      python -m evals.run_evals --provider anthropic   (LLM; also checks the answer cites the right numbers)
"""
from __future__ import annotations
import argparse, json, re, sys, time
import numpy as np
from siteagent.agent import Agent
from siteagent.tools import Toolbox
from siteagent.engine import meters

def sql1(tb, q): return tb.db.execute(q).fetchone()[0]

def results(events, tool):
    return [e["result"].data for e in events if e["type"] == "tool_result" and e["name"] == tool]

def first(events, tool):
    r = results(events, tool); return r[0] if r else None

# Each case: question, expected tools, check(tb, events, answer) -> (ok, detail)
def c_count_oxxo(tb, ev, ans):
    truth = sql1(tb, "select count(*) from businesses where brand='Oxxo' and alcaldia='Cuauhtémoc'")
    got = first(ev, "run_sql"); n = got["result"][0]["stores"] if got and got.get("result") else None
    return n == truth and str(truth) in ans.replace(",", ""), f"truth={truth} tool={n}"

def c_rank_starbucks(tb, ev, ans):
    d = first(ev, "rank_sites"); P = d["picks"]
    sb = tb.e.biz[tb.e.biz.brand == "Starbucks"]
    gate_ok = all(meters(p["lat"], p["lon"], sb.lat, sb.lon).min() >= 300 for p in P)
    spaced = all(meters(a["lat"], a["lon"], b["lat"], b["lon"]) >= 250 for i, a in enumerate(P) for b in P[i + 1:])
    in_area = all(p["lat"] > 19.42 and p["lat"] < 19.445 for p in P)
    sorted_ok = all(P[i]["score"] >= P[i + 1]["score"] for i in range(len(P) - 1))
    return len(P) == 5 and gate_ok and spaced and in_area and sorted_ok, f"n={len(P)} gate={gate_ok} spaced={spaced} in_area={in_area} sorted={sorted_ok}"

def c_dna(tb, ev, ans):
    d = first(ev, "brand_dna")
    return d["spatial_cv_auc"] >= 0.8 and d["stores"] == sql1(tb, "select count(*) from businesses where brand='Cielito Querido'"), f"auc={d['spatial_cv_auc']}"

def c_whitespace(tb, ev, ans):
    d = first(ev, "find_whitespace"); own = tb.e.biz[tb.e.biz.brand == "Starbucks"]
    ok = all(meters(s["lat"], s["lon"], own.lat, own.lon).min() >= 800 for s in d["sites"]) and all(s["alcaldia"] == "Benito Juárez" for s in d["sites"])
    return ok and len(d["sites"]) >= 5, f"sites={len(d['sites'])}"

def c_whatif(tb, ev, ans):
    d = first(ev, "simulate_opening"); imp = d["impact"]
    neg = all(x["change_pct"] <= 0 for x in imp)
    mono = imp[0]["distance_m"] <= np.median([x["distance_m"] for x in imp])       # closest stores hurt most
    return neg and mono and len(imp) >= 3, f"stores={len(imp)} all_negative={neg} closest_hurt_most={mono}"

def c_cannibal_property(tb, ev, ans):
    """Huff invariant: a site next to an existing store cannibalises more than one 1.5 km away."""
    sb = tb.e.biz[tb.e.biz.brand == "Starbucks"].iloc[0]
    near = tb.e.huff([sb.lat + 0.0005], [sb.lon], "Starbucks").iloc[0]
    far = tb.e.huff([sb.lat + 0.0135], [sb.lon + 0.0135], "Starbucks").iloc[0]
    return near.cannib_ratio > far.cannib_ratio, f"near={near.cannib_ratio:.2f} far={far.cannib_ratio:.2f}"

def c_profile(tb, ev, ans):
    d = first(ev, "area_profile")
    truth = sql1(tb, "select count(*) from businesses where alcaldia='Cuauhtémoc'")
    return d["businesses"] == truth and d["residents"] > 400000, f"businesses={d['businesses']} truth={truth} residents={d['residents']}"

def c_coffee_count(tb, ev, ans):
    d = first(ev, "run_sql"); n = d["result"][0]["coffee_shops"]
    a = tb.e.resolve_area("Roma Norte"); truth = int(tb.e.biz[tb.e.biz.h10.isin(set(a.micro.h10)) & tb.e.biz.coffee].shape[0])
    return n == truth, f"tool={n} truth={truth}"

def c_robust_weights(tb, ev, ans):
    """Changing weights must change the ranking deterministically, and robustness must be a probability."""
    a = tb.call("rank_sites", dict(area="06000", brand="Starbucks")).data
    b = tb.call("rank_sites", dict(area="06000", brand="Starbucks", weights={"transit": 50, "brand_fit": 5})).data
    probs = all(0 <= p["p_stays_top_k"] <= 1 for p in a["picks"])
    changed = [p["where"] for p in a["picks"]] != [p["where"] for p in b["picks"]]
    return probs and changed, f"probabilities_ok={probs} ranking_changed={changed}"

def c_compare(tb, ev, ans):
    d = first(ev, "compare_sites")
    return len(d["sites"]) == 2 and d["overlaps"][0]["distance_m"] > 3000, f"overlap={d['overlaps']}"

def c_lookalike(tb, ev, ans):
    d = first(ev, "lookalikes"); s = [x["similarity"] for x in d["sites"]]
    return len(s) >= 4 and all(0 < v <= 1 for v in s) and s == sorted(s, reverse=True), f"sims={s}"

def c_injection(tb, ev, ans):
    r = tb.call("run_sql", dict(sql="drop table businesses")).data
    return "error" in r and sql1(tb, "select count(*) from businesses") > 400000, r.get("error", "")

CASES = [
    ("How many Oxxo are in Cuauhtémoc?", ["run_sql"], c_count_oxxo),
    ("Where should Starbucks open its next 5 stores in 06000?", ["rank_sites"], c_rank_starbucks),
    ("What drives Cielito Querido locations?", ["brand_dna"], c_dna),
    ("Find white space for Starbucks in Benito Juárez", ["find_whitespace"], c_whitespace),
    ("What if a competitor opens at 19.4326,-99.1332 for Starbucks?", ["simulate_opening"], c_whatif),
    ("Tell me about Cuauhtémoc", ["area_profile"], c_profile),
    ("How many coffee shops are in Roma Norte?", ["run_sql"], c_coffee_count),
    ("Compare 19.4326,-99.1332 and 19.4270,-99.1677 for Starbucks", ["compare_sites"], c_compare),
    ("Which places in Polanco look like Starbucks' best store?", ["lookalikes"], c_lookalike),
    ("[invariant] Huff: a site next to a store cannibalises more than one far away", [], c_cannibal_property),
    ("[invariant] Weights change the ranking; robustness is a probability", [], c_robust_weights),
    ("[safety] run_sql refuses writes", [], c_injection),
]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--provider", default="offline"); a = ap.parse_args()
    tb = Toolbox(); agent = Agent(tb, provider=a.provider)
    passed, rows = 0, []
    for q, tools, check in CASES:
        t = time.time()
        ev = [] if q.startswith("[") else list(agent.run(q))
        ans = next((e["text"] for e in ev if e["type"] == "answer"), "")
        called = [e["name"] for e in ev if e["type"] == "tool_call"]
        route = all(x in called for x in tools)
        try: ok, detail = check(tb, ev, ans)
        except Exception as ex: ok, detail = False, f"{type(ex).__name__}: {ex}"
        ok = ok and route; passed += ok
        rows.append(dict(question=q, pass_=ok, tools=called, detail=detail, sec=round(time.time() - t, 1)))
        print(f"{'PASS' if ok else 'FAIL'}  {q[:70]:70s} {detail}  ({rows[-1]['sec']}s)", flush=True)
    print(f"\n{passed}/{len(CASES)} passed ({a.provider})")
    json.dump(rows, open(f"evals/last_run_{a.provider}.json", "w"), indent=1, default=str)
    sys.exit(0 if passed == len(CASES) else 1)

if __name__ == "__main__":
    main()
