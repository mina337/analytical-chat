"""The agent loop. Provider-agnostic:
   - Anthropic (ANTHROPIC_API_KEY)          model: SITEAGENT_MODEL (default claude-sonnet-5-5)
   - any OpenAI-compatible API (OPENAI_API_KEY [+ OPENAI_BASE_URL])  model: SITEAGENT_MODEL
   - offline planner (no key): deterministic intent router + templated answers. Used for evals and demos.
run() yields events so the UI can stream the tool trace:
   {"type": "tool_call", "name", "args"} / {"type": "tool_result", "name", "result": ToolResult} / {"type": "answer", "text"}
"""
from __future__ import annotations
import json, os, re
from pathlib import Path
from .tools import Toolbox, TOOL_SPECS, ToolResult

RULES = (Path(__file__).resolve().parent.parent / "RULES.md").read_text()
MAX_STEPS = 8

def system_prompt():
    return RULES + "\n\nToday is " + __import__("datetime").date.today().isoformat() + ". Answer in the user's language."

class Agent:
    def __init__(self, toolbox: Toolbox | None = None, provider: str | None = None, model: str | None = None):
        self.tb = toolbox or Toolbox()
        if provider is None:
            provider = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else ("openai" if os.getenv("OPENAI_API_KEY") else "offline")
        self.provider = provider
        self.model = model or os.getenv("SITEAGENT_MODEL") or ("claude-sonnet-5-5" if provider == "anthropic" else "gpt-4.1")
        self.planner = OfflinePlanner(self.tb)

    def run(self, question: str, history: list | None = None, prefs: dict | None = None):
        """prefs: {'weights': {...}, 'min_brand_m': 300, 'brand': 'Starbucks', 'area': '06000'} from the UI controls."""
        if self.provider == "offline": yield from self.planner.run(question, prefs or {}); return
        q = question
        if prefs:
            q += "\n\n[UI context – user's current settings: " + json.dumps(prefs, ensure_ascii=False) + ". Use these weights/gate in rank_sites unless the user says otherwise; use brand/area as defaults when the question omits them.]"
        if self.provider == "anthropic": yield from self._run_anthropic(q, history or [])
        else: yield from self._run_openai(q, history or [])

    # ------------------------------------------------------------ Anthropic
    def _run_anthropic(self, question, history):
        import anthropic
        client = anthropic.Anthropic()
        msgs = [{"role": h["role"], "content": h["content"]} for h in history if isinstance(h.get("content"), str)]
        msgs.append({"role": "user", "content": question})
        for _ in range(MAX_STEPS):
            resp = client.messages.create(model=self.model, max_tokens=2500, system=system_prompt(), tools=TOOL_SPECS, messages=msgs)
            msgs.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                yield {"type": "answer", "text": "".join(b.text for b in resp.content if b.type == "text")}; return
            results = []
            for c in calls:
                yield {"type": "tool_call", "name": c.name, "args": c.input}
                r = self.tb.call(c.name, dict(c.input))
                yield {"type": "tool_result", "name": c.name, "result": r}
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(r.data, default=str)[:15000]})
            msgs.append({"role": "user", "content": results})
        yield {"type": "answer", "text": "I hit the step limit; here is what the tools returned above."}

    # ------------------------------------------------------------ OpenAI-compatible
    def _run_openai(self, question, history):
        from openai import OpenAI
        client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in TOOL_SPECS]
        msgs = [{"role": "system", "content": system_prompt()}] + [h for h in history if isinstance(h.get("content"), str)] + [{"role": "user", "content": question}]
        for _ in range(MAX_STEPS):
            m = client.chat.completions.create(model=self.model, messages=msgs, tools=tools).choices[0].message
            msgs.append(m.model_dump(exclude_none=True))
            if not m.tool_calls:
                yield {"type": "answer", "text": m.content or ""}; return
            for c in m.tool_calls:
                args = json.loads(c.function.arguments or "{}")
                yield {"type": "tool_call", "name": c.function.name, "args": args}
                r = self.tb.call(c.function.name, args)
                yield {"type": "tool_result", "name": c.function.name, "result": r}
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(r.data, default=str)[:15000]})
        yield {"type": "answer", "text": "I hit the step limit; here is what the tools returned above."}


# ======================================================================== offline planner
ALCALDIAS = ["Álvaro Obregón", "Azcapotzalco", "Benito Juárez", "Coyoacán", "Cuajimalpa de Morelos", "Cuauhtémoc",
             "Gustavo A. Madero", "Iztacalco", "Iztapalapa", "La Magdalena Contreras", "Miguel Hidalgo", "Milpa Alta",
             "Tláhuac", "Tlalpan", "Venustiano Carranza", "Xochimilco"]
LENS = [(r"caf[eé]|coffee", "Starbucks"), (r"convenience|tiendita|minisuper", "Oxxo"), (r"pharma|farmacia|drugstore", "Farmacias del Ahorro"),
        (r"pizza", "Domino's"), (r"gym|fitness", "Smart Fit"), (r"burger", "Burger King")]

def _strip(s):
    import unicodedata
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()

class OfflinePlanner:
    def __init__(self, tb: Toolbox): self.tb = tb

    def parse(self, q: str):
        ql = _strip(q)
        brand = None
        for b in sorted(self.tb.e.brands, key=len, reverse=True):
            if _strip(b) in ql or _strip(b).replace("-", "") in ql.replace("-", ""): brand = b; break
        if not brand:
            for rx, b in LENS:
                if re.search(rx, ql): brand = b; break
        pts = [(float(a), float(b)) for a, b in re.findall(r"(19\.\d+)\s*,\s*(-99\.\d+)", q)]
        area = None
        cps = set(self.tb.e.micro.cp)
        for c in re.findall(r"(?<![\.\d])(\d{4,5})(?![\.\d])", q):
            if c.zfill(5) in cps and not re.fullmatch(r"20\d\d", c): area = c.zfill(5); break
        if not area:
            for a in ALCALDIAS:
                if _strip(a) in ql: area = a; break
        if not area:
            m = re.search(r"\b(?:in|near|around|en|for)\s+([A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ\.]*(?:\s+(?:de\s+|del\s+|la\s+)?[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ\.]*)*)", q)
            if m and (not brand or _strip(m.group(1)) != _strip(brand)): area = m.group(1)
        if not area and re.search(r"\b(cdmx|mexico city|the city|city-?wide)\b", ql): area = "CDMX"
        m = re.search(r"\btop\s*(\d+)|\b(\d+)\s+(?:sites|locations|places|spots|stores)", ql)
        k = int(next(g for g in m.groups() if g)) if m else 5
        return dict(q=ql, brand=brand, area=area, pts=pts, k=k)

    def plan(self, q, prefs=None):
        prefs = prefs or {}
        p = self.parse(q); ql, pts = p["q"], p["pts"]
        brand = p["brand"] or prefs.get("brand"); area = p["area"] or prefs.get("area")
        if pts and re.search(r"what if|competitor|simulate|opens? at|rival", ql) and brand:
            who = "brand" if re.search(r"(we|i) open|own store|new " + _strip(brand), ql) else "competitor"
            return [("simulate_opening", dict(lat=pts[0][0], lon=pts[0][1], brand=brand, who=who))]
        if len(pts) >= 2 and brand: return [("compare_sites", dict(points=[list(x) for x in pts[:5]], brand=brand))]
        if pts: return [("profile_site", dict(lat=pts[0][0], lon=pts[0][1], **({"brand": brand} if brand else {})))]
        if brand and re.search(r"\bdna\b|drive|what makes|why does|pattern|where does .* (open|locate)|success", ql):
            return [("brand_dna", dict(brand=brand))]
        if brand and area and re.search(r"white ?space|gap|untapped|under-?served|missing|no .* nearby", ql):
            return [("find_whitespace", dict(area=area, brand=brand))]
        if brand and area and re.search(r"lookalike|look like|similar|like (its|their) best", ql):
            return [("lookalikes", dict(brand=brand, area=area))]
        if area and re.search(r"how many|count|number of|cuant", ql):
            return [("run_sql", dict(sql=self.count_sql(ql, brand, area)))]
        if area and re.search(r"chart|plot|graph|breakdown|mix", ql):
            return [("make_chart", dict(sql=self.mix_sql(area), kind="bar", x="activity", y="n", title=f"Top activities – {area}"))]
        if brand and area and re.search(r"where|best|rank|open|site|location|recommend|top|should", ql):
            return [("area_profile", dict(area=area)), ("rank_sites", dict(area=area, brand=brand, k=p["k"]))]
        if area: return [("area_profile", dict(area=area))]
        if brand: return [("brand_dna", dict(brand=brand))]
        return [("list_brands", {})]

    def _where(self, area):
        a = self.tb.e.resolve_area(area)
        if a.kind == "postal_code": return f"cp = '{a.name.split()[-1]}' and h10 in ({','.join(repr(h) for h in a.micro.h10)})"
        if a.kind == "alcaldia": return f"alcaldia = '{a.name}'"
        if a.kind == "city": return "true"
        hs = ",".join(f"'{h}'" for h in a.micro.h10)
        return f"h10 in ({hs})"

    def count_sql(self, ql, brand, area):
        w = self._where(area)
        if brand and not re.search(r"caf[eé]s?\b|coffee shops", ql): return f"select brand, count(*) as stores from businesses where brand = '{brand}' and {w} group by 1"
        if re.search(r"caf[eé]|coffee", ql): return f"select count(*) as coffee_shops, count(*) filter (where brand <> '') as chain from businesses where coffee and {w}"
        if re.search(r"vendor|semifij|street stall", ql): return f"select count(*) as street_vendors from businesses where unit_type = 'Semifijo' and {w}"
        return f"select count(*) as businesses, sum(workers) as workers from businesses where {w}"

    def mix_sql(self, area):
        return f"select activity, count(*) as n from businesses where {self._where(area)} group by 1 order by 2 desc limit 12"

    def run(self, q, prefs=None):
        prefs = prefs or {}
        steps = self.plan(q, prefs); outs = []
        for name, args in steps:
            if name == "rank_sites":
                if prefs.get("weights"): args["weights"] = prefs["weights"]
                if prefs.get("min_brand_m") is not None: args["min_brand_m"] = prefs["min_brand_m"]
            yield {"type": "tool_call", "name": name, "args": args}
            r = self.tb.call(name, args); outs.append((name, r))
            yield {"type": "tool_result", "name": name, "result": r}
        yield {"type": "answer", "text": self.write(outs)}

    # templated answers ------------------------------------------------------------
    def write(self, outs):
        parts = []
        for name, r in outs:
            d = r.data
            if isinstance(d, dict) and "error" in d: parts.append(f"⚠️ {d['error']}"); continue
            parts.append(getattr(self, "w_" + name, lambda d: "```\n" + json.dumps(d, indent=1, default=str)[:3000] + "\n```")(d))
        return "\n\n".join(parts)

    def w_area_profile(self, d):
        sp = ", ".join(f"{x['activity'].lower()} (×{x['lq']})" for x in d["specialities"][:4])
        br = ", ".join(f"{k} {v}" for k, v in list(d["brands"].items())[:5]) or "none detected"
        return (f"**{d['area']}** – {d['businesses']:,} businesses on ~{d['approx_km2']} km² ({d['per_km2']:,}/km² vs city {d['city_per_km2']:,}), "
                f"~{d['daytime_workers']:,} daytime workers and {d['residents']:,} residents. Avg schooling {d['avg_schooling']} yrs (city {d['city_avg_schooling']}); "
                f"{int(d['car_share'] * 100)}% of households own a car. {d['street_vendor_share'] * 100:.1f}% of units are semi-fixed stalls and "
                f"{d['opened_since_2024'] * 100:.0f}% of records are from 2024+. It is unusually concentrated in: {sp}. Chains present: {br}.")

    def w_rank_sites(self, d):
        rows = ["| # | Where | Score · fit | Net capture | Robust |", "|---|---|---|---|---|"]
        for p in d["picks"]:
            rows.append(f"| {p['rank']} | {p['where']} | {p['score']} · p{p['dna_fit_percentile']} | {p['huff_captured'] - p['huff_cannibalised']:,} ({int(p['cannibalisation_ratio'] * 100)}% cannib.) | {int(p['p_stays_top_k'] * 100)}% · {p['data_confidence']} |")
        top = d["picks"][0] if d["picks"] else None
        why = ""
        if top:
            best = sorted(top["points"].items(), key=lambda x: -x[1])[:3]
            why = f"\n\n**Why #1:** " + ", ".join(f"{k.split(' (')[0].lower()} {v} pts" for k, v in best) + "; local drivers: " + ", ".join(f"{x['feature'].lower()} ({x['direction']})" for x in top["drivers"]) + "."
        fr = [str(p["rank"]) for p in d["picks"] if p["robustness"] == "fragile"]
        return (f"**{d['brand']} in {d['area']}** – {d['candidates']} candidate cells, {d['gated_out']} removed by the gate ({d['gate']}).\n\n" + "\n".join(rows) + why +
                (f"\n\n⚠️ Pick(s) {', '.join(fr)} are fragile – they drop out of the top list under modest weight changes." if fr else "") +
                "\n\n_Not measured: " + ", ".join(d["not_measured"]) + "._")

    def w_find_whitespace(self, d):
        s = "\n".join(f"{i + 1}. **{x['where']}** ({x['colonia']}, {x['alcaldia']}) – DNA fit p{x['dna_fit_percentile']}, nearest {d['brand']} {x['nearest_own_m']:,} m" for i, x in enumerate(d["sites"]))
        return f"**White space for {d['brand']} in {d['area']}** ({d['rule']}):\n\n{s}"

    def w_brand_dna(self, d):
        return (f"**{d['brand']} location DNA** – learned from {d['stores']} stores ({d['cells_with_store']} cells) vs {d['cells_compared']:,} urban cells. "
                f"Spatial-CV AUC **{d['spatial_cv_auc']}** ({d['model']}); the top 10% of cells by fit contain {int(d['share_of_stores_in_top10pct_cells'] * 100)}% of its stores.\n\n"
                f"Opens where there is more: {', '.join(x.lower() for x in d['strongest_positive'])}.\nAvoids: {', '.join(x.lower() for x in d['strongest_negative'])}.")

    def w_profile_site(self, d):
        s = (f"**{d['corner']}** (400 m): {d['businesses']:,} businesses, ~{d['daytime_workers']:,} workers, {d['residents']:,} residents, {d['coffee_shops']} coffee shops, "
             f"{d['hotels']} hotels, {d['culture']} cultural venues; nearest transit {d['nearest_transit'][0]['name']} ({d['nearest_transit'][0]['m']} m). Data confidence {d['confidence']}.")
        if d.get("brand"):
            s += (f"\n\nFor **{d['brand']}**: DNA fit p{d['fit_percentile']} ({', '.join(x['feature'].lower() + ' ' + x['direction'] for x in d['drivers'][:3])}); "
                  f"Huff captures {d['huff_captured']:,} with {int(d['cannibalisation_ratio'] * 100)}% cannibalised; nearest own store {d['nearest_own_m']} m.")
        return s

    def w_compare_sites(self, d):
        rows = ["| | " + " | ".join(f"Site {i + 1}" for i in range(len(d["sites"]))) + " |", "|---" * (len(d["sites"]) + 1) + "|"]
        for k in ["corner", "daytime_workers", "residents", "coffee_shops", "fit_percentile", "huff_captured", "cannibalisation_ratio", "nearest_own_m", "confidence"]:
            rows.append(f"| {k.replace('_', ' ')} | " + " | ".join(str(s.get(k)) for s in d["sites"]) + " |")
        ov = "; ".join(f"sites {o['a']}–{o['b']}: {o['distance_m']} m apart, {int(o['catchment_overlap'] * 100)}% catchment overlap" for o in d["overlaps"])
        return "\n".join(rows) + (f"\n\n{ov}" if ov else "")

    def w_simulate_opening(self, d):
        if not d["impact"]: return d.get("note") or "No stores affected."
        s = "\n".join(f"- {x['store']} ({x['distance_m']} m): {x['change_pct']}%" for x in d["impact"][:6])
        return f"**What-if: a new {d['who']} opens there.** {d['brand']} stores within 1.5 km lose {abs(d['total_change_pct'])}% of their modelled demand in total:\n\n{s}"

    def w_lookalikes(self, d):
        return (f"Places most like **{d['reference']}** (similarity = share of the city's commercial cells that are less alike):\n\n" +
                "\n".join(f"{i + 1}. {x['where']} ({x['colonia']}) – more alike than {int(x['similarity'] * 100)}% of the city" for i, x in enumerate(d["sites"])))

    def w_run_sql(self, d):
        res = d["result"]
        if len(res) == 1: return ", ".join(f"**{k.replace('_', ' ')}**: {v:,}" if isinstance(v, (int, float)) else f"**{k}**: {v}" for k, v in res[0].items())
        return f"{d['rows']} rows."

    def w_make_chart(self, d): return f"Chart ready ({d['rows']} rows)."
    def w_list_brands(self, d): return "Brands I can analyse: " + ", ".join(f"{k} ({v})" for k, v in d.items())
