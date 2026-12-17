"""Assemble docs/data.json from the analysis outputs.

Run after: analysis.py, analysis_the.py, analysis_markets.py, robust_eu.py, nextday_eu.py, analysis_nl.py, analysis_all.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
J = lambda n: json.loads((ROOT / n).read_text())


def thin(curve, step=3):
    return [[d, round(v, 3)] for i, (d, v) in enumerate(curve) if i % step == 0 or i == len(curve) - 1]


r, t, m, rb, nd = J("results.json"), J("the_results.json"), J("markets_results.json"), J("robust_eu.json"), J("nextday_eu.json")
nl = J("nl_results.json")
allr = J("all_results.json")
nl["hourly"]["series"] = [[a.replace(" ", "T"), b, c] for a, b, c in nl["hourly"]["series"]]

price = {}
for k, v in r["price"].items():
    v = dict(v)
    v["curve"] = thin(v["curve"], 1)
    price[k] = v
daily = [[x["date"], x["s_obs"], x["rest_short"], x["extra_gas_gwh"], x.get("ttf_ret")] for x in r["daily"]]
t["rule_dvtp"]["curve"] = thin(t["rule_dvtp"]["curve"], 3)

countries = {k: v for k, v in m.items() if not k.startswith("_")}
europe = dict(m["_europe"])
europe.pop("corr", None)
for k, v in nd["tests"].items():
    v["curve"] = thin(v["curve"], 3)

out = {"period": r["period"], "hours": r["hours"], "days": r["days"], "bias": r["bias_gw"],
       "physical": r["physical"], "persistence": r["persistence"], "price": price,
       "ttf_days": r["ttf_days_intraday"], "live": r["ttf_live_bar_share"],
       "cols": ["date", "morning_short_gw", "rest_short_gw", "extra_gas_gwh", "ttf_10_to_close"], "daily": daily,
       "the": t, "nl": nl, "all": allr, "countries": countries, "europe": europe, "robust": rb, "nextday": nd}
(ROOT / "docs" / "data.json").write_text(json.dumps(out, separators=(",", ":"), default=float))
print("data.json", len(json.dumps(out, default=float)) // 1024, "KB")
