"""Robustness checks for the European-aggregate price result (see analysis_markets.py)."""
import json
import numpy as np, pandas as pd
import analysis as A, analysis_eu as E, markets as M
from analysis_markets import power, COUNTRIES, HUB
from analysis_the import robust_slope

morn = {}
for cc in COUNTRIES:
    h = power(cc); s = E.summary(cc, h); dd = A.daily(h, s["gas_share"])
    morn[cc] = s["gas_share"] * dd["s_obs"] * 24 / A.EFF
B = pd.DataFrame(morn).dropna(); sig = B.sum(axis=1)
print("signal SD GWh/d", round(sig.std(), 1), "days", len(sig))

def t_of(x, y):
    v = pd.DataFrame({"x": x, "y": y}).dropna()
    b, t = robust_slope(v.x.values, v.y.values); return b, t, len(v)

out = {}
for cc, f in M.LOADERS.items():
    m = f(); hub = HUB[cc]
    ys = {"dpx": m["px"].diff()}
    if "da" in m: ys["wd_minus_da"] = m["wd"] - m["da"]; ys["last_minus_da"] = m["wd_last"] - m["da"]
    for yn, y in ys.items():
        x = pd.DataFrame({"s": sig, "y": y}).dropna()
        r = {}
        b, t, n = t_of(x.s, x.y); r["all"] = (round(b * sig.std(), 3), round(t, 2), n)   # effect per 1 SD of signal, €/MWh
        for yr in sorted(set(x.index.year)):
            g = x[x.index.year == yr]; b, t, n = t_of(g.s, g.y); r[str(yr)] = (round(b * sig.std(), 3), round(t, 2), n)
        w = x.index.month.isin([10, 11, 12, 1, 2, 3])
        for nm, g in [("winter", x[w]), ("summer", x[~w])]:
            b, t, n = t_of(g.s, g.y); r[nm] = (round(b * sig.std(), 3), round(t, 2), n)
        r["spearman"] = round(x[["s", "y"]].corr(method="spearman").iloc[0, 1], 3)
        # weekday control: demean y by weekday
        yd = x.y - x.groupby(x.index.dayofweek).y.transform("mean")
        b, t, n = t_of(x.s, yd); r["weekday_adj"] = (round(b * sig.std(), 3), round(t, 2), n)
        # trim outliers: drop top/bottom 1% of y
        lo, hi = x.y.quantile([.01, .99]); g = x[(x.y > lo) & (x.y < hi)]
        b, t, n = t_of(g.s, g.y); r["trim1pct"] = (round(b * sig.std(), 3), round(t, 2), n)
        # which country drives it
        r["by_country_t"] = {c: round(t_of(B[c].reindex(x.index), x.y)[1], 2) for c in B.columns}
        # leave Spain / Italy out
        for drop in ["es", "it", "de", "uk"]:
            s2 = B.drop(columns=drop).sum(axis=1).reindex(x.index)
            r[f"without_{drop}"] = round(t_of(s2, x.y)[1], 2)
        out[f"{hub}:{yn}"] = r
        print(hub, yn, json.dumps(r))
json.dump(out, open("robust_eu.json", "w"))
