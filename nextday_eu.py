"""Is the European-aggregate signal tradable at 10:00? Test the NEXT gas day's prices, which can still be bought.
Spain: day-ahead price for D+1 (traded on D) minus day-ahead for D (traded on D-1): MIBGAS GDAES_D+1.
Also within-day D+1 minus within-day D at PEG and PVB, and a threshold rule with costs."""
import json
import numpy as np, pandas as pd
import analysis as A, analysis_eu as E, markets as M
from analysis_markets import power, COUNTRIES, HUB
from analysis_the import robust_slope
COST = 0.10   # €/MWh round trip, wider than at TTF: thinner hubs
morn = {}
for cc in COUNTRIES:
    h = power(cc); s = E.summary(cc, h); dd = A.daily(h, s["gas_share"])
    morn[cc] = s["gas_share"] * dd["s_obs"] * 24 / A.EFF
sig = pd.DataFrame(morn).dropna().sum(axis=1)
res = {}
def test(name, y):
    x = pd.DataFrame({"s": sig, "y": y}).dropna()
    b, t = robust_slope(x.s.values, x.y.values)
    thr = x.s.abs().quantile(0.7)
    pos = np.where(x.s > thr, 1, np.where(x.s < -thr, -1, 0))
    pnl = pos * x.y.values - (pos != 0) * COST; tr = pnl[pos != 0]
    w = x.index.month.isin([10,11,12,1,2,3])
    bw, tw = robust_slope(x.s.values[w], x.y.values[w])
    res[name] = {"per_sd": b * sig.std(), "t": t, "t_winter": tw, "n": len(x), "trades": int((pos != 0).sum()),
                 "hit": float((np.sign(pos[pos != 0]) == np.sign(x.y.values[pos != 0])).mean()),
                 "mean_pnl": float(tr.mean()), "t_pnl": float(tr.mean() / tr.std(ddof=1) * np.sqrt(len(tr))),
                 "curve": [[d.strftime("%Y-%m-%d"), float(c)] for d, c in zip(x.index, np.cumsum(pnl))]}
    r = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[name].items() if k != "curve"}
    print(name, r)
es = M.mibgas(); fr = M.natran(); de = M.the(); uk = M.national_gas()
test("ES day-ahead D+1 minus D", es["da"].shift(-1) - es["da"])
test("ES within-day D+1 minus D", es["wd"].shift(-1) - es["wd"])
test("ES within-day minus day-ahead, same day (not tradable)", es["wd"] - es["da"])
test("FR PEG D+1 minus D", fr["px"].shift(-1) - fr["px"])
test("DE THE D+1 minus D", de["px"].shift(-1) - de["px"])
test("FR PEG D minus D-1 (not tradable)", fr["px"].diff())
test("UK NBP D+1 minus D", uk["px"].shift(-1) - uk["px"])
test("UK NBP D minus D-1 (not tradable)", uk["px"].diff())
json.dump({"signal_sd_gwh": float(sig.std()), "cost": COST, "tests": res}, open("nextday_eu.json", "w"))
