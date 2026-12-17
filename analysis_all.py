"""Every signal against every price: the German tests, repeated for each country and for Europe as a whole.

Signals, one row per gas day, all converted to the extra gas they imply (GWh for the day) so countries compare:
  morning   06:00-09:00 actual shortfall (published by 10:00) x gas share x 24 h / 50% efficiency
  intraday  intraday-minus-day-ahead forecast gap for 10:00-22:00, same conversion (may look ahead: see analysis.py)
  wholeday  actual shortfall over the whole gas day (not known at 10:00: shows the size of the true effect)
  Europe    the sum over the eight countries
Targets
  TTF front-month 10:00 -> close (Yahoo hourly, mostly stale), TTF close-to-close
  hub prices: THE, PEG (day on day), PVB within-day minus day-ahead, last within-day trade minus day-ahead
  next gas day (can still be traded at 10:00): THE, PEG, PVB day-ahead
  grid operator buys gas (pp): THE, NaTran, Enagas, GTS
For each pair: slope per 1 SD of the signal, robust t, and for price targets a top/bottom-30% rule with costs.
Bonferroni: with N tests, |t| above the printed threshold is significant at 5% overall.
Writes all_results.json.
"""
import json
from statistics import NormalDist
from pathlib import Path
import numpy as np
import pandas as pd
import analysis as A
import analysis_eu as E
import markets as M
from analysis_markets import power, COUNTRIES, NAMES
from analysis_nl import load_actions
from analysis_the import robust_slope

ROOT = Path(__file__).parent
COST = {"ttf": 0.05, "hub": 0.10}


def signals():
    sig = {"morning": {}, "intraday": {}, "wholeday": {}}
    for cc in COUNTRIES:
        h = power(cc)
        b = E.summary(cc, h)["gas_share"]
        dd = A.daily(h, b)
        k = b * 24 / A.EFF
        sig["morning"][cc] = dd["s_obs"] * k
        sig["intraday"][cc] = dd["s_id"] * k
        sig["wholeday"][cc] = dd["day_short"] * k
    out = {}
    for kind, d in sig.items():
        df = pd.DataFrame(d)
        full = df.dropna(axis=1, how="all")
        df["eu"] = full.dropna().sum(axis=1).reindex(df.index) if len(full.columns) else np.nan
        out[kind] = df
    return out


def targets():
    t = {}
    ti = A.ttf_intraday()
    td = A.ttf_daily()
    t["TTF 10:00→close"] = ("ttf", ti["ttf_ret"])
    t["TTF close-to-close"] = ("ttf", td["ttf_d1"])
    de, fr, es = M.the(), M.natran(), M.mibgas()
    t["THE day on day"] = ("hub", de["px"].diff())
    t["PEG day on day"] = ("hub", fr["px"].diff())
    t["PVB within-day − day-ahead"] = ("hub", es["wd"] - es["da"])
    t["PVB last trade − day-ahead"] = ("hub", es["wd_last"] - es["da"])
    uk = M.national_gas()
    t["NBP day on day"] = ("hub", uk["px"].diff())
    t["THE next day"] = ("hub", de["px"].shift(-1) - de["px"])
    t["PEG next day"] = ("hub", fr["px"].shift(-1) - fr["px"])
    t["PVB day-ahead next day"] = ("hub", es["da"].shift(-1) - es["da"])
    t["NBP next day"] = ("hub", uk["px"].shift(-1) - uk["px"])
    a = load_actions()
    g = a.groupby("gasday")["total"].sum()
    gts = pd.Series(0.0, index=pd.date_range("2023-01-01", "2026-12-15"))
    gts[g.index[g > 0].intersection(gts.index)] = 100
    t["THE buys (pp)"] = ("sys", de["tso_buy"].astype(float) * 100)
    t["NaTran buys (pp)"] = ("sys", fr["tso_buy"].astype(float) * 100)
    t["Enagás buys (pp)"] = ("sys", es["tso_buy"].astype(float) * 100)
    t["GTS buys (pp)"] = ("sys", gts)
    t["National Gas buys (pp)"] = ("sys", uk["tso_buy"].astype(float) * 100)
    return t


def test(s, y, kind):
    x = pd.DataFrame({"s": s, "y": y}).dropna()
    if len(x) < 100 or x["s"].std() == 0:
        return None
    b, t = robust_slope(x["s"].values, x["y"].values)
    sd = x["s"].std()
    r = {"per_sd": float(b * sd), "t": float(t), "n": int(len(x)), "sd": float(sd)}
    if kind in COST:
        thr = x["s"].abs().quantile(0.7)
        pos = np.where(x["s"] > thr, 1, np.where(x["s"] < -thr, -1, 0))
        pnl = pos * x["y"].values - (pos != 0) * COST[kind]
        tr = pnl[pos != 0]
        r.update({"trades": int((pos != 0).sum()), "hit": float((np.sign(pos[pos != 0]) == np.sign(x["y"].values[pos != 0])).mean()),
                  "pnl": float(tr.mean()), "t_pnl": float(tr.mean() / tr.std(ddof=1) * np.sqrt(len(tr)))})
    return r


def main():
    S, T = signals(), targets()
    rows = COUNTRIES + ["eu"]
    res = {"rows": rows, "names": {**NAMES, "eu": "Europe total"}, "cols": list(T), "kinds": {k: v[0] for k, v in T.items()},
           "matrix": {}}
    for kind, df in S.items():
        res["matrix"][kind] = {r: {c: test(df[r], y, tk) for c, (tk, y) in T.items()} for r in rows}
    for kind in S:
        ts = [v["t"] for r in rows for v in res["matrix"][kind][r].values() if v]
        n = len(ts)
        res.setdefault("multiple", {})[kind] = {"tests": n, "bonferroni_t": NormalDist().inv_cdf(1 - 0.025 / n),
                                                "above_2": int(sum(abs(t) > 2 for t in ts)), "expected_above_2": n * 0.0455}
    res["intraday_countries"] = [c for c in COUNTRIES if S["intraday"][c].notna().sum() > 100]
    (ROOT / "all_results.json").write_text(json.dumps(res, default=float))
    for kind in S:
        mm = res["multiple"][kind]
        print(f"\n== {kind}: {mm['tests']} tests, Bonferroni |t| > {mm['bonferroni_t']:.2f}, |t|>2: {mm['above_2']} "
              f"(chance alone: {mm['expected_above_2']:.1f})")
        print("".ljust(8) + "".join(c[:11].rjust(12) for c in T))
        for r in rows:
            print(r.ljust(8) + "".join((f"{v['t']:+.1f}" if v else "-").rjust(12) for v in res["matrix"][kind][r].values()))


if __name__ == "__main__":
    main()
