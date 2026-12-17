"""Second test: does the renewables shortfall show up in German within-day and balancing prices?

Input: THE "Imbalance Prices" export (data/the/*.csv, one row per gas day) and results.json from analysis.py.
- VTP-Index: THE's daily reference price from within-day trading at the German hub.
- Price System Buy / Sell: present only when the market area manager had to buy (system short) or sell (system long).

Tests
1. System state: on days with a bigger morning shortfall, does THE buy more often and sell less often?
2. Within-day price: VTP-Index today minus yesterday's VTP-Index, against the morning shortfall
   (a trader at 10:00 knows yesterday's index and today's morning shortfall).
3. Balancing premium: how far above the VTP-Index THE pays on buy days, against the shortfall.
Writes the_results.json and appends nothing else.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
COST = 0.05


def load_the():
    f = sorted((ROOT / "data" / "the").glob("*.csv"))[0]
    t = pd.read_csv(f, sep=";", na_values=["n/a"])
    t.columns = ["gasday", "neg", "pos", "sys_buy", "sys_sell", "vtp", "vtp_p2", "vtp_m2"]
    t["gasday"] = pd.to_datetime(t["gasday"], format="%d/%m/%Y")
    return t.set_index("gasday").sort_index()


def robust_slope(x, y):
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    inv = np.linalg.pinv(X.T @ X)
    V = inv @ (X.T * e**2) @ X @ inv
    return float(b[1]), float(b[1] / np.sqrt(V[1, 1]))


def main():
    r = json.loads((ROOT / "results.json").read_text())
    d = pd.DataFrame(r["daily"])
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date")
    t = load_the()
    t["buy"] = t["sys_buy"].notna()
    t["sell"] = t["sys_sell"].notna()
    t["state"] = np.select([t.buy & ~t.sell, t.sell & ~t.buy, t.buy & t.sell], ["short", "long", "both"], "none")
    t["dvtp"] = t["vtp"].diff()
    t["buy_prem"] = t["sys_buy"] - t["vtp"]
    x = d.join(t, how="inner")
    x = x[x["s_obs"].notna()]
    x["q"] = pd.qcut(x["s_obs"], 5, labels=["Most surplus", "Surplus", "Neutral", "Shortfall", "Biggest shortfall"])

    by_q = []
    for q, g in x.groupby("q", observed=True):
        by_q.append({"q": str(q), "days": int(len(g)), "s_obs": float(g["s_obs"].mean()),
                     "p_buy_only": float((g["state"] == "short").mean()), "p_sell_only": float((g["state"] == "long").mean()),
                     "p_any_buy": float(g["buy"].mean()), "dvtp": float(g["dvtp"].mean()),
                     "buy_prem": float(g["buy_prem"].mean()) if g["buy_prem"].notna().any() else None})

    v = x[["s_obs", "dvtp"]].dropna()
    slope, tstat = robust_slope(v["s_obs"].values, v["dvtp"].values)
    thr = v["s_obs"].abs().quantile(0.7)
    pos = np.where(v["s_obs"] > thr, 1, np.where(v["s_obs"] < -thr, -1, 0))
    pnl = pos * v["dvtp"].values - (pos != 0) * COST
    tr = pnl[pos != 0]
    rule = {"n": int(len(v)), "corr": float(np.corrcoef(v["s_obs"], v["dvtp"])[0, 1]), "slope": slope, "t": tstat,
            "threshold_gw": float(thr), "trades": int((pos != 0).sum()),
            "hit": float((np.sign(pos[pos != 0]) == np.sign(v["dvtp"].values[pos != 0])).mean()),
            "mean_pnl": float(tr.mean()), "t_pnl": float(tr.mean() / tr.std(ddof=1) * np.sqrt(len(tr))),
            "curve": [[i.strftime("%Y-%m-%d"), float(c)] for i, c in zip(v.index, np.cumsum(pnl))]}
    # whole-day shortfall (not tradeable at 10:00, shows the size of the true effect)
    w = x[["day_short", "dvtp"]].dropna()
    s2, t2 = robust_slope(w["day_short"].values, w["dvtp"].values)
    b = x[["s_obs", "buy_prem"]].dropna()
    s3, t3 = robust_slope(b["s_obs"].values, b["buy_prem"].values) if len(b) > 30 else (None, None)
    # logistic-free view of system state: linear probability slope
    s4, t4 = robust_slope(x["s_obs"].values, (x["state"] == "short").astype(float).values)
    win = x.index.month.isin([10, 11, 12, 1, 2, 3])
    sell_only = (x["state"] == "long").astype(float).values
    ab, abt = robust_slope(x["s_obs"].values, x["buy"].astype(float).values)
    so, sot = robust_slope(x["s_obs"].values, sell_only)
    abw, abwt = robust_slope(x["s_obs"].values[win], x["buy"].astype(float).values[win])
    sow, sowt = robust_slope(x["s_obs"].values[win], sell_only[win])
    vw = x[["s_obs", "dvtp"]].dropna()
    vw = vw[vw.index.month.isin([10, 11, 12, 1, 2, 3])]
    dw, dwt = robust_slope(vw["s_obs"].values, vw["dvtp"].values)
    out = {"days": int(len(x)), "period": [str(x.index.min().date()), str(x.index.max().date())],
           "state_share": x["state"].value_counts(normalize=True).round(3).to_dict(),
           "by_quintile": by_q, "rule_dvtp": rule,
           "dvtp_on_day_short": {"slope": s2, "t": t2}, "buy_prem_on_s_obs": {"slope": s3, "t": t3, "n": int(len(b))},
           "p_short_on_s_obs": {"slope": s4, "t": t4},
           "any_buy_slope": {"pp": ab * 100, "t": abt}, "sell_only_slope": {"pp": so * 100, "t": sot},
           "winter": {"any_buy_pp": abw * 100, "any_buy_t": abwt, "sell_only_pp": sow * 100, "sell_only_t": sowt,
                      "dvtp_t": dwt},
           "vtp_sd": float(x["dvtp"].std())}
    (ROOT / "the_results.json").write_text(json.dumps(out))
    s = dict(out)
    s["rule_dvtp"] = {k: v for k, v in rule.items() if k != "curve"}
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
