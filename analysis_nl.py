"""Netherlands: does the renewables shortfall show up in the Dutch gas system (GTS)?

Inputs (user exports from the GTS dataport, https://dataport.gasunie.nl):
- data/gts/data.xlsx                 Historical SBS, hourly, 15 Nov 2026 onward (the dashboard offers no earlier history)
                                     SBS = System Balance Signal: the running position of the Dutch gas system, kWh
- data/gts/Balancing Actions *.xlsx  every within-day trade GTS made to balance the system, 2023-2026

Tests
1. Hourly (1 month): change in SBS each hour against that hour's Dutch wind and solar shortfall, and against Dutch
   gas-fired generation. Physical expectation: 1 GW short for an hour x gas share / 50% efficiency = extra gas burned,
   which should pull the SBS down by about that much if shippers do not rebalance.
2. Daily (4 years): does GTS buy gas more often, and sell less often, on days with a Dutch or Europe-wide shortfall?
Writes nl_results.json.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import analysis as A
import analysis_eu as E
from analysis_markets import power, COUNTRIES
from analysis_the import robust_slope

ROOT = Path(__file__).parent
G = ROOT / "data" / "gts"
TZ = "Europe/Amsterdam"


def ols_t(y, X):
    X = np.column_stack(X)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    inv = np.linalg.pinv(X.T @ X)
    # Newey-West (6 lags) errors: hourly data are strongly autocorrelated
    S = (X.T * e**2) @ X
    for L in range(1, 7):
        w = 1 - L / 7
        G_ = (X[L:].T * (e[L:] * e[:-L])) @ X[:-L]
        S += w * (G_ + G_.T)
    V = inv @ S @ inv
    return b, b / np.sqrt(np.diag(V))


def load_sbs():
    s = pd.read_excel(G / "data.xlsx")
    s = s[pd.to_datetime(s.iloc[:, 0], errors="coerce").notna()].copy()
    s.columns = ["hour", "sbs", "causers", "helpers", "or_min", "lg_min", "g_min", "g_max", "lg_max", "or_max"]
    s["hour"] = pd.to_datetime(s["hour"]).dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    s = s.dropna(subset=["hour"]).set_index("hour").sort_index()
    return s.apply(pd.to_numeric, errors="coerce") / 1e6          # kWh -> GWh


def load_actions():
    fs = sorted(G.glob("Balancing Actions *.xlsx"))
    a = pd.concat([pd.read_excel(f) for f in fs])
    a = a[pd.to_datetime(a.iloc[:, 0], errors="coerce").notna()].copy()
    a.columns = ["call", "deliv", "product", "prog_sbs", "dg", "lg", "orange", "prev", "total", "per_h", "causers", "px"]
    a["call"] = pd.to_datetime(a["call"])
    for c in ["prog_sbs", "total", "per_h", "px"]:
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a["gasday"] = (a["call"] - pd.Timedelta(hours=6)).dt.normalize()
    return a                                                        # total > 0: GTS bought (system short)


def main():
    out = {}
    h = power("nl")
    beta = E.summary("nl", h)["gas_share"]
    hn = h.tz_convert(TZ)

    # 1. hourly
    s = load_sbs()
    s["d_sbs"] = s["sbs"].diff()                   # GWh per hour, + = system got longer
    x = s.join(hn[["short", "act_fossil_gas", "resid_da"]], how="inner").dropna(subset=["d_sbs", "short"])
    x["gas_dev"] = x["act_fossil_gas"] - x.groupby(x.index.hour)["act_fossil_gas"].transform("mean")
    hd = pd.get_dummies(x.index.hour, drop_first=True).values.astype(float)
    base = [np.ones(len(x))] + list(hd.T)
    b1, t1 = ols_t(x["d_sbs"].values, [x["short"].values / 1000] + base)
    b2, t2 = ols_t(x["d_sbs"].values, [x["gas_dev"].values / 1000] + base)
    # same-gas-day cumulative: SBS move from 06:00 against the average shortfall since 06:00
    x["gd"] = (x.index - pd.Timedelta(hours=6)).date
    x["cum_short"] = x.groupby("gd")["short"].transform(lambda v: v.expanding().sum()) / 1000   # GWh of power missing
    x["cum_sbs"] = x.groupby("gd")["d_sbs"].cumsum()
    late = x[x.index.hour == 5]                   # end of each gas day (05:00-06:00 hour)
    b3, t3 = robust_slope(late["cum_short"].values, late["cum_sbs"].values) if len(late) > 10 else (None, None)
    out["hourly"] = {"hours": int(len(x)), "period": [str(x.index.min()), str(x.index.max())],
                     "expected_gwh_per_gw_h": -beta / A.EFF,
                     "d_sbs_on_short": {"b": float(b1[0]), "t": float(t1[0])},
                     "d_sbs_on_gas_dev": {"b": float(b2[0]), "t": float(t2[0])},
                     "day_end": {"days": int(len(late)), "b": b3, "t": t3},
                     "sbs_sd": float(s["sbs"].std()), "d_sbs_sd": float(s["d_sbs"].std()),
                     "series": [[i.strftime("%Y-%m-%d %H:%M"), round(r.sbs, 2), round(r.short / 1000, 2)]
                                for i, r in x.iterrows()]}

    # 2. daily, 2023-2026
    a = load_actions()
    g = a.groupby("gasday").agg(net=("total", "sum"), n=("total", "size"))
    dd = A.daily(h, beta)
    morn = {}
    for cc in COUNTRIES:
        hc = power(cc)
        sc = E.summary(cc, hc)
        dc = A.daily(hc, sc["gas_share"])
        morn[cc] = sc["gas_share"] * dc["s_obs"] * 24 / A.EFF
    eu = pd.DataFrame(morn).dropna().sum(axis=1)
    d = dd[["s_obs", "day_short"]].join(eu.rename("eu"), how="left")
    d["buy"] = d.index.isin(g.index[g["net"] > 0]).astype(float) * 100
    d["sell"] = d.index.isin(g.index[g["net"] < 0]).astype(float) * 100
    res = {}
    for sig in ["s_obs", "day_short", "eu"]:
        v = d.dropna(subset=[sig])
        res[sig] = {k: dict(zip(["b", "t"], robust_slope(v[sig].values, v[k].values))) for k in ["buy", "sell"]}
    q = d.dropna(subset=["s_obs"]).copy()
    q["q"] = pd.qcut(q["s_obs"], 5, labels=["Most surplus", "Surplus", "Neutral", "Shortfall", "Biggest shortfall"])
    out["daily"] = {"days": int(len(d)), "action_days": int(len(g)), "buy_days": int((g["net"] > 0).sum()),
                    "sell_days": int((g["net"] < 0).sum()), "by_year": {str(k): int(v) for k, v in g.groupby(g.index.year).size().items()},
                    "tests": res, "eu_sd": float(eu.std()),
                    "by_quintile": [{"q": str(k), "days": int(len(v)), "s_obs": float(v["s_obs"].mean()),
                                     "p_buy": float(v["buy"].mean() / 100), "p_sell": float(v["sell"].mean() / 100)}
                                    for k, v in q.groupby("q", observed=True)],
                    "call_hours": {int(k): int(v) for k, v in a["call"].dt.hour.value_counts().sort_index().items()}}
    (ROOT / "nl_results.json").write_text(json.dumps(out, default=float))
    s_ = {k: v for k, v in out["hourly"].items() if k != "series"}
    print(json.dumps(s_, indent=1, default=float))
    print(json.dumps({k: v for k, v in out["daily"].items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
