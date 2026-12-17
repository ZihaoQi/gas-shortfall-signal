"""Renewables shortfall -> gas-for-power burn -> TTF price: does a morning signal predict the rest of the day?

Steps
1. Hourly German data: day-ahead (DA) forecasts, intraday (ID) forecasts and actuals for wind and solar; actual gas
   and coal generation.
2. Physical link: regress hourly gas-fired (and coal) generation on the renewables shortfall (DA forecast minus
   actual), controlling for planned residual load, hour of day and month. Coefficient = share of a shortfall that
   German gas plants fill.
3. Signal known at 10:00 CET: average renewables shortfall observed 06:00-09:00 (actuals are published about an hour
   late, so 09:00-10:00 is not yet known at 10:00), and the ID-vs-DA forecast gap for 10:00-22:00. Days are gas days
   (06:00-06:00). Check they predict the rest-of-day shortfall and gas burn.
   Caveats that free data cannot remove: actuals are the revised values, not the first publication, and the intraday
   forecast archive may hold a later update than the one available at 10:00 (so the s_id test may look ahead).
4. Price test: TTF front-month (Yahoo TTF=F hourly) move from the 10:00 CET bar to the last bar before 18:00 CET, against
   the signal. Simple rule backtest with costs. Also daily close-to-close as a robustness check.

Writes results.json (summary + daily table) for the report page.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).parent / "data"
TZ = "Europe/Berlin"
EFF = 0.50          # average efficiency of the gas fleet, to turn MW of power into MW of gas
COST = 0.05         # €/MWh round-trip cost assumed for the price test
MORNING = (6, 9)    # hours (local) whose actual output is published by 10:00: actuals arrive about 1 hour late,
                    # so at 10:00 a trader has 06:00-09:00, not 06:00-10:00
MORNING_NAIVE = (6, 10)  # the original window, kept to show how much the delay matters
REST = (10, 22)     # hours the signal tries to predict (exchange trading hours)
GAS_DAY_START = 6   # the gas day runs 06:00 to 06:00 local time


def load_power():
    fs = sorted(D.glob("de_*.csv"))
    df = pd.concat([pd.read_csv(f, index_col=0, parse_dates=True) for f in fs])
    df = df[~df.index.duplicated()].sort_index()
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    h = df.resample("1h").mean()
    w = lambda p: h[f"{p}_wind_onshore"].fillna(0) + h[f"{p}_wind_offshore"].fillna(0)
    h["ren_da"] = w("da") + h["da_solar"]
    h["ren_id"] = w("id") + h["id_solar"]
    h["ren_act"] = w("act") + h["act_solar"]
    h["short"] = h["ren_da"] - h["ren_act"]            # + = less wind/solar than forecast day-ahead
    h["short_id"] = h["ren_da"] - h["ren_id"]          # + = intraday forecast below day-ahead
    h["resid_da"] = h["da_load"] - h["ren_da"]
    h = h.dropna(subset=["ren_da", "ren_act", "act_fossil_gas", "resid_da"])
    return h


def ols(y, X, names):
    X = np.column_stack(X)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    XtX_inv = np.linalg.pinv(X.T @ X)
    V = XtX_inv @ (X.T * e**2) @ X @ XtX_inv             # HC0 robust covariance
    se = np.sqrt(np.diag(V))
    r2 = 1 - (e**2).sum() / ((y - y.mean())**2).sum()
    return {n: {"b": float(b[i]), "t": float(b[i] / se[i])} for i, n in enumerate(names) if n}, float(r2)


def physical(h):
    dummies_h = pd.get_dummies(h.index.hour, prefix="h", drop_first=True).values.astype(float)
    dummies_m = pd.get_dummies(h.index.month, prefix="m", drop_first=True).values.astype(float)
    base = [np.ones(len(h)), h["short"].values / 1000, h["resid_da"].values / 1000]
    names = ["const", "short", "resid_da"]
    X = base + list(dummies_h.T) + list(dummies_m.T)
    nm = names + [None] * (dummies_h.shape[1] + dummies_m.shape[1])
    out = {}
    for fuel in ["act_fossil_gas", "act_fossil_hard_coal", "act_fossil_brown_coal_lignite"]:
        c, r2 = ols(h[fuel].values / 1000, X, nm)
        out[fuel] = {"short": c["short"], "resid_da": c["resid_da"], "r2": r2}
    return out


def daily(h, beta_gas):
    """One row per gas day (06:00 to 06:00 the next morning), labelled with the date it starts."""
    rows = []
    gas_day = (h.index - pd.Timedelta(hours=GAS_DAY_START)).date
    for d, g in h.groupby(gas_day):
        same = g.index.date == d                     # the 06:00-24:00 part of the gas day
        hr = g.index.hour
        m = g[same & (hr >= MORNING[0]) & (hr < MORNING[1])]
        m0 = g[same & (hr >= MORNING_NAIVE[0]) & (hr < MORNING_NAIVE[1])]
        r = g[same & (hr >= REST[0]) & (hr < REST[1])]
        rg = g[~(same & (hr < REST[0]))]             # 10:00 to 06:00 next morning: the rest of the gas day
        if len(m) < 3 or len(r) < 12 or len(g) < 20:
            continue
        rows.append({"date": pd.Timestamp(d), "s_obs": m["short"].mean() / 1000, "s_obs_naive": m0["short"].mean() / 1000,
                     "s_id": r["short_id"].mean() / 1000,
                     "rest_short": r["short"].mean() / 1000, "rest_gasday_short": rg["short"].mean() / 1000,
                     "day_short": g["short"].mean() / 1000,
                     "gas_power_gw": g["act_fossil_gas"].mean() / 1000,
                     "extra_gas_gwh": beta_gas * g["short"].sum() / 1000 / EFF,
                     "rest_extra_gas_gwh": beta_gas * r["short"].sum() / 1000 / EFF})
    return pd.DataFrame(rows).set_index("date")


def ttf_intraday():
    t = pd.read_csv(D / "ttf_1h.csv", parse_dates=["ts"])
    t["ts"] = pd.to_datetime(t["ts"], utc=True).dt.tz_convert(TZ)
    t = t[t["close"] > 0]
    out = {}
    for d, g in t.groupby(t["ts"].dt.date):
        a = g[g["ts"].dt.hour >= 10]
        b = g[(g["ts"].dt.hour < 18)]
        if a.empty or b.empty:
            continue
        ent, ex = a.iloc[0], b.iloc[-1]
        if ex["ts"] <= ent["ts"] or ent["ts"].hour > 11:
            continue
        out[pd.Timestamp(d)] = {"ttf_entry": ent["close"], "ttf_exit": ex["close"], "ttf_ret": ex["close"] - ent["close"],
                                "live": int((g["volume"].fillna(0) > 0).sum())}
    return pd.DataFrame.from_dict(out, orient="index")


def ttf_daily():
    t = pd.read_csv(D / "ttf_1d.csv", parse_dates=["ts"])
    t["date"] = pd.to_datetime(t["ts"], utc=True).dt.tz_convert(TZ).dt.normalize().dt.tz_localize(None)
    t = t.set_index("date")["close"]
    return pd.DataFrame({"ttf_close": t, "ttf_d1": t.diff()})


def backtest(df, sig, ret, q=0.7):
    x = df[[sig, ret]].dropna()
    if len(x) < 30:
        return None
    thr = x[sig].abs().quantile(q)
    pos = np.where(x[sig] > thr, 1, np.where(x[sig] < -thr, -1, 0))
    pnl = pos * x[ret] - (pos != 0) * COST
    traded = pnl[pos != 0]
    c, _ = ols(x[ret].values, [np.ones(len(x)), x[sig].values], ["const", "slope"])
    return {"n": int(len(x)), "corr": float(np.corrcoef(x[sig], x[ret])[0, 1]), "slope": c["slope"],
            "threshold_gw": float(thr), "trades": int((pos != 0).sum()),
            "hit": float((np.sign(pos[pos != 0]) == np.sign(x[ret].values[pos != 0])).mean()) if (pos != 0).any() else None,
            "mean_pnl": float(traded.mean()) if len(traded) else None,
            "t_pnl": float(traded.mean() / traded.std(ddof=1) * np.sqrt(len(traded))) if len(traded) > 2 else None,
            "total_pnl": float(pnl.sum()),
            "curve": [[d.strftime("%Y-%m-%d"), float(v)] for d, v in pnl.cumsum().items()]}


def main():
    h = load_power()
    phys = physical(h)
    beta = phys["act_fossil_gas"]["short"]["b"]
    dd = daily(h, beta)
    dd = dd.join(ttf_intraday(), how="left").join(ttf_daily(), how="left")
    winter = dd.index.month.isin([10, 11, 12, 1, 2, 3])
    res = {
        "period": [str(h.index.min().date()), str(h.index.max().date())], "hours": int(len(h)), "days": int(len(dd)),
        "bias_gw": {"short_mean": float(h["short"].mean() / 1000), "short_sd": float(h["short"].std() / 1000)},
        "physical": phys,
        "persistence": {
            "corr_obs_rest": float(dd[["s_obs", "rest_short"]].corr().iloc[0, 1]),
            "corr_naive_rest": float(dd[["s_obs_naive", "rest_short"]].corr().iloc[0, 1]),
            "corr_obs_rest_gasday": float(dd[["s_obs", "rest_gasday_short"]].corr().iloc[0, 1]),
            "corr_id_rest": float(dd[["s_id", "rest_short"]].dropna().corr().iloc[0, 1]),
            "extra_gas_sd_gwh": float(dd["extra_gas_gwh"].std()),
            "extra_gas_p95_gwh": float(dd["extra_gas_gwh"].quantile(0.95))},
        "price": {
            "obs_intraday": backtest(dd, "s_obs", "ttf_ret"), "id_intraday": backtest(dd, "s_id", "ttf_ret"),
            "obs_intraday_winter": backtest(dd[winter], "s_obs", "ttf_ret"),
            "day_short_vs_close_to_close": backtest(dd, "day_short", "ttf_d1")},
        "ttf_days_intraday": int(dd["ttf_ret"].notna().sum()),
        "ttf_live_bar_share": float((dd["live"] > 0).mean()) if "live" in dd else None,
    }
    tab = dd.reset_index().rename(columns={"index": "date"})
    tab["date"] = tab["date"].dt.strftime("%Y-%m-%d")
    res["daily"] = json.loads(tab.round(4).to_json(orient="records"))
    (Path(__file__).parent / "results.json").write_text(json.dumps(res))
    s = {k: v for k, v in res.items() if k != "daily"}
    for k in s["price"]:
        if s["price"][k]:
            s["price"][k] = {a: b for a, b in s["price"][k].items() if a != "curve"}
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
