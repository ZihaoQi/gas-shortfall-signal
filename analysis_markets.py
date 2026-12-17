"""The renewables-shortfall test, country by country, across European power and gas markets.

For every country with power data (Germany from data/de_*.csv, the rest from data/eu/):
  1. Fill shares: which sources make up a missing GW of wind and solar (analysis_eu.fill_shares).
  2. Persistence: does the 06:00-09:00 shortfall (what is published by 10:00) predict 10:00-22:00?
  3. Extra gas burn: share x shortfall x 24 h / efficiency, per gas day.
For every country whose gas grid operator publishes balancing data (markets.py: DE, FR, ES), also:
  4. Does the operator buy more often / sell less often on shortfall days? (linear probability, robust t)
  5. Does the daily within-day price change? Spain also: within-day minus day-ahead price for the same gas day.
Plus a European aggregate: total extra gas burn across all countries per gas day (its size), and the 10:00 signal
summed across countries (implied GWh for the day), tested against every hub.

Writes markets_results.json.  Usage: .venv/bin/python analysis_markets.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import analysis as A
import analysis_eu as E
import markets as M
from analysis_the import robust_slope

ROOT = Path(__file__).parent
COUNTRIES = ["de", "it", "nl", "es", "be", "fr", "pl", "at", "uk"]
NAMES = {"de": "Germany", "it": "Italy", "nl": "Netherlands", "es": "Spain", "be": "Belgium", "fr": "France",
         "pl": "Poland", "at": "Austria", "uk": "United Kingdom"}
HUB = {"de": "THE", "fr": "PEG", "es": "PVB", "uk": "NBP"}
WINTER = [10, 11, 12, 1, 2, 3]


def power(cc):
    if cc == "de":
        h = A.load_power()
        h["net_imports"] = np.nan
    else:
        h = E.load(cc)
        if h is None:
            return None
    if "short_id" not in h:
        h["short_id"] = np.nan
    return h


def slope(x, y):
    v = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(v) < 60 or v["y"].std() == 0:
        return None
    b, t = robust_slope(v["x"].values, v["y"].values)
    return {"b": b, "t": t, "n": int(len(v))}


def market_tests(dd, m):
    x = dd.join(m, how="inner")
    x = x[x["s_obs"].notna()]
    win = x.index.month.isin(WINTER)
    buy, sell = x["tso_buy"].astype(float), x["tso_sell"].astype(float)
    x["dpx"] = x["px"].diff()
    out = {"days": int(len(x)), "period": [str(x.index.min().date()), str(x.index.max().date())],
           "p_buy": float(buy.mean()), "p_sell": float(sell.mean()),
           "buy": slope(x["s_obs"], buy * 100), "sell": slope(x["s_obs"], sell * 100),
           "buy_winter": slope(x["s_obs"][win], buy[win] * 100), "sell_winter": slope(x["s_obs"][win], sell[win] * 100),
           "dpx": slope(x["s_obs"], x["dpx"]), "dpx_winter": slope(x["s_obs"][win], x["dpx"][win]),
           "dpx_sd": float(x["dpx"].std())}
    if "buy_px" in x:
        out["buy_prem"] = slope(x["s_obs"], x["buy_px"] - x["px"])
    if "net_mwh" in x:
        out["net_gwh"] = slope(x["s_obs"], x["net_mwh"] / 1000)
    if "da" in x:
        out["wd_minus_da"] = slope(x["s_obs"], x["wd"] - x["da"])
        out["last_minus_da"] = slope(x["s_obs"], x["wd_last"] - x["da"])
        out["wd_minus_da_winter"] = slope(x["s_obs"][win], (x["wd"] - x["da"])[win])
        out["wd_minus_da_sd"] = float((x["wd"] - x["da"]).std())
    x["q"] = pd.qcut(x["s_obs"], 5, labels=["Most surplus", "Surplus", "Neutral", "Shortfall", "Biggest shortfall"])
    out["by_quintile"] = [{"q": str(q), "days": int(len(g)), "s_obs": float(g["s_obs"].mean()),
                           "p_buy": float(g["tso_buy"].mean()), "p_sell": float(g["tso_sell"].mean())}
                          for q, g in x.groupby("q", observed=True)]
    return out


def main():
    res, burn, morn = {}, {}, {}
    for cc in COUNTRIES:
        h = power(cc)
        if h is None or len(h) < 2000:
            print(cc, "no power data")
            continue
        s = E.summary(cc, h)
        dd = A.daily(h, s["gas_share"])
        burn[cc] = dd["extra_gas_gwh"]
        morn[cc] = s["gas_share"] * dd["s_obs"] * 24 / A.EFF     # what the 10:00 signal implies for the day
        r = {"name": NAMES[cc], **{k: s[k] for k in ["hours", "period", "gas_share", "gas_t", "shares", "avg_gas_gw",
                                                         "avg_load_gw", "avg_ren_gw", "daily_short_sd_gw"]},
             "extra_gas_sd_gwh": float(dd["extra_gas_gwh"].std()),
             "extra_gas_p95_gwh": float(dd["extra_gas_gwh"].abs().quantile(0.95)),
             "persistence": float(dd[["s_obs", "rest_short"]].corr().iloc[0, 1]),
             "persistence_naive": float(dd[["s_obs_naive", "rest_short"]].corr().iloc[0, 1])}
        if cc in M.LOADERS:
            r["hub"] = HUB[cc]
            r["market"] = market_tests(dd, M.LOADERS[cc]())
        res[cc] = r
        mk = r.get("market", {})
        f = lambda k: f"{mk[k]['b']:+.2f} (t {mk[k]['t']:+.1f})" if mk.get(k) else "-"
        print(f"{cc}: gas {s['gas_share']:.0%} t{s['gas_t']:.0f} | extra gas SD {r['extra_gas_sd_gwh']:.0f} GWh/d | "
              f"persist {r['persistence']:.2f} (naive {r['persistence_naive']:.2f}) | buy pp/GW {f('buy')} sell {f('sell')} "
              f"dpx {f('dpx')} wd-da {f('wd_minus_da')} net GWh {f('net_gwh')}", flush=True)

    # European aggregate: total extra gas burn per gas day, all countries with data on that day
    B = pd.DataFrame(burn)
    full = B.dropna()
    agg = full.sum(axis=1)
    corr = full.corr()
    res["_europe"] = {"countries": list(full.columns), "days": int(len(full)), "extra_gas_sd_gwh": float(agg.std()),
                      "sum_of_country_sd": float(full.std().sum()),
                      "avg_pair_corr": float(corr.values[np.triu_indices(len(corr), 1)].mean()),
                      "corr": corr.round(3).to_dict()}
    sig = pd.DataFrame(morn).dropna().sum(axis=1)      # tested against prices: only what is known at 10:00
    hubs = {}
    for cc, f in M.LOADERS.items():
        m = f()
        x = pd.DataFrame({"burn": sig}).join(m, how="inner")
        x["dpx"] = x["px"].diff()
        hubs[HUB[cc]] = {"buy": slope(x["burn"], x["tso_buy"].astype(float) * 100),
                         "dpx": slope(x["burn"], x["dpx"])}
        if "da" in x:
            hubs[HUB[cc]]["wd_minus_da"] = slope(x["burn"], x["wd"] - x["da"])
    res["_europe"]["hubs"] = hubs
    print("Europe:", {k: v for k, v in res["_europe"].items() if k != "corr"})
    (ROOT / "markets_results.json").write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
