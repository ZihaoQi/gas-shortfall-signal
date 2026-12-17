"""Which European countries fill a renewables shortfall with gas, and how much?

For each country in data/eu/ (from fetch_eu.py), regress hourly output of every source on the renewables shortfall
(day-ahead wind+solar forecast minus actual), controlling for the planned residual load and hour-of-day and month
effects, exactly as analysis.py does for Germany. The coefficient on the shortfall is the share of a missing GW
that each source makes up. Net imports = Energy-Charts' cross-border trading as published: it equals load minus generation
(checked: correlation -0.99 with generation minus load), so positive means importing.

Usage: .venv/bin/python analysis_eu.py [cc,cc,...] [--years 2025]   writes eu_results.json
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import ols, EFF

ROOT = Path(__file__).parent
EU = ROOT / "data" / "eu"
TZ = "Europe/Brussels"          # EU gas day: 06:00-06:00 CET in every market area
SOURCES = {"act_fossil_gas": "Gas", "act_fossil_hard_coal": "Hard coal", "act_fossil_brown_coal_lignite": "Lignite",
           "net_imports": "Net imports", "act_hydro_water_reservoir": "Hydro reservoir",
           "act_hydro_pumped_storage": "Pumped storage", "act_nuclear": "Nuclear", "act_fossil_oil": "Oil",
           "act_biomass": "Biomass", "act_others": "Other"}


def load(cc, years=None):
    fs = sorted(EU.glob(f"{cc}_*.csv"))
    if years:
        fs = [f for f in fs if any(f.name.startswith(f"{cc}_{y}") for y in years)]
    if not fs:
        return None
    df = pd.concat([pd.read_csv(f, index_col=0) for f in fs])
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    df = df[~df.index.duplicated()].sort_index().apply(pd.to_numeric, errors="coerce")
    h = df.resample("1h").mean()
    col = lambda c: h[c] if c in h else pd.Series(0.0, index=h.index)
    for p in ("da", "act"):
        h[f"ren_{p}"] = col(f"{p}_wind_onshore").fillna(0) + col(f"{p}_wind_offshore").fillna(0) + col(f"{p}_solar").fillna(0)
    # if a country has no offshore forecast, leave its offshore actual out too, so the shortfall is like for like
    for t in ("wind_offshore", "solar", "wind_onshore"):
        if f"da_{t}" not in h and f"act_{t}" in h:
            h["ren_act"] -= h[f"act_{t}"].fillna(0)
    h["short"] = h["ren_da"] - h["ren_act"]
    # intraday forecast (if downloaded): use the day-ahead value for any part without an intraday series
    if any(c.startswith("id_") for c in h.columns):
        h["ren_id"] = sum((col(f"id_{t}") if f"id_{t}" in h else col(f"da_{t}")).fillna(0)
                          for t in ("wind_onshore", "wind_offshore", "solar") if f"da_{t}" in h)
        h["short_id"] = h["ren_da"] - h["ren_id"]
        if (h["short_id"].abs() < 1).mean() > 0.95:      # e.g. the Netherlands: "intraday" is a copy of day-ahead
            h["short_id"] = np.nan
        # a real intraday update tracks actual output at least as well as day-ahead; Italy's does not (0.89 vs 0.99)
        elif h["ren_id"].corr(h["ren_act"]) < h["ren_da"].corr(h["ren_act"]) - 0.02:
            h["short_id"] = np.nan
    h["resid_da"] = col("da_load") - h["ren_da"]
    if "act_cross_border_electricity_trading" in h:
        h["net_imports"] = h["act_cross_border_electricity_trading"]
    need = ["ren_da", "ren_act", "act_fossil_gas"] + (["da_load"] if "da_load" in h else [])
    h = h.dropna(subset=need)
    h = h[(h["ren_da"] > 0) & (h["ren_act"] > 0)]
    return h


def fill_shares(h):
    dh = pd.get_dummies(h.index.hour, drop_first=True).values.astype(float)
    dm = pd.get_dummies(h.index.month, drop_first=True).values.astype(float)
    X = [np.ones(len(h)), h["short"].values / 1000]
    nm = ["const", "short"]
    if h["resid_da"].abs().sum() > 0:
        X.append(h["resid_da"].values / 1000)
        nm.append("resid_da")
    X += list(dh.T) + list(dm.T)
    nm += [None] * (dh.shape[1] + dm.shape[1])
    out = {}
    for c, name in SOURCES.items():
        if c in h and h[c].notna().mean() > 0.9 and h[c].abs().mean() > 50:
            y = h[c].fillna(0).values / 1000
            co, _ = ols(y, X, nm)
            out[name] = {"b": co["short"]["b"], "t": co["short"]["t"]}
    return out


def summary(cc, h):
    sh = fill_shares(h)
    g = sh.get("Gas", {"b": np.nan, "t": np.nan})
    daily = h["short"].groupby((h.index - pd.Timedelta(hours=6)).date).mean() / 1000
    return {"cc": cc, "hours": int(len(h)), "period": [str(h.index.min().date()), str(h.index.max().date())],
            "gas_share": g["b"], "gas_t": g["t"], "shares": sh,
            "avg_gas_gw": float(h["act_fossil_gas"].mean() / 1000), "avg_load_gw": float(h["act_load"].mean() / 1000) if "act_load" in h else None,
            "avg_ren_gw": float(h["ren_act"].mean() / 1000), "short_sd_gw": float(h["short"].std() / 1000),
            "daily_short_sd_gw": float(daily.std()),
            # typical day's extra gas burn from forecast misses: share x daily shortfall SD x 24 h / efficiency
            "extra_gas_sd_gwh": float(g["b"] * daily.std() * 24 / EFF)}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    years = None
    if "--years" in sys.argv:
        years = sys.argv[sys.argv.index("--years") + 1].split(",")
        args = [a for a in args if a not in years]
    ccs = args[0].split(",") if args else sorted({f.name.split("_")[0] for f in EU.glob("*_*.csv")})
    res = []
    for cc in ccs:
        h = load(cc, years)
        if h is None or len(h) < 500:
            print(cc, "no data")
            continue
        s = summary(cc, h)
        res.append(s)
        top = sorted(s["shares"].items(), key=lambda kv: -kv[1]["b"])[:4]
        print(f"{cc}: gas {s['gas_share']:.0%} (t {s['gas_t']:.0f}), extra gas SD {s['extra_gas_sd_gwh']:.0f} GWh/d, "
              f"shortfall SD {s['daily_short_sd_gw']:.2f} GW/day | " + ", ".join(f"{k} {v['b']:.0%}" for k, v in top))
    out = ROOT / ("eu_results.json" if not years else f"eu_results_{'_'.join(years)}.json")
    out.write_text(json.dumps(res, default=float))
