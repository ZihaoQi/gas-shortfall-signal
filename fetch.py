"""Download the free data used by the renewables-shortfall signal.

Sources
- Energy-Charts API (Fraunhofer ISE), https://api.energy-charts.info, no key needed:
  German wind/solar/load day-ahead and intraday forecasts, and actual generation by fuel (15-min, MW).
- Yahoo Finance chart API: TTF front-month (NYMEX look-alike listing, symbol TTF=F), daily and hourly.

Everything is cached as CSV in data/; re-running only fetches missing months.
Usage: .venv/bin/python fetch.py [start YYYY-MM] [end YYYY-MM]
"""
import sys, time, json, datetime as dt
from pathlib import Path
import requests
import pandas as pd

DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)
EC = "https://api.energy-charts.info/v2"
UA = {"User-Agent": "research-script/1.0 (gas-shortfall-signal)"}
FORECASTS = [("wind_onshore", "day-ahead"), ("wind_offshore", "day-ahead"), ("solar", "day-ahead"), ("load", "day-ahead"),
             ("wind_onshore", "intraday"), ("wind_offshore", "intraday"), ("solar", "intraday")]
ACTUAL = ["wind_onshore", "wind_offshore", "solar", "load", "fossil_gas", "fossil_hard_coal", "fossil_brown_coal_lignite"]


def get(url, params, tries=6):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=90)
            if r.status_code == 200:
                return r.json()
            print("  HTTP", r.status_code, params.get("production_type", "actual"), params.get("start"))
            if r.status_code == 429:
                time.sleep(20 * (i + 1))
                continue
        except requests.RequestException as e:
            print("  error", e)
        time.sleep(3 * (i + 1))
    return None


def frame(js, rename=None):
    rows = [{"ts": d["timestamp"], **(d.get("values") or {})} for d in js.get("data", [])]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.set_index("ts")
    if rename:
        df = df.rename(columns=rename)
    return df.apply(pd.to_numeric, errors="coerce")


def month_range(a, b):
    y, m = map(int, a.split("-"))
    Y, M = map(int, b.split("-"))
    while (y, m) <= (Y, M):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def fetch_month(y, m):
    out = DATA / f"de_{y}-{m:02d}.csv"
    today = dt.date.today()
    last = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1))
    complete = last < today - dt.timedelta(days=2)
    if out.exists() and complete:
        return
    start, end = f"{y}-{m:02d}-01", min(last, today - dt.timedelta(days=1)).isoformat()
    parts = []
    js = get(f"{EC}/public_power", {"country": "de", "start": start, "end": end})
    if js:
        a = frame(js)
        parts.append(a[[c for c in ACTUAL if c in a.columns]].add_prefix("act_"))
    for ptype, ftype in FORECASTS:
        js = get(f"{EC}/public_power_forecast", {"country": "de", "production_type": ptype, "forecast_type": ftype, "start": start, "end": end})
        if js:
            f = frame(js)
            if not f.empty:
                parts.append(f.iloc[:, :1].set_axis([f"{'da' if ftype == 'day-ahead' else 'id'}_{ptype}"], axis=1))
        time.sleep(1.5)
    if not parts:
        print("  no data", y, m)
        return
    df = pd.concat(parts, axis=1).sort_index()
    df.to_csv(out)
    print(f"  {out.name}: {len(df)} rows, {df.notna().mean().round(2).to_dict()}")


def fetch_ttf():
    for rng, iv in [("5y", "1d"), ("730d", "1h")]:
        js = get("https://query1.finance.yahoo.com/v8/finance/chart/TTF=F", {"range": rng, "interval": iv})
        if not js:
            continue
        r = js["chart"]["result"][0]
        q = r["indicators"]["quote"][0]
        df = pd.DataFrame({"ts": pd.to_datetime(r["timestamp"], unit="s", utc=True), "open": q["open"], "high": q["high"],
                           "low": q["low"], "close": q["close"], "volume": q["volume"]}).dropna(subset=["close"])
        df.to_csv(DATA / f"ttf_{iv}.csv", index=False)
        print(f"  ttf_{iv}.csv: {len(df)} rows {df.ts.min()} → {df.ts.max()}")


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "2023-01"
    b = sys.argv[2] if len(sys.argv) > 2 else dt.date.today().strftime("%Y-%m")
    for y, m in month_range(a, b):
        print("month", y, m)
        fetch_month(y, m)
    fetch_ttf()
