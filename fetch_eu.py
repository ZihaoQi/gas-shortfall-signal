"""Download Energy-Charts power data for any European country, in half-year chunks.

Same series as fetch.py (day-ahead and intraday wind and solar forecasts, day-ahead load forecast, actual
generation by fuel), but every fuel the API returns is kept, including cross-border trading (net imports).
Files: data/eu/<cc>_<YYYY>H<1|2>.csv. Re-running skips finished chunks.

Usage: .venv/bin/python fetch_eu.py nl,it,es 2025 2025 [--no-id | --id-only]
"""
import sys, time, datetime as dt
from pathlib import Path
import pandas as pd
import requests
from fetch import frame, EC, FORECASTS, UA

SKIP_ID = "--no-id" in sys.argv     # screening: the intraday forecast is not needed to measure fill shares
ID_ONLY = "--id-only" in sys.argv   # add intraday forecasts to chunks already downloaded with --no-id
PAUSE = 4


def get(url, params, tries=8):
    """Like fetch.get, but waits longer on HTTP 429 (Energy-Charts rate-limits bursts)."""
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                wait = 45 * (i + 1)
                print(f"  429 on {params.get('production_type', 'actual')} {params.get('start')}, waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            print("  HTTP", r.status_code, params, flush=True)
            if r.status_code in (400, 404, 422):
                return None
        except requests.RequestException as e:
            print("  error", e, flush=True)
        time.sleep(5 * (i + 1))
    return None

OUT = Path(__file__).parent / "data" / "eu"
OUT.mkdir(parents=True, exist_ok=True)


def add_id(cc, y, half):
    out = OUT / f"{cc}_{y}H{half}.csv"
    if not out.exists():
        return
    df = pd.read_csv(out, index_col=0)
    if any(c.startswith("id_") for c in df.columns):
        return
    start = dt.date(y, 1 if half == 1 else 7, 1).isoformat()
    end = pd.to_datetime(df.index.max(), utc=True).date().isoformat()
    for ptype, ftype in FORECASTS:
        if ftype != "intraday":
            continue
        js = get(f"{EC}/public_power_forecast", {"country": cc, "production_type": ptype, "forecast_type": ftype,
                                                  "start": start, "end": end})
        time.sleep(PAUSE)
        if js:
            f = frame(js)
            if not f.empty:
                f = f.iloc[:, :1].set_axis([f"id_{ptype}"], axis=1)
                f.index = f.index.astype(str)
                df = df.join(f, how="left")
    df.to_csv(out)
    print(f"  {out.name}: id columns {[c for c in df.columns if c.startswith('id_')]}", flush=True)


def fetch_chunk(cc, y, half):
    if ID_ONLY:
        return add_id(cc, y, half)
    out = OUT / f"{cc}_{y}H{half}.csv"
    today = dt.date.today()
    start = dt.date(y, 1 if half == 1 else 7, 1)
    last = dt.date(y, 6, 30) if half == 1 else dt.date(y, 12, 31)
    if start >= today:
        return
    complete = last < today - dt.timedelta(days=2)
    if out.exists() and complete:
        return
    end = min(last, today - dt.timedelta(days=1))
    parts = []
    js = get(f"{EC}/public_power", {"country": cc, "start": start.isoformat(), "end": end.isoformat()})
    if not js:
        print("  FAILED actuals, not saved", cc, y, half, flush=True)
        return
    parts.append(frame(js).add_prefix("act_"))
    time.sleep(PAUSE)
    for ptype, ftype in FORECASTS:
        if SKIP_ID and ftype == "intraday":
            continue
        js = get(f"{EC}/public_power_forecast", {"country": cc, "production_type": ptype, "forecast_type": ftype,
                                                  "start": start.isoformat(), "end": end.isoformat()})
        if js:
            f = frame(js)
            if not f.empty:
                parts.append(f.iloc[:, :1].set_axis([f"{'da' if ftype == 'day-ahead' else 'id'}_{ptype}"], axis=1))
        elif ptype != "wind_offshore":     # offshore is missing for land-locked countries; anything else is a failure
            print("  FAILED", ptype, ftype, "not saved", cc, y, half, flush=True)
            return
        time.sleep(PAUSE)
    if not parts:
        print("  no data", cc, y, half, flush=True)
        return
    df = pd.concat(parts, axis=1).sort_index()
    df.to_csv(out)
    print(f"  {out.name}: {len(df)} rows, cols {list(df.columns)}", flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    ccs = a[0].split(",")
    y0, y1 = int(a[1]), int(a[2])
    for cc in ccs:
        for y in range(y0, y1 + 1):
            for h in (1, 2):
                print("chunk", cc, y, h, flush=True)
                fetch_chunk(cc, y, h)
