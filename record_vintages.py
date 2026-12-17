"""Point-in-time recorder: save what the public data said at the moment it was published.

The historical backtest has two biases free archives cannot remove: actual output is the later, revised value,
and the intraday forecast archive may hold a later update than the one a trader saw at 10:00. The fix is to
record every vintage from now on. Each run saves today's and tomorrow's forecasts and the latest
actuals to data/vintages/<cc>/<YYYY-MM-DD>/<HHMMSS>Z.csv with a fetched_at column. A backtest then filters fetched_at <= decision time.

Run every 15 minutes, e.g. with cron:
  */15 * * * * cd /path/to/gas-shortfall-signal && .venv/bin/python record_vintages.py de,nl,it >> data/vintages/log.txt 2>&1
"""
import sys, time, datetime as dt
from pathlib import Path
import pandas as pd
from fetch import get, frame, EC, FORECASTS

OUT = Path(__file__).parent / "data" / "vintages"
OUT.mkdir(parents=True, exist_ok=True)


def snapshot(cc):
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    today = dt.date.today()
    start, end = today.isoformat(), (today + dt.timedelta(days=1)).isoformat()
    parts = []
    js = get(f"{EC}/public_power", {"country": cc, "start": start, "end": end})
    if js:
        a = frame(js)
        parts.append(a.add_prefix("act_"))
    for ptype, ftype in FORECASTS:
        js = get(f"{EC}/public_power_forecast", {"country": cc, "production_type": ptype, "forecast_type": ftype,
                                                  "start": start, "end": end})
        if js:
            f = frame(js)
            if not f.empty:
                parts.append(f.iloc[:, :1].set_axis([f"{'da' if ftype == 'day-ahead' else 'id'}_{ptype}"], axis=1))
        time.sleep(1.5)
    if not parts:
        print(now.isoformat(), cc, "no data", flush=True)
        return
    df = pd.concat(parts, axis=1).sort_index()
    df.insert(0, "fetched_at", now.isoformat())
    d = OUT / cc / today.isoformat()
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{now.strftime('%H%M%S')}Z.csv")   # one file per snapshot: columns can differ between runs
    print(now.isoformat(), cc, len(df), "rows", flush=True)


if __name__ == "__main__":
    for cc in (sys.argv[1] if len(sys.argv) > 1 else "de").split(","):
        snapshot(cc)
