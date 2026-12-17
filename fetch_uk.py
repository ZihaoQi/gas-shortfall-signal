"""Download UK (Great Britain) power and gas data and convert it to the format of data/eu/<cc>_<YYYY>H<n>.csv.

Power: Elexon Insights API (https://data.elexon.co.uk/bmrs/api/v1), no key needed, at most 7 days per request
  WINDFOR  wind forecast for transmission-connected wind, every publication kept (8 a day, 48 h ahead)
  FUELHH   actual generation by fuel, half-hourly (CCGT, OCGT, WIND, NUCLEAR, COAL, interconnectors INT*)
  NDF      national demand forecast
  Because every forecast publication is stored, the UK forecasts are true point-in-time:
    day-ahead = latest publication at or before 16:00 UTC the day before the gas day
    intraday  = latest publication at or before 09:00 UTC on the gas day (10:00 CET)
  UK solar is almost all small rooftop and field systems not metered here, so the UK shortfall is wind only.
Gas: National Gas Transmission data portal (https://data.nationalgas.com), documented download API
  SAP (system average price, p/kWh), SMP buy and sell, and National Gas's balancing trades (NBP title and
  physical), bought and sold, the day before and in each 6-hour block of the gas day.

Usage: .venv/bin/python fetch_uk.py 2023 2026
"""
import sys, time, io, datetime as dt
from pathlib import Path
import requests
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "uk"
EU = ROOT / "data" / "eu"
RAW.mkdir(parents=True, exist_ok=True)
EL = "https://data.elexon.co.uk/bmrs/api/v1"
NG = "https://data.nationalgas.com/api/find-gas-data-download"
UA = {"User-Agent": "research-script/1.0 (gas-shortfall-signal)"}

NG_IDS = {"PUBOB603": "sap", "PUBOB604": "smp_buy", "PUBOB605": "smp_sell"}
for kind, buy0, sell0 in [("title", 2756, 2616), ("phys", 2766, 2626)]:
    for i, blk in enumerate(["dm1", "h0_6", "h6_12", "h12_18", "h18_24"]):
        NG_IDS[f"PUBOB{buy0 + 2 * i}"] = f"{kind}_buy_{blk}"
        NG_IDS[f"PUBOB{sell0 + 2 * i}"] = f"{kind}_sell_{blk}"


def get(url, params, tries=6, as_json=True):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=120)
            if r.status_code == 200:
                return r.json() if as_json else r.text
            print("  HTTP", r.status_code, url.split("/")[-1], params, flush=True)
            if r.status_code == 429:
                time.sleep(30 * (i + 1))
                continue
        except requests.RequestException as e:
            print("  error", e, flush=True)
        time.sleep(3 * (i + 1))
    return None


def weeks(y0, y1, step=7):
    d = dt.date(y0, 1, 1) - dt.timedelta(days=2)          # day-ahead forecasts for 1 Jan are published in December
    end = min(dt.date(y1, 12, 31), dt.date.today() - dt.timedelta(days=1))
    while d <= end:
        yield d, min(d + dt.timedelta(days=step - 1), end)
        d += dt.timedelta(days=step)


def fetch_elexon(y0, y1):
    for name, dateparams in [("WINDFOR", "publish"), ("FUELHH", "settlement"), ("NDF", "publish")]:
        out = RAW / f"{name}_{y0}_{y1}.csv"
        if out.exists() and out.stat().st_size > 10:
            continue
        rows = []
        # NDF's /datasets endpoint rejects windows over 1 day; its /stream endpoint takes 3
        url, step = (f"{EL}/datasets/{name}/stream", 3) if name == "NDF" else (f"{EL}/datasets/{name}", 7)
        for a, b in weeks(y0, y1, step):
            if dateparams == "publish":
                p = {"publishDateTimeFrom": f"{a}T00:00Z", "publishDateTimeTo": f"{b + dt.timedelta(days=1)}T00:00Z", "format": "json"}
            else:
                p = {"settlementDateFrom": a.isoformat(), "settlementDateTo": b.isoformat(), "format": "json"}
            js = get(url, p)
            if isinstance(js, list):
                rows.extend(js)
            elif js and js.get("data"):
                rows.extend(js["data"])
            time.sleep(0.3)
        df = pd.DataFrame(rows)
        df.to_csv(out, index=False)
        print(f"  {out.name}: {len(df)} rows", flush=True)


def fetch_ng(y0, y1):
    out = RAW / f"nationalgas_{y0}_{y1}.csv"
    if out.exists():
        return
    parts = []
    ids = list(NG_IDS)
    for y in range(y0, y1 + 1):
        for k in range(0, len(ids), 8):
            txt = get(NG, {"applicableFor": "Y", "dateFrom": f"{y}-01-01", "dateTo": f"{y}-12-31", "dateType": "GASDAY",
                           "latestFlag": "Y", "ids": ",".join(ids[k:k + 8]), "type": "CSV"}, as_json=False)
            if txt and txt.strip():
                parts.append(pd.read_csv(io.StringIO(txt)))
            time.sleep(1)
    df = pd.concat(parts)
    df.to_csv(out, index=False)
    print(f"  {out.name}: {len(df)} rows", flush=True)


def vintage(df, value, cutoff_fn):
    """For each target time keep the latest publication made at or before the cutoff for its gas day."""
    d = df[["publishTime", "startTime", value]].copy()
    d["publishTime"] = pd.to_datetime(d["publishTime"], utc=True)
    d["startTime"] = pd.to_datetime(d["startTime"], utc=True)
    gd = (d["startTime"] - pd.Timedelta(hours=5)).dt.normalize()   # UK gas day starts 05:00 UTC (06:00 CET)
    d = d[d["publishTime"] <= cutoff_fn(gd)]
    d = d.sort_values("publishTime").groupby("startTime").tail(1)
    return d.set_index("startTime")[value].sort_index()


def build(y0, y1):
    wf = pd.read_csv(RAW / f"WINDFOR_{y0}_{y1}.csv")
    fh = pd.read_csv(RAW / f"FUELHH_{y0}_{y1}.csv")
    nd = pd.read_csv(RAW / f"NDF_{y0}_{y1}.csv")
    da_cut = lambda gd: gd - pd.Timedelta(days=1) + pd.Timedelta(hours=16)
    id_cut = lambda gd: gd + pd.Timedelta(hours=9)
    da_w = vintage(wf, "generation", da_cut).resample("1h").mean()
    id_w = vintage(wf, "generation", id_cut).resample("1h").mean()
    da_l = vintage(nd, "demand", da_cut).resample("1h").mean()
    fh["startTime"] = pd.to_datetime(fh["startTime"], utc=True)
    fh = fh.drop_duplicates(["startTime", "fuelType"], keep="last")
    p = fh.pivot_table(index="startTime", columns="fuelType", values="generation", aggfunc="mean").resample("1h").mean()
    col = lambda c: p[c] if c in p else 0.0
    ints = [c for c in p.columns if c.startswith("INT")]
    out = pd.DataFrame(index=p.index)
    out["act_fossil_gas"] = col("CCGT") + col("OCGT")
    out["act_fossil_hard_coal"] = col("COAL")
    out["act_nuclear"] = col("NUCLEAR")
    out["act_biomass"] = col("BIOMASS")
    out["act_hydro_pumped_storage"] = col("PS")
    out["act_hydro_water_reservoir"] = col("NPSHYD")
    out["act_fossil_oil"] = col("OIL")
    out["act_others"] = col("OTHER")
    out["act_cross_border_electricity_trading"] = p[ints].sum(axis=1)   # positive = imports
    out["act_wind_onshore"] = col("WIND")                              # all metered wind, onshore and offshore
    gen = [c for c in out.columns if c.startswith("act_") and c != "act_cross_border_electricity_trading"]
    out["act_load"] = out[gen].sum(axis=1) + out["act_cross_border_electricity_trading"]
    out["da_wind_onshore"] = da_w
    out["id_wind_onshore"] = id_w
    out["da_load"] = da_l
    # the D-1 16:00 forecast stops short of 04:00 UTC at the end of the gas day: fill that single hour from its neighbours
    out["da_load"] = out["da_load"].interpolate(limit=2, limit_area="inside")
    out.index.name = "ts"
    for y in range(y0, y1 + 1):
        for h, (a, b) in enumerate([(f"{y}-01-01", f"{y}-07-01"), (f"{y}-07-01", f"{y + 1}-01-01")], 1):
            part = out[(out.index >= pd.Timestamp(a, tz="UTC")) & (out.index < pd.Timestamp(b, tz="UTC"))]
            if len(part):
                part.to_csv(EU / f"uk_{y}H{h}.csv")
    print("  built data/eu/uk_*.csv:", len(out), "hours;", out[["act_wind_onshore", "da_wind_onshore", "id_wind_onshore",
          "act_fossil_gas", "da_load", "act_load"]].mean().round(0).to_dict(), flush=True)


if __name__ == "__main__":
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    fetch_ng(y0, y1)
    fetch_elexon(y0, y1)
    build(y0, y1)
