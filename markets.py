"""Load gas-market data, one row per gas day, for each market area that publishes it for free.

Germany (THE)   data/the/*.csv           user-downloaded THE imbalance-price export (see analysis_the.py)
France (NaTran) data/natran/*.csv        https://smart.natrangroupe.com/api/v1/en/prix_bourse/export/ZONE.csv
Spain (MIBGAS)  data/mibgas/*.xlsx       https://www.mibgas.es/en/file-access (MIBGAS_Data_<year>.xlsx)
UK (National Gas) data/uk/nationalgas_*.csv  fetch_uk.py: SAP, SMP buy/sell and National Gas balancing trades

Common columns
  tso_buy      the grid operator bought gas to balance the system that day (system short)
  tso_sell     it sold gas (system long)
  px           a daily within-day price for the hub (€/MWh)
Market-specific columns
  FR net_mwh       NaTran's net balancing purchases (purchases minus sales, MWh)
  ES wd, wd_last, da   within-day reference and last price for the gas day, and the day-ahead price for the same
                       gas day (traded the day before). wd - da is how far the market moved once the day started.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent / "data"


def the():
    f = sorted((ROOT / "the").glob("*.csv"))[0]
    t = pd.read_csv(f, sep=";", na_values=["n/a"])
    t.columns = ["gasday", "neg", "pos", "sys_buy", "sys_sell", "vtp", "vtp_p2", "vtp_m2"]
    t["gasday"] = pd.to_datetime(t["gasday"], format="%d/%m/%Y")
    t = t.set_index("gasday").sort_index()
    return pd.DataFrame({"tso_buy": t["sys_buy"].notna(), "tso_sell": t["sys_sell"].notna(), "px": t["vtp"],
                         "buy_px": t["sys_buy"]})


def natran():
    f = sorted((ROOT / "natran").glob("*.csv"), key=lambda p: p.stat().st_size)[-1]
    t = pd.read_csv(f, sep=";", encoding="utf-8-sig")
    t.columns = [c.strip() for c in t.columns]
    t["gasday"] = pd.to_datetime(t["Date"], format="%d/%m/%Y")
    t = t.set_index("gasday").sort_index()
    net = pd.Series(0.0, index=t.index)
    buy = pd.Series(False, index=t.index)
    sell = pd.Series(False, index=t.index)
    for k in ["1st", "2nd", "3rd", "4th", "5th", "Locational"]:
        q = pd.to_numeric(t.get(f"Quantity_NaTran_{k}_intervention"), errors="coerce").fillna(0)
        d = t.get(f"Direction_NaTran_{k}_intervention", pd.Series("", index=t.index)).fillna("").astype(str).str.upper()
        sgn = np.where(d.str.startswith("PURCH"), 1, np.where(d.str.startswith("SELL"), -1, 0))
        net += q * sgn
        buy |= (q > 0) & (sgn > 0)
        sell |= (q > 0) & (sgn < 0)
    return pd.DataFrame({"tso_buy": buy, "tso_sell": sell, "px": pd.to_numeric(t["Average_price"], errors="coerce"),
                         "buy_px": pd.to_numeric(t["Marginal_buying_price"], errors="coerce"), "net_mwh": net})


def mibgas():
    trades, imb = [], []
    for f in sorted((ROOT / "mibgas").glob("MIBGAS_Data_*.xlsx")):
        x = pd.read_excel(f, sheet_name=None)
        tr = next(v for k, v in x.items() if k.startswith("Trading Data PVB&VTP"))
        im = next(v for k, v in x.items() if k.startswith("Prices PVB&VTP Imbalances"))
        trades.append(tr)
        imb.append(im)
    tr = pd.concat(trades)
    tr.columns = [str(c).split("\n")[0].strip() for c in tr.columns]
    tr = tr[tr["Area"] == "ES"]
    tr["day"] = pd.to_datetime(tr["First Day Delivery"])
    wd = tr[tr["Product"] == "GWDES"].drop_duplicates("day").set_index("day")
    da = tr[tr["Product"] == "GDAES_D+1"].drop_duplicates("day").set_index("day")
    im = pd.concat(imb)
    im.columns = [str(c).split("\n")[0].strip() for c in im.columns]
    im = im[im["Zone"] == "ES"].copy()
    im["day"] = pd.to_datetime(im["Date"])
    im = im.drop_duplicates("day").set_index("day").sort_index()
    out = pd.DataFrame(index=im.index)
    out["tso_buy"] = pd.to_numeric(im["TSO highest purchase price for balancing actions"], errors="coerce").notna()
    out["tso_sell"] = pd.to_numeric(im["TSO lowest sale price for balancing actions"], errors="coerce").notna()
    out["wd"] = pd.to_numeric(wd["Reference Price"], errors="coerce")
    out["wd_last"] = pd.to_numeric(wd["Last Price"], errors="coerce")
    out["da"] = pd.to_numeric(da["Reference Price"], errors="coerce")
    out["px"] = out["wd"]
    out["buy_px"] = pd.to_numeric(im["Marginal purchase price"], errors="coerce")
    return out.sort_index()


EUR_PER_GBP = 1.16     # fixed rate: only price changes are tested, so the exact rate barely matters


def national_gas():
    f = sorted((ROOT / "uk").glob("nationalgas_*.csv"))[-1]
    t = pd.read_csv(f)
    t["gasday"] = pd.to_datetime(t["Applicable For"], format="%d/%m/%Y")
    t["Value"] = pd.to_numeric(t["Value"], errors="coerce")
    t = t.sort_values("Applicable At").drop_duplicates(["gasday", "Data Item"], keep="last")
    w = t.pivot_table(index="gasday", columns="Data Item", values="Value", aggfunc="last").sort_index()
    pick = lambda *k: [c for c in w.columns if all(x in c for x in k)]
    p2e = 10 * EUR_PER_GBP                     # p/kWh -> GBP/MWh -> EUR/MWh
    out = pd.DataFrame(index=w.index)
    out["px"] = w[pick("SAP, Actual Day")[0]] * p2e
    out["buy_px"] = w[pick("SMP Buy, Actual Day")[0]] * p2e
    buy = w[pick("Quantity", "Buy")].fillna(0).sum(axis=1)
    sell = w[pick("Quantity", "Sell")].fillna(0).sum(axis=1)
    out["tso_buy"] = buy > 0
    out["tso_sell"] = sell > 0
    out["net_mwh"] = buy - sell
    for blk, key in [("D-1", "dm1"), ("0 to 6", "h0_6"), ("6 to 12", "h6_12"), ("12 to 18", "h12_18"), ("18 to 24", "h18_24")]:
        b = w[pick("Quantity", blk, "Buy")].fillna(0).sum(axis=1)
        s_ = w[pick("Quantity", blk, "Sell")].fillna(0).sum(axis=1)
        out[f"buy_{key}"] = b > 0
        out[f"sell_{key}"] = s_ > 0
    return out


LOADERS = {"de": the, "fr": natran, "es": mibgas, "uk": national_gas}

if __name__ == "__main__":
    for k, f in LOADERS.items():
        d = f()
        print(k, d.index.min().date(), d.index.max().date(), len(d), "| buy", round(d.tso_buy.mean(), 3),
              "sell", round(d.tso_sell.mean(), 3), "| px", round(d.px.mean(), 2))
        print(d.tail(3).round(2).to_string())
