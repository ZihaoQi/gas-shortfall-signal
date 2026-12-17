# Do wind forecast misses move short-term European gas?

Every evening the power market plans the next day around a wind and solar forecast. When output falls short, gas plants
fill part of the gap and burn gas nobody bought the day before. This project follows that chain through four years of
public data (2023–2026) for **9 European power markets and 5 gas grid operators**. It asks whether the miss shows up
in gas grids and hub prices early enough for a short-term gas trader to act on it.

**[Interactive report](https://YOUR-USERNAME.github.io/gas-shortfall-signal/)** ·
**[Two-page brief (PDF)](brief/gas-shortfall-signal-brief.pdf)**

## Key findings

| | |
|---|---|
| **86%** | of a UK wind shortfall is filled by gas plants (Italy 89%, Spain 38%, Netherlands 35%, Germany 16%) |
| **±78 GWh** | typical daily swing in Europe's extra gas burn from forecast misses, most of it from the UK |
| **t = 3.0** | UK misses known at 10:00 move the NBP price: +€0.07/MWh per GW of shortfall |
| **≈ €0** | earned by simple daily trading rules after costs: the edge, if any, is intraday |

<img src="docs/img/gas_share.png" width="420" alt="Share of a renewables shortfall filled by gas plants, by country"> <img src="docs/img/uk_quintiles.png" width="400" alt="National Gas buying and selling by UK wind shortfall quintile">

## The chain, step by step

1. **Forecasts miss, and gas fills part of the gap: yes.** 86–89% in the UK and Italy, about a third in Spain and Benelux,
   11–16% in Germany, France, Poland and Austria, where imports, coal or hydro take the rest.
2. **The miss is visible by 10:00: partly.** Output is published about an hour late, so a trader at 10:00 sees
   06:00–09:00. That predicts the rest of the day with a correlation of 0.33 (Netherlands) to 0.72 (UK).
3. **The gas grid goes short: yes in the UK and Germany.** National Gas buys more often on UK shortfall days
   (+3.0 pp per GW, t 4.0) and sells less often; THE does the same in Germany (t 2.8). The Dutch grid runs long, and a
   Dutch shortfall makes THE *less* likely to buy (t −5.0).
4. **Gas prices move: yes, but small.** Only the UK's own miss moves its own hub. Elsewhere it takes Europe's misses added
   together: +€0.14/MWh at PEG on a typical day (t 3.2), +€0.11 on next-day THE (t 3.2).
5. **A trader can make money: not on daily data.** The best rule, buying next-day NBP after a large Europe-wide
   shortfall, is right 56% of the time at +€0.13/MWh after costs, which could be luck (t 1.7).

## How it was tested

- **No look-ahead.** Signals use only data published by 10:00, on gas days (06:00–06:00). UK forecasts are taken
  point-in-time from every published version. Assuming one more hour were known would overstate persistence (Germany:
  0.61 against an honest 0.53).
- **Many tests, strict bar.** Each signal is tested against 16 outcomes for 10 regions (160 tests per signal type),
  with heteroskedasticity-robust standard errors (Newey–West for hourly data) and a Bonferroni threshold (|t| > 3.6).
  27 morning tests have |t| > 2, where chance would give about 7.
- **Robustness.** By year and season, with weekday effects removed, with the most extreme 2% of days dropped, and
  leaving out each country in turn.
- **Costs.** Rules pay €0.05/MWh (TTF) or €0.10/MWh (hubs) per trade. A TTF rule that looked profitable (58% right,
  +€0.24/MWh) fell to 53% and +€0.10 once the UK joined the Europe total.

## Limits

- Prices are daily; any reaction likely happens within hours. The next test is hourly within-day trades at NBP, TTF and
  THE, timed to when output data is published.
- Outside the UK, actual output is the later, revised figure, and archived intraday forecasts may be later than what was
  known at 10:00. `record_vintages.py` records point-in-time snapshots for future backtests.
- Italy's published actuals track its day-ahead forecast almost perfectly (r 0.99), so they may be partly modelled.
  Italian gas prices are not included (GME data needs API registration).
- UK: wind only (UK solar is mostly unmetered). The wind forecast runs about 1.1 GW above metered output, partly from
  wind farms paid to switch off behind grid constraints. NBP prices use a fixed €1.16/£.

## Repository

| File | What it does |
|---|---|
| `fetch.py`, `fetch_eu.py`, `fetch_uk.py` | Download power data (Energy-Charts, Elexon), TTF and UK gas data (National Gas) |
| `markets.py` | Loaders for grid-operator data: THE, NaTran, MIBGAS/Enagás, National Gas |
| `analysis.py`, `analysis_the.py` | Germany: gas-burn link, morning persistence, THE balancing |
| `analysis_eu.py`, `analysis_markets.py` | Gas share by country, the Europe total, own-hub and grid tests |
| `robust_eu.py`, `nextday_eu.py` | Robustness of the Europe-wide result; next-day (tradable) tests and rules after costs |
| `analysis_nl.py` | Netherlands: hourly grid position and GTS balancing actions |
| `analysis_all.py` | Every signal against every outcome, with the multiple-testing bar |
| `build_report.py` | Assembles `docs/data.json` for the interactive report in `docs/` |
| `brief/` | Static figures and the two-page PDF brief |

## Run it

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python fetch.py 2023-01 2026-12                           # Germany + TTF → data/
.venv/bin/python fetch_eu.py it,nl,es,be,fr,pl,at 2023 2026         # other countries → data/eu/ (rate-limited, slow)
.venv/bin/python fetch_uk.py 2023 2026                              # UK power + National Gas → data/uk/, data/eu/
.venv/bin/python analysis.py && .venv/bin/python analysis_the.py
.venv/bin/python analysis_markets.py && .venv/bin/python robust_eu.py
.venv/bin/python nextday_eu.py && .venv/bin/python analysis_nl.py
.venv/bin/python analysis_all.py && .venv/bin/python build_report.py
.venv/bin/python brief/make_figures.py && .venv/bin/python brief/build_brief.py <github-username>
```

Raw data is not included. Four sources need a manual download into `data/` because they have no open API:

- THE imbalance prices: tradinghub.eu → `data/the/`
- GTS System Balance Signal and Balancing Actions: dataport.gasunie.nl → `data/gts/`
- NaTran balancing prices: export from smart.natrangroupe.com → `data/natran/`
- MIBGAS yearly files: mibgas.es → `data/mibgas/`

## Data sources

- **Power:** [Energy-Charts](https://api.energy-charts.info) (Fraunhofer ISE) for DE, IT, NL, ES, BE, FR, PL and AT;
  [Elexon Insights](https://data.elexon.co.uk/bmrs/api/v1) for the UK (WINDFOR, FUELHH, NDF).
- **Gas:** Trading Hub Europe (DE), NaTran (FR), MIBGAS and Enagás (ES), Gasunie Transport Services (NL),
  [National Gas](https://data.nationalgas.com) (UK); TTF front-month from Yahoo Finance.

Independent portfolio project, not affiliated with any company or data provider named.
