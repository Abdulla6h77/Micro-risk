from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


SECTOR_ETFS = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financials": "XLF",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Materials": "XLB",
    "ConsumerDisc": "XLY",
    "ConsumerStap": "XLP",
    "Utilities": "XLU",
    "RealEstate": "XLRE",
    "Communications": "XLC",
}

TARIFF_BASELINES = {
    "Technology": 18.0,
    "Healthcare": 6.5,
    "Financials": 4.0,
    "Energy": 7.5,
    "Industrials": 14.5,
    "Materials": 16.0,
    "ConsumerDisc": 12.0,
    "ConsumerStap": 8.5,
    "Utilities": 2.5,
    "RealEstate": 3.0,
    "Communications": 5.0,
}

NOAA_TYPES = [
    "Severe Storm",
    "Hurricane",
    "Flood",
    "Winter Storm",
    "Wildfire",
    "Drought",
]


def _weekly_dates(start_date: str | datetime, end_date: str | datetime) -> pd.DatetimeIndex:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    return pd.date_range(start=start, end=end, freq="W-FRI")


def generate_fallback_fred(start_date: str, end_date: str) -> pd.DataFrame:
    dates = _weekly_dates(start_date, end_date)
    if len(dates) == 0:
        return pd.DataFrame(
            columns=["date", "yield_curve", "unemployment", "cpi", "fed_rate", "pmi", "retail_sales"]
        )

    rng = np.random.default_rng(42)
    t = np.linspace(0, 1, len(dates))

    df = pd.DataFrame(
        {
            "date": dates,
            "yield_curve": np.clip(1.8 - 2.4 * t + rng.normal(0, 0.18, len(dates)), -1.0, 2.5),
            "unemployment": np.clip(3.8 + 1.4 * np.sin(2 * np.pi * t * 1.6) + rng.normal(0, 0.18, len(dates)), 3.0, 10.0),
            "cpi": np.clip(2.0 + 4.8 * np.exp(-((t - 0.52) ** 2) / 0.05) + rng.normal(0, 0.22, len(dates)), 1.0, 9.0),
            "fed_rate": np.clip(0.25 + 5.0 * np.sin(np.pi * np.clip(t, 0, 0.9)) + rng.normal(0, 0.14, len(dates)), 0.0, 5.5),
            "pmi": np.clip(54 - 8 * np.sin(2 * np.pi * t * 1.1) + rng.normal(0, 1.3, len(dates)), 40, 65),
            "retail_sales": np.clip(2.0 + 4.0 * np.sin(2 * np.pi * t * 1.2) + rng.normal(0, 1.2, len(dates)), -5, 10),
        }
    )
    return df.round(
        {
            "yield_curve": 3,
            "unemployment": 2,
            "cpi": 2,
            "fed_rate": 2,
            "pmi": 2,
            "retail_sales": 2,
        }
    )


def generate_fallback_stocks(start_date: str, end_date: str) -> pd.DataFrame:
    dates = _weekly_dates(start_date, end_date)
    if len(dates) == 0:
        return pd.DataFrame(columns=["date", "sector", *[f"{ticker}_close" for ticker in SECTOR_ETFS.values()], "target_4w_return"])

    rng = np.random.default_rng(7)
    market_shock = np.clip(rng.normal(0.003, 0.018, len(dates)), -0.06, 0.06)
    close_series: dict[str, np.ndarray] = {}

    for idx, ticker in enumerate(SECTOR_ETFS.values()):
        start_price = 50 + idx * 8 + rng.uniform(-2, 2)
        idiosyncratic = np.clip(rng.normal(0.001 + idx * 0.00015, 0.022, len(dates)), -0.08, 0.08)
        weekly_returns = np.clip(market_shock + idiosyncratic, -0.12, 0.12)
        prices = [start_price]
        for ret in weekly_returns[1:]:
            prices.append(max(20.0, prices[-1] * (1 + ret)))
        close_series[ticker] = np.array(prices)

    wide_df = pd.DataFrame({"date": dates})
    for sector, ticker in SECTOR_ETFS.items():
        wide_df[f"{ticker}_close"] = np.round(close_series[ticker], 2)
        returns = pd.Series(close_series[ticker]).pct_change(periods=4).shift(-4).clip(-0.15, 0.15)
        wide_df[f"{sector}_target_4w_return"] = returns.round(4)

    long_rows = []
    close_columns = [f"{ticker}_close" for ticker in SECTOR_ETFS.values()]
    for sector in SECTOR_ETFS:
        sector_frame = wide_df[["date", *close_columns, f"{sector}_target_4w_return"]].copy()
        sector_frame["sector"] = sector
        sector_frame = sector_frame.rename(columns={f"{sector}_target_4w_return": "target_4w_return"})
        long_rows.append(sector_frame[["date", "sector", *close_columns, "target_4w_return"]])

    return pd.concat(long_rows, ignore_index=True)


def generate_fallback_noaa(start_date: str, end_date: str) -> pd.DataFrame:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    years = list(range(start.year, end.year + 1))
    rows = []

    for idx, year in enumerate(years):
        event_date = pd.Timestamp(year=year, month=((idx * 2) % 12) + 1, day=min(12 + idx, 28))
        rows.append(
            {
                "name": f"{NOAA_TYPES[idx % len(NOAA_TYPES)]} Episode {year}",
                "year": year,
                "start_date": event_date,
                "end_date": event_date + pd.Timedelta(days=2 + (idx % 4)),
                "disaster_type": NOAA_TYPES[idx % len(NOAA_TYPES)],
                "cost_billions": round(1.1 + idx * 0.35, 2),
                "deaths": int(4 + idx * 3),
            }
        )

    return pd.DataFrame(
        rows,
        columns=["name", "year", "start_date", "end_date", "disaster_type", "cost_billions", "deaths"],
    )


def generate_fallback_edgar() -> pd.DataFrame:
    rows = []
    for sector, baseline in TARIFF_BASELINES.items():
        rows.append(
            {
                "sector": sector,
                "tariff_mention_count": int(round(baseline * 2.3)),
                "tariff_exposure_score": round(float(np.clip(baseline, 0.0, 20.0)), 2),
            }
        )
    return pd.DataFrame(rows).sort_values("tariff_exposure_score", ascending=False).reset_index(drop=True)
