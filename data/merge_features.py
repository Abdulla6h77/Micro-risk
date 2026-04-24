import numpy as np
import pandas as pd


MODELING_START_DATE = "2020-01-01"
MIN_SECTOR_HISTORY_ROWS = 520
EXPECTED_SECTORS = [
    "Technology",
    "Healthcare",
    "Financials",
    "Energy",
    "Industrials",
    "Materials",
    "ConsumerDisc",
    "ConsumerStap",
    "Utilities",
    "RealEstate",
    "Communications",
]


def load_fred_data():
    fred_df = pd.read_csv("data/fred_indicators.csv", index_col=0, parse_dates=True)
    fred_df = fred_df.sort_index().resample("W").last().ffill()
    print(
        f"FRED loaded: {fred_df.shape} | "
        f"Range: {fred_df.index.min().date()} -> {fred_df.index.max().date()}"
    )
    return fred_df


def load_stocks_data():
    stocks_df = pd.read_csv("data/sector_stocks.csv", index_col=0, parse_dates=True)
    stocks_df = stocks_df.sort_index()
    print(
        f"Stocks loaded: {stocks_df.shape} | "
        f"Range: {stocks_df.index.min().date()} -> {stocks_df.index.max().date()}"
    )
    return stocks_df


def load_noaa_data():
    noaa_df = pd.read_csv("data/noaa_disasters.csv", parse_dates=["start_date"])
    noaa_df = noaa_df.dropna(subset=["start_date"]).copy()
    noaa_df["week"] = noaa_df["start_date"].dt.to_period("W").dt.start_time

    weekly_noaa = noaa_df.groupby("week").agg(
        disaster_count=("name", "count"),
        total_damage_billions=("cost_billions", "sum"),
        total_deaths=("deaths", "sum"),
    )
    weekly_noaa.index = pd.to_datetime(weekly_noaa.index)

    print(
        f"NOAA loaded: {weekly_noaa.shape} | "
        f"Range: {weekly_noaa.index.min().date()} -> {weekly_noaa.index.max().date()}"
    )
    return weekly_noaa


def load_edgar_data():
    edgar_df = pd.read_csv("data/tariff_exposure.csv")
    required_cols = {"sector", "tariff_exposure_score"}
    if not required_cols.issubset(edgar_df.columns):
        print("EDGAR tariff exposure missing required columns; skipping tariff feature")
        return pd.DataFrame(columns=["sector", "tariff_exposure_score"])

    nonzero_count = int((edgar_df["tariff_exposure_score"] > 0).sum())
    if nonzero_count == 0:
        print("EDGAR tariff exposure is constant zero; skipping tariff feature")
        return pd.DataFrame(columns=["sector", "tariff_exposure_score"])

    print(
        f"EDGAR loaded: {edgar_df.shape} | "
        f"Sectors with non-zero exposure: {nonzero_count}"
    )
    return edgar_df[["sector", "tariff_exposure_score"]].copy()


def get_valid_sectors(stocks_df):
    valid_sectors = []
    skipped = []

    for sector in EXPECTED_SECTORS:
        return_col = f"{sector}_4w_return"
        if return_col not in stocks_df.columns:
            skipped.append((sector, "missing return column"))
            continue

        non_null_count = int(stocks_df[return_col].notna().sum())
        if non_null_count < MIN_SECTOR_HISTORY_ROWS:
            skipped.append((sector, f"insufficient history ({non_null_count} rows)"))
            continue

        valid_sectors.append(sector)

    print(f"Valid sectors for modeling: {valid_sectors}")
    if skipped:
        print("Skipped sectors:")
        for sector, reason in skipped:
            print(f"  - {sector}: {reason}")

    return valid_sectors


def load_and_merge_all():
    print("Loading all data sources...")

    fred_df = load_fred_data()
    stocks_df = load_stocks_data()
    weekly_noaa = load_noaa_data()
    edgar_df = load_edgar_data()

    cutoff = pd.Timestamp(MODELING_START_DATE)
    master_idx = stocks_df[stocks_df.index >= cutoff].index
    print(f"Using modeling window from {cutoff.date()}: {len(master_idx)} timestamps")

    fred_aligned = fred_df.reindex(master_idx, method="ffill")

    # Disaster features are point-in-time events, so use zero-fill only.
    noaa_aligned = weekly_noaa.reindex(master_idx).fillna(0)

    tariff_map = {}
    if not edgar_df.empty:
        tariff_map = dict(zip(edgar_df["sector"], edgar_df["tariff_exposure_score"]))

    valid_sectors = get_valid_sectors(stocks_df)

    rows = []
    for date in master_idx:
        for sector in valid_sectors:
            return_col = f"{sector}_4w_return"
            target = stocks_df.loc[date, return_col]

            rows.append(
                {
                    "date": date,
                    "sector": sector,
                    "target_4w_return": target,
                    "yield_curve": fred_aligned.loc[date, "yield_curve"]
                    if "yield_curve" in fred_aligned.columns
                    else np.nan,
                    "unemployment": fred_aligned.loc[date, "unemployment"]
                    if "unemployment" in fred_aligned.columns
                    else np.nan,
                    "cpi": fred_aligned.loc[date, "cpi"]
                    if "cpi" in fred_aligned.columns
                    else np.nan,
                    "fed_rate": fred_aligned.loc[date, "fed_rate"]
                    if "fed_rate" in fred_aligned.columns
                    else np.nan,
                    "pmi": fred_aligned.loc[date, "pmi"]
                    if "pmi" in fred_aligned.columns
                    else np.nan,
                    "retail_sales": fred_aligned.loc[date, "retail_sales"]
                    if "retail_sales" in fred_aligned.columns
                    else np.nan,
                    "disaster_count": noaa_aligned.loc[date, "disaster_count"],
                    "climate_damage_billions": noaa_aligned.loc[date, "total_damage_billions"],
                    "tariff_exposure_score": tariff_map.get(sector, 0.0),
                }
            )

    master_df = pd.DataFrame(rows)

    before = len(master_df)
    master_df = master_df.dropna(subset=["target_4w_return"]).reset_index(drop=True)
    print(f"Dropped {before - len(master_df)} rows with missing target")

    fred_cols = [
        "yield_curve",
        "unemployment",
        "cpi",
        "fed_rate",
        "pmi",
        "retail_sales",
    ]
    master_df[fred_cols] = master_df[fred_cols].ffill()
    master_df[fred_cols] = master_df[fred_cols].fillna(master_df[fred_cols].median())

    print("\nFinal master dataset")
    print(f"Shape: {master_df.shape}")
    print(
        f"Date range: {master_df['date'].min()} -> {master_df['date'].max()}"
    )
    print(f"Sectors: {sorted(master_df['sector'].unique())}")
    print("\nMissing values per column:")
    print(master_df.isna().sum().to_string())
    print("\nSector row counts:")
    print(master_df["sector"].value_counts().sort_index().to_string())
    print("\nFeature summary:")
    print(master_df.describe(include=[np.number]).round(4).to_string())

    master_df.to_csv("data/master_dataset.csv", index=False)
    print("\nSaved to data/master_dataset.csv")
    return master_df


if __name__ == "__main__":
    load_and_merge_all()
