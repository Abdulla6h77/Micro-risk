import re
from datetime import datetime

import pandas as pd
import requests

STORM_EVENTS_INDEX_URL = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
USER_AGENT = "MacroRisk Research Tool"


def parse_damage_amount(value):
    """Convert NOAA damage strings like 25K, 12.5M, or 1.2B into dollars."""
    if pd.isna(value):
        return 0.0

    text = str(value).strip().upper()
    if not text or text == "0":
        return 0.0

    multipliers = {
        "K": 1_000,
        "M": 1_000_000,
        "B": 1_000_000_000,
    }

    suffix = text[-1]
    if suffix in multipliers:
        try:
            return float(text[:-1]) * multipliers[suffix]
        except ValueError:
            return 0.0

    try:
        return float(text)
    except ValueError:
        return 0.0


def get_storm_event_file_urls(start_year=2020, end_year=None):
    """Read the NOAA directory listing and resolve the latest CSV for each year."""
    if end_year is None:
        end_year = datetime.now().year

    response = requests.get(
        STORM_EVENTS_INDEX_URL,
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    response.raise_for_status()

    matches = re.findall(
        r"(StormEvents_details-ftp_v1\.0_d(\d{4})_c\d+\.csv\.gz)",
        response.text,
    )

    file_map = {}
    for filename, year_text in matches:
        year = int(year_text)
        if start_year <= year <= end_year:
            file_map[year] = f"{STORM_EVENTS_INDEX_URL}{filename}"

    return [file_map[year] for year in sorted(file_map)]


def fetch_weather_disasters(start_year=2020):
    print("🌪️ Fetching NOAA storm events data...")

    try:
        file_urls = get_storm_event_file_urls(start_year=start_year)
    except requests.RequestException as exc:
        print(f"❌ Failed to load NOAA file index: {exc}")
        return pd.DataFrame()

    if not file_urls:
        print("❌ No NOAA storm event files were found for the requested years")
        return pd.DataFrame()

    yearly_frames = []

    for file_url in file_urls:
        year_match = re.search(r"_d(\d{4})_", file_url)
        year_label = year_match.group(1) if year_match else "unknown"

        try:
            df_year = pd.read_csv(file_url, compression="gzip", low_memory=False)
            yearly_frames.append(df_year)
            print(f"  ✅ Loaded NOAA storm events for {year_label}")
        except Exception as exc:
            print(f"  ❌ Failed to load NOAA storm events for {year_label}: {exc}")

    if not yearly_frames:
        print("❌ No NOAA storm event data could be loaded")
        return pd.DataFrame()

    df = pd.concat(yearly_frames, ignore_index=True, sort=False)

    df["property_damage"] = df["DAMAGE_PROPERTY"].apply(parse_damage_amount)
    df["crop_damage"] = df["DAMAGE_CROPS"].apply(parse_damage_amount)
    df["total_damage"] = df["property_damage"] + df["crop_damage"]

    df["BEGIN_DATE_TIME"] = pd.to_datetime(df["BEGIN_DATE_TIME"], errors="coerce")
    df["END_DATE_TIME"] = pd.to_datetime(df["END_DATE_TIME"], errors="coerce")

    grouped = (
        df.groupby("EPISODE_ID", dropna=True)
        .agg(
            year=("YEAR", "max"),
            start_date=("BEGIN_DATE_TIME", "min"),
            end_date=("END_DATE_TIME", "max"),
            disaster_type=("EVENT_TYPE", lambda s: s.mode().iat[0] if not s.mode().empty else s.dropna().iat[0] if not s.dropna().empty else "Unknown"),
            cost_dollars=("total_damage", "sum"),
            deaths=("DEATHS_DIRECT", "sum"),
            indirect_deaths=("DEATHS_INDIRECT", "sum"),
        )
        .reset_index()
    )

    grouped["deaths"] = grouped["deaths"].fillna(0) + grouped["indirect_deaths"].fillna(0)
    grouped["cost_billions"] = grouped["cost_dollars"] / 1_000_000_000

    disasters = grouped[
        (grouped["year"] >= start_year) & (grouped["cost_billions"] >= 1)
    ].copy()

    disasters["name"] = disasters.apply(
        lambda row: f"{row['disaster_type']} Episode {int(row['EPISODE_ID'])}",
        axis=1,
    )

    result = disasters[
        ["name", "year", "start_date", "end_date", "disaster_type", "cost_billions", "deaths"]
    ].sort_values(["year", "cost_billions"], ascending=[False, False])

    print(
        f"✅ NOAA data fetched: {len(result)} major disaster episodes since {start_year}"
    )
    return result


if __name__ == "__main__":
    df = fetch_weather_disasters()
    if not df.empty:
        df.to_csv("data/noaa_disasters.csv", index=False)
        print("✅ Saved to data/noaa_disasters.csv")
    else:
        print("⚠️ No file saved because no NOAA data was fetched")
