from datetime import datetime

import pandas as pd
import requests

SEC_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
USER_AGENT = "MacroRisk Research abdullahresearch@email.com"
DEFAULT_QUERY = '"tariff" OR "trade war" OR "import duty"'
SECTORS = [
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

# Fallback only when SIC is missing or unhelpful.
SECTOR_KEYWORDS = {
    "Technology": [
        "tech",
        "software",
        "semiconductor",
        "chip",
        "network",
        "systems",
        "oracle",
        "microsoft",
        "apple",
        "intel",
        "nvidia",
        "arista",
    ],
    "Industrials": [
        "industrial",
        "manufactur",
        "aerospace",
        "defense",
        "machinery",
        "logistics",
        "transport",
        "airlines",
        "railroad",
        "caterpillar",
        "deere",
    ],
    "Materials": [
        "steel",
        "aluminum",
        "chemical",
        "materials",
        "mining",
        "paper",
        "forest",
        "lumber",
        "dow",
        "dupont",
    ],
    "ConsumerDisc": [
        "retail",
        "apparel",
        "automotive",
        "auto",
        "restaurants",
        "leisure",
        "hotel",
        "cruise",
        "nike",
        "tesla",
        "abercrombie",
    ],
    "ConsumerStap": [
        "food",
        "beverage",
        "grocery",
        "household",
        "consumer products",
        "procter",
        "campbell",
        "coca-cola",
        "pepsi",
        "walmart",
        "costco",
    ],
    "Energy": [
        "oil",
        "gas",
        "energy",
        "petroleum",
        "pipeline",
        "drilling",
        "refining",
        "exxon",
        "chevron",
        "delek",
    ],
    "Healthcare": [
        "pharma",
        "medical",
        "health",
        "biotech",
        "therapeutics",
        "laboratories",
        "pfizer",
        "johnson",
    ],
    "Financials": [
        "bank",
        "financial",
        "insurance",
        "capital",
        "asset management",
        "holdings",
        "jpmorgan",
        "goldman",
    ],
    "Utilities": [
        "utility",
        "utilities",
        "electric",
        "power",
        "water",
        "gas company",
    ],
    "RealEstate": [
        "reit",
        "realty",
        "properties",
        "property trust",
        "real estate",
    ],
    "Communications": [
        "communications",
        "telecom",
        "media",
        "broadcast",
        "wireless",
        "internet",
    ],
}


def first_value(value):
    if isinstance(value, list):
        return value[0] if value else None
    return value


def parse_sic(value):
    raw = first_value(value)
    if raw is None or pd.isna(raw):
        return None

    text = str(raw).strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return None
    return int(digits)


def map_sic_to_sector(sic):
    if sic is None:
        return None

    # Healthcare
    if 2830 <= sic <= 2836 or 3840 <= sic <= 3851 or 8000 <= sic <= 8099:
        return "Healthcare"

    # Technology
    if 3570 <= sic <= 3579 or 3660 <= sic <= 3692 or 3670 <= sic <= 3679 or 7370 <= sic <= 7379:
        return "Technology"

    # Communications
    if 4800 <= sic <= 4899:
        return "Communications"

    # Utilities
    if 4900 <= sic <= 4999:
        return "Utilities"

    # Financials / Real Estate
    if 6000 <= sic <= 6411:
        return "Financials"
    if 6500 <= sic <= 6799:
        return "RealEstate"

    # Energy
    if 1200 <= sic <= 1399 or 2910 <= sic <= 2999:
        return "Energy"

    # Materials
    if 1000 <= sic <= 1099 or 1400 <= sic <= 1499 or 2400 <= sic <= 2899:
        return "Materials"

    # Industrials
    if 1500 <= sic <= 1799 or 3400 <= sic <= 3569 or 3700 <= sic <= 3799 or 4000 <= sic <= 4799 or 8700 <= sic <= 8799:
        return "Industrials"

    # Consumer Staples
    if 2000 <= sic <= 2099 or 2100 <= sic <= 2199 or 5400 <= sic <= 5499 or 5900 <= sic <= 5995:
        return "ConsumerStap"

    # Consumer Discretionary
    if 2200 <= sic <= 2399 or 5000 <= sic <= 5399 or 5500 <= sic <= 5899 or 7000 <= sic <= 7999:
        return "ConsumerDisc"

    return None


def map_company_to_sector(company_name):
    if not company_name or pd.isna(company_name):
        return None

    company_lower = str(company_name).lower()
    for sector, keywords in SECTOR_KEYWORDS.items():
        if any(keyword in company_lower for keyword in keywords):
            return sector
    return None


def fetch_tariff_mentions(start_date="2024-01-01", end_date=None, page_size=100, max_pages=10):
    """
    Fetch SEC full-text search hits for tariff-related language in 10-K and 10-Q filings.
    Returns one row per filing with parsed metadata including company and SIC.
    """

    if end_date is None:
        end_date = datetime.today().strftime("%Y-%m-%d")

    print("Fetching tariff mentions from SEC EDGAR...")

    headers = {"User-Agent": USER_AGENT}
    all_hits = []

    for page in range(max_pages):
        params = {
            "q": DEFAULT_QUERY,
            "dateRange": "custom",
            "startdt": start_date,
            "enddt": end_date,
            "forms": "10-K,10-Q",
            "from": page * page_size,
            "size": page_size,
            "_source": ",".join(
                [
                    "file_date",
                    "period_ending",
                    "display_names",
                    "entity_name",
                    "form",
                    "file_num",
                    "ciks",
                    "sics",
                ]
            ),
        }

        try:
            response = requests.get(SEC_SEARCH_URL, params=params, headers=headers, timeout=30)
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"Error fetching EDGAR data: {exc}")
            return pd.DataFrame()

        data = response.json()
        hits = data.get("hits", {}).get("hits", [])
        if page == 0 and hits:
            first_source = hits[0].get("_source", {})
            print("First SEC hit keys:", sorted(first_source.keys()))

        if not hits:
            break

        all_hits.extend(hits)
        if len(hits) < page_size:
            break

    records = []
    for hit in all_hits:
        source = hit.get("_source", {})
        company = first_value(source.get("display_names")) or source.get("entity_name")
        records.append(
            {
                "date": source.get("file_date"),
                "company": company,
                "form_type": source.get("form"),
                "period": source.get("period_ending"),
                "cik": first_value(source.get("ciks")),
                "sic": parse_sic(source.get("sics")),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        print("Found 0 filings mentioning tariff-related terms")
        return df

    df = df.drop_duplicates(subset=["date", "company", "form_type", "period", "cik"]).reset_index(drop=True)
    print(f"Found {len(df)} filings mentioning tariff-related terms")
    print("Sample parsed rows:")
    print(df.head(5).to_string(index=False))
    return df


def get_tariff_exposure_by_sector(start_date="2024-01-01", end_date=None):
    """
    Build sector-level tariff exposure using SEC full-text matches.
    Sector mapping uses SIC first, then company-name keyword fallback.
    """

    df = fetch_tariff_mentions(start_date=start_date, end_date=end_date)
    if df.empty:
        print("No EDGAR filings were returned")
        return pd.DataFrame()

    df["sector_from_sic"] = df["sic"].apply(map_sic_to_sector)
    df["sector_from_name"] = df["company"].apply(map_company_to_sector)
    df["sector"] = df["sector_from_sic"].fillna(df["sector_from_name"])
    df["mapping_method"] = "unmatched"
    df.loc[df["sector_from_sic"].notna(), "mapping_method"] = "sic"
    df.loc[df["sector_from_sic"].isna() & df["sector_from_name"].notna(), "mapping_method"] = "keyword"

    matched_df = df[df["sector"].notna()].copy()
    unmatched_df = df[df["sector"].isna()].copy()

    sector_counts = matched_df["sector"].value_counts().reindex(SECTORS, fill_value=0)
    total = int(sector_counts.sum())

    exposure_df = pd.DataFrame(
        {
            "sector": SECTORS,
            "tariff_mention_count": sector_counts.values,
            "tariff_exposure_score": [
                round((count / total) * 100, 2) if total else 0.0 for count in sector_counts.values
            ],
        }
    ).sort_values(["tariff_exposure_score", "tariff_mention_count"], ascending=[False, False])

    print(f"Matched {len(matched_df)} filings to sectors")
    print(f"  via SIC: {(df['mapping_method'] == 'sic').sum()}")
    print(f"  via keyword fallback: {(df['mapping_method'] == 'keyword').sum()}")
    print(f"Unmatched filings: {len(unmatched_df)}")

    if not unmatched_df.empty:
        print("Sample unmatched companies:")
        for company in sorted(unmatched_df["company"].dropna().astype(str).unique())[:10]:
            print(f"  - {company}")

    print("\nTariff Exposure by Sector:")
    print(exposure_df.to_string(index=False))

    return exposure_df


if __name__ == "__main__":
    df = get_tariff_exposure_by_sector()
    if not df.empty:
        df.to_csv("data/tariff_exposure.csv", index=False)
        print("\nSaved to data/tariff_exposure.csv")
    else:
        print("\nNo file saved because no EDGAR tariff data was produced")
