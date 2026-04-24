import os
import pandas as pd
import fredapi
from dotenv import load_dotenv

load_dotenv()

def fetch_recession_indicators():
    print("📈 Fetching FRED recession indicators...")
    
    fred = fredapi.Fred(api_key=os.getenv('FRED_API_KEY'))
    
    indicators = {
        'yield_curve': 'T10Y2Y',       # 10Y-2Y spread (negative = recession signal)
        'unemployment': 'UNRATE',       # Unemployment rate
        'cpi': 'CPIAUCSL',             # Inflation
        'fed_rate': 'FEDFUNDS',        # Fed funds rate
        'pmi': 'MANEMP',               # Manufacturing employment
        'retail_sales': 'RSAFS',       # Retail sales
    }
    
    dfs = []
    for name, series_id in indicators.items():
        try:
            series = fred.get_series(series_id, observation_start='2020-01-01')
            series.name = name
            dfs.append(series)
            print(f"  ✅ {name} ({series_id}) fetched")
        except Exception as exc:
            print(f"  ❌ {name} ({series_id}) failed: {exc}")

    if not dfs:
        print("❌ No FRED indicators were fetched successfully")
        return pd.DataFrame()
    
    df = pd.concat(dfs, axis=1, sort=False)
    df = df.ffill()    # Forward fill missing values
    
    print(f"✅ FRED data fetched: {df.shape[0]} rows, {df.shape[1]} indicators")
    return df


if __name__ == "__main__":
    df = fetch_recession_indicators()
    if not df.empty:
        df.to_csv('data/fred_indicators.csv')
        print("✅ Saved to data/fred_indicators.csv")
    else:
        print("⚠️ No file saved because no data was fetched")
