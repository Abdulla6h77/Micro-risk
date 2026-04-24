import os
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

SECTORS = {
    'Technology': 'XLK',
    'Healthcare': 'XLV',
    'Financials': 'XLF',
    'Energy': 'XLE',
    'Industrials': 'XLI',
    'Materials': 'XLB',
    'ConsumerDisc': 'XLY',
    'ConsumerStap': 'XLP',
    'Utilities': 'XLU',
    'RealEstate': 'XLRE',
    'Communications': 'XLC'
}

def fetch_sector_performance():
    print("📊 Fetching sector ETF data from Alpha Vantage...")
    
    api_key = os.getenv('ALPHA_VANTAGE_API_KEY')
    all_data = {}
    
    for sector_name, ticker in SECTORS.items():
        url = f"https://www.alphavantage.co/query"
        params = {
            'function': 'TIME_SERIES_WEEKLY_ADJUSTED',
            'symbol': ticker,
            'apikey': api_key
        }
        
        response = requests.get(url, params=params)
        data = response.json()
        
        if 'Weekly Adjusted Time Series' in data:
            series = data['Weekly Adjusted Time Series']
            prices = {
                date: float(vals['5. adjusted close'])
                for date, vals in series.items()
            }
            all_data[sector_name] = prices
            print(f"  ✅ {sector_name} ({ticker}) fetched")
        else:
            print(f"  ❌ {sector_name} failed — rate limit likely, wait 60s")
    
    df = pd.DataFrame(all_data)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    
    # Calculate 4-week forward returns (our target variable)
    returns_df = df.pct_change(periods=4).shift(-4)
    returns_df.columns = [f"{col}_4w_return" for col in returns_df.columns]
    
    result = pd.concat([df, returns_df], axis=1)
    print(f"\n✅ Stock data fetched: {result.shape}")
    return result


if __name__ == "__main__":
    df = fetch_sector_performance()
    df.to_csv('data/sector_stocks.csv')
    print("✅ Saved to data/sector_stocks.csv")