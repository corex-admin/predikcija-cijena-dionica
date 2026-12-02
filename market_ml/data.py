"""Preuzimanje i ucitavanje dnevnih OHLCV podataka burze - OPEN, HIGH, LOW, CLOSE, VOLUME"""

import pandas as pd
from .config import DATA_DIR, TICKERS

COLUMNS = ['Open', 'High', 'Low', 'Close', 'Volume']

def load_cached(ticker: str, data_dir=DATA_DIR) -> pd.DataFrame:
    #Ucitava ranije preuzete podatke, nije potreban internet
    path = data_dir / f'{ticker}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Nema {path}. Pokrenuti python skriptu download_data.py')
    df = pd.read_csv(path, parse_dates=['Date'], index_col='Date')
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return clean_history(df)

def clean_history(df: pd.DataFrame) -> pd.DataFrame:
    #Sredivanje podataka bez ukljucivanja buducih informacija
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f'Nedostaju stupci: {sorted(missing)}')
    result = df[COLUMNS].copy()
    for name in COLUMNS:
        result[name] = pd.to_numeric(result[name], errors='coerce')
    result = result.replace([float('inf'), float('-inf')], float('nan'))
    result = result.dropna().sort_index()
    result = result[~result.index.duplicated(keep='last')]
    result = result[(result['Close'] > 0) & (result['Volume'] >= 0)]
    return result

def download_ticker(ticker: str, period='5y', data_dir=DATA_DIR) -> pd.DataFrame:
    #Skida 1d podatke s Yahoo Finance preko yfinance i sprema za offline demo
    if ticker not in TICKERS:
        raise ValueError(f'Dozvoljeni tickeri: {list(TICKERS)}')
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError('Instalirati pakete naredbom: pip install -r requirements.txt') from exc
    df = yf.Ticker(ticker).history(period=period, interval='1d', auto_adjust=True)
    if df is None or df.empty:
        raise RuntimeError(f'Nisu vraceni podaci za {ticker}; provjeriti internet i oznaku.')
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    df = clean_history(df)
    data_dir.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.index.name = 'Date'
    out.to_csv(data_dir / f'{ticker}.csv', float_format='%.8f')
    return df
