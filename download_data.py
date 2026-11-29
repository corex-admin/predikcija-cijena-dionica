#skripta za preuzimanje povijesnih dnevnih podataka
#sprema ih kao lokalne CSV datoteke

import argparse
from market_ml.config import TICKERS
from market_ml.data import download_ticker

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Yahoo Finance OHLCV 1d -> data/*.csv')
    parser.add_argument('--period', default='5y', help='npr. 2y, 5y, 10y')
    args = parser.parse_args()
    for sym, name in TICKERS.items():
        try:
            df = download_ticker(sym, period=args.period)
            print(f'{sym:6} {name:20} {len(df):5} redaka -> data/{sym}.csv')
        except Exception as exc:
            print(f'GRESKA za {sym}: {exc}')
