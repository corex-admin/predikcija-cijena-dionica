"""Pokazatelji se izracunavaju samo iz dostupnih povijesnih podataka"""

import numpy as np
import pandas as pd
from .config import LABELS, THRESHOLD

FEATURES = [
    'return_1', 'return_2', 'return_5', 'return_10',
    'ma_dist_5', 'ma_dist_10', 'ma_dist_20',
    'volatility_5', 'volatility_20', 'range_rel', 'body_rel',
    'volume_rel_20', 'rsi_14', 'weekday',
]

def return_to_signal(values, threshold=THRESHOLD):
    #Predvidjeni dnevni povrat pretvara u 3 klase
    arr = np.asarray(values, dtype=float)
    return np.where(arr > threshold, 'BUY',
                    np.where(arr < -threshold, 'SELL', 'KEEP'))

def build_features(history: pd.DataFrame, threshold=THRESHOLD) -> pd.DataFrame:
    #Formira X i ciljni povrat Close[t+1] / Close[t] - 1
    #Zadnji red NEMA cilj, ali se koristi za aktualni signal.
    df = history.copy().sort_index()
    close = df['Close'].astype(float)
    daily = close.pct_change(fill_method=None)

    df['return_1'] = daily
    df['return_2'] = close.pct_change(2, fill_method=None)
    df['return_5'] = close.pct_change(5, fill_method=None)
    df['return_10'] = close.pct_change(10, fill_method=None)
    for n in [5, 10, 20]:
        df[f'ma_dist_{n}'] = close / close.rolling(n).mean() - 1
    for n in [5, 20]:
        df[f'volatility_{n}'] = daily.rolling(n).std()
    df['range_rel'] = (df['High'] - df['Low']) / close
    df['body_rel'] = (df['Close'] - df['Open']) / close
    df['volume_rel_20'] = df['Volume'] / df['Volume'].rolling(20).mean().replace(0, np.nan) - 1

    diff = close.diff()
    avg_up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_down = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_up / avg_down.replace(0, 1e-12)
    df['rsi_14'] = 100 - (100 / (1 + rs))
    df['weekday'] = df.index.dayofweek

    #cilj se izracunava samo za redove za koje postoji sljedeci dan
    df['target_return'] = close.shift(-1) / close - 1
    df['label'] = None
    valid = df['target_return'].notna()
    df.loc[valid, 'label'] = return_to_signal(df.loc[valid, 'target_return'], threshold)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna(subset=FEATURES).copy()

def split_time(labeled: pd.DataFrame):
    """Kronoloski rezovi: 70/15/15, s jednom preskocenom oznakom na granicama.
    Preskace se kraj train/validation intervala jer njegova oznaka koristi buduce zatvaranje iz sljedeceg intervala
    """
    n = len(labeled)
    if n < 100:
        raise ValueError('Za procjenu treba najmanje 100 redaka nakon indikatora')
    t = int(n * .70)
    v = int(n * .85)
    return (labeled.iloc[:t - 1].copy(),
            labeled.iloc[t:v - 1].copy(),
            labeled.iloc[v:].copy())
