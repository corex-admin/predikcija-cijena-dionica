"""Jednostavna linearna regresija cijene za edukacijski prikaz u Flask-u

Nije glavni BUY/KEEP/SELL klasifikator, metrika opisuje samo prilagodbu na prikazanom povijesnom prozoru
"""

from io import BytesIO
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.linear_model import LinearRegression

ALLOWED_WINDOWS = (30, 60, 90)

def linear_trend(history: pd.DataFrame, window: int = 60) -> dict:
    """Procijeni Close(N) iz zadnjih N zatvaranja, bez buducih ulaza

    x = 0 je prvi promatrani trgovacki dan
    x = N je sljedeci trgovacki dan, povijesni Close ostaje netaknut
    """
    if window not in ALLOWED_WINDOWS:
        raise ValueError(f'Dozvoljeni prozori su {ALLOWED_WINDOWS}.')
    if 'Close' not in history:
        raise ValueError('Nedostaje stupac Close')
    close = pd.to_numeric(history['Close'], errors='coerce').dropna().sort_index()
    close = close.loc[close > 0]
    if len(close) < window:
        raise ValueError(f'Za trend treba barem {window} ispravnih cijena.')
    close = close.tail(window)
    x = np.arange(window, dtype=float).reshape(-1, 1)
    y = close.to_numpy(dtype=float)
    model = LinearRegression()
    model.fit(x, y)
    fitted = model.predict(x)
    forecast = float(model.predict([[float(window)]])[0])
    last_close = float(y[-1])
    return {
        'window': window,
        'dates': list(close.index),
        'actual': y,
        'fitted': fitted,
        'slope': float(model.coef_[0]),
        'intercept': float(model.intercept_),
        'forecast': forecast,
        'last_close': last_close,
        'change_pct': (forecast / last_close - 1) * 100,
        'r2_in_sample': float(model.score(x, y)),
        'last_date': str(close.index[-1].date()) if hasattr(close.index[-1], 'date') else str(close.index[-1]),
    }

def render_trend_png(trend: dict, ticker: str) -> bytes:
    #crtanje stvarne cijene, regresijskog pravca i T+1 prognozu u PNG-u
    n = trend['window']
    xx = np.arange(n)
    fig = Figure(figsize=(11.2, 4.65), dpi=135, facecolor='#ffffff')
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor('#ffffff')

    ax.plot(xx, trend['actual'], color='#3477ad', linewidth=2.1,
            label='Stvarna cijena zatvaranja', zorder=2)
    ax.plot(xx, trend['fitted'], color='#7356ba', linewidth=2.1,
            label='Linearni regresijski pravac', zorder=3)
    ax.plot([n - 1, n], [trend['fitted'][-1], trend['forecast']],
            color='#7356ba', linestyle='--', linewidth=2, alpha=.85)
    ax.plot([n - 1, n], [trend['actual'][-1], trend['forecast']],
            color='#d17b3a', linestyle=':', linewidth=1.8,
            label='Promjena do prognoze', zorder=3)
    ax.scatter([n], [trend['forecast']], color='#e0993b', edgecolor='#744a12',
               linewidth=1, s=90, marker='D', label='Predikcija T+1', zorder=5)

    #X su redni brojevi trgovackih dana, nisu kalendarski dani
    ticks = sorted(set([0, n // 4, n // 2, 3 * n // 4]))
    def datum(v):
        d = trend['dates'][v]
        return d.strftime('%d.%m.') if hasattr(d, 'strftime') else str(d)[:10]
    ax.set_xticks(ticks + [n])
    ax.set_xticklabels([datum(i) for i in ticks] + ['T+1'])
    ax.axvspan(n - .5, n + .5, facecolor='#f8edd9', alpha=.7, zorder=0)

    step = (max(trend['actual'].max(), trend['forecast']) - min(trend['actual'].min(), trend['forecast']))
    pad = max(step * .12, trend['last_close'] * .007)
    ax.set_ylim(min(trend['actual'].min(), trend['forecast']) - pad,
                max(trend['actual'].max(), trend['forecast']) + pad)
    ax.annotate(f"${trend['forecast']:,.2f}", xy=(n, trend['forecast']),
                xytext=(-10, 14), textcoords='offset points', ha='right',
                fontsize=10, fontweight='bold', color='#88561a')
    ax.set_xlim(-1, n + 4)
    ax.set_ylabel('Cijena zatvaranja (USD)', fontsize=10)
    ax.set_xlabel('Trgovacki dani (T+1 = sljedeci trgovacki dan)', fontsize=9)
    ax.set_title(f'{ticker} - povijest, linearni trend i procjena T+1',
                 loc='left', fontsize=13, fontweight='bold', color='#29233d', pad=16)
    ax.grid(color='#e9e7f1', linewidth=.8, alpha=.85)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower left', ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(pad=1.7)
    png = BytesIO()
    fig.savefig(png, format='png', dpi=135, bbox_inches='tight', facecolor='#ffffff')
    return png.getvalue()
