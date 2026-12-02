"""Lokalni Flask UX/UI koji koristi vec istrenirane modele i spremljene CSV-ove."""

import json
from pathlib import Path
from io import BytesIO
import joblib
from flask import Flask, render_template, request, abort, send_from_directory, send_file
from market_ml.config import TICKERS, MODEL_DIR, RESULTS_DIR
from market_ml.data import load_cached
from market_ml.features import FEATURES, build_features, return_to_signal
from market_ml.learning import signal_probabilities
from market_ml.trend import linear_trend, render_trend_png, ALLOWED_WINDOWS

app = Flask(__name__)


@app.get('/')
def dashboard():
    ticker = request.args.get('ticker', 'GOOGL').upper()
    try:
        trend_days = int(request.args.get('trend_days', 60))
    except (TypeError, ValueError):
        abort(400, 'Neispravan broj dana za trend')
    if trend_days not in ALLOWED_WINDOWS:
        abort(400, 'Neispravan vremenski period')
    if ticker not in TICKERS:
        abort(400, 'Nepodrzana oznaka dionice')
    metric_path = RESULTS_DIR / f'{ticker}_metrics.json'
    model_path = MODEL_DIR / f'{ticker}_model.joblib'
    result = None
    error = None
    if not metric_path.is_file() or not model_path.is_file():
        error = f'Za {ticker} nema spremljenih rezultata, potrebno je pokrenuti download_data.py i train.py.'
    else:
        try:
            #sadrzaj modela mora biti lokalno iz treninga
            metric = json.loads(metric_path.read_text(encoding='utf-8'))
            bundle = joblib.load(model_path)
            history = load_cached(ticker)
            last_features = build_features(history, bundle['threshold']).iloc[[-1]]
            X = last_features[FEATURES]
            if bundle['selected'] == 'BayesianRidge':
                signal = str(return_to_signal(bundle['fitted_model'].predict(X), bundle['threshold'])[0])
            else:
                signal = str(bundle['fitted_model'].predict(X)[0])
            #linearni trend ne ovisi o klasifikatoru BUY/KEEP/SELL.
            trend = linear_trend(history, window=trend_days)
            #prikaz procijenjene vjerojatnosti odabranog signala, ne testne tocnosti.
            probabilities = signal_probabilities(
                bundle['fitted_model'], X, bundle['selected'], bundle['threshold'])
            signal_confidence = float(probabilities[signal]) * 100
            #postotak se prikazuje kao zaseban izlaz BayesianRidge-a
            bayesian_estimate = float(bundle['bayesian_model'].predict(X)[0]) * 100
            result = {
                'ticker': ticker, 'name': TICKERS[ticker], 'signal': signal,
                'trend': trend,
                'model': metric['selected'],
                'probabilities': {k: v * 100 for k, v in probabilities.items()},
                'signal_confidence': signal_confidence,
                'last_close': float(last_features['Close'].iloc[-1]),
                'as_of': str(last_features.index[-1].date()),
                'bayesian_estimate': bayesian_estimate,
                'threshold': metric['threshold'] * 100,
                'accuracy': metric['test_selected']['accuracy'] * 100,
                'macro_f1': metric['test_selected']['macro_f1'],
                'baseline_accuracy': metric['baseline_test']['accuracy'] * 100,
                'test_count': metric['test_selected']['n_samples'],
                'tp_table': metric['test_selected']['tp_tn_fp_fn'],
                'trained_utc': metric['trained_utc'],
            }
        except Exception as exc:
            error = f'Neuspjesno ucitavanje lokalnih podataka: {exc}'
    return render_template('index.html', tickers=TICKERS, ticker=ticker,
                           result=result, error=error, trend_days=trend_days)


@app.get('/plots/<ticker>/<kind>')
def plot(ticker, kind):
    if ticker not in TICKERS or kind not in ('close', 'histogram', 'confusion'):
        abort(404)
    return send_from_directory(RESULTS_DIR / 'plots', f'{ticker}_{kind}.png')



@app.get('/trend/<ticker>.png')
def trend_plot(ticker):
    #posluzuje samo lokalne podatke bez ponovnog treniranja
    ticker = ticker.upper()
    if ticker not in TICKERS:
        abort(404)
    #neispravan URL je 400 bad request, a ne 404
    #parsiranje je izvan try bloka za obradu podataka
    try:
        days = int(request.args.get('days', 60))
    except (TypeError, ValueError):
        abort(400, 'Parametar days mora biti cijeli broj: 30, 60 ili 90')
    if days not in ALLOWED_WINDOWS:
        abort(400, 'Dozvoljeni brojevi dana su 30, 60 i 90')

    #neuspjesno ucitavanje lokalnih CSV podataka ili racunanje trenda
    try:
        stats = linear_trend(load_cached(ticker), window=days)
        payload = render_trend_png(stats, ticker)
    except (TypeError, ValueError, FileNotFoundError) as exc:
        app.logger.warning('Linearni graf nije dostupan za %s: %s', ticker, exc)
        abort(404, 'Trend nije dostupan za ove podatke')
    return send_file(BytesIO(payload), mimetype='image/png', max_age=0)

@app.get('/health')
def health():
    return {'status': 'ok', 'mode': 'offline-models'}


if __name__ == '__main__':
    #lokalni demo, debug je namjerno iskljucen
    app.run(host='127.0.0.1', port=5000, debug=False)
