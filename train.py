"""Treniranje, validacija, test, spremanje rezultata i modela.

python train.py                        # automatski odabir modela
python train.py --model BayesianRidge
python train.py --model RandomForest
python train.py --model GradientBoosting
python train.py --tune                 # GridSearchCV + TimeSeriesSplit za RandomForest i GradientBoosting
"""
import argparse
import json
from datetime import datetime, timezone
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from market_ml.config import TICKERS, LABELS, THRESHOLD, MIN_ROWS, MODEL_DIR, RESULTS_DIR
from market_ml.data import load_cached
from market_ml.features import FEATURES, build_features, split_time, return_to_signal
from market_ml.learning import fit_models, signal_probabilities


def save_graphs(ticker, history, df, summary, results_dir=RESULTS_DIR):
    path = results_dir / 'plots'
    path.mkdir(exist_ok=True, parents=True)
    #graf povijesne cijene bez interpoliranja buducnosti
    recent = history.tail(150)
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.plot(recent.index, recent['Close'], color='#3179c7', linewidth=2.1)
    ax.set_title(f'{ticker} - prilagodena dnevna cijena zatvaranja')
    ax.set_ylabel('USD')
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path / f'{ticker}_close.png', dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.3))
    returns = (history['Close'].pct_change(fill_method=None).dropna() * 100)
    ax.hist(returns, bins=42, color='#6b91cd', edgecolor='white', linewidth=.3)
    ax.axvline(-summary['threshold'] * 100, linestyle='--', color='#c95156', label='SELL prag')
    ax.axvline(summary['threshold'] * 100, linestyle='--', color='#239878', label='BUY prag')
    ax.set_title(f'{ticker} - histogram dnevnih promjena')
    ax.set_xlabel('Promjena (%)')
    ax.set_ylabel('Broj dana')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path / f'{ticker}_histogram.png', dpi=130)
    plt.close(fig)

    cm = np.array(summary['test_selected']['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(cm, display_labels=LABELS)
    disp.plot(ax=ax, cmap='Blues', colorbar=False, values_format='d')
    ax.set_title(f'{ticker} - test: {summary["selected"]}')
    fig.tight_layout()
    fig.savefig(path / f'{ticker}_confusion.png', dpi=130)
    plt.close(fig)


def train_symbol(ticker, threshold=THRESHOLD, model_name='auto', min_rows=MIN_ROWS,
                 model_dir=MODEL_DIR, results_dir=RESULTS_DIR, tune=False):
    history = load_cached(ticker)
    table = build_features(history, threshold=threshold)
    labeled = table[table['target_return'].notna()].copy()
    if len(labeled) < min_rows:
        raise ValueError(f'{ticker}: samo {len(labeled)} upotrebljivih dana; minimum {min_rows}')
    train, valid, test = split_time(labeled)
    outputs = fit_models(train, valid, test, threshold=threshold,
                         select=model_name, all_labeled=labeled, tune=tune)
    chosen = outputs['selected']

    #prognoza na zadnjem dostupnom candle-u, nema buduceg cilja
    last = table.iloc[[-1]]
    Xlatest = last[FEATURES]
    estimate_pct = float(outputs['bayes_final_model'].predict(Xlatest)[0] * 100)
    if chosen == 'BayesianRidge':
        signal = str(return_to_signal(outputs['final_model'].predict(Xlatest), threshold)[0])
    else:
        signal = str(outputs['final_model'].predict(Xlatest)[0])

    #vjerojatnosti su modelne procjene, nije  testna tocnost
    probabilities = signal_probabilities(
        outputs['final_model'], Xlatest, chosen, threshold)

    summary = {
        'ticker': ticker, 'name': TICKERS[ticker],
        'selected': chosen, 'threshold': threshold,
        'tuning_enabled': bool(tune), 'tuning': outputs['tuning'],
        'as_of': str(table.index[-1].date()),
        'last_close': float(table['Close'].iloc[-1]),
        'signal': signal, 'bayesian_return_percent': estimate_pct,
        'signal_probabilities': probabilities,
        'signal_confidence': probabilities[signal],
        'validation': outputs['validation'], 'test': outputs['test'],
        'test_selected': outputs['test'][chosen],
        'baseline_test': outputs['baseline_test'],
        'counts': {'train': len(train), 'validation': len(valid), 'test': len(test),
                   'all_labeled': len(labeled)},
        'trained_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    model_dir.mkdir(exist_ok=True, parents=True)
    results_dir.mkdir(exist_ok=True, parents=True)
    #joblib sadrzi Python objekte koji se ucitavaju samo ako su pouzdani
    joblib.dump({
        'fitted_model': outputs['final_model'],
        'bayesian_model': outputs['bayes_final_model'],
        'selected': chosen, 'features': FEATURES, 'threshold': threshold,
        'as_of': summary['as_of'],
    }, model_dir / f'{ticker}_model.joblib')
    (results_dir / f'{ticker}_metrics.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    test_lines = [f'{ticker} - {chosen} - TEST',
                  f'Accuracy: {summary["test_selected"]["accuracy"]:.3f}',
                  f'Macro F1: {summary["test_selected"]["macro_f1"]:.3f}',
                  f'Baseline accuracy: {summary["baseline_test"]["accuracy"]:.3f}',
                  '\nTP TN FP FN za svaku od 3 klase:']
    for label, values in summary['test_selected']['tp_tn_fp_fn'].items():
        test_lines.append(label + ': ' + ', '.join(f'{k}={v}' for k, v in values.items()))
    (results_dir / f'{ticker}_classification_report.txt').write_text(
        '\n'.join(test_lines), encoding='utf-8')
    save_graphs(ticker, history, table, summary, results_dir)
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='3-klasna analiza BUY / KEEP / SELL')
    ap.add_argument('--model', choices=['auto', 'BayesianRidge', 'RandomForest', 'GradientBoosting'], default='auto')
    ap.add_argument('--threshold', type=float, default=THRESHOLD,
                    help='Postotna promjena kao decimalni broj, npr. 0.005 = 0.5%%')
    ap.add_argument('--ticker', choices=['ALL', *TICKERS], default='ALL')
    ap.add_argument('--tune', action='store_true',
                    help='GridSearchCV + TimeSeriesSplit na trening skupu (malo duze traje)')
    args = ap.parse_args()
    if not (0.0 < args.threshold < .2):
        ap.error('--threshold treba biti izmedu 0 i 0.2')
    selected_tickers = TICKERS if args.ticker == 'ALL' else [args.ticker]
    n_ok = 0
    for ticker in selected_tickers:
        try:
            r = train_symbol(ticker, threshold=args.threshold, model_name=args.model, tune=args.tune)
            print(f'{ticker}: {r["selected"]}, TEST acc {r["test_selected"]["accuracy"]:.1%}, '
                  f'macro-F1 {r["test_selected"]["macro_f1"]:.3f}, signal {r["signal"]}')
            if args.tune:
                for name, info in r['tuning'].items():
                    print(f'  {name} best CV macro-F1={info["cv_macro_f1"]:.3f}: {info["best_params"]}')
            n_ok += 1
        except Exception as exc:
            print(f'GRESKA {ticker}: {exc}')
    if n_ok == 0:
        raise SystemExit('Nema niti jednog istreniranog modela, provjeriti data folder da li je prazan')
