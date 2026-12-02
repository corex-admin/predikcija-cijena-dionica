"""Modeli, validacijski odabir i vremenski ispravan GridSearchCV

Ovaj modul koristi tri kandidata:
- BayesianRidge: regresija prinosa te pretvorba u BUY/KEEP/SELL
- RandomForest: izravna klasifikacija u tri klase
- GradientBoosting: izravna klasifikacija u 3 klase

DummyClassifier sluzi samo kao referentna vrijednost (baseline)
"""
import numpy as np
from scipy.stats import norm
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import LABELS, RANDOM_STATE
from .evaluate import metrics_dict
from .features import FEATURES, return_to_signal

#izrada kandidata
def candidates():
    return {
        'BayesianRidge': make_pipeline(StandardScaler(), BayesianRidge()),
        'RandomForest': RandomForestClassifier(
            n_estimators=180,
            max_depth=8,
            min_samples_leaf=5,
            class_weight='balanced_subsample',
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            subsample=0.90,
            random_state=RANDOM_STATE,
        ),
    }

#manja mreza parametara kako bi projekt radio na CPU bez poteskoca
def parameter_grids():
    return {
        'RandomForest': {
            'n_estimators': [100, 180],
            'max_depth': [4, 8],
            'min_samples_leaf': [3, 5],
        },
        'GradientBoosting': {
            'n_estimators': [80, 140],
            'learning_rate': [0.03, 0.07],
            'max_depth': [2, 3],
        },
    }

def _macro_f1_scorer(estimator, X, y):
    #izbjegavanje zadanog pos_label=1 kod string oznaka BUY/KEEP/SELL jer se koriste te 3 a ne binarne 0 i 1
    return f1_score(y, estimator.predict(X), labels=LABELS, average='macro', zero_division=0)

def tune_classifier(name, estimator, X_train, y_train, n_splits=3, n_jobs=2):
    """GridSearchCV je samo na trening podacima, bez validacije i testa
    TimeSeriesSplit cuva vremenski redoslijed. 
    gap=1 izbacuje jedan susjedni red zato sto oznaka koristi zatvaranje sljedeceg dana.
    """
    grids = parameter_grids()
    if name not in grids:
        raise ValueError(f'GridSearchCV nije predvidjen za model: {name}')

    cv = TimeSeriesSplit(n_splits=n_splits, gap=1)

    #macro F1 sa sve tri klase, i kada neka klasa izostane u predikcijama
    #izravna scorer funkcija radi i sa string oznakama BUY/KEEP/SELL
    search = GridSearchCV(
        estimator=clone(estimator),
        param_grid=grids[name],
        scoring=_macro_f1_scorer,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
        error_score='raise',
    )
    search.fit(X_train, y_train)
    details = {
        'best_params': search.best_params_,
        'cv_macro_f1': float(search.best_score_),
        'cv_splits': n_splits,
        'cv_gap': 1,
        'n_combinations': len(search.cv_results_['params']),
    }
    #best_estimator_ je vec treniran samo na cijelom X_train
    return search.best_estimator_, details


def fit_models(train, valid, test, threshold=0.005, select='auto',
               all_labeled=None, tune=False):
    """Vremenski ispravno: training -> validation (odabir) -> test (ocjena)
    
    tune=True koristi GridSearchCV na training skupu za RandomForest i BayesianRidge
    Izbor najboljeg od tri kandidata ipak se odvija na validation skupu
    test ne utjece ni na tuniranje ni na izbor modela
    """
    choices = candidates()
    ytr = train['label'].astype(str)
    yva = valid['label'].astype(str)
    yte = test['label'].astype(str)
    Xtr, Xva, Xte = (part[FEATURES] for part in (train, valid, test))

    fitted = {}
    val_scores = {}
    test_scores = {}
    tuning = {}

    for name, estimator in choices.items():
        if tune and name in parameter_grids():
            fitted[name], tuning[name] = tune_classifier(name, estimator, Xtr, ytr)
        else:
            y_target = train['target_return'] if name == 'BayesianRidge' else ytr
            fitted[name] = clone(estimator).fit(Xtr, y_target)

        #jedinstvene oznake za metrike (BayesianRidge predvidja broj, ostali klasu)
        pva = (return_to_signal(fitted[name].predict(Xva), threshold)
               if name == 'BayesianRidge' else fitted[name].predict(Xva))
        val_scores[name] = metrics_dict(yva, pva)

    if select == 'auto':
        #odabir iskljucivo na validation, prioritet Macro F1, zatim Accuracy
        selected = max(
            fitted,
            key=lambda n: (val_scores[n]['macro_f1'], val_scores[n]['accuracy'])
        )
    else:
        if select not in fitted:
            raise ValueError(f'Nepoznata metoda: {select}')
        selected = select

    #odvojeni test, ni jedan rezultat nije koristen za biranje modela
    for name, estimator in fitted.items():
        pte = (return_to_signal(estimator.predict(Xte), threshold)
               if name == 'BayesianRidge' else estimator.predict(Xte))
        test_scores[name] = metrics_dict(yte, pte)
        if name == 'BayesianRidge':
            pred_return = estimator.predict(Xte)
            true_return = test['target_return']
            test_scores[name]['mae_return'] = float(mean_absolute_error(true_return, pred_return))
            test_scores[name]['rmse_return'] = float(
                np.sqrt(mean_squared_error(true_return, pred_return))
            )

    #dummy baseline se ne natjece za automatski odabir
    baseline = DummyClassifier(strategy='most_frequent').fit(Xtr, ytr)
    baseline_score = metrics_dict(yte, baseline.predict(Xte))

    #nakon evaluacije odabrani pristup ponovno ucimo na svim poznatim oznakama
    if all_labeled is None:
        import pandas as pd
        all_labeled = pd.concat([train, valid, test]).sort_index()
    final_model = clone(fitted[selected])
    final_y = (all_labeled['target_return'] if selected == 'BayesianRidge'
               else all_labeled['label'].astype(str))
    final_model.fit(all_labeled[FEATURES], final_y)

    #zasebna procjena brojcanog prinosa za web panel neovisno o odabranom modelu
    bayes_final_model = clone(choices['BayesianRidge'])
    bayes_final_model.fit(all_labeled[FEATURES], all_labeled['target_return'])

    return {
        'selected': selected,
        'final_model': final_model,
        'bayes_final_model': bayes_final_model,
        'validation': val_scores,
        'test': test_scores,
        'baseline_test': baseline_score,
        'tuning': tuning,
        'tuning_enabled': bool(tune),
    }

def signal_probabilities(model, X, method, threshold=0.005):
    """Procjene BUY/KEEP/SELL za tocno jedan red; nisu kalibrirane

    BayesianRidge i GradientBoosting imaju predict_proba(). BayesianRidge predvida normalnu
    raspodjelu buduceg prinosa (modelna pretpostavka, ne jamstvo)
    """
    if len(X) != 1:
        raise ValueError('Za prikaz treba tocno jedan red ulaznih znacajki')
    if method in ('RandomForest', 'GradientBoosting'):
        probs = model.predict_proba(X)[0]
        raw = {str(label): float(value)
               for label, value in zip(model.classes_, probs)}
    elif method == 'BayesianRidge':
        #Pipeline StandardScaler -> BayesianRidge
        Xt = model[:-1].transform(X)
        mean, std = model.steps[-1][1].predict(Xt, return_std=True)
        mu, sigma = float(mean[0]), max(float(std[0]), 1e-12)
        sell = float(norm.cdf((-threshold - mu) / sigma))
        buy = float(norm.sf((threshold - mu) / sigma))
        raw = {'SELL': sell, 'KEEP': 1.0 - sell - buy, 'BUY': buy}
    else:
        raise ValueError(f'Nepoznata metoda: {method}')

    clean = {label: max(0.0, float(raw.get(label, 0.0))) for label in LABELS}
    total = sum(clean.values())
    if total <= 0:
        raise ValueError('Procjene vjerojatnosti nisu valjane')
    return {label: value / total for label, value in clean.items()}
