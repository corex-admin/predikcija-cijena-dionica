"""Standardne klasifikacijske metrike i TP/TN/FP/FN po klasi"""

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score, balanced_accuracy_score)
from .config import LABELS

def metrics_dict(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    by_class = {}
    for i, label in enumerate(LABELS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(cm.sum() - tp - fp - fn)
        by_class[label] = {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn}
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=LABELS, average='macro', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'confusion_matrix': cm.tolist(),
        'report': classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0),
        'tp_tn_fp_fn': by_class,
        'n_samples': int(len(y_true)),
    }
