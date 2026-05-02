"""
VANET Traffic Congestion Prediction — Evaluation Module

Generates all evaluation metrics and plots for model assessment:
- Confusion matrix heatmap
- ROC-AUC curves (one-vs-rest)
- Feature importance bar chart
- SHAP summary and bar plots
- Precision-Recall curves
- Learning curves
- Model comparison tables
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score, f1_score,
    accuracy_score
)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)

LABEL_NAMES = ['Free-flow', 'Moderate', 'Heavy', 'Gridlock']
LABEL_COLORS = {
    'Free-flow': '#10b981',
    'Moderate': '#f59e0b',
    'Heavy': '#f97316',
    'Gridlock': '#ef4444'
}

plt.rcParams.update({
    'figure.facecolor': '#0f172a',
    'axes.facecolor': '#1e293b',
    'axes.edgecolor': '#334155',
    'axes.labelcolor': '#e2e8f0',
    'text.color': '#e2e8f0',
    'xtick.color': '#94a3b8',
    'ytick.color': '#94a3b8',
    'grid.color': '#334155',
    'legend.facecolor': '#1e293b',
    'legend.edgecolor': '#334155',
    'font.size': 11,
    'figure.dpi': 150,
})


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str,
    normalize: bool = True
) -> np.ndarray:
    """
    Plot and save a normalized confusion matrix heatmap.

    Args:
        y_true: True labels (encoded).
        y_pred: Predicted labels (encoded).
        save_path: Path to save the plot.
        normalize: Whether to normalize by true labels.

    Returns:
        The confusion matrix array.
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    else:
        cm_norm = cm

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_norm, annot=True, fmt='.3f' if normalize else 'd',
        cmap='YlOrRd', xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
        linewidths=0.5, linecolor='#334155',
        cbar_kws={'label': 'Proportion' if normalize else 'Count'},
        ax=ax
    )
    ax.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=13, fontweight='bold')
    ax.set_title('Normalized Confusion Matrix — XGBoost', fontsize=15, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")
    return cm


def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: str,
    n_classes: int = 4
) -> Dict[str, float]:
    """
    Plot ROC-AUC curves for all classes (one-vs-rest) on a single plot.

    Args:
        y_true: True labels (encoded).
        y_proba: Predicted probabilities (n_samples, n_classes).
        save_path: Path to save the plot.
        n_classes: Number of classes.

    Returns:
        Dictionary of AUC scores per class.
    """
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    colors = ['#10b981', '#f59e0b', '#f97316', '#ef4444']
    auc_scores = {}

    fig, ax = plt.subplots(figsize=(10, 8))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores[LABEL_NAMES[i]] = round(roc_auc, 4)
        ax.plot(fpr, tpr, color=colors[i], lw=2.5,
                label=f'{LABEL_NAMES[i]} (AUC = {roc_auc:.4f})')

    ax.plot([0, 1], [0, 1], 'w--', lw=1, alpha=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=13, fontweight='bold')
    ax.set_title('ROC-AUC Curves — One-vs-Rest (XGBoost)', fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    logger.info(f"ROC curves saved to {save_path}")
    return auc_scores


def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    save_path: str,
    top_n: int = 20
) -> List[Dict[str, Any]]:
    """
    Plot top-N feature importances from the XGBoost model.

    Args:
        model: Trained XGBoost model.
        feature_names: List of feature names.
        save_path: Path to save the plot.
        top_n: Number of top features to display.

    Returns:
        List of dicts with feature name and importance score.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
    y_pos = np.arange(top_n)

    ax.barh(y_pos, importances[indices][::-1], color=colors[::-1], edgecolor='#334155')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in indices][::-1], fontsize=10)
    ax.set_xlabel('Feature Importance (Gain)', fontsize=13, fontweight='bold')
    ax.set_title(f'Top {top_n} Feature Importances — XGBoost', fontsize=15, fontweight='bold', pad=15)
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    logger.info(f"Feature importance plot saved to {save_path}")

    result = []
    for i in indices:
        result.append({
            'feature': feature_names[i],
            'importance': round(float(importances[i]), 6)
        })
    return result


def plot_shap_summary(
    model: Any,
    X_sample: np.ndarray,
    feature_names: List[str],
    save_path_beeswarm: str,
    save_path_bar: str,
    max_samples: int = 2000
) -> None:
    """
    Generate SHAP beeswarm and bar plots.

    Args:
        model: Trained XGBoost model.
        X_sample: Feature array (will be subsampled if > max_samples).
        feature_names: List of feature names.
        save_path_beeswarm: Path to save beeswarm plot.
        save_path_bar: Path to save bar plot.
        max_samples: Maximum samples for SHAP computation.
    """
    try:
        import shap

        if len(X_sample) > max_samples:
            idx = np.random.choice(len(X_sample), max_samples, replace=False)
            X_sample = X_sample[idx]

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # Beeswarm plot
        fig, ax = plt.subplots(figsize=(14, 10))
        plt.sca(ax)
        shap.summary_plot(
            shap_values, X_sample,
            feature_names=feature_names,
            show=False, max_display=20,
            plot_size=None
        )
        ax.set_title('SHAP Summary Plot (Beeswarm)', fontsize=15, fontweight='bold', pad=15)
        plt.tight_layout()
        plt.savefig(save_path_beeswarm, bbox_inches='tight')
        plt.close()
        logger.info(f"SHAP beeswarm plot saved to {save_path_beeswarm}")

        # Bar plot
        fig, ax = plt.subplots(figsize=(12, 8))
        plt.sca(ax)
        shap.summary_plot(
            shap_values, X_sample,
            feature_names=feature_names,
            plot_type='bar', show=False,
            max_display=20, plot_size=None
        )
        ax.set_title('SHAP Feature Importance (Mean |SHAP|)', fontsize=15, fontweight='bold', pad=15)
        plt.tight_layout()
        plt.savefig(save_path_bar, bbox_inches='tight')
        plt.close()
        logger.info(f"SHAP bar plot saved to {save_path_bar}")

    except Exception as e:
        logger.error(f"SHAP plot generation failed: {e}")


def plot_precision_recall_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: str,
    n_classes: int = 4
) -> Dict[str, float]:
    """
    Plot Precision-Recall curves for all classes.

    Args:
        y_true: True labels (encoded).
        y_proba: Predicted probabilities.
        save_path: Path to save the plot.
        n_classes: Number of classes.

    Returns:
        Dictionary of average precision scores per class.
    """
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    colors = ['#10b981', '#f59e0b', '#f97316', '#ef4444']
    ap_scores = {}

    fig, ax = plt.subplots(figsize=(10, 8))
    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
        ap = average_precision_score(y_bin[:, i], y_proba[:, i])
        ap_scores[LABEL_NAMES[i]] = round(ap, 4)
        ax.plot(recall, precision, color=colors[i], lw=2.5,
                label=f'{LABEL_NAMES[i]} (AP = {ap:.4f})')

    ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=13, fontweight='bold')
    ax.set_title('Precision-Recall Curves — XGBoost', fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='lower left', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    logger.info(f"Precision-Recall curves saved to {save_path}")
    return ap_scores


def plot_learning_curve(
    results: Dict[str, Dict[str, List[float]]],
    save_path: str
) -> None:
    """
    Plot training vs validation loss over boosting rounds.

    Args:
        results: XGBoost evals_result dict.
        save_path: Path to save the plot.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    train_key = list(results.keys())[0]
    val_key = list(results.keys())[1] if len(results) > 1 else train_key

    train_loss = results[train_key]['mlogloss']
    val_loss = results[val_key]['mlogloss']
    epochs = range(1, len(train_loss) + 1)

    ax.plot(epochs, train_loss, color='#6366f1', lw=2, label='Train Loss')
    ax.plot(epochs, val_loss, color='#ef4444', lw=2, label='Validation Loss')
    ax.set_xlabel('Boosting Rounds', fontsize=13, fontweight='bold')
    ax.set_ylabel('Multi-class Log Loss', fontsize=13, fontweight='bold')
    ax.set_title('Learning Curve — Train vs Validation Loss', fontsize=15, fontweight='bold', pad=15)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    logger.info(f"Learning curve saved to {save_path}")


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray
) -> Dict[str, Any]:
    """
    Generate a comprehensive classification report.

    Args:
        y_true: True labels (encoded).
        y_pred: Predicted labels (encoded).
        y_proba: Predicted probabilities.

    Returns:
        Dictionary with all metrics.
    """
    report = classification_report(
        y_true, y_pred, target_names=LABEL_NAMES, output_dict=True
    )
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    return {
        'accuracy': round(acc, 6),
        'macro_f1': round(macro_f1, 6),
        'per_class': {
            name: {
                'precision': round(report[name]['precision'], 4),
                'recall': round(report[name]['recall'], 4),
                'f1_score': round(report[name]['f1-score'], 4),
                'support': int(report[name]['support'])
            }
            for name in LABEL_NAMES
        },
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_normalized': cm_norm.tolist()
    }


def generate_model_comparison(
    models_metrics: Dict[str, Dict[str, Any]]
) -> pd.DataFrame:
    """
    Create a comparison table for multiple models.

    Args:
        models_metrics: Dict mapping model name to its metrics dict.

    Returns:
        DataFrame with comparison data.
    """
    rows = []
    for name, metrics in models_metrics.items():
        rows.append({
            'Model': name,
            'Accuracy': metrics.get('accuracy', 0),
            'Macro F1': metrics.get('macro_f1', 0),
            'Training Time (s)': metrics.get('training_time', 0),
            'Inference Time (ms)': metrics.get('inference_time', 0),
            'Model Size (MB)': metrics.get('model_size', 0)
        })
    return pd.DataFrame(rows)
