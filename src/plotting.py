"""
Plotting utilities for SHAP analysis and model evaluation.

This module contains all plotting functions for:
- Model performance visualization
- Confusion matrices
- SHAP value plots (violin, decision, comparison)
- Clustering visualizations
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
import seaborn as sns
import shap
from scipy import stats

# Nilearn imports (for brain visualization)
try:
    from nilearn import plotting as niplot
    from nilearn import datasets
    NILEARN_AVAILABLE = True
except ImportError:
    NILEARN_AVAILABLE = False
    print("Warning: nilearn not installed. Brain visualization will not be available.")


# ============================================================================
# Utility Functions (Confusion Matrices, etc.)
# ============================================================================

def plot_confusion_matrix(cm, title, save_path, labels=None):
    """
    Plot a single confusion matrix.

    Parameters:
    -----------
    cm : array-like
        Confusion matrix
    title : str
        Title for the plot
    save_path : str
        Full path to save the figure
    labels : list, optional
        Labels for the axes
    """
    if labels is None:
        labels = ['Predicted Negative', 'Predicted Positive']

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=['Actual Negative', 'Actual Positive']
    )
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('Actual label', fontsize=11)
    plt.xlabel('Predicted label', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices_comparison(cm_model, cm_voting, save_path):
    """
    Plot side-by-side comparison of model and voting confusion matrices.

    Parameters:
    -----------
    cm_model : array-like
        Confusion matrix for model predictions
    cm_voting : array-like
        Confusion matrix for voting predictions
    save_path : str
        Full path to save the figure
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 12))

    sns.heatmap(
        cm_model,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Predicted Negative', 'Predicted Positive'],
        yticklabels=['Actual Negative', 'Actual Positive'],
        ax=axes[0]
    )
    axes[0].set_title('Confusion Matrix - Model', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Predicted Label', fontsize=11)
    axes[0].set_ylabel('True Label', fontsize=11)

    sns.heatmap(
        cm_voting,
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=['Predicted Negative', 'Predicted Positive'],
        yticklabels=['Actual Negative', 'Actual Positive'],
        ax=axes[1]
    )
    axes[1].set_title('Confusion Matrix - SHAP-Voting', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Predicted Label', fontsize=11)
    axes[1].set_ylabel('True Label', fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_voting_performance(thetas, accs, aucs, save_path):
    """
    Plot SHAP voting performance across different thresholds.

    Parameters:
    -----------
    thetas : array-like
        Threshold values
    accs : array-like
        Accuracy scores for each threshold
    aucs : array-like
        AUC scores for each threshold
    save_path : str
        Full path to save the figure
    """
    plt.figure(figsize=(10, 6))
    plt.plot(thetas, accs, label="Accuracy", color="blue")
    plt.plot(thetas, aucs, label="AUC", color="red")
    plt.xlabel("Theta", fontsize=11)
    plt.ylabel("Performance", fontsize=11)
    plt.title("SHAP Voting Performance for Different Thresholds", fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_shap_violin(shap_values, features, feature_names, title, save_path, max_display=10, normalize=True):
    """
    Create SHAP violin plot.

    Parameters:
    -----------
    shap_values : array-like
        SHAP values
    features : array-like
        Feature values
    feature_names : list
        Names of features
    title : str
        Plot title
    save_path : str
        Full path to save the figure
    max_display : int
        Maximum number of features to display
    normalize : bool, optional
        If True, apply z-score normalization (mean=0, std=1) to make features
        with different scales comparable. Default: True
    """
    
    # Defensive validation: check for minimum sample count
    if len(shap_values) < 2:
        print(f"Warning: Cannot create violin plot '{title}' with {len(shap_values)} sample(s). Minimum 2 required.")
        return

    # Apply z-score normalization if requested
    if normalize:
        features_normalized = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-10)
    else:
        features_normalized = features

    shap.plots.violin(
        shap_values,
        features=features_normalized,
        max_display=max_display,
        feature_names=feature_names,
        plot_type="layered_violin",
        show=False
    )
    plt.title(title, fontsize=14, fontweight='bold')

    # Set symmetric x-axis limits based on SHAP values
    max_abs_shap = np.abs(shap_values).max()
    padding = max_abs_shap * 0.1  # Add 10% padding
    plt.xlim(-max_abs_shap - padding, max_abs_shap + padding)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_shap_decision(expected_value, shap_values, feature_names, title, save_path,
                       xlim=(-0.02, 1.02), highlight=None):
    """
    Create SHAP decision plot.

    Parameters:
    -----------
    expected_value : float
        Expected value from SHAP explainer
    shap_values : array-like
        SHAP values (already on probability scale)
    feature_names : list
        Names of features
    title : str
        Plot title
    save_path : str
        Full path to save the figure
    xlim : tuple, optional
        X-axis limits
    highlight : list, optional
        Indices to highlight
    """
    shap.decision_plot(
        expected_value,
        shap_values,
        feature_names,
        xlim=xlim,
        highlight=highlight,
        show=False
    )
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_comparison_scatter(values1, values2, shap_values1, shap_values2,
                           feature_names, labels, colors, title, save_path):
    """
    Create side-by-side comparison scatter plots for feature values and SHAP values.
    Uses the 2 features with highest mean absolute SHAP values.

    Parameters:
    -----------
    values1 : array-like
        Feature values for first group (e.g., TP)
    values2 : array-like
        Feature values for second group (e.g., FP)
    shap_values1 : array-like
        SHAP values for first group
    shap_values2 : array-like
        SHAP values for second group
    feature_names : list
        Names of all features
    labels : list
        Labels for legend [label1, label2]
    colors : list
        Colors for groups [color1, color2]
    title : str
        Main title for the figure
    save_path : str
        Full path to save the figure
    """
    # Find the 2 features with highest mean absolute SHAP values across both groups
    all_shap = np.vstack([shap_values1, shap_values2])
    mean_abs_shap = np.abs(all_shap).mean(axis=0)
    top_2_indices = np.argsort(mean_abs_shap)[-2:][::-1]

    top_feature_names = [feature_names[i] for i in top_2_indices]

    fig, axs = plt.subplots(2, 1, figsize=(10, 12))

    # Feature values plot
    axs[0].scatter(values1[:, top_2_indices[0]],
                   values1[:, top_2_indices[1]],
                   color=colors[0], alpha=0.8, label=labels[0], s=50)
    axs[0].scatter(values2[:, top_2_indices[0]],
                   values2[:, top_2_indices[1]],
                   color=colors[1], alpha=0.8, label=labels[1], s=50)
    axs[0].axhline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.3)
    axs[0].axvline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.3)
    axs[0].set_title('Feature Values', fontsize=12, fontweight='bold')
    axs[0].set_xlabel(top_feature_names[0], fontsize=11)
    axs[0].set_ylabel(top_feature_names[1], fontsize=11)
    axs[0].grid(True, linestyle='--', alpha=0.4)
    axs[0].legend(fontsize=10)

    # SHAP values plot
    axs[1].scatter(shap_values1[:, top_2_indices[0]],
                   shap_values1[:, top_2_indices[1]],
                   color=colors[0], alpha=0.8, label=labels[0], s=50)
    axs[1].scatter(shap_values2[:, top_2_indices[0]],
                   shap_values2[:, top_2_indices[1]],
                   color=colors[1], alpha=0.8, label=labels[1], s=50)
    axs[1].axhline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.3)
    axs[1].axvline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.3)
    axs[1].set_title('SHAP Values', fontsize=12, fontweight='bold')
    axs[1].set_xlabel(top_feature_names[0], fontsize=11)
    axs[1].set_ylabel(top_feature_names[1], fontsize=11)
    axs[1].grid(True, linestyle='--', alpha=0.4)
    axs[1].legend(fontsize=10)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# 1. MODEL PERFORMANCE ANALYSIS PLOTTING FUNCTIONS
# ============================================================================

def plot_model_performance_lines(metrics_df, save_path,
                                  reference_auc=0.927, reference_acc=0.846):
    """
    Plot line plots showing model performance across all splits.
    Creates two subplots: one for test AUC and one for test accuracy.

    Parameters:
    -----------
    metrics_df : pd.DataFrame
        DataFrame containing model metrics with columns:
        'model_name', 'split', 'test_auc', 'test_accuracy'
    save_path : str
        Full path to save the figure
    reference_auc : float, optional
        Reference AUC value to plot as horizontal line (default: 0.927)
    reference_acc : float, optional
        Reference accuracy value to plot as horizontal line (default: 0.846)
    """
    # Get unique models and create color palette
    unique_models = metrics_df['model_name'].unique()
    num_models = len(unique_models)
    colors = plt.cm.tab20(np.linspace(0, 1, num_models))
    model_colors = {model: colors[i] for i, model in enumerate(unique_models)}

    # Create figure with 2 subplots (one for AUC, one for Accuracy)
    fig, axes = plt.subplots(2, 1, figsize=(20, 14))

    # Sort splits numerically for better visualization
    sorted_splits = sorted(metrics_df['split'].unique(), key=lambda x: int(x))

    # Create mapping from split name to sequential index for even spacing
    split_to_index = {split: i for i, split in enumerate(sorted_splits)}

    # Plot 1: Test AUC across all splits
    ax1 = axes[0]
    for model_name in unique_models:
        model_data = metrics_df[metrics_df['model_name'] == model_name].copy()
        model_data['split_int'] = model_data['split'].astype(int)
        model_data = model_data.sort_values('split_int')

        # Map splits to sequential indices for even spacing
        model_data['split_index'] = model_data['split'].map(split_to_index)

        # Plot using sequential indices for even spacing
        ax1.plot(model_data['split_index'], model_data['test_auc'],
                 marker='o', label=model_name, alpha=0.7,
                 linewidth=1.5, markersize=4, color=model_colors[model_name])

    ax1.set_xlabel('Split', fontsize=14)
    ax1.set_ylabel('Test AUC', fontsize=14)
    ax1.set_title('Test AUC Across Splits', fontsize=16, fontweight='bold')
    ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=reference_auc, color='red', linestyle='--', linewidth=2,
                alpha=0.5, label='Original AUC')

    # Adjust x-axis labels - use sequential indices with split names as labels
    tick_step = max(1, len(sorted_splits)//20)
    ax1.set_xticks(range(0, len(sorted_splits), tick_step))
    ax1.set_xticklabels([sorted_splits[i] for i in range(0, len(sorted_splits), tick_step)],
                         rotation=45, ha='right')

    # Plot 2: Test Accuracy across all splits
    ax2 = axes[1]
    for model_name in unique_models:
        model_data = metrics_df[metrics_df['model_name'] == model_name].copy()
        model_data['split_int'] = model_data['split'].astype(int)
        model_data = model_data.sort_values('split_int')

        # Map splits to sequential indices for even spacing
        model_data['split_index'] = model_data['split'].map(split_to_index)

        # Plot using sequential indices for even spacing
        ax2.plot(model_data['split_index'], model_data['test_accuracy'],
                 marker='o', label=model_name, alpha=0.7,
                 linewidth=1.5, markersize=4, color=model_colors[model_name])

    ax2.set_xlabel('Split', fontsize=14)
    ax2.set_ylabel('Test Accuracy', fontsize=14)
    ax2.set_title('Test Accuracy Across Splits', fontsize=16, fontweight='bold')
    ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=reference_acc, color='pink', linestyle='--', linewidth=2,
                alpha=0.5, label='Original Accuracy')

    # Adjust x-axis labels - use sequential indices with split names as labels
    ax2.set_xticks(range(0, len(sorted_splits), tick_step))
    ax2.set_xticklabels([sorted_splits[i] for i in range(0, len(sorted_splits), tick_step)],
                         rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_model_performance_violinplots(metrics_df, save_path,
                                        reference_auc=0.927, reference_acc=0.846):
    """
    Plot violin plots showing distribution of model performance across all splits.
    Creates two subplots: one for test AUC and one for test accuracy.

    Parameters:
    -----------
    metrics_df : pd.DataFrame
        DataFrame containing model metrics with columns:
        'model_name', 'test_auc', 'test_accuracy'
    save_path : str
        Full path to save the figure
    reference_auc : float, optional
        Reference AUC value to plot as horizontal line (default: 0.927)
    reference_acc : float, optional
        Reference accuracy value to plot as horizontal line (default: 0.846)
    """
    # Create violin plots to show distribution of performance across splits
    fig, axes = plt.subplots(2, 1, figsize=(12, 12))

    # Violin plot for Test AUC
    ax1 = axes[0]
    sns.violinplot(data=metrics_df, x='model_name', y='test_auc', ax=ax1, inner='box')
    ax1.set_title('Test AUC Distribution by Model',
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Test AUC', fontsize=12)
    ax1.tick_params(axis='x', rotation=45)

    # Add reference line with label
    ax1.axhline(y=reference_auc, color='red', linestyle='--', linewidth=2,
                alpha=0.7, label=f'Reference AUC: {reference_auc:.3f}')
    ax1.legend(loc='lower right', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')

    # Violin plot for Test Accuracy
    ax2 = axes[1]
    sns.violinplot(data=metrics_df, x='model_name', y='test_accuracy', ax=ax2, inner='box')
    ax2.set_title('Test Accuracy Distribution by Model',
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Test Accuracy', fontsize=12)
    ax2.tick_params(axis='x', rotation=45)

    # Add reference line with label
    ax2.axhline(y=reference_acc, color='red', linestyle='--', linewidth=2,
                alpha=0.7, label=f'Reference Accuracy: {reference_acc:.3f}')
    ax2.legend(loc='lower right', fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# 2. GLOBAL LIME ANALYSIS PLOTTING FUNCTIONS
# ============================================================================

# ============================================================================
# 3. SHAP ANALYSIS PLOTTING FUNCTIONS
# ============================================================================


def plot_shap_feature_consistency(all_shap_results, metrics_df, feature_names, save_path, n_top_features=10):
    """
    Plot showing relationship between feature usage consistency and model performance.

    Analyzes whether models that value different features than the consensus perform
    better or worse. Two visualizations:
    1. Scatter plot: Model AUC vs feature usage deviation from consensus
    2. Feature importance plot: Which features distinguish high vs low performers

    Parameters:
    -----------
    all_shap_results : list of dict
        List of SHAP result dictionaries with 'shap_values_test', 'split', 'model'
    feature_names : list or pd.Index
        Names of all features
    save_path : str
        Full path to save the figure
    n_top_features : int
        Number of top features to track (default: 10)
    metrics_df : pd.DataFrame, optional
        DataFrame with 'split', 'model_name', 'test_auc' columns
    """
    if len(all_shap_results) == 0:
        print("Warning: No SHAP results provided for consistency plot")
        return

    # Step 1: Calculate mean SHAP importance across all splits (consensus)
    all_mean_shap = []
    for result in all_shap_results:
        mean_abs_shap = np.abs(result['shap_values_test']).mean(axis=0)
        all_mean_shap.append(mean_abs_shap)

    # Global consensus: mean SHAP across all splits
    consensus_shap = np.mean(all_mean_shap, axis=0)

    # Step 2: Calculate deviation from consensus for each split
    split_deviations = []
    for i, result in enumerate(all_shap_results):
        # Normalize both to sum to 1 (relative importance)
        split_shap_norm = all_mean_shap[i] / all_mean_shap[i].sum()
        consensus_norm = consensus_shap / consensus_shap.sum()

        # Calculate deviation (using MAD - mean absolute deviation)
        deviation = np.abs(split_shap_norm - consensus_norm).mean()

        split_deviations.append({
            'split': result['split'],
            'model': result.get('model', 'unknown'),
            'deviation': deviation,
            'shap_values': all_mean_shap[i]
        })

    deviation_df = pd.DataFrame(split_deviations)

    # Step 3: Merge with performance metrics if available
    if metrics_df is not None:
        metrics_df_copy = metrics_df.copy()
        metrics_df_copy['split'] = metrics_df_copy['split'].astype(str)
        deviation_df['split'] = deviation_df['split'].astype(str)

        # Match on split and model
        merged_df = pd.merge(
            deviation_df,
            metrics_df_copy[['split', 'model_name', 'test_auc']],
            left_on=['split', 'model'],
            right_on=['split', 'model_name'],
            how='left'
        )
    else:
        merged_df = deviation_df
        merged_df['test_auc'] = np.nan

    # Create two-panel plot
    fig = plt.figure(figsize=(12, 12))
    gs = fig.add_gridspec(2, 1, hspace=0.4)

    # =========================================================================
    # Panel 1: AUC vs Feature Usage Deviation
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 0])

    if not merged_df['test_auc'].isna().all():
        # Scatter plot with color gradient
        scatter = ax1.scatter(merged_df['deviation'], merged_df['test_auc'],
                            c=merged_df['test_auc'], cmap='RdYlGn',
                            s=100, alpha=0.7, edgecolors='black', linewidth=0.5)

        # Add trend line
        valid_mask = ~merged_df['test_auc'].isna()
        if valid_mask.sum() > 1:
            z = np.polyfit(merged_df.loc[valid_mask, 'deviation'],
                          merged_df.loc[valid_mask, 'test_auc'], 1)
            p = np.poly1d(z)
            x_trend = np.linspace(merged_df['deviation'].min(),
                                 merged_df['deviation'].max(), 100)
            ax1.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2,
                    label='Trend line')

            # Calculate correlation
            corr = merged_df.loc[valid_mask, 'deviation'].corr(
                   merged_df.loc[valid_mask, 'test_auc'])
            ax1.text(0.05, 0.95, f'Correlation: {corr:.3f}',
                    transform=ax1.transAxes, fontsize=11,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax1)
        cbar.set_label('Test AUC', fontsize=10)

        ax1.set_xlabel('Feature Usage Deviation from Consensus', fontsize=12)
        ax1.set_ylabel('Test AUC', fontsize=12)
        ax1.set_title('Model Performance vs Feature Usage Consistency',
                     fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='lower right')
    else:
        ax1.text(0.5, 0.5, 'No performance metrics available',
                ha='center', va='center', fontsize=12)
        ax1.set_xlabel('Feature Usage Deviation from Consensus', fontsize=12)
        ax1.set_ylabel('Test AUC', fontsize=12)

    # =========================================================================
    # Panel 2: Feature Importance Comparison (High vs Low Performers)
    # =========================================================================
    ax2 = fig.add_subplot(gs[1, 0])

    if not merged_df['test_auc'].isna().all():
        # Split into high and low performers (median split)
        median_auc = merged_df['test_auc'].median()
        high_performers = merged_df[merged_df['test_auc'] >= median_auc]
        low_performers = merged_df[merged_df['test_auc'] < median_auc]

        # Calculate mean SHAP for each group
        high_perf_shap = np.mean([row['shap_values'] for _, row in high_performers.iterrows()], axis=0)
        low_perf_shap = np.mean([row['shap_values'] for _, row in low_performers.iterrows()], axis=0)

        # Find features with biggest difference
        shap_diff = high_perf_shap - low_perf_shap
        top_diff_indices = np.argsort(np.abs(shap_diff))[-n_top_features:][::-1]

        # Create comparison bar plot
        y_pos = np.arange(n_top_features)
        width = 0.35

        high_vals = high_perf_shap[top_diff_indices]
        low_vals = low_perf_shap[top_diff_indices]
        feature_labels = [feature_names[i] for i in top_diff_indices]

        bars1 = ax2.barh(y_pos - width/2, high_vals, width,
                        label=f'High Performers (AUC ≥ {median_auc:.3f})',
                        color='green', alpha=0.7)
        bars2 = ax2.barh(y_pos + width/2, low_vals, width,
                        label=f'Low Performers (AUC < {median_auc:.3f})',
                        color='red', alpha=0.7)

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(feature_labels, fontsize=10)
        ax2.set_xlabel('Mean Absolute SHAP Value', fontsize=12)
        ax2.set_title(f'Top {n_top_features} Features Distinguishing Performance',
                     fontsize=13, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        ax2.legend(loc='lower right', fontsize=9)
        ax2.invert_yaxis()
    else:
        ax2.text(0.5, 0.5, 'No performance metrics available',
                ha='center', va='center', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ SHAP consistency-performance plot saved to {save_path}")

    # Print summary statistics
    if not merged_df['test_auc'].isna().all():
        valid_mask = ~merged_df['test_auc'].isna()
        corr = merged_df.loc[valid_mask, 'deviation'].corr(
               merged_df.loc[valid_mask, 'test_auc'])
        print(f"  Correlation (Deviation vs AUC): {corr:.3f}")
        if corr < -0.3:
            print("  → Models consistent with consensus perform BETTER")
        elif corr > 0.3:
            print("  → Models deviating from consensus perform BETTER")
        else:
            print("  → Weak/no relationship between consistency and performance")


def plot_auc_vs_shap_deviation(all_shap_results, metrics_df, feature_names, save_path):
    """
    Plot correlation between AUC performance and SHAP value deviation from mean.

    Tests the hypothesis that worse performance (lower AUC) correlates with
    higher deviation in SHAP values from the overall mean SHAP values.

    Parameters:
    -----------
    all_shap_results : list of dict
        List of SHAP result dictionaries, each containing:
        - 'shap_values_test': SHAP values for test set
        - 'split': split name
        - 'model': model name
    metrics_df : pd.DataFrame
        DataFrame containing model metrics with columns:
        'model_name', 'split', 'test_auc'
    feature_names : list or pd.Index
        Names of all features
    save_path : str
        Full path to save the figure
    """
    if len(all_shap_results) == 0:
        print("Warning: No SHAP results provided for AUC vs deviation plot")
        return

    # Step 1: Calculate mean absolute SHAP values for each split
    split_mean_shap = []
    split_info = []

    for result in all_shap_results:
        mean_abs_shap = np.abs(result['shap_values_test']).mean(axis=0)
        split_mean_shap.append(mean_abs_shap)
        split_info.append({
            'split': result['split'],
            'model': result['model']
        })

    # Convert to array (n_splits x n_features)
    split_mean_shap = np.array(split_mean_shap)

    # Step 2: Calculate global mean SHAP values across all splits
    global_mean_shap = np.mean(split_mean_shap, axis=0)

    # Step 3: Calculate deviation metrics for each split
    deviations = []
    sample_deviations = []  # Store per-sample deviations for distribution plot

    for i, info in enumerate(split_info):
        # Calculate different deviation metrics
        # 1. Mean absolute deviation from global mean
        mad = np.abs(split_mean_shap[i] - global_mean_shap).mean()

        # 2. Root mean squared deviation
        rmsd = np.sqrt(((split_mean_shap[i] - global_mean_shap) ** 2).mean())

        cv = np.abs((split_mean_shap[i] - global_mean_shap) / (global_mean_shap + 1e-10)).mean()

        deviations.append({
            'split': info['split'],
            'model': info['model'],
            'mad': mad,
            'rmsd': rmsd,
            'cv': cv
        })

        # Calculate per-sample deviation for distribution plot
        result = all_shap_results[i]
        abs_shap = np.abs(result['shap_values_test'])
        sample_dev = np.abs(abs_shap - global_mean_shap).mean(axis=1)
        sample_deviations.extend(sample_dev)

    deviation_df = pd.DataFrame(deviations)
    sample_deviations = np.array(sample_deviations)

    # Step 4: Merge with metrics to get AUC
    metrics_df_copy = metrics_df.copy()
    metrics_df_copy['split'] = metrics_df_copy['split'].astype(str)
    deviation_df['split'] = deviation_df['split'].astype(str)

    merged_df = deviation_df.merge(
        metrics_df_copy[['split', 'model_name', 'test_auc']],
        left_on=['split', 'model'],
        right_on=['split', 'model_name'],
        how='inner'
    )

    if len(merged_df) == 0:
        print("Warning: No matching splits found between SHAP results and metrics")
        return

    # Step 5: Create separate visualizations
    import os
    base_dir = os.path.dirname(save_path)

    # =========================================================================
    # PLOT 1: AUC vs SHAP Correlation (Both scatter plots)
    # =========================================================================
    # Create single plot figure
    fig1 = plt.figure(figsize=(10, 6))
    ax1 = fig1.add_subplot(111)  # Single subplot

    # AUC vs MAD scatter plot
    scatter1 = ax1.scatter(merged_df['test_auc'], merged_df['mad'],
                          c='steelblue',
                          s=100, alpha=0.6, edgecolors='black', linewidth=0.5)

    # Add trend line
    z1 = np.polyfit(merged_df['test_auc'], merged_df['mad'], 1)
    p1 = np.poly1d(z1)
    x_trend = np.linspace(merged_df['test_auc'].min(), merged_df['test_auc'].max(), 100)
    ax1.plot(x_trend, p1(x_trend), "r--", alpha=0.8, linewidth=2, label='Trend line')

    # Calculate correlation
    corr1 = merged_df['test_auc'].corr(merged_df['mad'])
    ax1.set_xlabel('Test AUC', fontsize=12)
    ax1.set_ylabel('Mean Absolute Deviation', fontsize=12)
    ax1.set_title('AUC vs SHAP Deviation',
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    correlation_save_path = os.path.join(base_dir, 'auc_vs_shap_correlation.pdf')
    plt.tight_layout()
    plt.savefig(correlation_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ AUC vs SHAP correlation plot saved to {correlation_save_path}")

    # =========================================================================
    # PLOT 1b: Fine-grained Sample-Level Correlation
    # =========================================================================
    # Calculate per-sample deviations and prediction confidence
    sample_level_data = []

    # Check if labels and probabilities are available
    has_data = all('test_labels' in result and 'test_probabilities' in result
                   for result in all_shap_results)

    if has_data:
        # Calculate per-sample deviations and confidence error
        for i, result in enumerate(all_shap_results):
            # Get SHAP values, probabilities, and labels for this split
            shap_values = result['shap_values_test']
            probabilities = result.get('test_probabilities', None)
            labels = result.get('test_labels', None)

            if probabilities is None or labels is None:
                continue

            # Convert labels to numpy if needed
            if hasattr(labels, 'values'):
                labels = labels.values

            # Calculate per-sample deviation from split mean (not global mean)
            split_mean = np.abs(shap_values).mean(axis=0)
            abs_shap = np.abs(shap_values)

            for j in range(len(shap_values)):
                # Calculate MAD for this sample from split mean
                sample_mad = np.abs(abs_shap[j] - split_mean).mean()

                # Calculate prediction confidence: 1 - |probability - actual_label|
                # High value (close to 1) = confident and correct
                # Low value (close to 0) = confident but wrong
                prob_error = np.abs(probabilities[j] - labels[j])
                confidence = 1 - prob_error

                sample_level_data.append({
                    'split': result['split'],
                    'sample_idx': j,
                    'mad': sample_mad,
                    'confidence': confidence
                })

    if len(sample_level_data) > 0:
        sample_df = pd.DataFrame(sample_level_data)

        # Create fine-grained scatter plot
        fig1b = plt.figure(figsize=(10, 6))
        ax1b = fig1b.add_subplot(111)

        # Color by confidence (gradient from red=low to green=high)
        scatter1b = ax1b.scatter(sample_df['mad'], sample_df['confidence'],
                                c=sample_df['confidence'], cmap='RdYlGn',
                                s=30, alpha=0.5, edgecolors='none', vmin=0, vmax=1)

        # Add colorbar
        cbar = plt.colorbar(scatter1b, ax=ax1b)
        cbar.set_label('Prediction Confidence', fontsize=10)

        # Add trend line - Calculate mean confidence per MAD bin
        sample_df_sorted = sample_df.sort_values('mad')
        window_size = max(10, len(sample_df) // 20)
        mad_bins = []
        conf_bins = []

        for i in range(0, len(sample_df_sorted) - window_size, window_size // 2):
            window = sample_df_sorted.iloc[i:i+window_size]
            mad_bins.append(window['mad'].mean())
            conf_bins.append(window['confidence'].mean())

        if len(mad_bins) > 1:
            ax1b.plot(mad_bins, conf_bins, 'b-', linewidth=2, alpha=0.8, label='Moving average')

        # Calculate correlation
        corr_fine = sample_df['mad'].corr(sample_df['confidence'])

        ax1b.set_xlabel('Sample MAD from Split Mean', fontsize=12)
        ax1b.set_ylabel('Prediction Confidence (1 - |prob - label|)', fontsize=12)
        ax1b.set_title('Sample-Level Confidence vs SHAP Deviation',
                      fontsize=14, fontweight='bold')
        ax1b.set_ylim(-0.05, 1.05)
        ax1b.grid(True, alpha=0.3)

        if len(mad_bins) > 1:
            ax1b.legend(loc='best')

        correlation_fine_save_path = os.path.join(base_dir, 'auc_vs_shap_correlation_fine.pdf')
        plt.tight_layout()
        plt.savefig(correlation_fine_save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Fine-grained correlation plot saved to {correlation_fine_save_path}")
        print(f"  Sample-level correlation (MAD vs Confidence): {corr_fine:.3f}")
    elif has_data:
        print("  ⚠ Skipping fine-grained plot: no valid sample data collected")
    else:
        print("  ⚠ Skipping fine-grained plot: test labels/probabilities not available in SHAP results")

    # =========================================================================
    # PLOT 2: AUC Quartiles Distribution
    # =========================================================================
    fig2 = plt.figure(figsize=(12, 6))
    ax3 = fig2.add_subplot(1, 1, 1)

    # Create AUC quartiles
    merged_df['auc_quartile'] = pd.qcut(merged_df['test_auc'], q=4,
                                         labels=['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)'])

    merged_df.boxplot(column='mad', by='auc_quartile', ax=ax3)
    ax3.set_xlabel('AUC Quartile', fontsize=12)
    ax3.set_ylabel('Mean Absolute Deviation', fontsize=12)
    ax3.set_title('SHAP Deviation Distribution by AUC Performance',
                  fontsize=14, fontweight='bold')
    plt.suptitle('')  # Remove automatic title
    ax3.grid(True, alpha=0.3, axis='y')

    quartiles_save_path = os.path.join(base_dir, 'auc_vs_shap_quartiles.pdf')
    plt.tight_layout()
    plt.savefig(quartiles_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ AUC quartiles plot saved to {quartiles_save_path}")

    # =========================================================================
    # PLOT 3: Per-Sample Deviation Distribution
    # =========================================================================
    fig3 = plt.figure(figsize=(12, 6))
    ax4 = fig3.add_subplot(1, 1, 1)

    # Create histogram/distribution plot
    ax4.hist(sample_deviations, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax4.axvline(np.mean(sample_deviations), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(sample_deviations):.4f}')
    ax4.axvline(np.median(sample_deviations), color='orange', linestyle='--', linewidth=2, label=f'Median: {np.median(sample_deviations):.4f}')

    ax4.set_xlabel('Per-Sample Deviation from Global Mean', fontsize=12)
    ax4.set_ylabel('Frequency', fontsize=12)
    ax4.set_title('Distribution of Sample-wise SHAP Deviations',
                  fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.legend()

    distribution_save_path = os.path.join(base_dir, 'auc_vs_shap_distribution.pdf')
    plt.tight_layout()
    plt.savefig(distribution_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Sample deviation distribution plot saved to {distribution_save_path}")

    print(f"  Correlation (AUC vs MAD): {corr1:.3f}")

    # Calculate RMSD correlation for return value (even though not plotted)
    corr2 = merged_df['test_auc'].corr(merged_df['rmsd'])

    # Return summary statistics for further analysis
    return {
        'correlation_mad': corr1,
        'correlation_rmsd': corr2,
        'merged_data': merged_df
    }


def plot_shap_generalization_comparison(
    main_shap_results,
    gen_shap_results,
    feature_names,
    save_path,
    n_top_features=15,
    vertical_spacing=0.5,
    ridge_height=0.4
):
    """
    Create ridge plot comparing SHAP value distributions between main and generalization datasets.

    Shows overlapping KDE curves for each feature across datasets, with:
    - Main dataset (blue)
    - Generalization dataset (orange)

    Parameters:
    -----------
    main_shap_results : list of dict
        SHAP results from main analysis (100 splits)
    gen_shap_results : list of dict
        SHAP results from generalization dataset (100 splits)
    feature_names : list
        Names of all features (58 brain regions)
    save_path : str
        Path to save the figure
    n_top_features : int
        Number of top features to display (default: 15)
    vertical_spacing : float
        Vertical space between feature rows (default: 0.5)
    ridge_height : float
        Maximum height of each ridge curve (default: 0.4)
    """
    print("Creating SHAP generalization comparison ridge plot...")

    # =========================================================================
    # STEP 1: Extract and aggregate SHAP values from both datasets
    # =========================================================================

    # Aggregate SHAP values: compute mean absolute SHAP per feature across all splits
    def aggregate_shap_values(shap_results):
        """Extract all test SHAP values and compute mean absolute value per feature."""
        all_shap_values = []

        for split_result in shap_results:
            if 'shap_values_test' in split_result:
                shap_test = split_result['shap_values_test']
                # Take absolute values
                all_shap_values.append(np.abs(shap_test))

        if len(all_shap_values) == 0:
            return None

        # Concatenate all samples from all splits
        all_shap_concat = np.vstack(all_shap_values)  # Shape: (total_samples, n_features)

        # Return all samples for each feature (for KDE)
        return all_shap_concat

    main_shap_data = aggregate_shap_values(main_shap_results)
    gen_shap_data = aggregate_shap_values(gen_shap_results)

    if main_shap_data is None or gen_shap_data is None:
        print("Error: Could not extract SHAP values from results")
        return

    print(f"  - Main dataset: {main_shap_data.shape[0]} samples × {main_shap_data.shape[1]} features")
    print(f"  - Generalization dataset: {gen_shap_data.shape[0]} samples × {gen_shap_data.shape[1]} features")

    # =========================================================================
    # STEP 2: Select top features based on combined importance
    # =========================================================================

    # Calculate statistics for each feature in both datasets
    main_mean = np.mean(main_shap_data, axis=0)
    main_median = np.median(main_shap_data, axis=0)
    main_std = np.std(main_shap_data, axis=0)

    gen_mean = np.mean(gen_shap_data, axis=0)
    gen_median = np.median(gen_shap_data, axis=0)
    gen_std = np.std(gen_shap_data, axis=0)

    # Combined importance (average of means for sorting)
    combined_importance = (main_mean + gen_mean) / 2

    # Print detailed statistics for all features sorted by combined importance (descending)
    print(f"\n{'='*120}")
    print("SHAP Value Statistics: Main vs Generalization Dataset (Descending Order)")
    print(f"{'='*120}")

    # Sort all features by combined importance (descending)
    all_sorted_indices = np.argsort(combined_importance)[::-1]

    print(f"\n{'Rank':<6}{'Feature':<35}{'Main Mean':<12}{'Main Med':<12}{'Main Std':<12}{'Gen Mean':<12}{'Gen Med':<12}{'Gen Std':<12}")
    print(f"{'-'*6}{'-'*35}{'-'*12}{'-'*12}{'-'*12}{'-'*12}{'-'*12}{'-'*12}")

    for rank, idx in enumerate(all_sorted_indices, 1):
        feature_name = feature_names[idx]
        print(f"{rank:<6}{feature_name:<35}{main_mean[idx]:<12.6f}{main_median[idx]:<12.6f}{main_std[idx]:<12.6f}"
              f"{gen_mean[idx]:<12.6f}{gen_median[idx]:<12.6f}{gen_std[idx]:<12.6f}")

    print(f"\n{'='*120}\n")

    # For backward compatibility with existing code
    main_importance = main_mean
    gen_importance = gen_mean

    # Get indices of top N features (sorted descending by importance)
    top_feature_indices = np.argsort(combined_importance)[-n_top_features:][::-1]

    # Get feature names - REVERSE order so highest importance is at top of plot
    top_features = [feature_names[i] for i in top_feature_indices[::-1]]
    top_feature_indices = top_feature_indices[::-1]

    print(f"  - Selected top {n_top_features} features by combined importance")
    print(f"  - Top feature: {feature_names[np.argsort(combined_importance)[-1]]} (mean |SHAP|: Main={main_importance[np.argsort(combined_importance)[-1]]:.4f}, Gen={gen_importance[np.argsort(combined_importance)[-1]]:.4f})")

    # =========================================================================
    # STEP 3: Setup figure and axes
    # =========================================================================

    # Optimize for A4: A4 is 8.27" x 11.69" in portrait
    # Use narrower width for better fit and adjust height based on features
    figsize = (8.0, max(6, n_top_features * 0.45))
    fig, ax = plt.subplots(figsize=figsize)

    # Define colors for datasets
    dataset_colors = {
        'Main': '#3498db',      # Blue
        'Generalization': '#e67e22'  # Orange
    }

    dataset_alphas = {
        'Main': 0.6,
        'Generalization': 0.5
    }

    # =========================================================================
    # STEP 4: Create KDE curves for each feature and dataset
    # =========================================================================

    y_positions = np.arange(n_top_features) * vertical_spacing

    # Determine x-axis range based on actual data
    all_values = np.concatenate([
        main_shap_data[:, top_feature_indices].flatten(),
        gen_shap_data[:, top_feature_indices].flatten()
    ])
    x_min, x_max = 0, np.percentile(all_values, 99.5)  # Use 99.5th percentile to avoid outliers
    x_range = np.linspace(x_min, x_max, 200)

    for feat_idx, (feature, feat_data_idx) in enumerate(zip(top_features, top_feature_indices)):
        y_baseline = y_positions[feat_idx]

        # Plot KDE for main dataset
        main_values = main_shap_data[:, feat_data_idx]
        gen_values = gen_shap_data[:, feat_data_idx]

        for dataset_name, values, color, alpha in [
            ('Main', main_values, dataset_colors['Main'], dataset_alphas['Main']),
            ('Generalization', gen_values, dataset_colors['Generalization'], dataset_alphas['Generalization'])
        ]:
            # Handle edge cases
            if len(values) < 2:
                print(f"  Warning: {dataset_name} has <2 samples for {feature}, skipping")
                continue

            # Check if all values are identical (KDE would fail)
            if np.std(values) < 1e-10:
                # Draw a vertical line instead
                mean_val = np.mean(values)
                ax.plot([mean_val, mean_val],
                       [y_baseline, y_baseline + ridge_height],
                       color=color,
                       linewidth=2,
                       alpha=alpha)
                continue

            # Create KDE
            try:
                kde = stats.gaussian_kde(values, bw_method='scott')
                density = kde(x_range)

                # Normalize density to ridge_height
                density_scaled = (density / density.max()) * ridge_height

                # Create filled polygon
                vertices = [(x_range[0], y_baseline)]
                for x, y in zip(x_range, y_baseline + density_scaled):
                    vertices.append((x, y))
                vertices.append((x_range[-1], y_baseline))

                poly = Polygon(
                    vertices,
                    facecolor=color,
                    edgecolor=color,
                    alpha=alpha,
                    linewidth=1.5
                )
                ax.add_patch(poly)

                # Add vertical line at mean
                mean_val = np.mean(values)
                ax.plot([mean_val, mean_val],
                       [y_baseline, y_baseline + ridge_height],
                       color=color,
                       linewidth=2,
                       alpha=0.9,
                       linestyle='--')

            except Exception as e:
                print(f"  Warning: KDE failed for {feature} - {dataset_name}: {e}")
                continue

    # =========================================================================
    # STEP 5: Format axes and labels
    # =========================================================================

    # Set y-axis labels (feature names) - optimized for A4
    ax.set_yticks(y_positions)
    ax.set_yticklabels(top_features, fontsize=9)

    # Set x-axis
    ax.set_xlabel('Absolute SHAP Value', fontsize=11, fontweight='bold')
    ax.set_xlim(x_min - 0.005, x_max * 1.05)

    # Remove y-axis label
    ax.set_ylabel('')

    # Set y-limits with padding
    ax.set_ylim(-0.3, y_positions[-1] + ridge_height + 0.3)

    # Add grid for readability
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Title - optimized for A4
    ax.set_title(
        f'SHAP Value Distributions: Main vs Generalization Dataset',
        fontsize=12,
        fontweight='bold',
        pad=15
    )

    # =========================================================================
    # STEP 6: Create legend
    # =========================================================================

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=dataset_colors['Main'], alpha=dataset_alphas['Main'],
              edgecolor=dataset_colors['Main'], label='Main Dataset'),
        Patch(facecolor=dataset_colors['Generalization'], alpha=dataset_alphas['Generalization'],
              edgecolor=dataset_colors['Generalization'], label='Generalization Dataset')
    ]
    ax.legend(
        handles=legend_elements,
        loc='lower right',
        frameon=True,
        framealpha=0.9,
        fontsize=9
    )

    # =========================================================================
    # STEP 7: Save figure
    # =========================================================================

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Ridge plot saved to {save_path}")


# ============================================================================
# 4. CLUSTERING ANALYSIS PLOTTING FUNCTIONS
# ============================================================================

def plot_clustering_with_model_performance(clustering_df, metrics_df, save_path,
                                          clustering_results=None, shap_results=None,
                                          feature_names=None):
    """
    Plot clustering performance scores split into 3 separate visualizations.

    Parameters:
    -----------
    clustering_df : pd.DataFrame
        DataFrame containing clustering scores with columns:
        'split', 'model', 'score_positive', 'score_negative', 'score_combined'
    metrics_df : pd.DataFrame
        DataFrame containing model metrics
    save_path : str
        Base path to save the figures (will create 3 separate files)
    clustering_results : list of dict, optional
        List of clustering result dictionaries from each split containing:
        - 'clusters_test': cluster assignments
        - 'split': split name
    shap_results : list of dict, optional
        List of SHAP result dictionaries for subtype analysis
    feature_names : list, optional
        Feature names for SHAP value analysis
    """
    # Handle missing values in clustering_df
    clustering_df_clean = clustering_df.dropna(subset=['bic_score'])

    if len(clustering_df_clean) == 0:
        print("Warning: No valid clustering data available")
        return

    # Determine save paths
    import os
    base_dir = os.path.dirname(save_path)
    performance_save_path = os.path.join(base_dir, 'clustering_performance.pdf')
    comparison_save_path = os.path.join(base_dir, 'clustering_train_test_comparison.pdf')
    subtype_save_path = os.path.join(base_dir, 'clustering_subtype_features.pdf')

    # =========================================================================
    # PLOT 1: Performance Distribution (Train vs Test)
    # =========================================================================
    fig1 = plt.figure(figsize=(12, 12))
    gs1 = fig1.add_gridspec(2, 1, hspace=0.4)

    # Subplot 1a: Box plots for train and test
    ax1a = fig1.add_subplot(gs1[0, 0])

    # Prepare data
    clustering_data = pd.DataFrame({
        'Training': clustering_df_clean['bic_score'],
        'Test': clustering_df_clean['bic_test']
    })

    # Create box plots
    bp = ax1a.boxplot([clustering_data['Training'].dropna(),
                        clustering_data['Test'].dropna()],
                       labels=['Training', 'Test'],
                       patch_artist=True,
                       widths=0.6)

    # Color the boxes
    colors = ['#2ecc71', '#3498db']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Add median annotations
    medians = [np.median(clustering_data['Training'].dropna()),
               np.median(clustering_data['Test'].dropna())]

    for i, median in enumerate(medians):
        ax1a.text(i + 1, median, f'{median:.3f}',
                  ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax1a.set_ylabel('BIC Score (Positive Samples)', fontsize=12)
    ax1a.set_title('BIC Score Distribution: Train vs Test',
                   fontsize=13, fontweight='bold')
    ax1a.grid(True, alpha=0.3, axis='y')

    # Subplot 1b: Histogram of training scores
    ax1b = fig1.add_subplot(gs1[1, 0])

    n, bins, patches = ax1b.hist(clustering_df_clean['bic_score'],
                                  bins=15, alpha=0.7, color='#2ecc71',
                                  edgecolor='black', linewidth=1.2)

    # Add median and mean lines
    median_train = np.median(clustering_df_clean['bic_score'])
    mean_train = clustering_df_clean['bic_score'].mean()

    ax1b.axvline(median_train, color='red', linestyle='--', linewidth=2,
                 label=f'Median: {median_train:.3f}')
    ax1b.axvline(mean_train, color='orange', linestyle='--', linewidth=2,
                 label=f'Mean: {mean_train:.3f}')

    ax1b.set_xlabel('Training BIC Score', fontsize=12)
    ax1b.set_ylabel('Number of Splits', fontsize=12)
    ax1b.set_title('Training BIC Distribution Across Splits',
                   fontsize=13, fontweight='bold')
    ax1b.legend(fontsize=10)
    ax1b.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Clustering Performance Overview', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(performance_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Clustering performance plot saved to {performance_save_path}")

    # =========================================================================
    # PLOT 2: Train vs Test Comparison
    # =========================================================================
    fig2 = plt.figure(figsize=(12, 6))
    ax2 = fig2.add_subplot(1, 1, 1)

    # Scatter plot comparing train vs test scores
    ax2.scatter(clustering_df_clean['bic_score'],
                clustering_df_clean['bic_test'],
                s=100, alpha=0.6, c='steelblue', edgecolors='black', linewidth=0.5)

    # Add diagonal reference line (y=x)
    min_val = min(clustering_df_clean['bic_score'].min(),
                  clustering_df_clean['bic_test'].min())
    max_val = max(clustering_df_clean['bic_score'].max(),
                  clustering_df_clean['bic_test'].max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
             alpha=0.5, label='Equal Performance Line')

    # Calculate correlation
    corr = clustering_df_clean['bic_score'].corr(clustering_df_clean['bic_test'])

    ax2.set_xlabel('Training BIC Score (Positive Samples)', fontsize=12)
    ax2.set_ylabel('Test BIC Score (Positive Samples)', fontsize=12)
    ax2.set_title('Train vs Test Clustering Performance',
                  fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    plt.savefig(comparison_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Train vs test comparison plot saved to {comparison_save_path}")

    # =========================================================================
    # PLOT 3: Subtype Feature Analysis (SHAP values per cluster)
    # =========================================================================
    if clustering_results is not None and shap_results is not None and feature_names is not None:
        plot_cluster_subtype_features(clustering_results, shap_results,
                                     feature_names, subtype_save_path)
    else:
        print("  ⚠ Skipping subtype feature analysis (missing clustering/SHAP results)")

    print(f"  Median training BIC score: {median_train:.4f}")
    print(f"  Median test BIC score: {medians[1]:.4f}")


def plot_cluster_subtype_features(clustering_results, shap_results, feature_names, save_path,
                                  n_top_features=10):
    """
    Plot which SHAP values are most present in each cluster to identify subtypes.

    Parameters:
    -----------
    clustering_results : list of dict
        Clustering results from each split
    shap_results : list of dict
        SHAP results from each split
    feature_names : list
        Feature names
    save_path : str
        Path to save the figure
    n_top_features : int
        Number of top features to show per cluster
    """
    print("  Analyzing cluster subtypes based on SHAP values...")

    # Aggregate SHAP values by cluster across all splits
    cluster_shap_data = {}

    for clust_res, shap_res in zip(clustering_results, shap_results):
        if 'clusters_test' not in clust_res or 'shap_values_test' not in shap_res:
            continue

        clusters = clust_res['clusters_test']
        shap_values_all = shap_res['shap_values_test']
        test_labels = shap_res['test_labels']

        # Filter SHAP values for positive samples only (since clusters are positive-only)
        positive_mask = test_labels == 1
        shap_values_positive = shap_values_all[positive_mask]

        # Group SHAP values by cluster
        unique_clusters = np.unique(clusters)
        for cluster_id in unique_clusters:
            if cluster_id not in cluster_shap_data:
                cluster_shap_data[cluster_id] = []

            # Get SHAP values for samples in this cluster
            cluster_mask = clusters == cluster_id
            cluster_shaps = shap_values_positive[cluster_mask]

            # Calculate mean absolute SHAP for this cluster
            mean_abs_shap = np.abs(cluster_shaps).mean(axis=0)
            cluster_shap_data[cluster_id].append(mean_abs_shap)

    if len(cluster_shap_data) == 0:
        print("  Warning: No cluster data available for subtype analysis")
        return

    # Calculate mean SHAP importance across splits for each cluster
    sorted_cluster_ids = sorted(cluster_shap_data.keys())

    # Create cluster name mapping
    cluster_names = {}
    for idx, cid in enumerate(sorted_cluster_ids):
        if idx == 0:
            cluster_names[cid] = "Majority Cluster"
        elif idx == 1:
            cluster_names[cid] = "Minority Cluster"
        else:
            cluster_names[cid] = f"Cluster {cid}"

    # Calculate mean SHAP for each cluster
    cluster_mean_shap = {}
    for cluster_id, shap_arrays in cluster_shap_data.items():
        mean_shap = np.mean(shap_arrays, axis=0)
        cluster_mean_shap[cluster_id] = mean_shap
        print(f"  Processing cluster {cluster_id} ({cluster_names.get(cluster_id, f'Cluster {cluster_id}')}): {len(shap_arrays)} splits")

    # Get the two cluster IDs (assuming 2 clusters: Majority and Minority)
    if len(sorted_cluster_ids) != 2:
        print(f"  Warning: Expected 2 clusters, found {len(sorted_cluster_ids)}. Using first two clusters.")

    cluster_0_id = sorted_cluster_ids[0]
    cluster_1_id = sorted_cluster_ids[1] if len(sorted_cluster_ids) > 1 else sorted_cluster_ids[0]

    cluster_0_shap = cluster_mean_shap[cluster_0_id]
    cluster_1_shap = cluster_mean_shap[cluster_1_id]

    # Get top 10 features for each cluster individually
    top_cluster_0_indices = np.argsort(cluster_0_shap)[-n_top_features:][::-1]
    top_cluster_1_indices = np.argsort(cluster_1_shap)[-n_top_features:][::-1]

    # Use union of top features from both clusters
    top_indices = np.unique(np.concatenate([top_cluster_0_indices, top_cluster_1_indices]))

    print(f"  Selected {len(top_indices)} unique features (union of top {n_top_features} from each cluster)")

    # Extract data for selected features
    selected_features = [feature_names[i] for i in top_indices]
    cluster_0_values = cluster_0_shap[top_indices]
    cluster_1_values = cluster_1_shap[top_indices]

    # Sort features by the difference between clusters (most distinctive first)
    diff_values = np.abs(cluster_0_values - cluster_1_values)
    sort_idx = np.argsort(diff_values)[::-1]

    selected_features = [selected_features[i] for i in sort_idx]
    cluster_0_values = cluster_0_values[sort_idx]
    cluster_1_values = cluster_1_values[sort_idx]

    # Create diverging bar chart
    fig, ax = plt.subplots(figsize=(14, max(8, len(selected_features) * 0.6)))

    y_pos = np.arange(len(selected_features))

    # Plot bars extending in opposite directions
    # Majority cluster: bars extend to the LEFT (negative values)
    # Minority cluster: bars extend to the RIGHT (positive values)
    ax.barh(y_pos, -cluster_0_values, height=0.7,
           label=cluster_names[cluster_0_id],
           color='steelblue', alpha=0.8, edgecolor='black', linewidth=0.5)

    ax.barh(y_pos, cluster_1_values, height=0.7,
           label=cluster_names[cluster_1_id],
           color='coral', alpha=0.8, edgecolor='black', linewidth=0.5)

    # Set y-axis labels (feature names) in the center
    ax.set_yticks(y_pos)
    ax.set_yticklabels(selected_features, fontsize=10)
    ax.invert_yaxis()  # Highest difference at top

    # Add vertical line at x=0 to separate the two sides
    ax.axvline(x=0, color='black', linewidth=1.5, linestyle='-', zorder=3)

    # Configure x-axis
    max_abs_value = max(cluster_0_values.max(), cluster_1_values.max())
    ax.set_xlim(-max_abs_value * 1.1, max_abs_value * 1.1)

    # Use absolute values for x-axis labels (both sides show positive numbers)
    ax.set_xlabel('Mean Absolute SHAP Value', fontsize=12, fontweight='bold')

    # Custom x-axis formatter to show absolute values
    from matplotlib.ticker import FuncFormatter
    def abs_formatter(x, pos):
        return f'{abs(x):.3f}'
    ax.xaxis.set_major_formatter(FuncFormatter(abs_formatter))

    # Add title
    ax.set_title('Cluster Comparison: Feature Importance',
                fontsize=14, fontweight='bold', pad=20)

    # Add grid for better readability (only vertical lines)
    ax.grid(True, alpha=0.3, axis='x', zorder=0)

    # Add legend
    ax.legend(fontsize=11, loc='lower right', framealpha=0.9)

    # Add text labels to indicate direction in the middle of the plot
    mid_y = len(selected_features) / 2
    ax.text(-max_abs_value * 0.95, mid_y, f'{cluster_names[cluster_0_id]} →',
           fontsize=11, ha='left', va='center', color='steelblue', fontweight='bold')
    ax.text(max_abs_value * 0.95, mid_y, f'← {cluster_names[cluster_1_id]}',
           fontsize=11, ha='right', va='center', color='coral', fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Cluster subtype analysis plot saved to {save_path}")


def plot_cluster_brain_visualization(clustering_results, shap_results, feature_names, save_path):
    """
    Create 3D brain visualizations showing mean absolute SHAP values for each cluster.

    Uses nilearn to visualize brain regions with SHAP importance mapped to anatomical locations.
    Creates a single figure with subplots for Majority and Minority clusters, using global
    normalization so differences between clusters are visible.

    Parameters:
    -----------
    clustering_results : list of dict
        Clustering results from each split
    shap_results : list of dict
        SHAP results from each split
    feature_names : list
        Feature names (should contain brain region identifiers)
    save_path : str
        Path to save the figure

    Note:
    -----
    Requires nilearn to be installed: pip install nilearn
    """
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    print("  Creating brain visualizations for cluster subtypes...")

    # Aggregate SHAP values by cluster across all splits
    # clusters_test already contains only positive sample cluster assignments (from clustering.py)
    cluster_shap_data = {}

    for clust_res, shap_res in zip(clustering_results, shap_results):
        if 'clusters_test' not in clust_res or 'shap_values_test' not in shap_res:
            continue

        clusters = clust_res['clusters_test']  # Already only positive samples
        shap_values_all = shap_res['shap_values_test']
        test_labels = shap_res['test_labels']

        # Get SHAP values for positive samples only
        positive_mask = test_labels == 1
        shap_values_positive = shap_values_all[positive_mask]

        # clusters and shap_values_positive should have the same length
        if len(clusters) != len(shap_values_positive):
            print(f"  Warning: Mismatch in lengths - clusters: {len(clusters)}, shap_positive: {len(shap_values_positive)}")
            continue

        # Group SHAP values by cluster
        for cluster_id in np.unique(clusters):
            if cluster_id not in cluster_shap_data:
                cluster_shap_data[cluster_id] = []

            # Get SHAP values for samples in this cluster
            cluster_mask = clusters == cluster_id
            cluster_shaps = shap_values_positive[cluster_mask]

            if len(cluster_shaps) > 0:
                # Calculate mean absolute SHAP for this cluster
                mean_abs_shap = np.abs(cluster_shaps).mean(axis=0)
                cluster_shap_data[cluster_id].append(mean_abs_shap)

    if len(cluster_shap_data) == 0:
        print("  Warning: No cluster data available for brain visualization")
        return

    # Calculate mean SHAP values across splits for each cluster
    cluster_mean_shap = {}
    for cluster_id, shap_arrays in cluster_shap_data.items():
        cluster_mean_shap[cluster_id] = np.mean(shap_arrays, axis=0)

    # Create brain region mapping from feature names
    brain_regions = _map_features_to_brain_regions(feature_names, cluster_mean_shap)

    if len(brain_regions) == 0:
        print("  Warning: Could not map features to brain regions for visualization")
        return

    # Get sorted cluster IDs (0 = Majority, 1 = Minority after relabeling in clustering.py)
    sorted_cluster_ids = sorted(cluster_shap_data.keys())
    n_clusters = min(len(sorted_cluster_ids), 2)

    # Create cluster names (0 = Majority, 1 = Minority based on clustering.py relabeling)
    cluster_names = {0: "Majority Cluster", 1: "Minority Cluster"}

    # Collect all mapped SHAP values across both clusters for GLOBAL normalization
    all_mapped_values = []
    cluster_data = {}

    for cluster_id in sorted_cluster_ids[:n_clusters]:
        shap_values = cluster_mean_shap[cluster_id]
        coords = []
        node_values = []
        mapped_features = []

        for i, feature in enumerate(feature_names):
            if feature in brain_regions:
                coords.append(brain_regions[feature])
                node_values.append(shap_values[i])
                mapped_features.append((feature, shap_values[i]))

        if len(coords) > 0:
            coords = np.array(coords)
            node_values = np.array(node_values)
            cluster_data[cluster_id] = {'coords': coords, 'values': node_values}
            all_mapped_values.extend(node_values.tolist())

            # Debug: print sum of SHAP values per cluster
            print(f"  Cluster {cluster_id} ({cluster_names.get(cluster_id, 'Unknown')}): "
                  f"sum={node_values.sum():.4f}, mean={node_values.mean():.6f}, max={node_values.max():.6f}")

            # Print top 5 features for this cluster with their coordinates
            sorted_features = sorted(mapped_features, key=lambda x: x[1], reverse=True)[:5]
            print(f"    Top 5 features:")
            for f, v in sorted_features:
                coord = brain_regions.get(f, "unmapped")
                print(f"      {f}: {v:.4f} at {coord}")

    if len(all_mapped_values) == 0:
        print("  Warning: No brain regions could be mapped")
        return

    # GLOBAL normalization so clusters are comparable
    all_values_array = np.array(all_mapped_values)
    global_min = 0.0
    global_max = np.percentile(all_values_array, 90)  # 90th percentile

    print(f"  Global color range (0-90th pctl): {global_min:.6f} - {global_max:.6f}")

    # Colormap
    cmap = cm.get_cmap('YlOrRd')  # Yellow-Orange-Red: light=low, dark=high
    norm = mcolors.Normalize(vmin=global_min, vmax=global_max)

    # Create figure - smaller to fit LaTeX page
    fig = plt.figure(figsize=(6.5, 8))

    from matplotlib.gridspec import GridSpec
    gs = GridSpec(n_clusters, 1, figure=fig, hspace=0.25, top=0.90, bottom=0.12)

    for idx, cluster_id in enumerate(sorted_cluster_ids[:n_clusters]):
        if cluster_id not in cluster_data:
            continue

        coords = cluster_data[cluster_id]['coords']
        node_values = cluster_data[cluster_id]['values']

        print(f"  Processing {cluster_names.get(cluster_id, f'Cluster {cluster_id}')}: {len(coords)} regions")

        # Create subplot
        ax = fig.add_subplot(gs[idx, 0])

        # Plot glass brain
        # display_mode='ortho' shows sagittal (L/R), coronal, and axial views
        # Neurological convention: left hemisphere on left side of image
        display = niplot.plot_glass_brain(
            None,
            threshold=0,
            colorbar=False,
            plot_abs=False,
            display_mode='ortho',  # Standard orthogonal views: sagittal, coronal, axial
            title=None,
            axes=ax
        )

        # Compute colors using GLOBAL normalization
        node_values_clipped = np.clip(node_values, global_min, global_max)
        marker_colors = [cmap(norm(val))[:3] for val in node_values_clipped]

        # Add markers
        display.add_markers(
            coords,
            marker_color=marker_colors,
            marker_size=70,
            alpha=0.9,
            edgecolor='black',
            linewidths=0.5
        )

        # Add cluster label
        ax.text(0.5, 1.02, cluster_names.get(cluster_id, f'Cluster {cluster_id}'),
                transform=ax.transAxes, fontsize=11, fontweight='bold',
                ha='center', va='bottom')

        # Add L/R labels to clarify laterality (neurological convention)
        ax.text(0.02, 0.5, 'L', transform=ax.transAxes, fontsize=9, fontweight='bold',
                ha='left', va='center', color='gray')
        ax.text(0.98, 0.5, 'R', transform=ax.transAxes, fontsize=9, fontweight='bold',
                ha='right', va='center', color='gray')

    # Add main title
    fig.suptitle('Mean Absolute SHAP Values by Cluster',
                 fontsize=12, fontweight='bold', y=0.96)

    # Add colorbar at the bottom
    cbar_ax = fig.add_axes([0.25, 0.05, 0.5, 0.02])
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Mean |SHAP|', fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # Save
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Brain visualization saved to {save_path}")


def _map_features_to_brain_regions(feature_names, cluster_mean_shap):
    """
    Map feature names to approximate brain region coordinates.

    This is a simplified mapping that assigns coordinates based on common
    neuroanatomical labels found in feature names.

    Returns:
    --------
    dict : Dictionary mapping region names to (x, y, z) coordinates
    """
    # Approximate MNI coordinates for major brain regions
    region_coords = {
        # Hippocampus
        'hippocampus_left': (-25, -20, -15),
        'hippocampus_right': (25, -20, -15),
        'hippocampus': (0, -20, -15),  # bilateral

        # Amygdala
        'amygdala_left': (-20, -5, -20),
        'amygdala_right': (20, -5, -20),
        'amygdala': (0, -5, -20),

        # Temporal lobe
        'temporal_left': (-55, -25, -10),
        'temporal_right': (55, -25, -10),
        'temporal': (0, -25, -10),

        # Parietal lobe
        'parietal_left': (-40, -50, 50),
        'parietal_right': (40, -50, 50),
        'parietal': (0, -50, 50),

        # Frontal lobe
        'frontal_left': (-30, 30, 30),
        'frontal_right': (30, 30, 30),
        'frontal': (0, 30, 30),

        # Occipital lobe
        'occipital_left': (-20, -90, 10),
        'occipital_right': (20, -90, 10),
        'occipital': (0, -90, 10),

        # Ventricles
        'ventricle_left': (-15, -30, 10),
        'ventricle_right': (15, -30, 10),
        'ventricle': (0, -30, 10),

        # Fourth ventricle
        'fourth_ventricle': (0, -40, -25),

        # Cerebellum
        'cerebellum_left': (-30, -60, -30),
        'cerebellum_right': (30, -60, -30),
        'cerebellum': (0, -60, -30),

        # White matter (centrum semiovale)
        'white_matter': (0, 0, 30),

        # Gray matter (cortical)
        'gray_matter': (0, 0, 40),
    }

    # Map feature names to regions
    mapped_regions = {}
    for feature in feature_names:
        feature_lower = feature.lower().replace(' ', '_')

        # Try to match feature name to region coordinates
        # Sort regions by length (longest first) to match more specific names first
        # e.g., 'hippocampus_left' should match before 'hippocampus'
        sorted_regions = sorted(region_coords.keys(), key=len, reverse=True)

        for region in sorted_regions:
            if region in feature_lower:
                mapped_regions[feature] = region_coords[region]
                break

    return mapped_regions


def _plot_brain_glass(ax, brain_regions, shap_values, feature_names, title=''):
    """
    Plot brain regions on glass brain using nilearn with SHAP values as node colors.

    Parameters:
        ax: matplotlib axis (will be used for positioning, nilearn creates its own figure)
        brain_regions: dict mapping feature names to MNI coordinates
        shap_values: array of SHAP values per feature
        feature_names: list of feature names
        title: plot title
    """
    if not NILEARN_AVAILABLE:
        print("Warning: nilearn not available. Install with: pip install nilearn")
        return

    # Prepare data for nilearn
    coords = []
    node_values = []

    for i, feature in enumerate(feature_names):
        if feature in brain_regions:
            coords.append(brain_regions[feature])
            node_values.append(shap_values[i])

    if len(coords) == 0:
        print(f"Warning: No brain regions mapped for {title}")
        return

    # Convert to numpy arrays
    coords = np.array(coords)
    node_values = np.array(node_values)

    # Normalize node values for coloring (0 to max)
    if node_values.max() > 0:
        node_values_norm = node_values / node_values.max()
    else:
        node_values_norm = node_values

    # Create glass brain plot
    # Use plot_markers to show nodes on glass brain
    display = niplot.plot_glass_brain(
        None,  # No stat map, just markers
        threshold=0,
        colorbar=True,
        plot_abs=False,
        display_mode='lyrz',  # Left, Y, Right, Z views
        title=title,
        figure=ax.figure,
        axes=ax
    )

    # Add markers for each brain region
    display.add_markers(
        coords,
        marker_color=node_values,
        marker_size=50 + node_values_norm * 100,  # Size proportional to SHAP value
        cmap='Oranges'
    )


def _plot_brain_regions_3d(ax, brain_regions, shap_values, feature_names, title=''):
    """
    Plot brain regions in 3D with SHAP values as colors and sizes.
    (Deprecated - use _plot_brain_glass instead)

    Parameters:
    -----------
    ax : matplotlib 3D axis
    brain_regions : dict
        Mapping of feature names to (x, y, z) coordinates
    shap_values : array
        SHAP values for each feature
    feature_names : list
        Feature names
    title : str
        Plot title
    """
    # Prepare data for plotting
    x_coords = []
    y_coords = []
    z_coords = []
    values = []
    labels = []

    for idx, feature in enumerate(feature_names):
        if feature in brain_regions:
            coords = brain_regions[feature]
            x_coords.append(coords[0])
            y_coords.append(coords[1])
            z_coords.append(coords[2])
            values.append(shap_values[idx])
            labels.append(feature)

    if len(x_coords) == 0:
        ax.text(0, 0, 0, 'No mappable\nbrain regions', ha='center', va='center', fontsize=12)
        ax.set_title(title, fontsize=12, fontweight='bold')
        return

    # Normalize values for color and size
    values = np.array(values)
    values_norm = values / (values.max() + 1e-10)

    # Create scatter plot
    scatter = ax.scatter(x_coords, y_coords, z_coords,
                        c=values, cmap='hot', s=values_norm * 500 + 50,
                        alpha=0.7, edgecolors='black', linewidth=1)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=10)
    cbar.set_label('Mean Absolute\nSHAP Value', fontsize=9)

    # Set labels and title
    ax.set_xlabel('Left ← X → Right', fontsize=9)
    ax.set_ylabel('Posterior ← Y → Anterior', fontsize=9)
    ax.set_zlabel('Inferior ← Z → Superior', fontsize=9)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10)

    # Set viewing angle
    ax.view_init(elev=20, azim=45)

    # Set axis limits for brain-like proportions
    ax.set_xlim(-80, 80)
    ax.set_ylim(-100, 70)
    ax.set_zlim(-50, 80)


# ============================================================================
# 5. PCA ANALYSIS PLOTTING FUNCTIONS
# ============================================================================

def plot_pca_analysis_comparison(pca_results, save_path):
    """
    Plot PCA analysis comparison across all splits.
    Shows explained variance statistics, component-wise feature importance patterns,
    and the relationship between PCA components and SHAP values.

    Parameters:
    -----------
    pca_results : list of dict
        List of PCA result dictionaries from each split, each containing:
        - 'comparison_df': DataFrame with feature rankings and importance
        - 'explained_variance': Explained variance ratio for components
        - 'split': Split name
        - 'model': Model name
    save_path : str
        Full path to save the figure
    """
    if len(pca_results) == 0:
        print("Warning: No PCA results provided for comparison plot")
        return

    # Determine save paths
    import os
    base_dir = os.path.dirname(save_path)
    variance_save_path = os.path.join(base_dir, 'pca_analysis_variance.pdf')
    consistency_save_path = os.path.join(base_dir, 'pca_analysis_consistency.pdf')
    importance_save_path = os.path.join(base_dir, 'pca_analysis_importance.pdf')

    # ========================================================================
    # PLOT 1: Explained Variance Statistics
    # ========================================================================
    fig1 = plt.figure(figsize=(12, 6))
    ax1 = fig1.add_subplot(1, 1, 1)

    # Calculate statistics for explained variance across splits
    all_explained_var = []
    for result in pca_results:
        explained_var = result['explained_variance']
        all_explained_var.append(explained_var)

    all_explained_var = np.array(all_explained_var)
    median_var = np.median(all_explained_var, axis=0)
    std_var = all_explained_var.std(axis=0)
    cumsum_median = np.cumsum(median_var)

    # Plot median and std for individual components
    components = np.arange(1, len(median_var) + 1)
    ax1.bar(components, median_var, yerr=std_var, alpha=0.7,
            color='steelblue', ecolor='black', capsize=3, label='Individual Component')

    # Overlay cumulative variance line
    ax1_twin = ax1.twinx()
    ax1_twin.plot(components, cumsum_median, 'ro-', linewidth=2,
                  markersize=6, label='Cumulative Variance')

    ax1.set_xlabel('Principal Component', fontsize=12)
    ax1.set_ylabel('Explained Variance (Median ± Std)', fontsize=12, color='steelblue')
    ax1_twin.set_ylabel('Cumulative Explained Variance', fontsize=12, color='red')
    ax1.set_title('PCA Explained Variance by Component',
                  fontsize=14, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax1_twin.tick_params(axis='y', labelcolor='red')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1_twin.set_ylim(0, 1)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig(variance_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ PCA variance plot saved to {variance_save_path}")

    # ========================================================================
    # PLOT 2: Feature Ranking Consistency
    # ========================================================================
    fig2 = plt.figure(figsize=(12, 6))
    ax2 = fig2.add_subplot(1, 1, 1)
    feature_pc1_counts = {}

    for result in pca_results:
        comparison_df = result['comparison_df']
        top_pc1_features = comparison_df.nlargest(10, 'PC1_Loading')
        for feature in top_pc1_features['Feature']:
            feature_pc1_counts[feature] = feature_pc1_counts.get(feature, 0) + 1

    # Sort and get top features
    sorted_features = sorted(feature_pc1_counts.items(), key=lambda x: x[1], reverse=True)[:15]
    features_names = [f[0] for f in sorted_features]
    counts = [f[1] for f in sorted_features]
    percentages = [c / len(pca_results) * 100 for c in counts]

    colors = plt.cm.RdYlGn(np.array(percentages) / 100)
    y_pos = np.arange(len(features_names))
    ax2.barh(y_pos, percentages, color=colors, alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(features_names, fontsize=10)
    ax2.set_xlabel('Percentage of Splits (%)', fontsize=12)
    ax2.set_title('Feature Consistency: Top 10 by PC1 Loading',
                  fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.savefig(consistency_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ PCA consistency plot saved to {consistency_save_path}")

    # ========================================================================
    # PLOT 3: Average SHAP Importance per PC Component
    # Shows which PCs capture features important for prediction
    # ========================================================================
    fig3 = plt.figure(figsize=(12, 6))
    ax3 = fig3.add_subplot(1, 1, 1)

    # Aggregate across all splits to get average feature importance per PC
    n_components = len(pca_results[0]['explained_variance'])
    pc_shap_importance = {f'PC{i+1}': [] for i in range(min(6, n_components))}

    for result in pca_results:
        comparison_df = result['comparison_df']

        # For each PC, calculate average SHAP importance of top features
        for i in range(min(6, n_components)):
            pc_col = f'PC{i+1}_Loading'
            # Get top 10 features by PC loading
            top_pc_features = comparison_df.nlargest(10, pc_col)
            # Average their SHAP importance
            avg_shap = top_pc_features['Shapley'].mean()
            pc_shap_importance[f'PC{i+1}'].append(avg_shap)

    # Calculate statistics
    pc_names = list(pc_shap_importance.keys())
    means = [np.mean(pc_shap_importance[pc]) for pc in pc_names]
    stds = [np.std(pc_shap_importance[pc]) for pc in pc_names]

    x_pos = np.arange(len(pc_names))
    bars = ax3.bar(x_pos, means, yerr=stds, alpha=0.8,
                   color='coral', ecolor='black', capsize=5)

    # Color bars by importance
    colors_gradient = plt.cm.YlOrRd(np.array(means) / max(means))
    for bar, color in zip(bars, colors_gradient):
        bar.set_color(color)

    ax3.set_xlabel('Principal Component', fontsize=12)
    ax3.set_ylabel('Avg SHAP Importance of Top 10 Features', fontsize=12)
    ax3.set_title('Predictive Importance by Principal Component',
                  fontsize=14, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(pc_names)
    ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(importance_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ PCA importance plot saved to {importance_save_path}")


# ============================================================================
# Helper Plotting Functions (Clustering, PCA details, LIME components)
# ============================================================================

def plot_bic_elbow(bic_scores, save_path):
    """
    Plot BIC scores for different numbers of clusters (elbow plot).

    Parameters:
    -----------
    bic_scores : list
        BIC scores for n_clusters from 2 to (2 + len(bic_scores) - 1)
        Typically for range(2, 7) which gives 5 scores
    save_path : str
        Full path to save the figure
    """
    # Clustering is done from 2 to 6, so n_clusters_range should be [2, 3, 4, 5, 6]
    n_clusters_range = list(range(2, len(bic_scores) + 2))

    plt.figure(figsize=(10, 6))
    plt.plot(n_clusters_range, bic_scores, marker='o', linewidth=2, markersize=8)

    # Mark the optimal point (lowest BIC)
    optimal_idx = bic_scores.index(min(bic_scores))
    optimal_n_clusters = n_clusters_range[optimal_idx]  # Use actual cluster number
    plt.plot(optimal_n_clusters, bic_scores[optimal_idx],
             marker='*', markersize=15, color='red',
             label=f'Optimal: {optimal_n_clusters} clusters')

    plt.xlabel('Number of Clusters', fontsize=11)
    plt.ylabel('BIC Score', fontsize=11)
    plt.title('BIC Elbow Plot - All Training Data', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    # Set x-axis to show only integer values
    plt.xticks(n_clusters_range)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_cluster_frequency_pie(cluster_labels, title, save_path):
    """
    Create pie chart of cluster frequencies.

    Parameters:
    -----------
    cluster_labels : pd.Series
        Cluster labels
    title : str
        Plot title
    save_path : str
        Full path to save the figure
    """
    plt.figure(figsize=(10, 8))
    plt.pie(
        cluster_labels.value_counts(normalize=True),
        labels=cluster_labels.value_counts(normalize=True).index,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.85
    )
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_nested_confusion_pie(group1_cluster_labels, group2_cluster_labels,
                               title, save_path,
                               group1_name='Group 1', group2_name='Group 2',
                               colors_main=None, colors_sub=None):
    """
    Create a general nested pie chart showing distribution of two groups by cluster.
    This is a flexible version that works for TP/FP, TN/FN, or any two groups.

    Parameters:
    -----------
    group1_cluster_labels : pd.Series
        Cluster labels for first group (e.g., TP or TN)
    group2_cluster_labels : pd.Series
        Cluster labels for second group (e.g., FP or FN)
    title : str
        Title for the plot
    save_path : str
        Full path to save the figure
    group1_name : str, optional
        Display name for first group (default: 'Group 1')
    group2_name : str, optional
        Display name for second group (default: 'Group 2')
    colors_main : list, optional
        Colors for main pie (2 colors). Default: ['#228833', '#ee6677']
    colors_sub : list, optional
        Colors for sub pie (4+ colors). Default: lighter shades for Majority, darker for Minority
    """
    # Count occurrences and sort by cluster name (alphabetically)
    # This ensures "Majority Cluster" comes before "Minority Cluster"
    group1_counts = group1_cluster_labels.value_counts().sort_index()
    group2_counts = group2_cluster_labels.value_counts().sort_index()

    # Default colors for main pie (inner ring)
    if colors_main is None:
        colors_main = ['#228833', '#ee6677']  # Green for group1, red for group2

    # Define color mapping based on cluster names (not position)
    # Lighter colors for Majority, darker for Minority
    color_map = {
        'Majority Cluster': '#66ccee',  # Light blue
        'Minority Cluster': '#4477aa',  # Dark blue
    }

    # Build the sizes and colors lists in the correct order
    sizes_sub = []
    colors_sub_list = []
    legend_patches = [
        mpatches.Patch(color=colors_main[0], label=group1_name),
        mpatches.Patch(color=colors_main[1], label=group2_name),
    ]

    # Process group1 (TP or TN)
    for cluster_name in sorted(group1_counts.index):
        count = group1_counts[cluster_name]
        sizes_sub.append(count)

        # Assign color based on cluster name
        if cluster_name in color_map:
            color = color_map[cluster_name]
        else:
            # Fallback for non-standard cluster names
            color = '#cccccc'

        colors_sub_list.append(color)
        legend_patches.append(
            mpatches.Patch(color=color, label=f'{group1_name} - {cluster_name}')
        )

    # Process group2 (FP or FN) - use slightly different shades
    color_map_group2 = {
        'Majority Cluster': '#ee9999',  # Light pink/red
        'Minority Cluster': '#cc6666',  # Darker pink/red
    }

    for cluster_name in sorted(group2_counts.index):
        count = group2_counts[cluster_name]
        sizes_sub.append(count)

        # Assign color based on cluster name
        if cluster_name in color_map_group2:
            color = color_map_group2[cluster_name]
        else:
            # Fallback for non-standard cluster names
            color = '#999999'

        colors_sub_list.append(color)
        legend_patches.append(
            mpatches.Patch(color=color, label=f'{group2_name} - {cluster_name}')
        )

    # Calculate sizes for main pie
    sizes_main = [len(group1_cluster_labels), len(group2_cluster_labels)]

    # Create figure
    plt.figure(figsize=(10, 8))

    # Outer pie (subcategories) - explicitly use our color list
    plt.pie(sizes_sub, radius=1.2, colors=colors_sub_list,
            wedgeprops=dict(width=0.4, edgecolor='w'),
            autopct='%1.1f%%', pctdistance=0.85)

    # Inner pie (main categories)
    plt.pie(sizes_main, radius=0.8, colors=colors_main,
            wedgeprops=dict(width=0.4, edgecolor='w'),
            autopct='%1.1f%%', pctdistance=0.7)

    plt.title(title, fontsize=14, fontweight='bold')

    # Add legend
    plt.legend(handles=legend_patches, loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_pca_shap_comparison(
    pc_loadings,
    shap_values,
    feature_names,
    n_components=6,
    n_top_features=10,
    save_path='pca_shap_comparison.pdf'
):
    """
    Plot PCA loadings vs SHAP values for multiple principal components.

    Parameters:
    -----------
    pc_loadings : np.ndarray
        PCA loadings array of shape (n_components, n_features)
    shap_values : np.ndarray
        SHAP values array of shape (n_samples, n_features)
    feature_names : list or pd.Index
        Names of features
    n_components : int
        Number of components to plot
    n_top_features : int
        Number of top features to highlight
    save_path : str
        Path to save the figure
    """
    import matplotlib.cm as cm

    # Create subplots - vertical layout
    fig, axes = plt.subplots(6, 1, figsize=(12, 24))
    axes = axes.flatten()

    # Get top features by absolute average Shapley importance
    top_features_idx = np.argsort(np.abs(shap_values).mean(axis=0))[-n_top_features:][::-1]

    # Generate colors for top features
    colors = cm.rainbow(np.linspace(0, 1, len(top_features_idx)))
    color_map = {idx: colors[i] for i, idx in enumerate(top_features_idx)}

    # Plot each PC
    for i, ax in enumerate(axes):
        if i >= n_components:
            ax.set_visible(False)
            continue

        # Plot only top features
        for color_idx, feat_idx in enumerate(top_features_idx):
            pc_loading = pc_loadings[i, feat_idx]
            shapley_vals = np.abs(shap_values[:, feat_idx])  # All Shapley values for this feature

            # Plot all points for this feature with consistent color
            ax.scatter([pc_loading] * len(shapley_vals),
                      shapley_vals,
                      alpha=0.5, s=20,
                      color=colors[color_idx])

        ax.set_xlabel(f'|PC{i+1} Loading| (from train)')
        ax.set_ylabel('|Shapley Value| (test samples)')
        ax.set_title(f'PC{i+1} vs Shapley Values')
        ax.grid(True, alpha=0.3)

    # Create legend with top features
    legend_elements = [mpatches.Patch(facecolor=colors[i], label=str(feature_names[idx]))
                      for i, idx in enumerate(top_features_idx)]

    # Add single legend for entire figure
    fig.legend(handles=legend_elements, bbox_to_anchor=(1.02, 0.5),
              loc='center left', fontsize=9, title=f'Top {n_top_features} Features')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_pca_loadings_comparison(
    comparison_df,
    n_components=3,
    save_path='pca_loadings_comparison.pdf'
):
    """
    Plot comparison of PCA loadings and Shapley importance.

    Parameters:
    -----------
    comparison_df : pd.DataFrame
        DataFrame with feature comparison metrics
    n_components : int
        Number of PCs to include in the plot
    save_path : str
        Path to save the figure
    """
    # Select top features by Shapley importance
    top_features_df = comparison_df.nlargest(15, 'Shapley').copy()

    fig, axes = plt.subplots(1, n_components, figsize=(15, 5))
    if n_components == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        pc_col = f'PC{i+1}_Loading'

        # Create bar plot
        x_pos = np.arange(len(top_features_df))
        width = 0.35

        ax.bar(x_pos - width/2, top_features_df['Shapley'], width,
              label='Shapley Importance', alpha=0.8, color='steelblue')
        ax.bar(x_pos + width/2, top_features_df[pc_col], width,
              label=f'PC{i+1} Loading', alpha=0.8, color='coral')

        ax.set_xlabel('Features')
        ax.set_ylabel('Absolute Value')
        ax.set_title(f'Shapley vs PC{i+1} Loading\n(Top 15 Features by Shapley)')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(top_features_df['Feature'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_logistic_regression_coefficients(coefficients, feature_names, save_path, top_n=10):
    """
    Plot top N coefficients from logistic regression model.

    Parameters:
    -----------
    coefficients : array-like
        Model coefficients
    feature_names : list or pd.Index
        Names of features
    save_path : str
        Full path to save the figure
    top_n : int
        Number of top coefficients to display
    """
    plt.figure(figsize=(10, 6))

    color_list = sns.color_palette("dark", len(feature_names))
    idx = np.argsort(np.abs(coefficients))[::-1]

    lreg_ax = plt.barh(
        feature_names[idx[:top_n]][::-1],
        coefficients[idx[:top_n]][::-1]
    )

    for i, bar in enumerate(lreg_ax):
        bar.set_color(color_list[idx[:top_n][::-1][i]])

    plt.box(False)
    plt.suptitle(f"Logistic Regression: Top {top_n} Coefficients",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_tree_model_feature_importance(tree_models, feature_names, save_path, top_n=10):
    """
    Plot feature importance for tree-based models.

    Parameters:
    -----------
    tree_models : list of dict
        List of dictionaries with 'name' and 'fi' (feature importance) keys
    feature_names : list or pd.Index
        Names of features
    save_path : str
        Full path to save the figure
    top_n : int
        Number of top features to display
    """
    color_list = sns.color_palette("dark", len(feature_names))

    fig, axs = plt.subplots(len(tree_models), 1, figsize=(6, 5 * len(tree_models)),
                            facecolor="w", edgecolor="k")
    fig.subplots_adjust(hspace=0.3, wspace=0.8)

    if len(tree_models) == 1:
        axs = [axs]
    else:
        axs = axs.ravel()

    for i in range(len(tree_models)):
        feature_importance = tree_models[i]["fi"]
        indices = np.argsort(feature_importance)
        indices = indices[-top_n:]

        bars = axs[i].barh(
            range(len(indices)),
            feature_importance[indices],
            color="b",
            align="center"
        )
        axs[i].set_title(tree_models[i]["name"], fontweight="normal", fontsize=16)

        plt.sca(axs[i])
        plt.yticks(
            range(len(indices)),
            [feature_names[j] for j in indices],
            fontweight="normal",
            fontsize=16,
        )

        for j, ticklabel in enumerate(plt.gca().get_yticklabels()):
            ticklabel.set_color(color_list[indices[j]])

        for j, bar in enumerate(bars):
            bar.set_color(color_list[indices[j]])
        plt.box(False)

    plt.suptitle(
        f"Tree Model Feature Importance: Top {top_n} Features",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_lime_explanations(lime_data_explanations, trained_models, feature_names,
                           save_path, top_n=10):
    """
    Plot LIME explanations for all models in a grid layout.

    Parameters:
    -----------
    lime_data_explanations : list of dict
        List of LIME importance dictionaries for each model
    trained_models : list of dict
        List of trained model dictionaries with 'name' key
    feature_names : list or pd.Index
        Names of features
    save_path : str
        Full path to save the figure
    top_n : int
        Number of top features displayed per model
    """
    color_list = sns.color_palette("dark", len(feature_names))

    # Determine grid size
    n_models = len(lime_data_explanations)
    n_cols = 2
    n_rows = (n_models + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 6 * n_rows))
    axes = axes.flatten()

    for i, exp_data in enumerate(lime_data_explanations):
        ax = axes[i]
        features = list(exp_data.keys())[::-1]
        explanations = list(exp_data.values())[::-1]

        bars = ax.barh(features, explanations)
        ax.set_title(trained_models[i]["name"], fontsize=16)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)

        # Color bars based on feature
        for bar, feature in zip(bars, features):
            bar.set_color(color_list[list(feature_names).index(feature)])

    # Hide unused subplots
    for i in range(n_models, len(axes)):
        axes[i].axis('off')

    plt.suptitle(
        f"LIME Explanations: Top {top_n} Features",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_lime_runtime(lime_explanation_time, save_path):
    """
    Plot runtime comparison for LIME explanations across models.

    Parameters:
    -----------
    lime_explanation_time : list of dict
        List of dictionaries with 'time' and 'model' keys
    save_path : str
        Full path to save the figure
    """
    lx_df = pd.DataFrame(lime_explanation_time).sort_values("time")

    fig, ax = plt.subplots(figsize=(11.7, 6))
    lx_df.plot(
        kind="line",
        x="model",
        y="time",
        ax=ax,
        title="Runtime (Seconds) for Single Test Data Instance LIME Explanation",
        legend=False
    )
    ax.set_ylabel("Run Time (Seconds)", fontsize=11)
    ax.set_xlabel("Model", fontsize=11)
    ax.title.set_size(14)
    ax.title.set_weight('bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_lime_quality_check(lime_metrics, save_path):
    """
    Plot LIME quality check comparing actual vs local predictions.

    Parameters:
    -----------
    lime_metrics : list of dict
        List of dictionaries with 'lime_class1', 'actual_class1', and 'model' keys
    save_path : str
        Full path to save the figure
    """
    lime_metrics_df = pd.DataFrame(lime_metrics)

    fig, ax = plt.subplots(figsize=(11.7, 6))
    lime_metrics_df[["lime_class1", "actual_class1", "model"]].plot(
        kind="line",
        x="model",
        y=["lime_class1", "actual_class1"],
        ax=ax,
        title="LIME Actual Prediction vs Local Prediction",
    )
    ax.set_ylabel("Prediction Probability", fontsize=11)
    ax.set_xlabel("Model", fontsize=11)
    ax.title.set_size(14)
    ax.title.set_weight('bold')
    ax.legend(["LIME Local Prediction", "Actual Prediction"], fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def abbreviate_feature_name(feature_name):
    """
    Abbreviate feature names for better readability in plots.
    Uses first letter of each word and ∇ (nabla) for 'gradient'.

    Examples:
    ---------
    'hippocampus left' -> 'hl'
    'gray matter temporal right' -> 'gmtr'
    'lateral ventricle right gradient' -> 'lvr∇'
    'fourth ventricle' -> 'fv'

    Parameters:
    -----------
    feature_name : str
        Full feature name

    Returns:
    --------
    str : Abbreviated feature name
    """
    # Replace 'gradient' with the nabla symbol
    name = feature_name.replace(' gradient', ' ∇')

    # Split into words and take first letter of each
    words = name.split()

    # Special handling for nabla symbol
    abbrev = ''.join([w[0] if w != '∇' else '∇' for w in words])

    return abbrev


def plot_pc_shap_subtype_analysis(pca_results, shap_results, feature_names, save_path,
                                   n_components=6, n_top_features=10):
    """
    Visualize component-specific feature importance using weighted SHAP values.

    Creates one PDF per component, each with dual-panel layout:
    - Left: Scatter plot of |PC Loading| vs Mean Absolute SHAP for top 10 features
    - Right: Bar plot of weighted SHAP (SHAP × |PC loading|) for same top 10 features

    Features are selected PER COMPONENT by their weighted SHAP values, so different
    components may show different features based on component-specific importance.

    Parameters:
    -----------
    pca_results : list of dict
        List of PCA result dictionaries, each containing:
        - 'pc_loadings': PC loadings (n_components x n_features)
        - 'explained_variance': Explained variance for each PC
        - 'split': split name
    shap_results : list of dict
        List of SHAP result dictionaries, each containing:
        - 'shap_values_test': SHAP values for test set
        - 'split': split name
    feature_names : list or pd.Index
        Names of all features
    save_path : str
        Base path for saving figures (creates individual PDFs per component)
    n_components : int, default=6
        Number of principal components to analyze
    n_top_features : int, default=10
        Number of top features per component (by weighted SHAP)

    Returns:
    --------
    dict : Dictionary containing analysis results

    Notes:
    ------
    - Creates individual PDF files: pc_shap_subtype_1.pdf, pc_shap_subtype_2.pdf, etc.
    - Features selected per component by SHAP × |PC loading|
    - Different features may appear for different components
    - Scatter plot: Shows relationship between loading and SHAP with abbreviated labels
    - Bar plot: Shows component-specific importance ranking with full feature names
    - Abbreviations use first letter of each word + ∇ for gradient (e.g., 'hl' = 'hippocampus left')
    """
    if len(pca_results) == 0 or len(shap_results) == 0:
        print("Warning: No PCA or SHAP results provided")
        return

    # Step 1: Calculate mean signed SHAP values across all splits
    print(f"Calculating mean signed SHAP values across {len(shap_results)} splits...")

    all_mean_shap = []
    for result in shap_results:
        # Mean SHAP values (keeping sign) for each feature
        mean_shap_signed = result['shap_values_test'].mean(axis=0)
        all_mean_shap.append(mean_shap_signed)

    # Calculate mean signed SHAP across all splits (n_features,)
    global_mean_shap_signed = np.mean(np.array(all_mean_shap), axis=0)

    # Also calculate mean absolute SHAP for ranking
    all_abs_shap = []
    for result in shap_results:
        mean_abs_shap = np.abs(result['shap_values_test']).mean(axis=0)
        all_abs_shap.append(mean_abs_shap)

    global_mean_shap_abs = np.mean(np.array(all_abs_shap), axis=0)

    # Step 2: Calculate median PC loadings across all splits
    print(f"Calculating mean PC loadings across {len(pca_results)} splits...")

    all_pc_loadings = []
    all_explained_var = []

    for result in pca_results:
        pc_loadings = result['pc_loadings']  # (n_components, n_features)
        all_pc_loadings.append(pc_loadings[:n_components, :])
        all_explained_var.append(result['explained_variance'][:n_components])

    # Calculate median PC loadings across splits (n_components, n_features)
    median_pc_loadings = np.median(np.array(all_pc_loadings), axis=0)
    median_explained_var = np.median(np.array(all_explained_var), axis=0)
    std_explained_var = np.array(all_explained_var).std(axis=0)

    # Step 3: Create a global color mapping for all features
    # This ensures each feature gets the same color across all plots
    import os
    import matplotlib.cm as cm
    base_dir = os.path.dirname(save_path)

    # Create a color map for all features based on their names
    # Use a larger colormap to avoid repetition
    unique_features = set()
    for pc_idx in range(n_components):
        weighted_shap = global_mean_shap_abs * np.abs(median_pc_loadings[pc_idx, :])
        top_indices = np.argsort(weighted_shap)[-n_top_features:][::-1]
        unique_features.update([feature_names[i] for i in top_indices])

    # Sort features alphabetically for consistent coloring
    unique_features = sorted(list(unique_features))

    # Create color map using Set3 (12 colors) + Paired (12 colors) + Dark2 (8 colors) for distinct, pleasant colors
    # These colormaps avoid the pink/purple hues and provide better visual separation
    set3_colors = cm.Set3(np.linspace(0, 1, 12))
    paired_colors = cm.Paired(np.linspace(0, 1, 12))
    dark2_colors = cm.Dark2(np.linspace(0, 1, 8))
    extended_colors = np.vstack([set3_colors, paired_colors, dark2_colors])

    # Map each unique feature to a color
    feature_color_map = {feat: extended_colors[i % len(extended_colors)]
                         for i, feat in enumerate(unique_features)}

    # Create one PDF per component
    for pc_idx in range(n_components):
        # Define output file for this component
        output_file = os.path.join(base_dir, f'pc_shap_subtype_{pc_idx+1}.pdf')

        # Create figure with 2 rows × 1 column (scatter + bar stacked vertically), optimized for A4
        fig = plt.figure(figsize=(8.3, 11.7))  # A4 dimensions (portrait orientation)
        gs = fig.add_gridspec(2, 1, hspace=0.4)

        # Calculate weighted SHAP for all features for this component
        weighted_shap = global_mean_shap_abs * np.abs(median_pc_loadings[pc_idx, :])

        # Select top n_top_features by weighted SHAP for this component
        top_indices = np.argsort(weighted_shap)[-n_top_features:][::-1]

        # Extract data for plotting
        top_feature_names = [feature_names[i] for i in top_indices]
        top_feature_names_abbrev = [abbreviate_feature_name(name) for name in top_feature_names]
        pc_loadings_abs = np.abs(median_pc_loadings[pc_idx, top_indices])
        shap_values = global_mean_shap_abs[top_indices]
        weighted_shap_values = weighted_shap[top_indices]

        # Get colors for these specific features from the global color map
        colors = [feature_color_map[name] for name in top_feature_names]

        # === TOP PANEL: Scatter Plot ===
        ax_scatter = fig.add_subplot(gs[0, 0])

        # Plot points with color encoding
        for i in range(n_top_features):
            ax_scatter.scatter(pc_loadings_abs[i], shap_values[i], s=150, alpha=0.7,
                             c=[colors[i]], edgecolors='black', linewidth=1)

        # Annotate points with smart positioning to avoid overlap
        # Get the axis limits to determine relative positioning
        x_range = pc_loadings_abs.max() - pc_loadings_abs.min()
        y_range = shap_values.max() - shap_values.min()

        for i, name_abbrev in enumerate(top_feature_names_abbrev):
            # Calculate relative position of point
            x_rel = (pc_loadings_abs[i] - pc_loadings_abs.min()) / x_range if x_range > 0 else 0.5
            y_rel = (shap_values[i] - shap_values.min()) / y_range if y_range > 0 else 0.5

            # Choose positioning to avoid edges and overlap
            # If point is on the right half, put label to the left; otherwise to the right
            if x_rel > 0.7:
                # Point is far right, label to the left
                xytext = (-10, 0)
                ha = 'right'
            else:
                # Point is left or center, label to the right (directly beside)
                xytext = (10, 0)
                ha = 'left'

            ax_scatter.annotate(name_abbrev, (pc_loadings_abs[i], shap_values[i]),
                              xytext=xytext, textcoords='offset points',
                              fontsize=9, ha=ha, va='center',
                              bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                       edgecolor='none', alpha=0.7))

        ax_scatter.set_xlabel('Absolute PC Loading', fontsize=11)
        ax_scatter.set_ylabel('Mean Absolute SHAP', fontsize=11)
        ax_scatter.set_title(f'PC{pc_idx+1}: Feature Importance vs Component Loading',
                           fontsize=12, fontweight='bold')
        ax_scatter.grid(True, alpha=0.3)

        # === BOTTOM PANEL: Bar Plot ===
        ax_bar = fig.add_subplot(gs[1, 0])

        # Sort by weighted SHAP for bar plot
        sort_idx = np.argsort(weighted_shap_values)[::-1]
        sorted_names = [top_feature_names[i] for i in sort_idx]
        sorted_weighted = weighted_shap_values[sort_idx]
        sorted_colors = [colors[i] for i in sort_idx]

        # Horizontal bar chart with matching colors
        y_pos = np.arange(len(sorted_names))
        ax_bar.barh(y_pos, sorted_weighted, alpha=0.7, color=sorted_colors,
                   edgecolor='black', linewidth=0.5)

        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(sorted_names, fontsize=10)  # Use full names in bar plot
        ax_bar.invert_yaxis()  # Highest at top
        ax_bar.set_xlabel('Weighted SHAP (SHAP × |PC Loading|)', fontsize=11)
        ax_bar.set_title(f'PC{pc_idx+1}: Component-Specific Importance Ranking',
                       fontsize=12, fontweight='bold')
        ax_bar.grid(True, alpha=0.3, axis='x')

        # Add overall title
        fig.suptitle(f'PC-SHAP Analysis: Component {pc_idx+1}',
                    fontsize=14, fontweight='bold', y=0.98)

        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ PC-SHAP analysis plot saved to {output_file}")

    # Print summary
    print(f"\nPC-SHAP Analysis Summary:")
    print("="*80)
    for pc_idx in range(n_components):
        weighted_shap = global_mean_shap_abs * np.abs(median_pc_loadings[pc_idx, :])
        top_indices = np.argsort(weighted_shap)[-n_top_features:][::-1]

        print(f"\nPC{pc_idx+1} (explains {median_explained_var[pc_idx]:.1%} variance):")
        print(f"  Top {n_top_features} features by weighted SHAP:")
        for rank, idx in enumerate(top_indices, 1):
            print(f"    {rank:2d}. {feature_names[idx]:45s} "
                  f"(Weighted: {weighted_shap[idx]:.4f})")
    print("="*80)

    # Return analysis results
    return {
        'global_mean_shap_abs': global_mean_shap_abs,
        'median_pc_loadings': median_pc_loadings,
        'median_explained_var': median_explained_var,
        'feature_names': feature_names
    }
# GLOBAL METHODS COMPARISON (LR, Trees, SHAP) - RIDGE PLOTS
# ============================================================================

def prepare_ridge_data(all_lime_results, all_shap_results, feature_names):
    """
    Extract and organize data from three global importance methods into long-format DataFrame.

    Parameters:
    -----------
    all_lime_results : list of dict
        LIME results containing LR coefficients and tree importances
    all_shap_results : list of dict
        SHAP results containing SHAP values per split
    feature_names : list
        Names of all features

    Returns:
    --------
    pd.DataFrame with columns:
        - 'feature': feature name
        - 'method': one of ['Logistic Regression', 'Tree Models', 'SHAP']
        - 'importance': raw importance value
        - 'split': split identifier
    """
    data_records = []

    # Extract LR coefficients (absolute values)
    for result in all_lime_results:
        if 'lr_coefficients' not in result or 'coefficients' not in result['lr_coefficients']:
            continue

        coefs = np.abs(result['lr_coefficients']['coefficients'])
        split_name = result['split']

        for feat_idx, feat_name in enumerate(feature_names):
            data_records.append({
                'feature': feat_name,
                'method': 'Logistic Regression',
                'importance': coefs[feat_idx],
                'split': split_name
            })

    # Tree models removed - using only Logistic Regression and SHAP

    # Extract SHAP values (mean absolute)
    for result in all_shap_results:
        if 'shap_values_test' not in result:
            continue

        mean_abs_shap = np.abs(result['shap_values_test']).mean(axis=0)
        split_name = result['split']

        for feat_idx, feat_name in enumerate(feature_names):
            data_records.append({
                'feature': feat_name,
                'method': 'SHAP',
                'importance': mean_abs_shap[feat_idx],
                'split': split_name
            })

    return pd.DataFrame(data_records)


def normalize_importance_values(df):
    """
    Normalize importance values to [0, 1] independently for each method.

    Uses global max normalization: for each method, divide all values by the
    global maximum across all splits. This preserves relative magnitudes while
    making methods comparable.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'method' and 'importance' columns

    Returns:
    --------
    pd.DataFrame
        Same DataFrame with additional 'importance_normalized' column
    """
    df_normalized = df.copy()
    df_normalized['importance_normalized'] = 0.0

    # Normalize within each method
    for method in df['method'].unique():
        method_mask = df['method'] == method

        # Get max value across ALL splits for this method (global max per method)
        global_max = df.loc[method_mask, 'importance'].max()

        # Normalize by global max (add epsilon to avoid division by zero)
        df_normalized.loc[method_mask, 'importance_normalized'] = (
            df.loc[method_mask, 'importance'] / (global_max + 1e-10)
        )

    return df_normalized


def get_top_features_union(df_normalized, n_top_per_method=10):
    """
    Get top N features by average importance across both methods (Logistic Regression and SHAP).

    Parameters:
    -----------
    df_normalized : pd.DataFrame
        Normalized data with 'feature', 'method', and 'importance_normalized' columns
    n_top_per_method : int
        Number of top features to select (default: 10)

    Returns:
    --------
    list
        Feature names sorted by overall median importance across all methods (descending)
    """
    # Calculate overall median importance across all methods for each feature
    overall_medians = df_normalized.groupby('feature')['importance_normalized'].median().sort_values(ascending=False)

    # Select top N features
    top_features = overall_medians.nlargest(n_top_per_method).index.tolist()

    return top_features


def plot_global_methods_comparison(
    all_lime_results,
    all_shap_results,
    feature_names,
    save_path,
    n_top_per_method=10,
    vertical_spacing=0.5,
    ridge_height=0.4,
    alpha=0.65
):
    """
    Create ridge plot comparing three feature importance methods.

    Shows overlapping KDE curves for each feature across methods, with:
    - Logistic regression coefficients (blue)
    - Tree-based importance (green)
    - SHAP values (orange)

    Parameters:
    -----------
    all_lime_results : list of dict
        LIME results containing LR coefficients and tree importances
    all_shap_results : list of dict
        SHAP results containing SHAP values per split
    feature_names : list
        Names of all features
    save_path : str
        Path to save the figure
    n_top_per_method : int
        Number of top features to include from each method (default: 10)
    vertical_spacing : float
        Vertical space between feature groups (default: 0.5)
    ridge_height : float
        Maximum height of each ridge curve (default: 0.4)
    alpha : float
        Transparency of filled curves (default: 0.65)
    """

    print("Creating global methods comparison ridge plot...")

    # =========================================================================
    # STEP 1: Prepare and normalize data
    # =========================================================================
    df = prepare_ridge_data(all_lime_results, all_shap_results, feature_names)

    if len(df) == 0:
        print("Warning: No data available for global methods comparison")
        return

    df_normalized = normalize_importance_values(df)

    # Get union of top features (already sorted descending by importance)
    top_features = get_top_features_union(df_normalized, n_top_per_method)
    n_features = len(top_features)

    # Reverse for plotting so most important feature appears at top
    top_features = top_features[::-1]

    if n_features == 0:
        print("Warning: No features to plot")
        return

    # Filter to top features only
    df_plot = df_normalized[df_normalized['feature'].isin(top_features)]

    print(f"  - {n_features} features selected (top {n_top_per_method} by average importance across both methods)")
    print(f"  - {len(df['split'].unique())} splits analyzed")
    print(f"  - Methods: Logistic Regression, SHAP (tree models removed)")

    # =========================================================================
    # STEP 2: Setup figure and axes
    # =========================================================================
    figsize = (12, max(8, n_features * 0.6))
    fig, ax = plt.subplots(figsize=figsize)

    # Define colors and transparency for each method
    method_colors = {
        'Logistic Regression': '#3498db',  # Blue
        'SHAP': '#e67e22'                   # Orange
    }

    # Different alpha values for each method
    method_alphas = {
        'Logistic Regression': 0.65,  # Keep blue at standard transparency
        'SHAP': 0.45                  # Make orange more transparent
    }

    methods = ['Logistic Regression', 'SHAP']

    # =========================================================================
    # STEP 3: Create KDE curves for each feature and method
    # =========================================================================
    y_positions = np.arange(n_features) * vertical_spacing

    # Create x-axis range for KDE evaluation (0 to 1 since normalized)
    x_range = np.linspace(0, 1, 200)

    for feat_idx, feature in enumerate(top_features):
        y_baseline = y_positions[feat_idx]

        # Plot KDE for each method
        for method in methods:
            # Get importance values for this feature and method across all splits
            method_feat_data = df_plot[
                (df_plot['feature'] == feature) &
                (df_plot['method'] == method)
            ]['importance_normalized'].values

            # Handle edge cases
            if len(method_feat_data) < 2:
                print(f"  Warning: {method} has <2 samples for {feature}, skipping")
                continue

            # Check if all values are identical (KDE would fail)
            if np.std(method_feat_data) < 1e-10:
                # Draw a vertical line instead
                mean_val = np.mean(method_feat_data)
                ax.plot([mean_val, mean_val],
                       [y_baseline, y_baseline + ridge_height],
                       color=method_colors[method],
                       linewidth=2,
                       alpha=method_alphas[method])
                continue

            # Create KDE
            try:
                kde = stats.gaussian_kde(method_feat_data, bw_method='scott')
                density = kde(x_range)

                # Normalize density to ridge_height
                density_scaled = (density / density.max()) * ridge_height

                # Create filled polygon
                vertices = [(x_range[0], y_baseline)]
                for x, y in zip(x_range, y_baseline + density_scaled):
                    vertices.append((x, y))
                vertices.append((x_range[-1], y_baseline))

                poly = Polygon(
                    vertices,
                    facecolor=method_colors[method],
                    edgecolor=method_colors[method],
                    alpha=method_alphas[method],
                    linewidth=1.5
                )
                ax.add_patch(poly)

                # Add vertical line at mean
                mean_val = np.mean(method_feat_data)
                ax.plot([mean_val, mean_val],
                       [y_baseline, y_baseline + ridge_height],
                       color=method_colors[method],
                       linewidth=2,
                       alpha=1.0,
                       linestyle='--')

            except Exception as e:
                print(f"  Warning: KDE failed for {feature} - {method}: {e}")
                continue

    # =========================================================================
    # STEP 4: Format axes and labels
    # =========================================================================
    # Set y-axis labels (feature names)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(top_features, fontsize=10)

    # Set x-axis
    ax.set_xlabel('Normalized Importance', fontsize=12)
    ax.set_xlim(-0.05, 1.05)

    # Remove y-axis label (feature names are self-explanatory)
    ax.set_ylabel('')

    # Set y-limits with padding
    ax.set_ylim(-0.3, y_positions[-1] + ridge_height + 0.3)

    # Add grid for readability
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Title
    ax.set_title(
        'Feature Importance Comparison Across Methods',
        fontsize=14,
        fontweight='bold',
        pad=20
    )

    # =========================================================================
    # STEP 5: Create custom legend
    # =========================================================================
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=method_colors[method], alpha=method_alphas[method],
              edgecolor=method_colors[method], label=method)
        for method in methods
    ]
    ax.legend(
        handles=legend_elements,
        loc='lower right',
        fontsize=11,
        framealpha=0.9,
        title='Method'
    )

    # =========================================================================
    # STEP 6: Save figure
    # =========================================================================
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Ridge plot saved to {save_path}")
