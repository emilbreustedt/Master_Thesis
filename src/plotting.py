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
import seaborn as sns
import shap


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
    plt.title(title)
    plt.ylabel('Actual label')
    plt.xlabel('Predicted label')
    plt.savefig(save_path, bbox_inches="tight")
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
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(
        cm_model,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Predicted Negative', 'Predicted Positive'],
        yticklabels=['Actual Negative', 'Actual Positive'],
        ax=axes[0]
    )
    axes[0].set_title('Confusion Matrix - Model')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')

    sns.heatmap(
        cm_voting,
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=['Predicted Negative', 'Predicted Positive'],
        yticklabels=['Actual Negative', 'Actual Positive'],
        ax=axes[1]
    )
    axes[1].set_title('Confusion Matrix - SHAP-Voting')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')

    plt.savefig(save_path, bbox_inches="tight")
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
    plt.xlabel("Theta")
    plt.ylabel("Performance")
    plt.title("SHAP Voting Performance for different thresholds")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_shap_violin(shap_values, features, feature_names, title, save_path, max_display=10):
    """
    Create SHAP violin plot.

    Parameters:
    -----------
    shap_values : array-like
        SHAP values
    features : array-like
        Feature values (normalized)
    feature_names : list
        Names of features
    title : str
        Plot title
    save_path : str
        Full path to save the figure
    max_display : int
        Maximum number of features to display
    """
    # Defensive validation: check for minimum sample count
    if len(shap_values) < 2:
        print(f"Warning: Cannot create violin plot '{title}' with {len(shap_values)} sample(s). Minimum 2 required.")
        return

    shap.plots.violin(
        shap_values,
        features=features,
        max_display=max_display,
        feature_names=feature_names,
        plot_type="layered_violin",
        show=False
    )
    plt.title(title)
    plt.xlim(-4, 4)
    plt.savefig(save_path, bbox_inches='tight')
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
    plt.title(title)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_comparison_scatter(values1, values2, shap_values1, shap_values2,
                           best_shap_idxs, best_shaps, labels, colors,
                           title, save_path):
    """
    Create side-by-side comparison scatter plots for feature values and SHAP values.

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
    best_shap_idxs : array-like
        Indices of best SHAP features
    best_shaps : array-like
        Names of best SHAP features
    labels : list
        Labels for legend [label1, label2]
    colors : list
        Colors for groups [color1, color2]
    title : str
        Main title for the figure
    save_path : str
        Full path to save the figure
    """
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))

    # Feature values plot
    axs[0].scatter(values1[:, best_shap_idxs][:, 0],
                   values1[:, best_shap_idxs][:, 1],
                   color=colors[0], alpha=0.8, label=labels[0])
    axs[0].scatter(values2[:, best_shap_idxs][:, 0],
                   values2[:, best_shap_idxs][:, 1],
                   color=colors[1], alpha=0.8, label=labels[1])
    axs[0].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axs[0].axvline(0, color='black', linewidth=0.5, linestyle='--')
    axs[0].set_title('Feature Values')
    axs[0].set_xlabel(best_shaps[0])
    axs[0].set_ylabel(best_shaps[1])
    axs[0].grid(True, linestyle='--', alpha=0.6)

    # SHAP values plot
    axs[1].scatter(shap_values1[:, best_shap_idxs][:, 0],
                   shap_values1[:, best_shap_idxs][:, 1],
                   color=colors[0], alpha=0.8, label=labels[0])
    axs[1].scatter(shap_values2[:, best_shap_idxs][:, 0],
                   shap_values2[:, best_shap_idxs][:, 1],
                   color=colors[1], alpha=0.8, label=labels[1])
    axs[1].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axs[1].axvline(0, color='black', linewidth=0.5, linestyle='--')
    axs[1].set_title('Shapley Values')
    axs[1].set_xlabel(best_shaps[0])
    axs[1].set_ylabel(best_shaps[1])
    axs[1].grid(True, linestyle='--', alpha=0.6)

    # Legend
    handles, labels_legend = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc='upper center', bbox_to_anchor=(0.5, 0), ncol=2)
    fig.suptitle(title)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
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
    ax1.set_title('Test AUC Across All Splits for All Models', fontsize=16, fontweight='bold')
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
    ax2.set_title('Test Accuracy Across All Splits for All Models', fontsize=16, fontweight='bold')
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


def plot_model_performance_boxplots(metrics_df, save_path,
                                     reference_auc=0.927, reference_acc=0.846):
    """
    Plot box plots showing distribution of model performance across all splits.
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
    # Create box plots to show distribution of performance across splits
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # Box plot for Test AUC
    ax1 = axes[0]
    metrics_df.boxplot(column='test_auc', by='model_name', ax=ax1, rot=45)
    ax1.set_title('Distribution of Test AUC Across All Splits by Model',
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Test AUC', fontsize=12)
    ax1.axhline(y=reference_auc, color='red', linestyle='--', linewidth=2,
                alpha=0.5, label='Original AUC')
    plt.suptitle('')  # Remove automatic title

    # Box plot for Test Accuracy
    ax2 = axes[1]
    metrics_df.boxplot(column='test_accuracy', by='model_name', ax=ax2, rot=45)
    ax2.set_title('Distribution of Test Accuracy Across All Splits by Model',
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Test Accuracy', fontsize=12)
    ax2.axhline(y=reference_acc, color='pink', linestyle='--', linewidth=2,
                alpha=0.5, label='Original Accuracy')
    plt.suptitle('')  # Remove automatic title

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# 2. GLOBAL LIME ANALYSIS PLOTTING FUNCTIONS
# ============================================================================

def plot_global_lime_analysis(all_lime_results, save_path):
    """
    Plot comprehensive analysis of global LIME results across all splits.

    Visualizes feature importance consistency, LIME quality metrics, and runtime
    performance across different models and splits.

    Parameters:
    -----------
    all_lime_results : list of dict
        List of LIME result dictionaries, each containing:
        - 'lr_coefficients': Dict with coefficients and feature names
        - 'tree_feature_importance': List of tree model feature importances
        - 'lime_explanations': List of LIME explanations per model
        - 'lime_metrics': List of quality metrics per model
        - 'runtime_metrics': List of runtime per model
        - 'split': split name
    save_path : str
        Full path to save the figure
    """
    if len(all_lime_results) == 0:
        print("Warning: No LIME results provided for global analysis plot")
        return

    # Extract feature names from first result
    feature_names = all_lime_results[0]['lr_coefficients']['feature_names']
    n_features = len(feature_names)

    # Step 1: Aggregate LR coefficients across splits
    all_lr_coefs = []
    for result in all_lime_results:
        coefs = result['lr_coefficients']['coefficients']
        all_lr_coefs.append(np.abs(coefs))

    all_lr_coefs = np.array(all_lr_coefs)
    mean_lr_coefs = all_lr_coefs.mean(axis=0)
    std_lr_coefs = all_lr_coefs.std(axis=0)

    # Step 2: Aggregate LIME quality metrics
    lime_quality_data = []
    for result in all_lime_results:
        for metric in result['lime_metrics']:
            lime_quality_data.append({
                'split': result['split'],
                'model': metric['model_name'],
                'class_diff': metric['class_diff']
            })

    lime_quality_df = pd.DataFrame(lime_quality_data)

    # Step 3: Aggregate runtime metrics
    runtime_data = []
    for result in all_lime_results:
        for runtime in result['runtime_metrics']:
            runtime_data.append({
                'split': result['split'],
                'model': runtime['model_name'],
                'time': runtime['time']
            })

    runtime_df = pd.DataFrame(runtime_data)

    # Step 4: Aggregate tree feature importances
    tree_importance_by_model = {}
    for result in all_lime_results:
        for tree in result['tree_feature_importance']:
            model_name = tree['model_name']
            if model_name not in tree_importance_by_model:
                tree_importance_by_model[model_name] = []
            tree_importance_by_model[model_name].append(tree['feature_importance'])

    # Average across splits for each tree model
    mean_tree_importance = {}
    for model_name, importances in tree_importance_by_model.items():
        mean_tree_importance[model_name] = np.array(importances).mean(axis=0)

    # Step 5: Create visualization with 4 subplots
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Plot 1: Top LR coefficients (mean across splits)
    ax1 = fig.add_subplot(gs[0, 0])

    # Get top 15 features by mean absolute coefficient
    top_lr_indices = np.argsort(mean_lr_coefs)[-15:][::-1]
    top_lr_names = [feature_names[i] for i in top_lr_indices]
    top_lr_means = mean_lr_coefs[top_lr_indices]
    top_lr_stds = std_lr_coefs[top_lr_indices]

    y_pos = np.arange(len(top_lr_names))
    bars = ax1.barh(y_pos, top_lr_means, xerr=top_lr_stds,
                    color='steelblue', alpha=0.8, ecolor='black', capsize=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_lr_names, fontsize=10)
    ax1.set_xlabel('Mean Absolute Coefficient', fontsize=12)
    ax1.set_title('Logistic Regression: Top 15 Feature Coefficients\n(Mean ± Std across splits)',
                  fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()

    # Plot 2: Tree model feature importance comparison
    ax2 = fig.add_subplot(gs[0, 1])

    # Get top 10 features by average importance across all tree models
    all_tree_importances = np.array(list(mean_tree_importance.values()))
    avg_importance = all_tree_importances.mean(axis=0)
    top_tree_indices = np.argsort(avg_importance)[-10:][::-1]
    top_tree_names = [feature_names[i] for i in top_tree_indices]

    # Plot grouped bars for each tree model
    n_models = len(mean_tree_importance)
    width = 0.8 / n_models
    x_pos = np.arange(len(top_tree_names))

    colors = ['#3498db', '#e74c3c', '#2ecc71']
    for i, (model_name, importances) in enumerate(mean_tree_importance.items()):
        offset = (i - n_models/2 + 0.5) * width
        top_importances = importances[top_tree_indices]
        ax2.barh(x_pos + offset, top_importances, width,
                label=model_name, alpha=0.8, color=colors[i % len(colors)])

    ax2.set_yticks(x_pos)
    ax2.set_yticklabels(top_tree_names, fontsize=10)
    ax2.set_xlabel('Feature Importance', fontsize=12)
    ax2.set_title('Tree Models: Top 10 Feature Importances\n(Averaged across splits)',
                  fontsize=14, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=9)
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()

    # Plot 3: LIME quality metrics (class difference) by model
    ax3 = fig.add_subplot(gs[1, 0])

    model_order = lime_quality_df.groupby('model')['class_diff'].median().sort_values().index
    lime_quality_df['model'] = pd.Categorical(lime_quality_df['model'],
                                               categories=model_order, ordered=True)

    lime_quality_df.boxplot(column='class_diff', by='model', ax=ax3, rot=45)
    ax3.set_xlabel('Model', fontsize=12)
    ax3.set_ylabel('|LIME - Actual| Prediction Difference', fontsize=12)
    ax3.set_title('LIME Quality: Prediction Difference Across Models\n(Lower = Better)',
                  fontsize=14, fontweight='bold')
    plt.suptitle('')  # Remove automatic title
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.axhline(y=0, color='green', linestyle='--', linewidth=2, alpha=0.5,
                label='Perfect match')

    # Plot 4: Runtime comparison across models
    ax4 = fig.add_subplot(gs[1, 1])

    model_runtime = runtime_df.groupby('model')['time'].agg(['mean', 'std']).sort_values('mean')

    y_pos = np.arange(len(model_runtime))
    bars = ax4.barh(y_pos, model_runtime['mean'], xerr=model_runtime['std'],
                    color='coral', alpha=0.8, ecolor='black', capsize=3)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(model_runtime.index, fontsize=10)
    ax4.set_xlabel('Runtime (seconds)', fontsize=12)
    ax4.set_title('LIME Explanation Runtime by Model\n(Mean ± Std across splits)',
                  fontsize=14, fontweight='bold')
    ax4.grid(axis='x', alpha=0.3)
    ax4.invert_yaxis()

    # Add summary statistics
    summary_text = (
        f'Global LIME Analysis Summary:\n'
        f'Total Splits: {len(all_lime_results)}\n'
        f'Models Analyzed: {len(runtime_df["model"].unique())}\n'
        f'Mean LIME Quality: {lime_quality_df["class_diff"].mean():.4f}\n'
        f'Mean Runtime: {runtime_df["time"].mean():.2f}s'
    )

    fig.text(0.02, 0.02, summary_text, fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
             verticalalignment='bottom', family='monospace')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Global LIME analysis plot saved to {save_path}")
    print(f"  Mean LIME quality (class diff): {lime_quality_df['class_diff'].mean():.4f}")
    print(f"  Mean runtime: {runtime_df['time'].mean():.2f}s")

    return {
        'lime_quality_df': lime_quality_df,
        'runtime_df': runtime_df,
        'mean_lr_coefs': mean_lr_coefs,
        'feature_names': feature_names
    }


# ============================================================================
# 3. SHAP ANALYSIS PLOTTING FUNCTIONS
# ============================================================================

def plot_shap_value_comparison(all_shap_results, feature_names, save_path, n_top_features=10):
    """
    Plot heatmaps comparing SHAP values across different splits and models.
    Shows mean absolute SHAP values and their standard deviation for top features.

    Parameters:
    -----------
    all_shap_results : list of dict
        List of SHAP result dictionaries, each containing:
        - 'shap_values_test': SHAP values for test set
        - 'split': split name
        - 'model': model name
    feature_names : list or pd.Index
        Names of all features
    save_path : str
        Full path to save the figure
    n_top_features : int
        Number of top features to display (default: 10)
    """
    if len(all_shap_results) == 0:
        print("Warning: No SHAP results provided for comparison plot")
        return

    # Collect SHAP values across all splits
    all_mean_shap = []
    splits = []
    models = []

    for result in all_shap_results:
        # Calculate mean absolute SHAP values for this split
        mean_abs_shap = np.abs(result['shap_values_test']).mean(axis=0)
        all_mean_shap.append(mean_abs_shap)
        splits.append(result['split'])
        models.append(result['model'])

    # Convert to numpy array (splits x features)
    all_mean_shap = np.array(all_mean_shap)

    # Calculate overall mean and std across all splits for each feature
    overall_mean = all_mean_shap.mean(axis=0)
    overall_std = all_mean_shap.std(axis=0)

    # Get top N features by mean importance
    top_feature_indices = np.argsort(overall_mean)[-n_top_features:][::-1]
    top_feature_names = [feature_names[i] for i in top_feature_indices]

    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(16, 18))

    # Plot 1: Heatmap of mean absolute SHAP values (splits x top features)
    ax1 = axes[0]
    shap_matrix = all_mean_shap[:, top_feature_indices]

    im1 = ax1.imshow(shap_matrix.T, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax1.set_yticks(range(n_top_features))
    ax1.set_yticklabels(top_feature_names, fontsize=10)
    ax1.set_xlabel('Split Index', fontsize=12)
    ax1.set_ylabel('Feature', fontsize=12)
    ax1.set_title(f'Mean Absolute SHAP Values Across Splits\n(Top {n_top_features} Features)',
                  fontsize=14, fontweight='bold')

    # Add colorbar
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Mean |SHAP Value|', fontsize=11)

    # Annotate with split names on x-axis (show every nth split to avoid crowding)
    n_splits = len(splits)
    tick_step = max(1, n_splits // 20)
    ax1.set_xticks(range(0, n_splits, tick_step))
    ax1.set_xticklabels([splits[i] for i in range(0, n_splits, tick_step)],
                         rotation=45, ha='right', fontsize=9)

    # Plot 2: Heatmap of coefficient of variation (CV = std/mean) for top features
    ax2 = axes[1]

    # Calculate coefficient of variation for each feature
    cv_matrix = np.zeros((n_top_features,))
    for i, feat_idx in enumerate(top_feature_indices):
        mean_val = all_mean_shap[:, feat_idx].mean()
        std_val = all_mean_shap[:, feat_idx].std()
        cv_matrix[i] = (std_val / mean_val) if mean_val > 0 else 0

    # Create a bar plot for CV
    y_pos = np.arange(n_top_features)
    bars = ax2.barh(y_pos, cv_matrix, color='steelblue', alpha=0.7)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_feature_names, fontsize=10)
    ax2.set_xlabel('Coefficient of Variation (Std/Mean)', fontsize=12)
    ax2.set_title(f'SHAP Value Variability Across Splits\n(Higher = More Variable)',
                  fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()

    # Plot 3: Mean ± Std for top features
    ax3 = axes[2]

    top_means = overall_mean[top_feature_indices]
    top_stds = overall_std[top_feature_indices]

    y_pos = np.arange(n_top_features)
    ax3.barh(y_pos, top_means, xerr=top_stds, color='darkorange', alpha=0.7,
             ecolor='black', capsize=5)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(top_feature_names, fontsize=10)
    ax3.set_xlabel('Mean Absolute SHAP Value', fontsize=12)
    ax3.set_title(f'Mean ± Std of SHAP Values Across All Splits\n(Top {n_top_features} Features)',
                  fontsize=14, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3)
    ax3.invert_yaxis()

    # Add summary statistics text
    fig.text(0.5, 0.02,
             f'Total Splits: {len(all_shap_results)} | '
             f'Models: {", ".join(sorted(set(models)))} | '
             f'Total Features: {len(feature_names)}',
             ha='center', fontsize=10, style='italic')

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ SHAP comparison plot saved to {save_path}")


def plot_shap_feature_consistency(all_shap_results, feature_names, save_path, n_top_features=10):
    """
    Plot showing how consistently features appear in the top N across different splits.

    Parameters:
    -----------
    all_shap_results : list of dict
        List of SHAP result dictionaries
    feature_names : list or pd.Index
        Names of all features
    save_path : str
        Full path to save the figure
    n_top_features : int
        Number of top features to track (default: 10)
    """
    if len(all_shap_results) == 0:
        print("Warning: No SHAP results provided for consistency plot")
        return

    # Track how often each feature appears in top N
    feature_counts = {fname: 0 for fname in feature_names}

    for result in all_shap_results:
        # Get mean absolute SHAP values for this split
        mean_abs_shap = np.abs(result['shap_values_test']).mean(axis=0)

        # Get top N features for this split
        top_indices = np.argsort(mean_abs_shap)[-n_top_features:]
        top_names = [feature_names[i] for i in top_indices]

        # Count occurrences
        for fname in top_names:
            feature_counts[fname] += 1

    # Sort by frequency and get top features
    sorted_features = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)
    top_consistent_features = sorted_features[:n_top_features * 2]  # Show more to see variation

    # Create bar plot
    fig, ax = plt.subplots(figsize=(14, 8))

    features = [f[0] for f in top_consistent_features]
    counts = [f[1] for f in top_consistent_features]
    percentages = [c / len(all_shap_results) * 100 for c in counts]

    # Color bars by consistency
    colors = plt.cm.RdYlGn(np.array(percentages) / 100)

    y_pos = np.arange(len(features))
    bars = ax.barh(y_pos, percentages, color=colors, alpha=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xlabel('Percentage of Splits where Feature is in Top 10 (%)', fontsize=12)
    ax.set_title(f'Feature Consistency Across Splits\n'
                 f'(How often does each feature appear in top {n_top_features}?)',
                 fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.invert_yaxis()

    # Add percentage labels on bars
    for i, (bar, pct) in enumerate(zip(bars, percentages)):
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2,
                f'{pct:.1f}%', ha='left', va='center', fontsize=9)

    # Add reference line at 100%
    ax.axvline(x=100, color='red', linestyle='--', linewidth=2, alpha=0.5, label='100% (Always in top 10)')

    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ SHAP consistency plot saved to {save_path}")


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
    global_mean_shap = split_mean_shap.mean(axis=0)

    # Step 3: Calculate deviation metrics for each split
    deviations = []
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

    deviation_df = pd.DataFrame(deviations)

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

    # Step 5: Create comprehensive visualization
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Plot 1: Scatter plot - AUC vs MAD
    ax1 = fig.add_subplot(gs[0, 0])
    scatter1 = ax1.scatter(merged_df['test_auc'], merged_df['mad'],
                          c=range(len(merged_df)), cmap='viridis',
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
    ax1.set_title(f'AUC vs SHAP Deviation (MAD)\nCorrelation: {corr1:.3f}',
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Plot 2: Scatter plot - AUC vs RMSD
    ax2 = fig.add_subplot(gs[0, 1])
    scatter2 = ax2.scatter(merged_df['test_auc'], merged_df['rmsd'],
                          c=range(len(merged_df)), cmap='viridis',
                          s=100, alpha=0.6, edgecolors='black', linewidth=0.5)

    z2 = np.polyfit(merged_df['test_auc'], merged_df['rmsd'], 1)
    p2 = np.poly1d(z2)
    ax2.plot(x_trend, p2(x_trend), "r--", alpha=0.8, linewidth=2, label='Trend line')

    corr2 = merged_df['test_auc'].corr(merged_df['rmsd'])
    ax2.set_xlabel('Test AUC', fontsize=12)
    ax2.set_ylabel('Root Mean Squared Deviation', fontsize=12)
    ax2.set_title(f'AUC vs SHAP Deviation (RMSD)\nCorrelation: {corr2:.3f}',
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Plot 3: Distribution of deviations by AUC quartiles
    ax3 = fig.add_subplot(gs[1, 0])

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

    # Plot 4: Model-wise comparison
    ax4 = fig.add_subplot(gs[1, 1])

    model_summary = merged_df.groupby('model').agg({
        'test_auc': 'mean',
        'mad': 'mean'
    }).reset_index()

    x_pos = np.arange(len(model_summary))
    ax4_twin = ax4.twinx()

    bars1 = ax4.bar(x_pos - 0.2, model_summary['test_auc'], 0.4,
                    label='Mean AUC', alpha=0.8, color='steelblue')
    bars2 = ax4_twin.bar(x_pos + 0.2, model_summary['mad'], 0.4,
                         label='Mean Deviation', alpha=0.8, color='coral')

    ax4.set_xlabel('Model', fontsize=12)
    ax4.set_ylabel('Mean Test AUC', fontsize=12, color='steelblue')
    ax4_twin.set_ylabel('Mean Absolute Deviation', fontsize=12, color='coral')
    ax4.set_title('Model Performance vs SHAP Deviation', fontsize=14, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(model_summary['model'], rotation=45, ha='right')
    ax4.tick_params(axis='y', labelcolor='steelblue')
    ax4_twin.tick_params(axis='y', labelcolor='coral')
    ax4.grid(True, alpha=0.3, axis='y')

    # Combine legends
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    # Add summary statistics as text
    summary_text = (
        f'Overall Statistics:\n'
        f'Mean AUC: {merged_df["test_auc"].mean():.4f} ± {merged_df["test_auc"].std():.4f}\n'
        f'Mean Deviation: {merged_df["mad"].mean():.6f} ± {merged_df["mad"].std():.6f}\n'
        f'Correlation (AUC vs MAD): {corr1:.3f}\n'
        f'Total Splits: {len(merged_df)}'
    )

    fig.text(0.02, 0.02, summary_text, fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
             verticalalignment='bottom', family='monospace')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ AUC vs SHAP deviation plot saved to {save_path}")
    print(f"  Correlation (AUC vs MAD): {corr1:.3f}")
    print(f"  Correlation (AUC vs RMSD): {corr2:.3f}")

    # Return summary statistics for further analysis
    return {
        'correlation_mad': corr1,
        'correlation_rmsd': corr2,
        'merged_data': merged_df
    }


# ============================================================================
# 4. CLUSTERING ANALYSIS PLOTTING FUNCTIONS
# ============================================================================

def plot_clustering_with_model_performance(clustering_df, metrics_df, save_path):
    """
    Plot clustering performance scores with overlaid model performance for comparison.
    Shows how different models perform alongside clustering quality metrics.

    Parameters:
    -----------
    clustering_df : pd.DataFrame
        DataFrame containing clustering scores with columns:
        'split', 'model', 'score_positive', 'score_negative', 'score_combined'
    metrics_df : pd.DataFrame
        DataFrame containing model metrics with columns:
        'split', 'model_name', 'test_auc', 'test_accuracy'
    save_path : str
        Full path to save the figure
    """
    # Handle missing values in clustering_df
    clustering_df_clean = clustering_df.dropna(subset=['score_combined'])

    if len(clustering_df_clean) == 0:
        print("Warning: No valid clustering data available")
        return

    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # Plot 1: Clustering scores by model
    ax1 = axes[0, 0]
    models_in_clustering = clustering_df_clean['model'].unique()
    model_clustering_data = clustering_df_clean.groupby('model')[['score_positive', 'score_negative', 'score_combined']].mean()

    x_pos = np.arange(len(model_clustering_data))
    width = 0.25

    ax1.bar(x_pos - width, model_clustering_data['score_positive'], width, label='Positive Samples', alpha=0.8, color='#2ecc71')
    ax1.bar(x_pos, model_clustering_data['score_negative'], width, label='Negative Samples', alpha=0.8, color='#e74c3c')
    ax1.bar(x_pos + width, model_clustering_data['score_combined'], width, label='Combined', alpha=0.8, color='#3498db')

    ax1.set_ylabel('Clustering Score', fontsize=12)
    ax1.set_title('Average Clustering Scores by Model', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(model_clustering_data.index, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim(0, 1)

    # Plot 2: Clustering vs Test AUC for each model
    ax2 = axes[0, 1]
    model_comparison = []

    for model_name in models_in_clustering:
        clustering_score = clustering_df_clean[clustering_df_clean['model'] == model_name]['score_combined'].mean()
        # Get matching model from metrics_df (handle naming differences)
        metric_matches = metrics_df[metrics_df['model_name'] == model_name]
        if len(metric_matches) > 0:
            test_auc = metric_matches['test_auc'].mean()
            model_comparison.append({'model': model_name, 'clustering': clustering_score, 'test_auc': test_auc})

    if len(model_comparison) > 0:
        comparison_df = pd.DataFrame(model_comparison)
        scatter = ax2.scatter(comparison_df['clustering'], comparison_df['test_auc'],
                             s=200, alpha=0.6, c=range(len(comparison_df)), cmap='viridis')

        for idx, row in comparison_df.iterrows():
            ax2.annotate(row['model'], (row['clustering'], row['test_auc']),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)

        ax2.set_xlabel('Clustering Score', fontsize=12)
        ax2.set_ylabel('Test AUC', fontsize=12)
        ax2.set_title('Clustering Score vs Model Test AUC', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0.74, 0.82)

    # Plot 3: Clustering score distribution across splits
    ax3 = axes[1, 0]
    clustering_df_clean.boxplot(column='score_combined', by='model', ax=ax3, rot=45)
    ax3.set_title('Distribution of Clustering Scores Across Splits by Model', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Model', fontsize=12)
    ax3.set_ylabel('Clustering Score', fontsize=12)
    plt.suptitle('')  # Remove automatic title

    # Plot 4: Model Test AUC distribution and clustering scores side by side
    ax4 = axes[1, 1]

    # Prepare data for comparison
    comparison_data = []
    for model_name in models_in_clustering:
        clustering_score = clustering_df_clean[clustering_df_clean['model'] == model_name]['score_combined'].mean()
        metric_matches = metrics_df[metrics_df['model_name'] == model_name]
        if len(metric_matches) > 0:
            test_auc = metric_matches['test_auc'].mean()
            comparison_data.append({'model': model_name, 'Clustering': clustering_score, 'Test AUC': test_auc})

    if len(comparison_data) > 0:
        comp_df = pd.DataFrame(comparison_data).set_index('model')

        x_pos = np.arange(len(comp_df))
        width = 0.35

        # Normalize both metrics to 0-1 range for visual comparison
        clustering_norm = (comp_df['Clustering'] - comp_df['Clustering'].min()) / (comp_df['Clustering'].max() - comp_df['Clustering'].min())
        auc_norm = (comp_df['Test AUC'] - comp_df['Test AUC'].min()) / (comp_df['Test AUC'].max() - comp_df['Test AUC'].min())

        ax4.bar(x_pos - width/2, clustering_norm, width, label='Clustering Score (normalized)', alpha=0.8, color='#9b59b6')
        ax4.bar(x_pos + width/2, auc_norm, width, label='Test AUC (normalized)', alpha=0.8, color='#f39c12')

        ax4.set_ylabel('Normalized Score', fontsize=12)
        ax4.set_title('Model Performance: Clustering vs Test AUC\n(Normalized for Comparison)', fontsize=14, fontweight='bold')
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(comp_df.index, rotation=45, ha='right')
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Clustering performance plot saved to {save_path}")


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

    # Create figure with 2x2 layout
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # ========================================================================
    # Plot 1 (Top Left): Explained Variance Statistics (replacing line plot)
    # ========================================================================
    ax1 = fig.add_subplot(gs[0, 0])

    # Calculate statistics for explained variance across splits
    all_explained_var = []
    for result in pca_results:
        explained_var = result['explained_variance']
        all_explained_var.append(explained_var)

    all_explained_var = np.array(all_explained_var)
    mean_var = all_explained_var.mean(axis=0)
    std_var = all_explained_var.std(axis=0)
    cumsum_mean = np.cumsum(mean_var)

    # Plot mean and std for individual components
    components = np.arange(1, len(mean_var) + 1)
    ax1.bar(components, mean_var, yerr=std_var, alpha=0.7,
            color='steelblue', ecolor='black', capsize=3, label='Individual Component')

    # Overlay cumulative variance line
    ax1_twin = ax1.twinx()
    ax1_twin.plot(components, cumsum_mean, 'ro-', linewidth=2,
                  markersize=6, label='Cumulative Variance')
    ax1_twin.axhline(0.95, color='green', linestyle='--', alpha=0.5,
                     linewidth=2, label='95% Threshold')

    ax1.set_xlabel('Principal Component', fontsize=12)
    ax1.set_ylabel('Explained Variance (Mean ± Std)', fontsize=12, color='steelblue')
    ax1_twin.set_ylabel('Cumulative Explained Variance', fontsize=12, color='red')
    ax1.set_title('PCA Explained Variance Across Components\n(Averaged over all splits)',
                  fontsize=14, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax1_twin.tick_params(axis='y', labelcolor='red')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1_twin.set_ylim(0, 1)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

    # ========================================================================
    # Plot 2 (Top Right): Feature ranking consistency (keep as is)
    # ========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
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

    # ========================================================================
    # Plot 3 (Bottom Left): Average SHAP importance per PC component
    # Shows which PCs capture features important for prediction
    # ========================================================================
    ax3 = fig.add_subplot(gs[1, 0])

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
    ax3.set_title('Predictive Importance Captured by Each PC\n(Higher = PC captures features important for prediction)',
                  fontsize=14, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(pc_names)
    ax3.grid(True, alpha=0.3, axis='y')

    # ========================================================================
    # Plot 4 (Bottom Right): PCA-SHAP correlation heatmap
    # Shows correlation between PC loadings and SHAP values across features
    # ========================================================================
    ax4 = fig.add_subplot(gs[1, 1])

    # Calculate correlation between each PC loading and SHAP values
    correlations = []
    for result in pca_results:
        comparison_df = result['comparison_df']
        split_corr = []
        for i in range(min(6, n_components)):
            pc_col = f'PC{i+1}_Loading'
            corr = comparison_df[pc_col].corr(comparison_df['Shapley'])
            split_corr.append(corr)
        correlations.append(split_corr)

    correlations = np.array(correlations)
    mean_corr = correlations.mean(axis=0)
    std_corr = correlations.std(axis=0)

    # Create grouped bar plot
    x_pos = np.arange(len(pc_names))
    bars = ax4.bar(x_pos, mean_corr, yerr=std_corr, alpha=0.8,
                   color='mediumpurple', ecolor='black', capsize=5)

    # Color by correlation strength
    for i, (bar, corr_val) in enumerate(zip(bars, mean_corr)):
        if corr_val > 0:
            bar.set_color(plt.cm.RdYlGn(0.5 + corr_val * 0.5))
        else:
            bar.set_color(plt.cm.RdYlGn(0.5 + corr_val * 0.5))

    ax4.axhline(0, color='black', linewidth=1, linestyle='-', alpha=0.3)
    ax4.set_xlabel('Principal Component', fontsize=12)
    ax4.set_ylabel('Correlation (PC Loading ↔ SHAP Importance)', fontsize=12)
    ax4.set_title('PCA-SHAP Correlation by Component\n(Higher = PC explains variance in predictive features)',
                  fontsize=14, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(pc_names)
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim(-1, 1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ PCA comparison plot saved to {save_path}")


# ============================================================================
# Helper Plotting Functions (Clustering, PCA details, LIME components)
# ============================================================================

def plot_cluster_performance(score_total, min_n_shap, max_n_shap, save_path):
    """
    Plot clustering performance scores for different numbers of clusters.

    Parameters:
    -----------
    score_total : list of lists
        Scores for each cluster configuration
    min_n_shap : int
        Minimum number of SHAP values
    max_n_shap : int
        Maximum number of SHAP values
    save_path : str
        Full path to save the figure
    """
    plt.figure(figsize=(10, 6))

    colors = ["blue", "green", "red"]
    labels = ["2 Clusters", "3 Clusters", "4 Clusters"]

    for i, (scores, color, label) in enumerate(zip(score_total, colors, labels)):
        plt.plot(range(min_n_shap, max_n_shap), scores, label=label, color=color)

    plt.xlabel("n most important shapley values")
    plt.ylabel("Separation Score")
    plt.title("Clustering Scores for different numbers of Clusters and Shapley Values")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, bbox_inches="tight")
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
    plt.title(title, fontsize=16)
    plt.axis('equal')
    plt.savefig(save_path, bbox_inches="tight")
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
        Colors for sub pie (4+ colors). Default: ['#66ccee', '#4477aa', '#aa3377', '#c17da5']
    """
    # Count occurrences
    group1_counts = group1_cluster_labels.value_counts()
    group2_counts = group2_cluster_labels.value_counts()

    # Calculate sizes
    sizes_main = [len(group1_cluster_labels), len(group2_cluster_labels)]
    sizes_sub = list(group1_counts.values) + list(group2_counts.values)

    # Default colors
    if colors_main is None:
        colors_main = ['#228833', '#ee6677']
    if colors_sub is None:
        colors_sub = ['#66ccee', '#4477aa', '#aa3377', '#c17da5']

    # Create figure
    plt.figure(figsize=(10, 8))

    # Outer pie (subcategories)
    plt.pie(sizes_sub, radius=1.2, colors=colors_sub,
            wedgeprops=dict(width=0.4, edgecolor='w'),
            autopct='%1.1f%%', pctdistance=0.85)

    # Inner pie (main categories)
    plt.pie(sizes_main, radius=0.8, colors=colors_main,
            wedgeprops=dict(width=0.4, edgecolor='w'),
            autopct='%1.1f%%', pctdistance=0.7)

    plt.title(title, fontsize=14)

    # Create legend
    legend_patches = [
        mpatches.Patch(color=colors_main[0], label=group1_name),
        mpatches.Patch(color=colors_main[1], label=group2_name),
    ]

    # Add group1 subcategories
    for i, cluster_name in enumerate(group1_counts.index):
        legend_patches.append(
            mpatches.Patch(color=colors_sub[i], label=f'{group1_name} - {cluster_name}')
        )

    # Add group2 subcategories (offset color index by number of group1 clusters)
    for i, cluster_name in enumerate(group2_counts.index):
        legend_patches.append(
            mpatches.Patch(color=colors_sub[len(group1_counts) + i],
                          label=f'{group2_name} - {cluster_name}')
        )

    plt.legend(handles=legend_patches, loc="best")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_pca_shap_comparison(
    pc_loadings,
    shap_values,
    feature_names,
    n_components=6,
    n_top_features=10,
    save_path='pca_shap_comparison.png'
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

    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(14, 10))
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


def plot_pca_shap_comparison_signed(
    pc_loadings,
    shap_values,
    feature_names,
    n_components=6,
    n_top_features=10,
    save_path='pca_shap_comparison_signed.png'
):
    """
    Plot PCA loadings vs SHAP values with SIGNED values (preserving direction).

    This version preserves the sign of both PCA loadings and SHAP values to show
    directional relationships:
    - SHAP: Positive = increases pMCI risk, Negative = protective/decreases risk
    - PCA: Positive/Negative = direction of contribution to component variance

    Quadrant interpretation:
    - Quadrant I (++): Positive PC loading + Positive SHAP (risk-increasing)
    - Quadrant II (-+): Negative PC loading + Positive SHAP
    - Quadrant III (--): Negative PC loading + Negative SHAP (protective)
    - Quadrant IV (+-): Positive PC loading + Negative SHAP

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
        Number of top features to highlight (selected by absolute importance)
    save_path : str
        Path to save the figure
    """
    import matplotlib.cm as cm

    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(14, 10))
    axes = axes.flatten()

    # Get top features by absolute average Shapley importance (for selection)
    top_features_idx = np.argsort(np.abs(shap_values).mean(axis=0))[-n_top_features:][::-1]

    # Generate colors for top features
    colors = cm.rainbow(np.linspace(0, 1, len(top_features_idx)))
    color_map = {idx: colors[i] for i, idx in enumerate(top_features_idx)}

    # Plot each PC
    for i, ax in enumerate(axes):
        if i >= n_components:
            ax.set_visible(False)
            continue

        # Plot only top features with SIGNED values
        for color_idx, feat_idx in enumerate(top_features_idx):
            pc_loading = pc_loadings[i, feat_idx]  # Keep sign!
            shapley_vals = shap_values[:, feat_idx]  # Keep sign!

            # Plot all points for this feature with consistent color
            ax.scatter([pc_loading] * len(shapley_vals),
                      shapley_vals,
                      alpha=0.5, s=20,
                      color=colors[color_idx])

        # Add quadrant reference lines
        ax.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.3)
        ax.axvline(0, color='black', linewidth=1, linestyle='--', alpha=0.3)

        ax.set_xlabel(f'PC{i+1} Loading (signed, from train)')
        ax.set_ylabel('SHAP Value (signed, test samples)')
        ax.set_title(f'PC{i+1} vs SHAP Values (Signed)')
        ax.grid(True, alpha=0.3)

    # Create legend with top features
    legend_elements = [mpatches.Patch(facecolor=colors[i], label=str(feature_names[idx]))
                      for i, idx in enumerate(top_features_idx)]

    # Add single legend for entire figure
    fig.legend(handles=legend_elements, bbox_to_anchor=(1.02, 0.5),
              loc='center left', fontsize=9,
              title=f'Top {n_top_features} Features\n(by |SHAP|)')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()

    print(f"✓ Signed PCA-SHAP comparison plot saved to {save_path}")


def plot_pca_loadings_comparison(
    comparison_df,
    n_components=3,
    save_path='pca_loadings_comparison.png'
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
    plt.suptitle(f"Logistic Regression. Top {top_n} Coefficients.",
                 fontsize=20, fontweight="normal")
    plt.savefig(save_path, bbox_inches="tight")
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
        f"Feature Importance for Tree Models. Top {top_n} Features.",
        fontsize=20,
        fontweight="normal",
    )
    plt.savefig(save_path, bbox_inches="tight")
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
        f"LIME Explanation for single test data instance. Top {top_n} Features",
        fontsize=20,
        fontweight="normal",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, bbox_inches="tight")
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

    fig, ax = plt.subplots(figsize=(22, 6))
    lx_df.plot(
        kind="line",
        x="model",
        y="time",
        ax=ax,
        title="Runtime (seconds) for single test data instance LIME explanation",
        legend=False
    )
    ax.set_ylabel("Run time (seconds)")
    ax.title.set_size(20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.savefig(save_path, bbox_inches="tight")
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

    fig, ax = plt.subplots(figsize=(22, 6))
    lime_metrics_df[["lime_class1", "actual_class1", "model"]].plot(
        kind="line",
        x="model",
        y=["lime_class1", "actual_class1"],
        ax=ax,
        title="LIME Actual Prediction vs Local Prediction",
    )
    ax.set_ylabel("Prediction Probability")
    ax.title.set_size(20)
    ax.legend(["LIME Local Prediction", "Actual Prediction"])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_pc_shap_subtype_analysis(pca_results, shap_results, feature_names, save_path,
                                   n_components=6, n_top_features=10):
    """
    Analyze and visualize signed SHAP importance in different Principal Components
    to identify potential disease subtypes.

    This plot shows how different features contribute (with direction) to each PC,
    averaged across all splits. Different PCs may represent different disease subtypes
    or pathways, with distinct feature profiles.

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
        Full path to save the figure
    n_components : int, default=6
        Number of principal components to analyze
    n_top_features : int, default=10
        Number of top features to show per component

    Returns:
    --------
    dict : Dictionary containing analysis results for further use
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

    # Average signed SHAP across all splits (n_features,)
    global_mean_shap_signed = np.array(all_mean_shap).mean(axis=0)

    # Also calculate mean absolute SHAP for ranking
    all_abs_shap = []
    for result in shap_results:
        mean_abs_shap = np.abs(result['shap_values_test']).mean(axis=0)
        all_abs_shap.append(mean_abs_shap)

    global_mean_shap_abs = np.array(all_abs_shap).mean(axis=0)

    # Step 2: Calculate mean PC loadings across all splits
    print(f"Calculating mean PC loadings across {len(pca_results)} splits...")

    all_pc_loadings = []
    all_explained_var = []

    for result in pca_results:
        pc_loadings = result['pc_loadings']  # (n_components, n_features)
        all_pc_loadings.append(pc_loadings[:n_components, :])
        all_explained_var.append(result['explained_variance'][:n_components])

    # Average PC loadings across splits (n_components, n_features)
    mean_pc_loadings = np.array(all_pc_loadings).mean(axis=0)
    mean_explained_var = np.array(all_explained_var).mean(axis=0)
    std_explained_var = np.array(all_explained_var).std(axis=0)

    # Step 3: Create comprehensive visualization
    fig = plt.figure(figsize=(32, 6.5 * n_components))
    gs = fig.add_gridspec(n_components, 3, hspace=0.6, wspace=0.5,
                          width_ratios=[1.5, 1.5, 1])

    pc_feature_profiles = []

    for pc_idx in range(n_components):
        # Get PC loadings for this component
        pc_loading = mean_pc_loadings[pc_idx, :]  # (n_features,)

        # Weight SHAP values by PC loadings to see which features are important
        # in this specific component
        weighted_shap = global_mean_shap_signed * pc_loading
        weighted_shap_abs = global_mean_shap_abs * np.abs(pc_loading)

        # Find top features for this PC by weighted absolute SHAP
        top_indices = np.argsort(np.abs(weighted_shap_abs))[-n_top_features:][::-1]
        top_feature_names = [feature_names[i] for i in top_indices]

        # Store profile
        pc_feature_profiles.append({
            'pc': pc_idx,
            'explained_var': mean_explained_var[pc_idx],
            'top_features': top_feature_names,
            'top_indices': top_indices,
            'weighted_shap': weighted_shap[top_indices],
            'pc_loading': pc_loading[top_indices],
            'mean_shap': global_mean_shap_signed[top_indices],
            'abs_shap': global_mean_shap_abs[top_indices]
        })

        # === Plot 1: Weighted SHAP values (signed) ===
        ax1 = fig.add_subplot(gs[pc_idx, 0])

        colors = ['#d62728' if v < 0 else '#2ca02c' for v in weighted_shap[top_indices]]
        bars1 = ax1.barh(range(len(top_indices)), weighted_shap[top_indices],
                         color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)

        ax1.set_yticks(range(len(top_indices)))
        ax1.set_yticklabels(top_feature_names, fontsize=9)
        ax1.set_xlabel('Weighted Signed SHAP\n(SHAP × PC Loading)', fontsize=10)
        ax1.set_title(f'PC{pc_idx+1} Feature Profile\n'
                     f'(Explains {mean_explained_var[pc_idx]:.1%} ± {std_explained_var[pc_idx]:.1%} variance)',
                     fontsize=12, fontweight='bold')
        ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # === Plot 2: PC Loading vs SHAP importance ===
        ax2 = fig.add_subplot(gs[pc_idx, 1])

        # Scatter plot: PC loading (x) vs absolute SHAP (y)
        scatter = ax2.scatter(pc_loading[top_indices],
                            global_mean_shap_abs[top_indices],
                            s=150, alpha=0.6, c=range(len(top_indices)),
                            cmap='viridis', edgecolors='black', linewidth=0.5)

        # Annotate top 5 features
        for i in range(min(5, len(top_indices))):
            ax2.annotate(top_feature_names[i],
                        (pc_loading[top_indices[i]], global_mean_shap_abs[top_indices[i]]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, alpha=0.7)

        ax2.axvline(x=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_xlabel('PC Loading (Component Weight)', fontsize=10)
        ax2.set_ylabel('Mean Absolute SHAP', fontsize=10)
        ax2.set_title(f'PC{pc_idx+1}: Loading vs SHAP Importance',
                     fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

        # === Plot 3: Signed SHAP distribution ===
        ax3 = fig.add_subplot(gs[pc_idx, 2])

        signed_shap_vals = global_mean_shap_signed[top_indices]
        colors_shap = ['#d62728' if v < 0 else '#2ca02c' for v in signed_shap_vals]

        bars3 = ax3.barh(range(len(top_indices)), signed_shap_vals,
                        color=colors_shap, alpha=0.7, edgecolor='black', linewidth=0.5)

        ax3.set_yticks(range(len(top_indices)))
        ax3.set_yticklabels(top_feature_names, fontsize=9)
        ax3.set_xlabel('Mean Signed SHAP\n(Across All Splits)', fontsize=10)
        ax3.set_title(f'PC{pc_idx+1}: SHAP Direction', fontsize=12, fontweight='bold')
        ax3.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax3.grid(True, alpha=0.3, axis='x')
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)

    # Add overall title (very close to plots)
    fig.suptitle('Disease Subtype Analysis: Feature Profiles Across Principal Components\n'
                 'Different PCs may represent different disease mechanisms or subtypes',
                 fontsize=16, fontweight='bold')

    # Add legend (very close to plots)
    red_patch = mpatches.Patch(color='#d62728', alpha=0.7, label='Negative contribution')
    green_patch = mpatches.Patch(color='#2ca02c', alpha=0.7, label='Positive contribution')
    fig.legend(handles=[green_patch, red_patch], loc='lower center', ncol=2, fontsize=11)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ PC-SHAP subtype analysis plot saved to {save_path}")

    # Print summary
    print(f"\nSubtype Analysis Summary:")
    print("="*80)
    for profile in pc_feature_profiles:
        print(f"\nPC{profile['pc']+1} (explains {profile['explained_var']:.1%} of variance):")
        print(f"  Top features: {', '.join(profile['top_features'][:5])}")

        # Identify predominant direction
        pos_count = np.sum(profile['weighted_shap'] > 0)
        neg_count = np.sum(profile['weighted_shap'] < 0)

        if pos_count > neg_count:
            print(f"  Predominant direction: POSITIVE ({pos_count}/{len(profile['top_features'])} features)")
        else:
            print(f"  Predominant direction: NEGATIVE ({neg_count}/{len(profile['top_features'])} features)")

    print("="*80)

    # Return analysis results
    return {
        'pc_profiles': pc_feature_profiles,
        'mean_pc_loadings': mean_pc_loadings,
        'mean_explained_var': mean_explained_var,
        'global_mean_shap_signed': global_mean_shap_signed,
        'global_mean_shap_abs': global_mean_shap_abs,
        'feature_names': feature_names
    }
