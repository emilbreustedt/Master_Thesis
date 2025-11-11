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
    plt.ylabel("Calinski-Harabasz Score")
    plt.title("Clustering Scores for different numbers of Clusters and Shapley Values")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_cluster_scatter(shap_values, clusters, best_shaps, gmm_to_ad_subtype_mapping,
                        n_clusters, title, save_path):
    """
    Create scatter plot of SHAP clusters.

    Parameters:
    -----------
    shap_values : array-like
        SHAP values (2D)
    clusters : array-like
        Cluster assignments
    best_shaps : array-like
        Names of best SHAP features
    gmm_to_ad_subtype_mapping : dict
        Mapping from cluster ID to subtype name
    n_clusters : int
        Number of clusters
    title : str
        Plot title
    save_path : str
        Full path to save the figure
    """
    fig = plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        shap_values[:, 0],
        shap_values[:, 1],
        c=clusters,
        cmap='viridis',
        alpha=0.7
    )

    plt.title(title)
    plt.xlabel(best_shaps[0])
    plt.ylabel(best_shaps[1])

    handles, _ = scatter.legend_elements()
    legend_labels = [gmm_to_ad_subtype_mapping[i] for i in range(n_clusters)]
    plt.legend(handles, legend_labels, title="Cluster")
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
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


def plot_nested_cluster_pie(tp_cluster_labels, fp_cluster_labels,
                            gmm_to_ad_subtype_mapping, save_path):
    """
    Create nested pie chart showing TP and FP distribution by cluster.

    Parameters:
    -----------
    tp_cluster_labels : pd.Series
        Cluster labels for true positives
    fp_cluster_labels : pd.Series
        Cluster labels for false positives
    gmm_to_ad_subtype_mapping : dict
        Mapping from cluster ID to subtype name
    save_path : str
        Full path to save the figure
    """
    tp_counts = tp_cluster_labels.value_counts()
    fp_counts = fp_cluster_labels.value_counts()

    sizes_main = [len(tp_cluster_labels), len(fp_cluster_labels)]
    sizes_sub = list(tp_counts.values) + list(fp_counts.values)

    colors_main = ['#228833', '#ee6677']
    colors_sub = ['#66ccee', '#4477aa', '#aa3377', '#c17da5']

    plt.figure(figsize=(10, 8))
    plt.pie(sizes_sub, radius=1.2, colors=colors_sub,
            wedgeprops=dict(width=0.4, edgecolor='w'),
            autopct='%1.1f%%', pctdistance=0.85)
    plt.pie(sizes_main, radius=0.8, colors=colors_main,
            wedgeprops=dict(width=0.4, edgecolor='w'),
            autopct='%1.1f%%', pctdistance=0.7)
    plt.title("Distribution of True Positives and False Positives by Cluster")

    legend_patches = [
        mpatches.Patch(color=colors_main[0], label='True Positives'),
        mpatches.Patch(color=colors_main[1], label='False Positives'),
        mpatches.Patch(color=colors_sub[0], label=f'TP - {tp_counts.index[0]}'),
        mpatches.Patch(color=colors_sub[1], label=f'TP - {tp_counts.index[1]}'),
        mpatches.Patch(color=colors_sub[2], label=f'FP - {fp_counts.index[0]}'),
        mpatches.Patch(color=colors_sub[3], label=f'FP - {fp_counts.index[1]}')
    ]
    plt.legend(handles=legend_patches, loc="best")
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


# ============================================================================
# PCA Analysis Plotting Functions
# ============================================================================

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


# ============================================================================
# Summary Plotting Functions for Main Analysis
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


def plot_pca_analysis_comparison(pca_results, save_path):
    """
    Plot PCA analysis comparison across all splits.
    Shows explained variance, top features comparison, and consistency of feature rankings.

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

    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # Plot 1: Explained variance across components for all splits
    ax1 = axes[0, 0]
    for i, result in enumerate(pca_results):
        explained_var = result['explained_variance']
        cumsum_var = np.cumsum(explained_var)
        ax1.plot(range(1, len(cumsum_var) + 1), cumsum_var,
                marker='o', label=f"Split {result['split']}", alpha=0.7, linewidth=2)

    ax1.set_xlabel('Number of Components', fontsize=12)
    ax1.set_ylabel('Cumulative Explained Variance', fontsize=12)
    ax1.set_title('PCA Cumulative Explained Variance Across Splits', fontsize=14, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)

    # Plot 2: Feature ranking consistency - how often features appear in top 10 by PC1
    ax2 = axes[0, 1]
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
    ax2.set_title('Feature Consistency: Top 10 by PC1 Loading Across Splits',
                  fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()

    # Plot 3: Shapley vs PC1 ranking differences across splits
    ax3 = axes[1, 0]
    rank_diffs = []
    split_labels = []

    for result in pca_results:
        comparison_df = result['comparison_df']
        rank_diff = comparison_df['Rank_Difference'].abs().mean()
        rank_diffs.append(rank_diff)
        split_labels.append(str(result['split']))

    x_pos = np.arange(len(rank_diffs))
    bars = ax3.bar(x_pos, rank_diffs, color='steelblue', alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Split', fontsize=12)
    ax3.set_ylabel('Mean Absolute Rank Difference', fontsize=12)
    ax3.set_title('Feature Ranking Difference: Shapley vs PC1\n(Lower = More Agreement)',
                  fontsize=14, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(split_labels, rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)

    # Plot 4: Top features comparison - Shapley vs PC1 importance
    ax4 = axes[1, 1]

    # Aggregate feature importance across all splits
    all_shapley_importance = {}
    all_pc1_importance = {}

    for result in pca_results:
        comparison_df = result['comparison_df']
        for _, row in comparison_df.iterrows():
            feature = row['Feature']
            all_shapley_importance[feature] = all_shapley_importance.get(feature, 0) + row['Shapley']
            all_pc1_importance[feature] = all_pc1_importance.get(feature, 0) + row['PC1_Loading']

    # Normalize by number of splits
    all_shapley_importance = {k: v / len(pca_results) for k, v in all_shapley_importance.items()}
    all_pc1_importance = {k: v / len(pca_results) for k, v in all_pc1_importance.items()}

    # Get top 10 features by average Shapley importance
    top_features = sorted(all_shapley_importance.items(), key=lambda x: x[1], reverse=True)[:10]
    top_feature_names = [f[0] for f in top_features]

    shapley_vals = [all_shapley_importance[f] for f in top_feature_names]
    pc1_vals = [all_pc1_importance[f] for f in top_feature_names]

    x_pos = np.arange(len(top_feature_names))
    width = 0.35

    ax4.bar(x_pos - width/2, shapley_vals, width, label='Avg Shapley Importance', alpha=0.8, color='#3498db')
    ax4.bar(x_pos + width/2, pc1_vals, width, label='Avg PC1 Loading', alpha=0.8, color='#e74c3c')

    ax4.set_xlabel('Features', fontsize=12)
    ax4.set_ylabel('Importance', fontsize=12)
    ax4.set_title('Top 10 Features: Shapley vs PC1 Importance (Averaged Across Splits)',
                  fontsize=14, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(top_feature_names, rotation=45, ha='right', fontsize=9)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ PCA comparison plot saved to {save_path}")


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
# Global LIME Explanation Plotting Functions
# ============================================================================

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
