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
                       link='identity', xlim=None, highlight=None):
    """
    Create SHAP decision plot.

    Parameters:
    -----------
    expected_value : float
        Expected value from SHAP explainer
    shap_values : array-like
        SHAP values
    feature_names : list
        Names of features
    title : str
        Plot title
    save_path : str
        Full path to save the figure
    link : str
        Link function ('identity' or 'logit')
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
        link=link,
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

    # Plot 1: Test AUC across all splits
    ax1 = axes[0]
    for model_name in unique_models:
        model_data = metrics_df[metrics_df['model_name'] == model_name].copy()
        model_data['split_int'] = model_data['split'].astype(int)
        model_data = model_data.sort_values('split_int')

        ax1.plot(model_data['split'], model_data['test_auc'],
                 marker='o', label=model_name, alpha=0.7,
                 linewidth=1.5, markersize=4, color=model_colors[model_name])

    ax1.set_xlabel('Split', fontsize=14)
    ax1.set_ylabel('Test AUC', fontsize=14)
    ax1.set_title('Test AUC Across All Splits for All Models', fontsize=16, fontweight='bold')
    ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=reference_auc, color='red', linestyle='--', linewidth=2,
                alpha=0.5, label='Original AUC')

    # Adjust x-axis labels
    ax1.set_xticks(range(0, len(sorted_splits), max(1, len(sorted_splits)//20)))
    ax1.set_xticklabels([sorted_splits[i] for i in range(0, len(sorted_splits), max(1, len(sorted_splits)//20))],
                         rotation=45, ha='right')

    # Plot 2: Test Accuracy across all splits
    ax2 = axes[1]
    for model_name in unique_models:
        model_data = metrics_df[metrics_df['model_name'] == model_name].copy()
        model_data['split_int'] = model_data['split'].astype(int)
        model_data = model_data.sort_values('split_int')

        ax2.plot(model_data['split'], model_data['test_accuracy'],
                 marker='o', label=model_name, alpha=0.7,
                 linewidth=1.5, markersize=4, color=model_colors[model_name])

    ax2.set_xlabel('Split', fontsize=14)
    ax2.set_ylabel('Test Accuracy', fontsize=14)
    ax2.set_title('Test Accuracy Across All Splits for All Models', fontsize=16, fontweight='bold')
    ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=reference_acc, color='pink', linestyle='--', linewidth=2,
                alpha=0.5, label='Original Accuracy')

    # Adjust x-axis labels
    ax2.set_xticks(range(0, len(sorted_splits), max(1, len(sorted_splits)//20)))
    ax2.set_xticklabels([sorted_splits[i] for i in range(0, len(sorted_splits), max(1, len(sorted_splits)//20))],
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
