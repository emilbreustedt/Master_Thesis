"""
SHAP Analysis Module

This module performs SHAP analysis on trained models, including:
- Computing SHAP values for train and test sets
- SHAP-based voting predictions
- GMM clustering on SHAP values
- Generating and saving various plots
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter

import shap
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    calinski_harabasz_score
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import RobustScaler

from utils import (
    load_trained_models,
    evaluate_loaded_model,
    get_shaps,
    get_cm_data,
    get_scaled_medians,
    setup_plot
)


def perform_shap_analysis(
    train_features,
    train_labels,
    test_features,
    test_labels,
    models_file='../models/best_models.pkl',
    params_file='../models/best_model_params.json',
    plots_dir='../plots',
    verbose=True
):
    """
    Perform SHAP analysis on trained models.

    Parameters:
    -----------
    train_features : pd.DataFrame
        Training feature data
    train_labels : pd.Series
        Training labels (True=pMCI, False=sMCI)
    test_features : pd.DataFrame
        Test feature data
    test_labels : pd.Series
        Test labels (True=pMCI, False=sMCI)
    models_file : str
        Path to saved models pickle file
    params_file : str
        Path to model parameters JSON file
    plots_dir : str
        Directory to save plots
    verbose : bool
        Whether to print progress information

    Returns:
    --------
    dict : Dictionary containing:
        - 'model_metrics': List of dicts with test_auc and test_accuracy for each model
        - 'best_model_info': Dict with detailed info about the best model
        - 'shap_values_train': SHAP values for training set
        - 'shap_values_test': SHAP values for test set
        - 'best_gmm': Best GMM clustering model
        - 'best_shap_idxs': Indices of best SHAP features for clustering
    """

    if verbose:
        print("="*60)
        print("Starting SHAP Analysis")
        print("="*60)

    # Setup plotting
    setup_plot()

    # Load trained models
    loaded_models, params_info = load_trained_models(
        models_file=models_file,
        params_file=params_file
    )

    # Evaluate each model
    trained_models = []
    model_metrics = []

    if verbose:
        print(f"\nEvaluating {len(loaded_models)} models...")

    for model_name, model_pipeline in loaded_models.items():
        model_details = evaluate_loaded_model(
            model_pipeline,
            model_name,
            train_features,
            train_labels,
            test_features,
            test_labels
        )
        trained_models.append(model_details)

        # Store metrics for return
        model_metrics.append({
            'model_name': model_name,
            'test_auc': model_details['test_auc'],
            'test_accuracy': model_details['test_accuracy'],
            'train_auc': model_details['train_auc'],
            'train_accuracy': model_details['train_accuracy']
        })

    # Create performance dataframe and plot
    model_df = pd.DataFrame(trained_models).sort_values("test_auc")

    ax = model_df[["train_accuracy", "test_accuracy", "train_auc", "test_auc", "name"]].plot(
        kind="line",
        x="name",
        figsize=(17, 7),
        title="Classifier Performance Sorted by Test AUC",
        color=['lightgreen', 'skyblue', 'darkgreen', 'dodgerblue'],
        marker='o',
        linewidth=2
    )

    ax.axhline(y=0.846, color='pink', linestyle='--', label='Original Accuracy')
    ax.axhline(y=0.927, color='red', linestyle='--', label='Original AUC')
    ax.legend(["Train Accuracy", "Test Accuracy", "Train AUC", "Test AUC",
               'Original Accuracy', 'Original AUC'], loc='lower right')

    plt.savefig(os.path.join(plots_dir, "model_performance.png"), bbox_inches="tight")
    plt.close()

    # Use best model for SHAP analysis
    current_model = max(trained_models, key=lambda x: x['test_auc'])
    clf = current_model["model"]["clf"]
    scaler = current_model["model"]["scaler"]

    if verbose:
        print(f"\nUsing best model: {current_model['name']}")
        print(f"  Test AUC: {current_model['test_auc']:.4f}")
        print(f"  Test Accuracy: {current_model['test_accuracy']:.4f}")

    # Scale data
    scaled_train_data = scaler.transform(train_features)
    scaled_test_data = scaler.transform(test_features)

    # Make predictions
    train_predictions = clf.predict(scaled_train_data)
    test_predictions = clf.predict(scaled_test_data)

    # Compute SHAP values
    if verbose:
        print("\nComputing SHAP values...")
    shap_values_train, shap_values_test = get_shaps(
        current_model,
        scaled_train_data,
        scaled_test_data
    )

    # Generate confusion matrix plot
    cm = confusion_matrix(test_labels, test_predictions)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Predicted Negative', 'Predicted Positive'],
        yticklabels=['Actual Negative', 'Actual Positive']
    )
    plt.title('Confusion Matrix')
    plt.ylabel('Actual label')
    plt.xlabel('Predicted label')
    plt.savefig(os.path.join(plots_dir, "CM_Gradient_Boost.png"), bbox_inches="tight")
    plt.close()

    # Generate violin plot for test data
    expected_value = clf.predict_proba(scaled_test_data).mean(axis=0)[0]

    if verbose:
        print(f"\nModel mean prediction for training data: {clf.predict_proba(scaled_train_data).mean(axis=0)}")
        print(f"Model mean prediction for test data: {clf.predict_proba(scaled_test_data).mean(axis=0)}")

    shap.plots.violin(
        shap_values_test,
        features=scaled_test_data,
        max_display=10,
        feature_names=train_features.columns,
        plot_type="layered_violin",
        show=False
    )
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "violin", "violin.png"), bbox_inches='tight')
    plt.close()

    # SHAP Voting Analysis
    if verbose:
        print("\nPerforming SHAP-based voting analysis...")

    aucs, accs, votes_temp, votes = [], [], [], []
    thetas = np.arange(0, np.absolute(shap_values_test).max() + 0.1, 0.1)

    for theta in thetas:
        votes_temp = []

        for values in shap_values_test:
            positive_count = sum(1 for value in values if value > 0 and abs(value) > theta)
            negative_count = sum(1 for value in values if value < 0 and abs(value) > theta)

            if negative_count > positive_count:
                votes_temp.append(0)
            else:
                votes_temp.append(1)

        aucs.append(roc_auc_score(test_labels, votes_temp))
        accs.append(accuracy_score(test_labels, votes_temp))
        votes.append(votes_temp)

    max_auc_idx = np.argmax(aucs)
    max_acc_idx = np.argmax(accs)

    if verbose:
        print(f"\nVoting Results:")
        print(f"  Model Accuracy: {current_model['test_accuracy']:.4f}, Model AUC: {current_model['test_auc']:.4f}")
        print(f"  Voting Accuracy: {accs[max_acc_idx]:.4f}, Voting AUC: {aucs[max_auc_idx]:.4f}")
        print(f"  Best thresholds: Accuracy={thetas[max_acc_idx]:.1f}, AUC={thetas[max_auc_idx]:.1f}")

    # Plot confusion matrices comparison
    cm_votes = confusion_matrix(test_labels, votes[max_auc_idx])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(
        cm,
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
        cm_votes,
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

    plt.savefig(os.path.join(plots_dir, "CMs_Voting.png"), bbox_inches="tight")
    plt.close()

    # Plot voting performance
    plt.figure(figsize=(10, 6))
    plt.plot(thetas, accs, label="Accuracy", color="blue")
    plt.plot(thetas, aucs, label="AUC", color="red")
    plt.xlabel("Theta")
    plt.ylabel("Performance")
    plt.title("SHAP Voting Performance for different thresholds")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "Voting_Performance.png"), bbox_inches="tight")
    plt.close()

    # GMM Clustering on positive samples
    if verbose:
        print("\nPerforming GMM clustering...")

    shap_values_train_positive = shap_values_train[train_labels]

    score_total, best_score = [], -1
    best_gmm = None
    min_n_shap = 2

    shap_importance_order = np.argsort(np.abs(shap_values_train_positive).mean(0))[::-1]

    for n_clusters in range(2, 5):
        scores = []

        for n_shaps in range(min_n_shap, len(shap_values_train_positive[0])):
            temp_train_data = shap_values_train_positive[:, shap_importance_order[:n_shaps]]

            gmm = GaussianMixture(n_components=n_clusters, random_state=42)
            gmm.fit(temp_train_data)
            clusters_train = gmm.predict(temp_train_data)

            score = calinski_harabasz_score(temp_train_data, clusters_train)
            scores.append(score)

            if score > best_score:
                best_score = score
                best_n_clusters = n_clusters
                best_n_shaps = n_shaps
                best_gmm = gmm
                best_shap_idxs = shap_importance_order[:n_shaps]

        score_total.append(scores)

    # Plot clustering performance
    plt.figure(figsize=(10, 6))
    plt.plot(range(min_n_shap, len(shap_values_train_positive[0])), score_total[0], label="2 Clusters", color="blue")
    plt.plot(range(min_n_shap, len(shap_values_train_positive[0])), score_total[1], label="3 Clusters", color="green")
    plt.plot(range(min_n_shap, len(shap_values_train_positive[0])), score_total[2], label="4 Clusters", color="red")
    plt.xlabel("n most important shapley values")
    plt.ylabel("Calinski-Harabasz Score")
    plt.title("Clustering Scores for different numbers of Clusters and Shapley Values")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "clusters", "cluster_performance.png"), bbox_inches="tight")
    plt.close()

    best_shaps = train_features.columns[best_shap_idxs]

    if verbose:
        print(f"\nBest clustering configuration:")
        print(f"  Calinski-Harabasz Score: {best_score:.2f}")
        print(f"  Number of clusters: {best_n_clusters}")
        print(f"  Number of SHAP values: {best_n_shaps}")
        print(f"  Best features: {best_shaps.values}")

    # Slice and predict clusters
    shap_values_train_positive = shap_values_train_positive[:, best_shap_idxs]
    clusters_train = best_gmm.predict(shap_values_train_positive)

    # Cluster analysis
    cluster_medians = get_scaled_medians(
        np.array([np.pad(sub_arr, (0, max(0, len(shap_values_train[0]) - len(sub_arr))))
                  for sub_arr in shap_values_train_positive]),
        clusters_train
    )

    cluster_medians = scaler.inverse_transform(cluster_medians)
    cluster_medians = cluster_medians[:, best_shap_idxs]
    cluster_medians = pd.DataFrame(cluster_medians, columns=train_features.columns[best_shap_idxs])
    cluster_medians.index.name = 'Cluster'

    if verbose:
        print("\nCluster Medians:")
        print(cluster_medians)
        print("\nCluster Frequencies:")
        print({key: value / len(clusters_train) for key, value in Counter(clusters_train).items()})

    # GMM to AD subtype mapping
    gmm_to_ad_subtype_mapping = {
        0: "'Easy to Diagnose'",
        1: "'Hard to Diagnose'",
        2: "Other",
        3: "Cluster 4"
    }

    cluster_labels = pd.Series([gmm_to_ad_subtype_mapping.get(item, item) for item in clusters_train])

    # Plot train cluster frequencies
    plt.figure(figsize=(10, 8))
    plt.pie(
        cluster_labels.value_counts(normalize=True),
        labels=cluster_labels.value_counts(normalize=True).index,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.85
    )
    plt.title('Relative Frequencies of Clusters in Train', fontsize=16)
    plt.axis('equal')
    plt.savefig(os.path.join(plots_dir, "clusters", "cluster_train_freq.png"), bbox_inches="tight")
    plt.close()

    # Plot train clusters
    fig = plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        shap_values_train_positive[:, 0],
        shap_values_train_positive[:, 1],
        c=clusters_train,
        cmap='viridis',
        alpha=0.7
    )
    plt.title('SHAP GMM Clusters')
    plt.xlabel(best_shaps[0])
    plt.ylabel(best_shaps[1])
    handles, _ = scatter.legend_elements()
    legend_labels = [gmm_to_ad_subtype_mapping[i] for i in range(best_n_clusters)]
    plt.legend(handles, legend_labels, title="Cluster")
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "clusters", "clusters_train.png"), bbox_inches="tight")
    plt.close()

    # Test data clustering
    shap_values_test_positive = shap_values_test[test_labels]
    shap_values_test_positive = shap_values_test_positive[:, best_shap_idxs]
    clusters_test = best_gmm.predict(shap_values_test_positive)
    cluster_test_labels = pd.Series([gmm_to_ad_subtype_mapping.get(item, item) for item in clusters_test])

    # Plot test clusters
    fig = plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        shap_values_test_positive[:, 0],
        shap_values_test_positive[:, 1],
        c=clusters_test,
        cmap='viridis',
        alpha=0.7
    )
    plt.title('SHAP GMM Clusters')
    plt.xlabel(best_shaps[0])
    plt.ylabel(best_shaps[1])
    handles, _ = scatter.legend_elements()
    legend_labels = [gmm_to_ad_subtype_mapping[i] for i in range(best_n_clusters)]
    plt.legend(handles, legend_labels, title="Cluster")
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "clusters", "clusters_test.png"), bbox_inches="tight")
    plt.close()

    # Plot test cluster frequencies
    plt.figure(figsize=(10, 8))
    plt.pie(
        cluster_test_labels.value_counts(normalize=True),
        labels=cluster_test_labels.value_counts(normalize=True).index,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.85
    )
    plt.title('Relative Frequencies of Clusters in Test', fontsize=16)
    plt.axis('equal')
    plt.savefig(os.path.join(plots_dir, "clusters", "cluster_test_freq.png"), bbox_inches="tight")
    plt.close()

    # Generate CM data and plots
    tp_idxs, tp_values, tp_shap_values, tp_cluster = get_cm_data(
        (1, 1), scaled_test_data, shap_values_test, test_predictions, test_labels, best_gmm, best_shap_idxs
    )
    tn_idxs, tn_values, tn_shap_values, _ = get_cm_data(
        (0, 0), scaled_test_data, shap_values_test, test_predictions, test_labels, best_gmm, best_shap_idxs
    )
    fp_idxs, fp_values, fp_shap_values, fp_cluster = get_cm_data(
        (1, 0), scaled_test_data, shap_values_test, test_predictions, test_labels, best_gmm, best_shap_idxs
    )
    fn_idxs, fn_values, fn_shap_values, fn_cluster = get_cm_data(
        (0, 1), scaled_test_data, shap_values_test, test_predictions, test_labels, best_gmm, best_shap_idxs
    )

    # Nested pie chart for TP/FP clusters
    tp_cluster_labels = pd.Series([gmm_to_ad_subtype_mapping.get(item, item) for item in tp_cluster])
    fp_cluster_labels = pd.Series([gmm_to_ad_subtype_mapping.get(item, item) for item in fp_cluster])

    tp_counts = tp_cluster_labels.value_counts()
    fp_counts = fp_cluster_labels.value_counts()

    sizes_main = [len(tp_cluster_labels), len(fp_cluster_labels)]
    sizes_sub = list(tp_counts.values) + list(fp_counts.values)

    colors_main = ['#228833', '#ee6677']
    colors_sub = ['#66ccee', '#4477aa', '#aa3377', '#c17da5']

    plt.figure(figsize=(10, 8))
    plt.pie(sizes_sub, radius=1.2, colors=colors_sub, wedgeprops=dict(width=0.4, edgecolor='w'),
            autopct='%1.1f%%', pctdistance=0.85)
    plt.pie(sizes_main, radius=0.8, colors=colors_main, wedgeprops=dict(width=0.4, edgecolor='w'),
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
    plt.savefig(os.path.join(plots_dir, "clusters", "nested_test_freq.png"), bbox_inches="tight")
    plt.close()

    # Comparison plots
    _generate_comparison_plots(
        tp_values, fp_values, tp_shap_values, fp_shap_values,
        tn_values, fn_values, tn_shap_values, fn_shap_values,
        best_shap_idxs, best_shaps, plots_dir
    )

    # Generate individual SHAP plots for each CM quadrant
    _generate_shap_detail_plots(
        expected_value, scaled_test_data, train_features,
        tp_shap_values, tp_values, tp_cluster,
        tn_shap_values, tn_values,
        fp_shap_values, fp_values,
        fn_shap_values, fn_values, fn_cluster,
        gmm_to_ad_subtype_mapping, plots_dir
    )

    if verbose:
        print("\n" + "="*60)
        print("SHAP Analysis Complete")
        print("="*60)

    return {
        'model_metrics': model_metrics,
        'best_model_info': {
            'name': current_model['name'],
            'test_auc': current_model['test_auc'],
            'test_accuracy': current_model['test_accuracy'],
            'train_auc': current_model['train_auc'],
            'train_accuracy': current_model['train_accuracy']
        },
        'shap_values_train': shap_values_train,
        'shap_values_test': shap_values_test,
        'best_gmm': best_gmm,
        'best_shap_idxs': best_shap_idxs,
        'best_n_clusters': best_n_clusters
    }


def _generate_comparison_plots(tp_values, fp_values, tp_shap_values, fp_shap_values,
                               tn_values, fn_values, tn_shap_values, fn_shap_values,
                               best_shap_idxs, best_shaps, plots_dir):
    """Generate comparison scatter plots for positive and negative samples."""

    # Positive samples comparison
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))

    axs[0].scatter(tp_values[:, best_shap_idxs][:, 0], tp_values[:, best_shap_idxs][:, 1],
                   color='#44863E', alpha=0.8, label='True Positives')
    axs[0].scatter(fp_values[:, best_shap_idxs][:, 0], fp_values[:, best_shap_idxs][:, 1],
                   color='#DE6F7A', alpha=0.8, label='False Positives')
    axs[0].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axs[0].axvline(0, color='black', linewidth=0.5, linestyle='--')
    axs[0].set_title('Feature Values')
    axs[0].set_xlabel(best_shaps[0])
    axs[0].set_ylabel(best_shaps[1])
    axs[0].grid(True, linestyle='--', alpha=0.6)

    axs[1].scatter(tp_shap_values[:, best_shap_idxs][:, 0], tp_shap_values[:, best_shap_idxs][:, 1],
                   color='#44863E', alpha=0.8, label='True Positives')
    axs[1].scatter(fp_shap_values[:, best_shap_idxs][:, 0], fp_shap_values[:, best_shap_idxs][:, 1],
                   color='#DE6F7A', alpha=0.8, label='False Positives')
    axs[1].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axs[1].axvline(0, color='black', linewidth=0.5, linestyle='--')
    axs[1].set_title('Shapley Values')
    axs[1].set_xlabel(best_shaps[0])
    axs[1].set_ylabel(best_shaps[1])
    axs[1].grid(True, linestyle='--', alpha=0.6)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0), ncol=2)
    fig.suptitle('Comparison of Positive Samples in the Test Set')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "comparison", "comparison_positive.png"), bbox_inches='tight')
    plt.close()

    # Negative samples comparison
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))

    axs[0].scatter(tn_values[:, best_shap_idxs][:, 0], tn_values[:, best_shap_idxs][:, 1],
                   color='#44863E', alpha=0.8, label='True Negatives')
    axs[0].scatter(fp_values[:, best_shap_idxs][:, 0], fp_values[:, best_shap_idxs][:, 1],
                   color='#DE6F7A', alpha=0.8, label='False Positives')
    axs[0].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axs[0].axvline(0, color='black', linewidth=0.5, linestyle='--')
    axs[0].set_title('Feature Values')
    axs[0].set_xlabel(best_shaps[0])
    axs[0].set_ylabel(best_shaps[1])
    axs[0].grid(True, linestyle='--', alpha=0.6)

    axs[1].scatter(tn_shap_values[:, best_shap_idxs][:, 0], tn_shap_values[:, best_shap_idxs][:, 1],
                   color='#44863E', alpha=0.8, label='True Negative')
    axs[1].scatter(fp_shap_values[:, best_shap_idxs][:, 0], fp_shap_values[:, best_shap_idxs][:, 1],
                   color='#DE6F7A', alpha=0.8, label='False Positive')
    axs[1].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axs[1].axvline(0, color='black', linewidth=0.5, linestyle='--')
    axs[1].set_title('Shapley Values')
    axs[1].set_xlabel(best_shaps[0])
    axs[1].set_ylabel(best_shaps[1])
    axs[1].grid(True, linestyle='--', alpha=0.6)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0), ncol=2)
    fig.suptitle('Comparison of Negatives Samples in the Test Set')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "comparison", "comparison_negative.png"), bbox_inches='tight')
    plt.close()


def _generate_shap_detail_plots(expected_value, scaled_test_data, train_features,
                                tp_shap_values, tp_values, tp_cluster,
                                tn_shap_values, tn_values,
                                fp_shap_values, fp_values,
                                fn_shap_values, fn_values, fn_cluster,
                                gmm_to_ad_subtype_mapping, plots_dir):
    """Generate detailed SHAP plots for each confusion matrix quadrant."""

    # True Positive plots
    shap.plots.violin(
        tp_shap_values,
        features=(tp_values - scaled_test_data.min()) / (scaled_test_data.max() - scaled_test_data.min()),
        max_display=10,
        feature_names=train_features.columns,
        show=False
    )
    plt.title("True Positive")
    plt.xlim(-4, 4)
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "violin", "violin_tp.png"), bbox_inches='tight')
    plt.close()

    shap.decision_plot(
        expected_value,
        tp_shap_values,
        train_features.columns,
        link="logit",
        highlight=[index for index, value in enumerate(tp_cluster) if value in ["Atypical AD"]],
        show=False
    )
    plt.title("True Positive")
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "decision", "decision_tp.png"), bbox_inches='tight')
    plt.close()

    # True Negative plots
    shap.plots.violin(
        tn_shap_values,
        features=(tn_values - scaled_test_data.min()) / (scaled_test_data.max() - scaled_test_data.min()),
        max_display=10,
        feature_names=train_features.columns,
        show=False
    )
    plt.title("True Negative")
    plt.xlim(-4, 4)
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "violin", "violin_tn.png"), bbox_inches='tight')
    plt.close()

    shap.decision_plot(
        expected_value,
        tn_shap_values,
        train_features.columns,
        link="logit",
        show=False
    )
    plt.title("True Negative")
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "decision", "decision_tn.png"), bbox_inches='tight')
    plt.close()

    # False Positive plots
    shap.plots.violin(
        fp_shap_values,
        features=(fp_values - scaled_test_data.min()) / (scaled_test_data.max() - scaled_test_data.min()),
        max_display=10,
        feature_names=train_features.columns,
        show=False
    )
    plt.title("False Positive")
    plt.xlim(-4, 4)
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "violin", "violin_fp.png"), bbox_inches='tight')
    plt.close()

    shap.decision_plot(
        expected_value,
        fp_shap_values,
        train_features.columns,
        link="logit",
        show=False
    )
    plt.title("False Positive")
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "decision", "decision_fp.png"), bbox_inches='tight')
    plt.close()

    # False Negative plots
    shap.plots.violin(
        fn_shap_values,
        features=(fn_values - scaled_test_data.min()) / (scaled_test_data.max() - scaled_test_data.min()),
        max_display=10,
        feature_names=train_features.columns,
        show=False
    )
    plt.title("False Negative")
    plt.xlim(-4, 4)
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "violin", "violin_fn.png"), bbox_inches='tight')
    plt.close()

    # FN cluster frequency
    fn_cluster_labels = pd.Series([gmm_to_ad_subtype_mapping.get(item, item) for item in fn_cluster])

    plt.figure(figsize=(10, 8))
    plt.pie(
        fn_cluster_labels.value_counts(normalize=True),
        labels=fn_cluster_labels.value_counts(normalize=True).index,
        colors=["C1", 'C0'],
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.85
    )
    plt.title('Relative Frequencies of Clusters in False Negative', fontsize=16)
    plt.axis('equal')
    plt.savefig(os.path.join(plots_dir, "clusters", "cluster_freq_fn.png"), bbox_inches="tight")
    plt.close()

    highlight_idx = [index for index, value in enumerate(fn_cluster) if value in ["Atypical AD"]]

    shap.decision_plot(
        expected_value,
        fn_shap_values,
        train_features.columns,
        link="logit",
        highlight=highlight_idx,
        show=False
    )
    plt.title("False Negative")
    plt.savefig(os.path.join(plots_dir, "local", "SHAP", "decision", "decision_fn.png"), bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    """
    Example usage when running as a standalone script.
    """
    from utils import read_subject_ids, load_data

    # Configuration
    DATA_DIR = '../data/SaVAD_data/bound_with-mci-qc'
    DATASET_PATH = os.path.join(DATA_DIR, 'dataset.csv')
    SPLIT_NAME = '366'
    TRAIN_SUBJECTS_FILE = os.path.join(DATA_DIR, f'{SPLIT_NAME}_train_subjects_adni.txt')

    # Load data
    train_subject_ids = read_subject_ids(TRAIN_SUBJECTS_FILE)
    train_features, train_labels, test_features, test_labels = load_data(
        train_subject_ids=train_subject_ids,
        dataset_path=DATASET_PATH,
    )

    # Run SHAP analysis
    results = perform_shap_analysis(
        train_features,
        train_labels,
        test_features,
        test_labels,
        verbose=True
    )

    print("\n" + "="*60)
    print("Results Summary:")
    print("="*60)
    print(f"\nBest Model: {results['best_model_info']['name']}")
    print(f"Test AUC: {results['best_model_info']['test_auc']:.4f}")
    print(f"Test Accuracy: {results['best_model_info']['test_accuracy']:.4f}")

    print("\nAll Models Performance:")
    for model in results['model_metrics']:
        print(f"  {model['model_name']}: AUC={model['test_auc']:.4f}, Acc={model['test_accuracy']:.4f}")
