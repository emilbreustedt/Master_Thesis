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
    get_shaps,
    get_cm_data,
    get_scaled_medians,
    setup_plot
)
from plotting import (
    plot_confusion_matrix,
    plot_confusion_matrices_comparison,
    plot_voting_performance,
    plot_shap_violin,
    plot_shap_decision,
    plot_comparison_scatter,
    plot_cluster_performance,
    plot_cluster_scatter,
    plot_cluster_frequency_pie,
    plot_nested_cluster_pie
)


def perform_shap_analysis(
    best_model,
    train_labels,
    test_labels,
    plots_dir='../plots',
    split_name=None,
    verbose=True,
    scaled_train_data=None,
    scaled_test_data=None
):
    """
    Perform SHAP analysis on the best trained model.

    Parameters:
    -----------
    best_model : dict
        Dictionary containing the best model details (from train_model())
        Must include 'name', 'model', 'test_auc', 'test_accuracy', 'feature_names'
    train_labels : pd.Series
        Training labels (True=pMCI, False=sMCI)
    test_labels : pd.Series
        Test labels (True=pMCI, False=sMCI)
    plots_dir : str
        Directory to save plots
    split_name : str, optional
        Name of the split (used to create split-specific subfolders)
    verbose : bool
        Whether to print progress information
    scaled_train_data : np.ndarray, required
        Pre-scaled training data.
    scaled_test_data : np.ndarray, required
        Pre-scaled test data.

    Returns:
    --------
    dict : Dictionary containing:
        - 'best_model_info': Dict with detailed info about the best model
        - 'shap_values_train': SHAP values for training set
        - 'shap_values_test': SHAP values for test set
        - 'best_gmm': Best GMM clustering model
        - 'best_shap_idxs': Indices of best SHAP features for clustering
        - 'scaled_train_data': Scaled training data (for reuse)
        - 'scaled_test_data': Scaled test data (for reuse)
        - 'train_predictions': Model predictions on training set
        - 'test_predictions': Model predictions on test set
    """

    if verbose:
        print("="*60)
        print("Starting SHAP Analysis")
        print("="*60)

    # Setup plotting
    setup_plot()

    # Create split-specific subdirectories if split_name is provided
    if split_name:
        plots_dir = os.path.join(plots_dir, f"split_{split_name}")
        if verbose:
            print(f"Saving plots to: {plots_dir}")

    # Create all necessary subdirectories
    os.makedirs(os.path.join(plots_dir, "performance"), exist_ok=True)
    os.makedirs(os.path.join(plots_dir, "local", "SHAP", "violin"), exist_ok=True)
    os.makedirs(os.path.join(plots_dir, "local", "SHAP", "decision"), exist_ok=True)
    os.makedirs(os.path.join(plots_dir, "local", "SHAP", "comparison"), exist_ok=True)
    os.makedirs(os.path.join(plots_dir, "clusters"), exist_ok=True)

    # Use the provided best model
    current_model = best_model
    clf = current_model["model"]["clf"]
    scaler = current_model["model"]["scaler"]
    feature_names = current_model.get('feature_names')

    if verbose:
        print(f"\nUsing best model: {current_model['name']}")
        print(f"  Test AUC: {current_model['test_auc']:.4f}")
        print(f"  Test Accuracy: {current_model['test_accuracy']:.4f}")

    # Validate that required scaled data is provided
    if scaled_train_data is None or scaled_test_data is None:
        raise ValueError("scaled_train_data and scaled_test_data must be provided to perform_shap_analysis()")

    # Make predictions
    train_predictions = clf.predict(scaled_train_data)
    test_predictions = clf.predict(scaled_test_data)

    # Compute SHAP values
    if verbose:
        print("\nComputing SHAP values...")
    shap_values_train, shap_values_test, expected_value, link = get_shaps(
        current_model,
        scaled_train_data,
        scaled_test_data
    )

    # Generate confusion matrix plot
    cm = confusion_matrix(test_labels, test_predictions)
    plot_confusion_matrix(
        cm,
        'Confusion Matrix',
        os.path.join(plots_dir, "performance", "CM_Gradient_Boost.png")
    )

    # Generate violin plot for test data
    expected_value = clf.predict_proba(scaled_test_data).mean(axis=0)[0]

    if verbose:
        print(f"\nModel mean prediction for training data: {clf.predict_proba(scaled_train_data).mean(axis=0)}")
        print(f"Model mean prediction for test data: {clf.predict_proba(scaled_test_data).mean(axis=0)}")

    plot_shap_violin(
        shap_values_test,
        scaled_test_data,
        feature_names,
        "SHAP Violin Plot - Test Data",
        os.path.join(plots_dir, "local", "SHAP", "violin", "violin.png")
    )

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
    plot_confusion_matrices_comparison(
        cm,
        cm_votes,
        os.path.join(plots_dir, "performance", "CMs_Voting.png")
    )

    # Plot voting performance
    plot_voting_performance(
        thetas,
        accs,
        aucs,
        os.path.join(plots_dir, "performance", "Voting_Performance.png")
    )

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
    plot_cluster_performance(
        score_total,
        min_n_shap,
        len(shap_values_train_positive[0]),
        os.path.join(plots_dir, "clusters", "cluster_performance.png")
    )

    best_shaps = [feature_names[idx] for idx in best_shap_idxs]

    if verbose:
        print(f"\nBest clustering configuration:")
        print(f"  Calinski-Harabasz Score: {best_score:.2f}")
        print(f"  Number of clusters: {best_n_clusters}")
        print(f"  Number of SHAP values: {best_n_shaps}")
        print(f"  Best features: {best_shaps}")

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
    cluster_medians = pd.DataFrame(cluster_medians, columns=[feature_names[idx] for idx in best_shap_idxs])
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
    plot_cluster_frequency_pie(
        cluster_labels,
        'Relative Frequencies of Clusters in Train',
        os.path.join(plots_dir, "clusters", "cluster_train_freq.png")
    )

    # Plot train clusters
    plot_cluster_scatter(
        shap_values_train_positive,
        clusters_train,
        best_shaps,
        gmm_to_ad_subtype_mapping,
        best_n_clusters,
        'SHAP GMM Clusters - Train',
        os.path.join(plots_dir, "clusters", "clusters_train.png")
    )

    # Test data clustering
    shap_values_test_positive = shap_values_test[test_labels]
    shap_values_test_positive = shap_values_test_positive[:, best_shap_idxs]
    clusters_test = best_gmm.predict(shap_values_test_positive)
    cluster_test_labels = pd.Series([gmm_to_ad_subtype_mapping.get(item, item) for item in clusters_test])

    # Plot test clusters
    plot_cluster_scatter(
        shap_values_test_positive,
        clusters_test,
        best_shaps,
        gmm_to_ad_subtype_mapping,
        best_n_clusters,
        'SHAP GMM Clusters - Test',
        os.path.join(plots_dir, "clusters", "clusters_test.png")
    )

    # Plot test cluster frequencies
    plot_cluster_frequency_pie(
        cluster_test_labels,
        'Relative Frequencies of Clusters in Test',
        os.path.join(plots_dir, "clusters", "cluster_test_freq.png")
    )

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

    plot_nested_cluster_pie(
        tp_cluster_labels,
        fp_cluster_labels,
        gmm_to_ad_subtype_mapping,
        os.path.join(plots_dir, "clusters", "nested_test_freq.png")
    )

    # Comparison plots
    _generate_comparison_plots(
        tp_values, fp_values, tp_shap_values, fp_shap_values,
        tn_values, fn_values, tn_shap_values, fn_shap_values,
        best_shap_idxs, best_shaps, plots_dir
    )

    # Generate individual SHAP plots for each CM quadrant
    _generate_shap_detail_plots(
        expected_value, link, scaled_test_data, feature_names,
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
        'best_n_clusters': best_n_clusters,
        'scaled_train_data': scaled_train_data,
        'scaled_test_data': scaled_test_data,
        'train_predictions': train_predictions,
        'test_predictions': test_predictions
    }


def _generate_comparison_plots(tp_values, fp_values, tp_shap_values, fp_shap_values,
                               tn_values, fn_values, tn_shap_values, fn_shap_values,
                               best_shap_idxs, best_shaps, plots_dir):
    """Generate comparison scatter plots for positive and negative samples."""

    # Positive samples comparison (test)
    plot_comparison_scatter(
        tp_values, fp_values,
        tp_shap_values, fp_shap_values,
        best_shap_idxs, best_shaps,
        ['True Positives', 'False Positives'],
        ['#44863E', '#DE6F7A'],
        'Comparison of Positive Samples in the Test Set',
        os.path.join(plots_dir, "local", "SHAP", "comparison", "comparison_positive_test.png")
    )

    # Negative samples comparison (test)
    plot_comparison_scatter(
        tn_values, fn_values,
        tn_shap_values, fn_shap_values,
        best_shap_idxs, best_shaps,
        ['True Negatives', 'False Negatives'],
        ['#44863E', '#DE6F7A'],
        'Comparison of Negative Samples in the Test Set',
        os.path.join(plots_dir, "local", "SHAP", "comparison", "comparison_negative_test.png")
    )


def _generate_shap_detail_plots(expected_value, link, scaled_test_data, feature_names,
                                tp_shap_values, tp_values, tp_cluster,
                                tn_shap_values, tn_values,
                                fp_shap_values, fp_values,
                                fn_shap_values, fn_values, fn_cluster,
                                gmm_to_ad_subtype_mapping, plots_dir):
    """Generate detailed SHAP plots for each confusion matrix quadrant."""

    # Normalize features for violin plots
    tp_features_norm = (tp_values - scaled_test_data.min()) / (scaled_test_data.max() - scaled_test_data.min())
    tn_features_norm = (tn_values - scaled_test_data.min()) / (scaled_test_data.max() - scaled_test_data.min())
    fp_features_norm = (fp_values - scaled_test_data.min()) / (scaled_test_data.max() - scaled_test_data.min())
    fn_features_norm = (fn_values - scaled_test_data.min()) / (scaled_test_data.max() - scaled_test_data.min())

    # True Positive plots
    plot_shap_violin(
        tp_shap_values, tp_features_norm, feature_names,
        "True Positive",
        os.path.join(plots_dir, "local", "SHAP", "violin", "violin_tp.png")
    )

    highlight_tp = [index for index, value in enumerate(tp_cluster) if value in ["Atypical AD"]]
    plot_shap_decision(
        expected_value, tp_shap_values, feature_names,
        "True Positive",
        os.path.join(plots_dir, "local", "SHAP", "decision", "decision_tp.png"),
        link=link, highlight=highlight_tp
    )

    # True Negative plots
    plot_shap_violin(
        tn_shap_values, tn_features_norm, feature_names,
        "True Negative",
        os.path.join(plots_dir, "local", "SHAP", "violin", "violin_tn.png")
    )

    plot_shap_decision(
        expected_value, tn_shap_values, feature_names,
        "True Negative",
        os.path.join(plots_dir, "local", "SHAP", "decision", "decision_tn.png"),
        link=link, xlim=(0, 1)
    )

    # False Positive plots
    plot_shap_violin(
        fp_shap_values, fp_features_norm, feature_names,
        "False Positive",
        os.path.join(plots_dir, "local", "SHAP", "violin", "violin_fp.png")
    )

    plot_shap_decision(
        expected_value, fp_shap_values, feature_names,
        "False Positive",
        os.path.join(plots_dir, "local", "SHAP", "decision", "decision_fp.png"),
        link=link, xlim=(0, 1)
    )

    # False Negative plots
    plot_shap_violin(
        fn_shap_values, fn_features_norm, feature_names,
        "False Negative",
        os.path.join(plots_dir, "local", "SHAP", "violin", "violin_fn.png")
    )

    # FN cluster frequency
    fn_cluster_labels = pd.Series([gmm_to_ad_subtype_mapping.get(item, item) for item in fn_cluster])
    plot_cluster_frequency_pie(
        fn_cluster_labels,
        'Relative Frequencies of Clusters in False Negative',
        os.path.join(plots_dir, "clusters", "cluster_freq_fn.png")
    )

    highlight_fn = [index for index, value in enumerate(fn_cluster) if value in ["Atypical AD"]]
    plot_shap_decision(
        expected_value, fn_shap_values, feature_names,
        "False Negative",
        os.path.join(plots_dir, "local", "SHAP", "decision", "decision_fn.png"),
        link=link, xlim=(0, 1), highlight=highlight_fn
    )


if __name__ == "__main__":
    """
    Example usage when running as a standalone script.
    """
    from utils import read_subject_ids, load_data, train_model
    import json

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

    # Load best parameters
    with open('../models/best_model_params_all_seeds.json', 'r') as f:
        all_params = json.load(f)

    # Train all models
    trained_models = []
    for model_name, param_info in all_params.items():
        print(f"Training {model_name}...")
        model_details = train_model(
            model_name,
            param_info['best_params'],
            train_features,
            train_labels,
            test_features,
            test_labels
        )
        trained_models.append(model_details)

    # Get best model
    best_model = max(trained_models, key=lambda x: x['test_auc'])

    print(f"\nBest Model: {best_model['name']}")
    print(f"Test AUC: {best_model['test_auc']:.4f}")
    print(f"Test Accuracy: {best_model['test_accuracy']:.4f}")

    # Add feature names to best_model
    best_model['feature_names'] = train_features.columns.tolist()

    # Scale data for SHAP analysis
    scaler = best_model["model"]["scaler"]
    scaled_train_data = scaler.transform(train_features)
    scaled_test_data = scaler.transform(test_features)

    # Run SHAP analysis
    results = perform_shap_analysis(
        best_model,
        train_labels,
        test_labels,
        verbose=True,
        scaled_train_data=scaled_train_data,
        scaled_test_data=scaled_test_data
    )

    print("\n" + "="*60)
    print("Results Summary:")
    print("="*60)
    print(f"\nBest Model: {results['best_model_info']['name']}")
    print(f"Test AUC: {results['best_model_info']['test_auc']:.4f}")
    print(f"Test Accuracy: {results['best_model_info']['test_accuracy']:.4f}")
