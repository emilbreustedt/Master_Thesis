"""
Clustering Analysis Module

This module performs GMM clustering on SHAP values, including:
- Clustering positive and negative samples separately
- Computing cluster separation scores
- Generating and saving cluster performance and distribution plots
- Returning best scores for tracking across iterations
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from sklearn.metrics import calinski_harabasz_score
from sklearn.mixture import GaussianMixture

from utils import (
    get_cm_data,
    cluster_separation_score,
    setup_plot
)
from plotting import (
    plot_cluster_performance,
    plot_cluster_frequency_pie,
    plot_nested_confusion_pie
)


def perform_clustering(
    shap_values_train,
    shap_values_test,
    train_labels,
    test_labels,
    train_features,
    scaled_train_data,
    scaled_test_data,
    train_predictions,
    test_predictions,
    plots_dir='../plots',
    split_name=None,
    verbose=True
):
    """
    Perform GMM clustering on SHAP values for both positive and negative samples.

    Parameters:
    -----------
    shap_values_train : np.ndarray
        SHAP values for training set
    shap_values_test : np.ndarray
        SHAP values for test set
    train_labels : pd.Series
        Training labels (True=pMCI/positive, False=sMCI/negative)
    test_labels : pd.Series
        Test labels (True=pMCI/positive, False=sMCI/negative)
    train_features : pd.DataFrame
        Training feature names
    scaled_train_data : np.ndarray
        Scaled training data
    scaled_test_data : np.ndarray
        Scaled test data
    train_predictions : np.ndarray
        Model predictions on training set
    test_predictions : np.ndarray
        Model predictions on test set
    plots_dir : str
        Base directory to save plots
    split_name : str, optional
        Name of the split (used to create split-specific subfolders)
    verbose : bool
        Whether to print progress information

    Returns:
    --------
    dict : Dictionary containing:
        - 'best_score_positive': Best Calinski-Harabasz score for positive samples
        - 'best_score_negative': Best Calinski-Harabasz score for negative samples
        - 'positive_clustering': Dict with positive clustering details
        - 'negative_clustering': Dict with negative clustering details
    """

    if verbose:
        print("="*60)
        print("Starting Clustering Analysis")
        print("="*60)

    # Setup plotting
    setup_plot()

    # Create split-specific subdirectories if split_name is provided
    if split_name:
        plots_dir = os.path.join(plots_dir, f"split_{split_name}")
        if verbose:
            print(f"Saving plots to: {plots_dir}")

    # Create all necessary subdirectories
    os.makedirs(os.path.join(plots_dir, "clusters"), exist_ok=True)

    # ======================
    # POSITIVE CLUSTERING
    # ======================
    if verbose:
        print("\n" + "-"*60)
        print("Clustering Positive Samples (pMCI)")
        print("-"*60)

    positive_result = _perform_sample_clustering(
        shap_values_train,
        shap_values_test,
        train_labels,
        test_labels,
        train_features,
        scaled_train_data,
        scaled_test_data,
        train_predictions,
        test_predictions,
        sample_type='positive',
        plots_dir=plots_dir,
        verbose=verbose
    )

    # ======================
    # NEGATIVE CLUSTERING
    # ======================
    if verbose:
        print("\n" + "-"*60)
        print("Clustering Negative Samples (sMCI)")
        print("-"*60)

    negative_result = _perform_sample_clustering(
        shap_values_train,
        shap_values_test,
        train_labels,
        test_labels,
        train_features,
        scaled_train_data,
        scaled_test_data,
        train_predictions,
        test_predictions,
        sample_type='negative',
        plots_dir=plots_dir,
        verbose=verbose
    )

    if verbose:
        print("\n" + "="*60)
        print("Clustering Analysis Complete")
        print("="*60)

    return {
        'best_score_positive': positive_result['best_score'],
        'best_score_negative': negative_result['best_score'],
        'positive_clustering': positive_result,
        'negative_clustering': negative_result
    }


def _perform_sample_clustering(
    shap_values_train,
    shap_values_test,
    train_labels,
    test_labels,
    train_features,
    scaled_train_data,
    scaled_test_data,
    train_predictions,
    test_predictions,
    sample_type='positive',
    plots_dir='../plots',
    verbose=True
):
    """
    Perform clustering for a specific sample type (positive or negative).

    Parameters:
    -----------
    sample_type : str
        Either 'positive' or 'negative'

    Returns:
    --------
    dict : Clustering details including best_score, best_gmm, best_shap_idxs
    """

    # Select samples based on type
    if sample_type == 'positive':
        shap_data_train = shap_values_train[train_labels]
        label_name = "Positive"
        confusion_matrix_pairs = [((1, 1), 'TP'), ((1, 0), 'FP')]
    else:
        shap_data_train = shap_values_train[~train_labels]
        label_name = "Negative"
        confusion_matrix_pairs = [((0, 0), 'TN'), ((0, 1), 'FN')]

    best_score = -1
    best_gmm = None
    best_shap_idxs = None
    best_n_clusters = None
    best_n_shaps = None
    min_n_shap = 2
    n_clusters = 2

    # Pre-compute feature importance order
    shap_importance_order = np.argsort(np.abs(shap_data_train).mean(0))[::-1]

    # Search for optimal number of SHAP features
    scores = []

    if verbose:
        print(f"Searching for optimal clustering configuration...")

    for n_shaps in range(min_n_shap, len(shap_data_train[0])):
        shap_idx = shap_importance_order[:n_shaps]

        # Select top n_shaps
        temp_data = shap_data_train[:, shap_idx]

        # Fit GMM
        gmm = GaussianMixture(n_components=n_clusters, random_state=42)
        gmm.fit(temp_data)

        # Get cluster assignments for CM quadrants
        first_pair, first_name = confusion_matrix_pairs[0]
        second_pair, second_name = confusion_matrix_pairs[1]

        _, _, _, cluster1 = get_cm_data(
            first_pair, scaled_train_data, shap_values_train,
            train_predictions, train_labels, gmm, shap_idx
        )
        _, _, _, cluster2 = get_cm_data(
            second_pair, scaled_train_data, shap_values_train,
            train_predictions, train_labels, gmm, shap_idx
        )

        # Calculate separation score
        score = cluster_separation_score(cluster1, cluster2)
        scores.append(score)

        # Skip NaN scores (occur when one CM quadrant is empty)
        if not np.isnan(score) and score > best_score:
            best_score = score
            best_n_shaps = n_shaps
            best_gmm = gmm
            best_shap_idxs = shap_idx
            best_n_clusters = n_clusters

    # Safety check: if all scores are NaN (all configurations had empty CM quadrants)
    if best_gmm is None or np.isnan(best_score):
        if verbose:
            print(f"Warning: Could not find valid clustering configuration for {label_name}")
            print(f"  All configurations had empty confusion matrix quadrants")
        # Use first configuration as fallback
        best_n_shaps = min_n_shap
        best_shap_idxs = shap_importance_order[:best_n_shaps]
        best_gmm = GaussianMixture(n_components=n_clusters, random_state=42)
        best_gmm.fit(shap_data_train[:, best_shap_idxs])
        best_score = np.nan  # Mark as invalid

    # Plot cluster performance
    plot_cluster_performance(
        [scores],  # List of score lists for each n_clusters
        min_n_shap,
        len(shap_data_train[0]),
        os.path.join(plots_dir, "clusters", f"cluster_performance_{sample_type}.pdf")
    )

    best_shaps = train_features.columns[best_shap_idxs]

    if verbose:
        print(f"Best clustering configuration for {label_name}:")
        if np.isnan(best_score):
            print(f"  Separation Score: NaN (no valid configurations found)")
        else:
            print(f"  Separation Score: {best_score:.4f}")
        print(f"  Number of clusters: {best_n_clusters}")
        print(f"  Number of SHAP values: {best_n_shaps}")
        print(f"  Best features: {best_shaps.values}")

    # ===========================
    # Train Data Clustering
    # ===========================
    shap_data_train_sliced = shap_data_train[:, best_shap_idxs]
    clusters_train = best_gmm.predict(shap_data_train_sliced)

    # Get CM data for train
    cm_data_train = {}
    for cm_pair, cm_name in confusion_matrix_pairs:
        idxs, values, shaps, cluster = get_cm_data(
            cm_pair, scaled_train_data, shap_values_train,
            train_predictions, train_labels, best_gmm, best_shap_idxs
        )
        cm_data_train[cm_name] = {'cluster': cluster, 'idxs': idxs}

    # Plot train cluster frequencies
    gmm_to_subtype_mapping = {
        0: "'Easy to Diagnose'",
        1: "'Hard to Diagnose'"
    }

    train_cluster_labels = pd.Series(
        [gmm_to_subtype_mapping.get(item, item) for item in clusters_train]
    )

    plot_cluster_frequency_pie(
        train_cluster_labels,
        f'Relative Frequencies of Clusters in Train ({label_name})',
        os.path.join(plots_dir, "clusters", f"cluster_train_freq_{sample_type}.pdf")
    )

    # Plot nested CM pie chart for train (only if both CM groups have samples)
    cm1_name, cm2_name = [name for _, name in confusion_matrix_pairs]
    cm1_cluster = cm_data_train[cm1_name]['cluster']
    cm2_cluster = cm_data_train[cm2_name]['cluster']

    if len(cm1_cluster) > 0 and len(cm2_cluster) > 0:
        cm1_labels = pd.Series([gmm_to_subtype_mapping.get(item, item)
                                for item in cm1_cluster])
        cm2_labels = pd.Series([gmm_to_subtype_mapping.get(item, item)
                                for item in cm2_cluster])

        plot_nested_confusion_pie(
            cm1_labels,
            cm2_labels,
            title=f"Distribution of {cm1_name} and {cm2_name} by Cluster in Train ({label_name})",
            save_path=os.path.join(plots_dir, "clusters", f"nested_train_freq_{sample_type}.pdf"),
            group1_name=cm1_name,
            group2_name=cm2_name
        )
    elif verbose:
        print(f"  Skipped nested pie chart for train: {cm1_name} or {cm2_name} has no samples")

    # ===========================
    # Test Data Clustering
    # ===========================
    if sample_type == 'positive':
        shap_data_test = shap_values_test[test_labels]
    else:
        shap_data_test = shap_values_test[~test_labels]

    shap_data_test_sliced = shap_data_test[:, best_shap_idxs]
    clusters_test = best_gmm.predict(shap_data_test_sliced)

    # Get CM data for test
    cm_data_test = {}
    for cm_pair, cm_name in confusion_matrix_pairs:
        idxs, values, shaps, cluster = get_cm_data(
            cm_pair, scaled_test_data, shap_values_test,
            test_predictions, test_labels, best_gmm, best_shap_idxs
        )
        cm_data_test[cm_name] = {'cluster': cluster, 'idxs': idxs}

    # Plot test cluster frequencies
    test_cluster_labels = pd.Series(
        [gmm_to_subtype_mapping.get(item, item) for item in clusters_test]
    )

    plot_cluster_frequency_pie(
        test_cluster_labels,
        f'Relative Frequencies of Clusters in Test ({label_name})',
        os.path.join(plots_dir, "clusters", f"cluster_test_freq_{sample_type}.pdf")
    )

    # Plot nested CM pie chart for test (only if both CM groups have samples)
    cm1_cluster_test = cm_data_test[cm1_name]['cluster']
    cm2_cluster_test = cm_data_test[cm2_name]['cluster']

    if len(cm1_cluster_test) > 0 and len(cm2_cluster_test) > 0:
        cm1_labels_test = pd.Series([gmm_to_subtype_mapping.get(item, item)
                                     for item in cm1_cluster_test])
        cm2_labels_test = pd.Series([gmm_to_subtype_mapping.get(item, item)
                                     for item in cm2_cluster_test])

        plot_nested_confusion_pie(
            cm1_labels_test,
            cm2_labels_test,
            title=f"Distribution of {cm1_name} and {cm2_name} by Cluster in Test ({label_name})",
            save_path=os.path.join(plots_dir, "clusters", f"nested_test_freq_{sample_type}.pdf"),
            group1_name=cm1_name,
            group2_name=cm2_name
        )
    elif verbose:
        print(f"  Skipped nested pie chart for test: {cm1_name} or {cm2_name} has no samples")

    # Print cluster distributions
    if verbose:
        print(f"\nTrain cluster distribution ({label_name}):")
        for cluster_id, count in Counter(clusters_train).items():
            print(f"  Cluster {cluster_id}: {count} ({count/len(clusters_train)*100:.1f}%)")

        print(f"\nTest cluster distribution ({label_name}):")
        for cluster_id, count in Counter(clusters_test).items():
            print(f"  Cluster {cluster_id}: {count} ({count/len(clusters_test)*100:.1f}%)")

    return {
        'best_score': best_score,
        'best_gmm': best_gmm,
        'best_shap_idxs': best_shap_idxs,
        'best_n_clusters': best_n_clusters,
        'best_n_shaps': best_n_shaps,
        'best_shaps': best_shaps,
        'clusters_train': clusters_train,
        'clusters_test': clusters_test
    }


if __name__ == "__main__":
    """
    Example usage when running as a standalone script.
    """
    from utils import read_subject_ids, load_data, train_model
    from shap_analysis import perform_shap_analysis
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

    # Run SHAP analysis
    shap_result = perform_shap_analysis(
        best_model,
        train_features,
        train_labels,
        test_features,
        test_labels,
        verbose=True
    )

    # Get predictions
    scaler = best_model["model"]["scaler"]
    clf = best_model["model"]["clf"]
    scaled_train_data = scaler.transform(train_features)
    scaled_test_data = scaler.transform(test_features)
    train_predictions = clf.predict(scaled_train_data)
    test_predictions = clf.predict(scaled_test_data)

    # Run clustering analysis
    clustering_result = perform_clustering(
        shap_values_train=shap_result['shap_values_train'],
        shap_values_test=shap_result['shap_values_test'],
        train_labels=train_labels,
        test_labels=test_labels,
        train_features=train_features,
        scaled_train_data=scaled_train_data,
        scaled_test_data=scaled_test_data,
        train_predictions=train_predictions,
        test_predictions=test_predictions,
        plots_dir='../plots',
        split_name=SPLIT_NAME,
        verbose=True
    )

    print("\n" + "="*60)
    print("Results Summary:")
    print("="*60)
    print(f"Best Score (Positive): {clustering_result['best_score_positive']:.4f}")
    print(f"Best Score (Negative): {clustering_result['best_score_negative']:.4f}")
