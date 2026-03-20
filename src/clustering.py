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

from sklearn.mixture import GaussianMixture

from utils import (
    get_cm_data,
    setup_plot
)
from plotting import (
    plot_bic_elbow,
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
    Perform GMM clustering on POSITIVE (pMCI) SHAP values only to identify subtypes.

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
        - 'best_score': Best BIC score (on positive training samples)
        - 'best_gmm': Best GMM model
        - 'best_n_clusters': Optimal number of clusters
        - 'clusters_train': Cluster assignments for positive training samples
        - 'clusters_test': Cluster assignments for positive test samples
        - 'bic_test': BIC score on positive test samples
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

    # ========================================
    # 1. CLUSTER ON POSITIVE TRAINING DATA ONLY
    # ========================================
    if verbose:
        print("\nClustering on positive (pMCI) training samples only...")
        print(f"Searching for optimal number of clusters using BIC...")

    # Filter for positive samples only
    shap_values_train_positive = shap_values_train[train_labels]

    if verbose:
        print(f"  Total training samples: {len(train_labels)}")
        print(f"  Positive training samples: {len(shap_values_train_positive)}")
        print(f"  Negative training samples: {len(train_labels) - len(shap_values_train_positive)}")

    best_score = np.inf  # BIC should be minimized
    best_gmm = None
    best_n_clusters = None
    bic_scores = []

    # Search for optimal number of clusters (2-6) using BIC
    for n_clusters in range(2, 7):
        gmm = GaussianMixture(n_components=n_clusters, random_state=42)
        gmm.fit(shap_values_train_positive)  # ONLY positive training data

        bic = gmm.bic(shap_values_train_positive)
        bic_scores.append(bic)

        # Track best configuration (lowest BIC)
        if bic < best_score:
            best_score = bic
            best_gmm = gmm
            best_n_clusters = n_clusters

    if verbose:
        print(f"\nBest clustering configuration:")
        print(f"  BIC Score: {best_score:.4f}")
        print(f"  Number of clusters: {best_n_clusters}")
        print(f"  Using all {shap_values_train.shape[1]} SHAP features")
        print(f"  Clustering based on {len(shap_values_train_positive)} positive samples")

    # Plot single BIC elbow curve
    plot_bic_elbow(
        bic_scores,
        os.path.join(plots_dir, "clusters", "bic_elbow.pdf")
    )

    if verbose:
        print(f"  ✓ BIC elbow plot saved")

    # ========================================
    # 2. ASSIGN CLUSTERS TO POSITIVE SAMPLES ONLY
    # ========================================
    # Predict clusters only for positive samples
    positive_train_clusters = best_gmm.predict(shap_values_train_positive)

    # Filter test data for positive samples
    shap_values_test_positive = shap_values_test[test_labels]
    positive_test_clusters = best_gmm.predict(shap_values_test_positive)

    # Relabel clusters so that cluster 0 is always the majority cluster
    cluster_counts = Counter(positive_train_clusters)
    sorted_clusters = sorted(cluster_counts.items(), key=lambda x: x[1], reverse=True)

    # Create relabeling mapping: most frequent -> 0, second most frequent -> 1, etc.
    relabel_mapping = {old_label: new_label for new_label, (old_label, _) in enumerate(sorted_clusters)}

    # Apply relabeling to positive clusters
    positive_train_clusters = np.array([relabel_mapping[c] for c in positive_train_clusters])
    positive_test_clusters = np.array([relabel_mapping[c] for c in positive_test_clusters])

    if verbose:
        print(f"\nCluster assignments for positive samples (relabeled by size):")
        for new_label in range(best_n_clusters):
            count = np.sum(positive_train_clusters == new_label)
            print(f"  Cluster {new_label}: {count} samples ({count/len(positive_train_clusters)*100:.1f}%)")

    # Create mapping with meaningful names for 2-cluster case
    if best_n_clusters == 2:
        gmm_to_subtype_mapping = {0: "Majority Cluster", 1: "Minority Cluster"}
    else:
        gmm_to_subtype_mapping = {i: f"Cluster {i}" for i in range(best_n_clusters)}

    # ========================================
    # 3. GENERATE FREQUENCY PLOTS FOR POSITIVE SAMPLES
    # ========================================
    shap_idx = np.arange(shap_values_train.shape[1])  # All SHAP features

    # POSITIVE samples only (since we clustered on positive samples)
    if verbose:
        print("\nGenerating frequency plots for positive samples...")

    # Confusion matrix pairs for positive samples: TP and FP
    confusion_matrix_pairs_positive = [((1, 1), 'TP'), ((1, 0), 'FP')]

    _create_frequency_plots(
        positive_train_clusters, positive_train_clusters,
        positive_test_clusters, positive_test_clusters,
        train_labels, test_labels,
        confusion_matrix_pairs_positive,
        scaled_train_data, scaled_test_data,
        shap_values_train, shap_values_test,
        train_predictions, test_predictions,
        best_gmm, gmm_to_subtype_mapping,
        shap_idx, plots_dir,
        sample_type='positive',
        label_name='Positive (pMCI)',
        relabel_mapping=relabel_mapping,
        verbose=verbose
    )

    # ========================================
    # 4. CALCULATE BIC SCORES FOR POSITIVE SAMPLES
    # ========================================
    # Calculate BIC for positive test samples
    if len(shap_values_test_positive) > best_n_clusters:
        bic_test_positive = best_gmm.bic(shap_values_test_positive)
    else:
        bic_test_positive = np.nan
        if verbose:
            print(f"\nWarning: Not enough positive test samples ({len(shap_values_test_positive)}) to calculate BIC")

    if verbose:
        print("\n" + "="*60)
        print("BIC Scores (Lower is Better)")
        print("="*60)
        print(f"Training positive samples: {best_score:.4f}")
        print(f"Test positive samples: {bic_test_positive:.4f}")
        print("\n" + "="*60)
        print("Clustering Analysis Complete (Positive Samples Only)")
        print("="*60)

    return {
        'best_score': best_score,
        'best_gmm': best_gmm,
        'best_n_clusters': best_n_clusters,
        'clusters_train': positive_train_clusters,
        'clusters_test': positive_test_clusters,
        'bic_test': bic_test_positive
    }


def _create_frequency_plots(
    clusters_train_all, sample_train_clusters,
    clusters_test_all, sample_test_clusters,
    train_labels, test_labels,
    confusion_matrix_pairs,
    scaled_train_data, scaled_test_data,
    shap_values_train, shap_values_test,
    train_predictions, test_predictions,
    best_gmm, gmm_to_subtype_mapping,
    shap_idx, plots_dir,
    sample_type, label_name, relabel_mapping, verbose
):
    """
    Create frequency plots for positive or negative samples.

    Parameters:
    -----------
    clusters_train_all : np.ndarray
        Cluster assignments for ALL training data
    sample_train_clusters : np.ndarray
        Cluster assignments for this sample type (positive or negative) in training
    clusters_test_all : np.ndarray
        Cluster assignments for ALL test data
    sample_test_clusters : np.ndarray
        Cluster assignments for this sample type in test
    confusion_matrix_pairs : list
        List of ((label, pred), name) tuples for CM quadrants
    ...other parameters as before...
    """

    # ===========================
    # Train Data Plots
    # ===========================
    # Get CM data for train
    cm_data_train = {}
    for cm_pair, cm_name in confusion_matrix_pairs:
        idxs, values, shaps, cluster = get_cm_data(
            cm_pair, scaled_train_data, shap_values_train,
            train_predictions, train_labels, best_gmm, shap_idx
        )
        # Apply relabeling to cluster predictions
        cluster_relabeled = np.array([relabel_mapping[c] for c in cluster])
        cm_data_train[cm_name] = {'cluster': cluster_relabeled, 'idxs': idxs}

    # Plot train cluster frequencies
    train_cluster_labels = pd.Series(
        [gmm_to_subtype_mapping.get(item, f"Cluster {item}") for item in sample_train_clusters]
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
        cm1_labels = pd.Series([gmm_to_subtype_mapping.get(item, f"Cluster {item}")
                                for item in cm1_cluster])
        cm2_labels = pd.Series([gmm_to_subtype_mapping.get(item, f"Cluster {item}")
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
    # Test Data Plots
    # ===========================
    # Get CM data for test
    cm_data_test = {}
    for cm_pair, cm_name in confusion_matrix_pairs:
        idxs, values, shaps, cluster = get_cm_data(
            cm_pair, scaled_test_data, shap_values_test,
            test_predictions, test_labels, best_gmm, shap_idx
        )
        # Apply relabeling to cluster predictions
        cluster_relabeled = np.array([relabel_mapping[c] for c in cluster])
        cm_data_test[cm_name] = {'cluster': cluster_relabeled, 'idxs': idxs}

    # Plot test cluster frequencies
    test_cluster_labels = pd.Series(
        [gmm_to_subtype_mapping.get(item, f"Cluster {item}") for item in sample_test_clusters]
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
        cm1_labels_test = pd.Series([gmm_to_subtype_mapping.get(item, f"Cluster {item}")
                                     for item in cm1_cluster_test])
        cm2_labels_test = pd.Series([gmm_to_subtype_mapping.get(item, f"Cluster {item}")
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
        print(f"  Train cluster distribution ({label_name}):")
        for cluster_id, count in Counter(sample_train_clusters).items():
            print(f"    Cluster {cluster_id}: {count} ({count/len(sample_train_clusters)*100:.1f}%)")

        print(f"  Test cluster distribution ({label_name}):")
        for cluster_id, count in Counter(sample_test_clusters).items():
            print(f"    Cluster {cluster_id}: {count} ({count/len(sample_test_clusters)*100:.1f}%)")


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
