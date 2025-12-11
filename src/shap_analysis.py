"""
SHAP Analysis Module

This module performs SHAP analysis on trained models, including:
- Computing SHAP values for train and test sets
- SHAP-based voting predictions
- Generating and saving various plots
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import shap
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import RobustScaler

from utils import (
    get_shaps,
    setup_plot
)
from plotting import (
    plot_confusion_matrix,
    plot_confusion_matrices_comparison,
    plot_voting_performance,
    plot_shap_violin,
    plot_shap_decision,
    plot_comparison_scatter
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
        - 'scaled_train_data': Scaled training data (for reuse)
        - 'scaled_test_data': Scaled test data (for reuse)
        - 'train_predictions': Model predictions on training set
        - 'test_predictions': Model predictions on test set
        - 'post_classification': Results from SHAP-based post-classification (TP vs FP, TN vs FN)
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

    # Use the provided best model
    current_model = best_model
    clf = current_model["model"]["clf"]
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

    # Get probability predictions for positive class (class 1)
    train_probabilities = clf.predict_proba(scaled_train_data)[:, 1]
    test_probabilities = clf.predict_proba(scaled_test_data)[:, 1]

    # Compute SHAP values
    if verbose:
        print("\nComputing SHAP values...")
    shap_values_train, shap_values_test, expected_value = get_shaps(
        current_model,
        scaled_train_data,
        scaled_test_data
    )

    # Generate confusion matrix plot
    cm = confusion_matrix(test_labels, test_predictions)
    plot_confusion_matrix(
        cm,
        'Confusion Matrix',
        os.path.join(plots_dir, "performance", "CM_Gradient_Boost.pdf")
    )

    # Generate violin plot for test data
    if verbose:
        print(f"\nModel mean prediction for training data: {clf.predict_proba(scaled_train_data).mean(axis=0)}")
        print(f"Model mean prediction for test data: {clf.predict_proba(scaled_test_data).mean(axis=0)}")

    plot_shap_violin(
        shap_values_test,
        scaled_test_data,
        feature_names,
        "SHAP Violin Plot - Test Data",
        os.path.join(plots_dir, "local", "SHAP", "violin", "violin.pdf")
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
        os.path.join(plots_dir, "performance", "CMs_Voting.pdf")
    )

    # Plot voting performance
    plot_voting_performance(
        thetas,
        accs,
        aucs,
        os.path.join(plots_dir, "performance", "Voting_Performance.pdf")
    )

    # Generate SHAP detail plots for confusion matrix quadrants
    _generate_shap_detail_plots(
        expected_value, scaled_test_data, shap_values_test,
        test_predictions, test_labels, feature_names, plots_dir
    )

    # Perform post-classification on SHAP values
    if verbose:
        print("\nPerforming post-classification on SHAP values...")

    post_classification_results = _perform_shap_post_classification(
        shap_values_test, test_predictions, test_labels, verbose=verbose
    )

    # Generate comparison scatter plots for train and test sets
    if verbose:
        print("\nGenerating comparison scatter plots...")

    # Train comparison: Positive vs Negative samples
    train_positive_mask = train_labels == 1
    train_negative_mask = train_labels == 0

    plot_comparison_scatter(
        values1=scaled_train_data[train_positive_mask],
        values2=scaled_train_data[train_negative_mask],
        shap_values1=shap_values_train[train_positive_mask],
        shap_values2=shap_values_train[train_negative_mask],
        feature_names=feature_names,
        labels=['Positive (pMCI)', 'Negative (sMCI)'],
        colors=['#d62728', '#1f77b4'],  # Red for positive, blue for negative
        title='Train Set: Feature Values vs SHAP Values (Top 2 Features)',
        save_path=os.path.join(plots_dir, "local", "SHAP", "comparison", "comparison_train.pdf")
    )

    # Test comparison: Positive vs Negative samples
    test_positive_mask = test_labels == 1
    test_negative_mask = test_labels == 0

    plot_comparison_scatter(
        values1=scaled_test_data[test_positive_mask],
        values2=scaled_test_data[test_negative_mask],
        shap_values1=shap_values_test[test_positive_mask],
        shap_values2=shap_values_test[test_negative_mask],
        feature_names=feature_names,
        labels=['Positive (pMCI)', 'Negative (sMCI)'],
        colors=['#d62728', '#1f77b4'],  # Red for positive, blue for negative
        title='Test Set: Feature Values vs SHAP Values (Top 2 Features)',
        save_path=os.path.join(plots_dir, "local", "SHAP", "comparison", "comparison_test.pdf")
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
        'feature_names': current_model.get('feature_names', []),
        'shap_values_train': shap_values_train,
        'shap_values_test': shap_values_test,
        'scaled_train_data': scaled_train_data,
        'scaled_test_data': scaled_test_data,
        'train_predictions': train_predictions,
        'test_predictions': test_predictions,
        'train_probabilities': train_probabilities,
        'test_probabilities': test_probabilities,
        'train_labels': train_labels,
        'test_labels': test_labels,
        'post_classification': post_classification_results
    }


def _generate_shap_detail_plots(expected_value, scaled_test_data, shap_values_test,
                                test_predictions, test_labels, feature_names, plots_dir):
    """Generate detailed SHAP plots for each confusion matrix quadrant."""

    # Minimum samples required for violin plot (needs at least 2 for meaningful distribution)
    MIN_SAMPLES_FOR_VIOLIN = 2

    # Get indices for each confusion matrix quadrant
    tp_mask = (test_predictions == 1) & (test_labels == 1)
    tn_mask = (test_predictions == 0) & (test_labels == 0)
    fp_mask = (test_predictions == 1) & (test_labels == 0)
    fn_mask = (test_predictions == 0) & (test_labels == 1)

    # Extract data for each quadrant
    tp_shap_values = shap_values_test[tp_mask]
    tn_shap_values = shap_values_test[tn_mask]
    fp_shap_values = shap_values_test[fp_mask]
    fn_shap_values = shap_values_test[fn_mask]

    tp_values = scaled_test_data[tp_mask]
    tn_values = scaled_test_data[tn_mask]
    fp_values = scaled_test_data[fp_mask]
    fn_values = scaled_test_data[fn_mask]

    # True Positive plots
    if len(tp_shap_values) >= MIN_SAMPLES_FOR_VIOLIN:
        plot_shap_violin(
            tp_shap_values, tp_values, feature_names,
            "True Positive",
            os.path.join(plots_dir, "local", "SHAP", "violin", "violin_tp.pdf")
        )
    else:
        print(f"  ⚠ Skipping TP violin plot: insufficient samples ({len(tp_shap_values)} < {MIN_SAMPLES_FOR_VIOLIN})")

    if len(tp_shap_values) > 0:
        plot_shap_decision(
            expected_value, tp_shap_values, feature_names,
            "True Positive",
            os.path.join(plots_dir, "local", "SHAP", "decision", "decision_tp.pdf")
        )

    # True Negative plots
    if len(tn_shap_values) >= MIN_SAMPLES_FOR_VIOLIN:
        plot_shap_violin(
            tn_shap_values, tn_values, feature_names,
            "True Negative",
            os.path.join(plots_dir, "local", "SHAP", "violin", "violin_tn.pdf")
        )
    else:
        print(f"  ⚠ Skipping TN violin plot: insufficient samples ({len(tn_shap_values)} < {MIN_SAMPLES_FOR_VIOLIN})")

    if len(tn_shap_values) > 0:
        plot_shap_decision(
            expected_value, tn_shap_values, feature_names,
            "True Negative",
            os.path.join(plots_dir, "local", "SHAP", "decision", "decision_tn.pdf")
        )

    # False Positive plots
    if len(fp_shap_values) >= MIN_SAMPLES_FOR_VIOLIN:
        plot_shap_violin(
            fp_shap_values, fp_values, feature_names,
            "False Positive",
            os.path.join(plots_dir, "local", "SHAP", "violin", "violin_fp.pdf")
        )
    else:
        print(f"  ⚠ Skipping FP violin plot: insufficient samples ({len(fp_shap_values)} < {MIN_SAMPLES_FOR_VIOLIN})")

    if len(fp_shap_values) > 0:
        plot_shap_decision(
            expected_value, fp_shap_values, feature_names,
            "False Positive",
            os.path.join(plots_dir, "local", "SHAP", "decision", "decision_fp.pdf")
        )

    # False Negative plots
    if len(fn_shap_values) >= MIN_SAMPLES_FOR_VIOLIN:
        plot_shap_violin(
            fn_shap_values, fn_values, feature_names,
            "False Negative",
            os.path.join(plots_dir, "local", "SHAP", "violin", "violin_fn.pdf")
        )
    else:
        print(f"  ⚠ Skipping FN violin plot: insufficient samples ({len(fn_shap_values)} < {MIN_SAMPLES_FOR_VIOLIN})")

    if len(fn_shap_values) > 0:
        plot_shap_decision(
            expected_value, fn_shap_values, feature_names,
            "False Negative",
            os.path.join(plots_dir, "local", "SHAP", "decision", "decision_fn.pdf")
        )


def _perform_shap_post_classification(shap_values_test, test_predictions, test_labels, verbose=True):
    """
    Perform post-classification on SHAP values to distinguish between confusion matrix quadrants.

    This trains SVM classifiers on SHAP values to separate:
    1. True Positives (TP) vs False Positives (FP) - among positive predictions
    2. True Negatives (TN) vs False Negatives (FN) - among negative predictions

    Parameters:
    -----------
    shap_values_test : np.ndarray
        SHAP values for test set (n_samples x n_features)
    test_predictions : np.ndarray
        Model predictions on test set
    test_labels : pd.Series or np.ndarray
        True labels for test set
    verbose : bool
        Whether to print progress information

    Returns:
    --------
    dict : Dictionary containing:
        - 'tp_vs_fp': Results for TP vs FP classification
        - 'tn_vs_fn': Results for TN vs FN classification
    """

    # Get confusion matrix quadrant masks
    tp_mask = (test_predictions == 1) & (test_labels == 1)
    tn_mask = (test_predictions == 0) & (test_labels == 0)
    fp_mask = (test_predictions == 1) & (test_labels == 0)
    fn_mask = (test_predictions == 0) & (test_labels == 1)

    # Extract SHAP values for each quadrant
    tp_shap_values = shap_values_test[tp_mask]
    tn_shap_values = shap_values_test[tn_mask]
    fp_shap_values = shap_values_test[fp_mask]
    fn_shap_values = shap_values_test[fn_mask]

    results = {}

    # ============================================================================
    # Post-Classification 1: TP vs FP (among positive predictions)
    # ============================================================================
    MIN_SAMPLES_PER_CLASS = 2
    MIN_TOTAL_SAMPLES = 10

    # Single comprehensive check before attempting post-classification
    if (len(tp_shap_values) >= MIN_SAMPLES_PER_CLASS and
        len(fp_shap_values) >= MIN_SAMPLES_PER_CLASS and
        (len(tp_shap_values) + len(fp_shap_values)) >= MIN_TOTAL_SAMPLES):

        # Combine arrays and create labels (1 = TP, 0 = FP)
        X_positive = np.vstack([tp_shap_values, fp_shap_values])
        y_positive = np.concatenate([
            np.ones(tp_shap_values.shape[0]),
            np.zeros(fp_shap_values.shape[0])
        ])

        # Check if stratification is possible (each class needs at least 2 samples)
        class_counts = np.bincount(y_positive.astype(int))
        can_stratify = np.all(class_counts >= 2)

        # Split into train and test sets (80-20 split)
        X_train, X_test, y_train, y_test = train_test_split(
            X_positive, y_positive, test_size=0.2, random_state=42,
            stratify=y_positive if can_stratify else None
        )

        # Final validation: ensure both classes exist in training set
        if len(np.unique(y_train)) >= 2:
            # Scale SHAP values
            scaler_svm = RobustScaler()
            X_train_scaled = scaler_svm.fit_transform(X_train)
            X_test_scaled = scaler_svm.transform(X_test)

            # Train SVM classifier with linear kernel
            svm_model = SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42)
            svm_model.fit(X_train_scaled, y_train)

            # Make predictions
            y_pred = svm_model.predict(X_test_scaled)
            y_pred_proba = svm_model.predict_proba(X_test_scaled)[:, 1]

            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)

            # Calculate AUC (handle case where test set has only one class)
            if len(np.unique(y_test)) >= 2:
                auc = roc_auc_score(y_test, y_pred_proba)
            else:
                auc = None

            cm = confusion_matrix(y_test, y_pred)

            results['tp_vs_fp'] = {
                'accuracy': float(accuracy),
                'auc': float(auc) if auc is not None else None,
                'confusion_matrix': cm.tolist(),
                'n_samples_train': len(X_train),
                'n_samples_test': len(X_test),
                'n_tp': int(tp_shap_values.shape[0]),
                'n_fp': int(fp_shap_values.shape[0])
            }

            if verbose:
                auc_str = f"{auc:.4f}" if auc is not None else "N/A"
                print(f"\n  TP vs FP Classification:")
                print(f"    Accuracy: {accuracy:.4f}, AUC: {auc_str}")
                print(f"    Training samples: {len(X_train)} (TP: {int((y_train == 1).sum())}, FP: {int((y_train == 0).sum())})")
                print(f"    Test samples: {len(X_test)} (TP: {int((y_test == 1).sum())}, FP: {int((y_test == 0).sum())})")
        else:
            results['tp_vs_fp'] = {
                'error': 'Insufficient class diversity in training set after split',
                'n_tp': int(tp_shap_values.shape[0]),
                'n_fp': int(fp_shap_values.shape[0])
            }
            if verbose:
                print(f"\n  TP vs FP: Skipped (only one class in training set after split)")
    else:
        results['tp_vs_fp'] = {
            'error': 'Insufficient samples for classification',
            'n_tp': int(tp_shap_values.shape[0]) if len(tp_shap_values) > 0 else 0,
            'n_fp': int(fp_shap_values.shape[0]) if len(fp_shap_values) > 0 else 0
        }
        if verbose:
            print(f"\n  TP vs FP: Skipped (need at least {MIN_SAMPLES_PER_CLASS} per class and {MIN_TOTAL_SAMPLES} total, got TP={len(tp_shap_values)}, FP={len(fp_shap_values)})")

    # ============================================================================
    # Post-Classification 2: TN vs FN (among negative predictions)
    # ============================================================================
    # Single comprehensive check before attempting post-classification
    if (len(tn_shap_values) >= MIN_SAMPLES_PER_CLASS and
        len(fn_shap_values) >= MIN_SAMPLES_PER_CLASS and
        (len(tn_shap_values) + len(fn_shap_values)) >= MIN_TOTAL_SAMPLES):

        # Combine arrays and create labels (1 = TN, 0 = FN)
        X_negative = np.vstack([tn_shap_values, fn_shap_values])
        y_negative = np.concatenate([
            np.ones(tn_shap_values.shape[0]),
            np.zeros(fn_shap_values.shape[0])
        ])

        # Check if stratification is possible (each class needs at least 2 samples)
        class_counts = np.bincount(y_negative.astype(int))
        can_stratify = np.all(class_counts >= 2)

        # Split into train and test sets (80-20 split)
        X_train, X_test, y_train, y_test = train_test_split(
            X_negative, y_negative, test_size=0.2, random_state=42,
            stratify=y_negative if can_stratify else None
        )

        # Final validation: ensure both classes exist in training set
        if len(np.unique(y_train)) >= 2:
            # Scale SHAP values
            scaler_svm = RobustScaler()
            X_train_scaled = scaler_svm.fit_transform(X_train)
            X_test_scaled = scaler_svm.transform(X_test)

            # Train SVM classifier with linear kernel
            svm_model = SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42)
            svm_model.fit(X_train_scaled, y_train)

            # Make predictions
            y_pred = svm_model.predict(X_test_scaled)
            y_pred_proba = svm_model.predict_proba(X_test_scaled)[:, 1]

            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)

            # Calculate AUC (handle case where test set has only one class)
            if len(np.unique(y_test)) >= 2:
                auc = roc_auc_score(y_test, y_pred_proba)
            else:
                auc = None

            cm = confusion_matrix(y_test, y_pred)

            results['tn_vs_fn'] = {
                'accuracy': float(accuracy),
                'auc': float(auc) if auc is not None else None,
                'confusion_matrix': cm.tolist(),
                'n_samples_train': len(X_train),
                'n_samples_test': len(X_test),
                'n_tn': int(tn_shap_values.shape[0]),
                'n_fn': int(fn_shap_values.shape[0])
            }

            if verbose:
                auc_str = f"{auc:.4f}" if auc is not None else "N/A"
                print(f"\n  TN vs FN Classification:")
                print(f"    Accuracy: {accuracy:.4f}, AUC: {auc_str}")
                print(f"    Training samples: {len(X_train)} (TN: {int((y_train == 1).sum())}, FN: {int((y_train == 0).sum())})")
                print(f"    Test samples: {len(X_test)} (TN: {int((y_test == 1).sum())}, FN: {int((y_test == 0).sum())})")
        else:
            results['tn_vs_fn'] = {
                'error': 'Insufficient class diversity in training set after split',
                'n_tn': int(tn_shap_values.shape[0]),
                'n_fn': int(fn_shap_values.shape[0])
            }
            if verbose:
                print(f"\n  TN vs FN: Skipped (only one class in training set after split)")
    else:
        results['tn_vs_fn'] = {
            'error': 'Insufficient samples for classification',
            'n_tn': int(tn_shap_values.shape[0]) if len(tn_shap_values) > 0 else 0,
            'n_fn': int(fn_shap_values.shape[0]) if len(fn_shap_values) > 0 else 0
        }
        if verbose:
            print(f"\n  TN vs FN: Skipped (need at least {MIN_SAMPLES_PER_CLASS} per class and {MIN_TOTAL_SAMPLES} total, got TN={len(tn_shap_values)}, FN={len(fn_shap_values)})")

    return results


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
