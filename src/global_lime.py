"""
Global LIME Analysis Module

This module performs global LIME explanations for all trained models, including:
- Logistic Regression coefficients
- Tree-based model feature importance
- LIME explanations for a test instance
- Runtime and quality metrics
"""

import warnings
warnings.filterwarnings("ignore")

import os
import time
import numpy as np
import pandas as pd

from utils import (
    explain_test_instance,
    setup_plot
)
from plotting import (
    plot_logistic_regression_coefficients,
    plot_tree_model_feature_importance,
    plot_lime_explanations,
    plot_lime_runtime,
    plot_lime_quality_check
)


def perform_global_lime_analysis(
    trained_models,
    train_features,
    train_labels,
    test_features,
    test_labels,
    plots_dir='../plots',
    split_name=None,
    test_data_index=0,
    top_n=10,
    verbose=True
):
    """
    Perform global LIME analysis on all trained models.

    Parameters:
    -----------
    trained_models : list of dict
        List of trained model dictionaries (from train_model())
        Each must include 'name', 'model' with 'clf' and 'scaler'
    train_features : pd.DataFrame
        Training features
    train_labels : pd.Series
        Training labels (True=pMCI, False=sMCI)
    test_features : pd.DataFrame
        Test features
    test_labels : pd.Series
        Test labels (True=pMCI, False=sMCI)
    plots_dir : str
        Base directory to save plots
    split_name : str, optional
        Name of the split (used to create split-specific subfolders)
    test_data_index : int
        Index of test instance to explain with LIME
    top_n : int
        Number of top features to display
    verbose : bool
        Whether to print progress information

    Returns:
    --------
    dict : Dictionary containing:
        - 'lr_coefficients': Logistic regression coefficients (if available)
        - 'tree_feature_importance': Feature importance for tree models
        - 'lime_explanations': LIME explanations for all models
        - 'lime_metrics': Quality metrics for LIME explanations
        - 'runtime_metrics': Runtime information for each model
    """

    if verbose:
        print("="*60)
        print("Starting Global LIME Analysis")
        print("="*60)

    # Setup plotting
    setup_plot()

    # Create split-specific subdirectories if split_name is provided
    if split_name:
        plots_dir = os.path.join(plots_dir, f"split_{split_name}")
        if verbose:
            print(f"Saving plots to: {plots_dir}")

    # Create all necessary subdirectories
    os.makedirs(os.path.join(plots_dir, "global"), exist_ok=True)
    os.makedirs(os.path.join(plots_dir, "local", "lime"), exist_ok=True)

    # Initialize result storage
    results = {
        'lr_coefficients': None,
        'tree_feature_importance': [],
        'lime_explanations': [],
        'lime_metrics': [],
        'runtime_metrics': []
    }

    # 1. Logistic Regression Coefficients
    if verbose:
        print("\n1. Analyzing Logistic Regression coefficients...")

    lr_model = None
    for model in trained_models:
        if 'Logistic' in model['name']:
            lr_model = model
            break

    if lr_model:
        logistic_reg_coeff = lr_model["model"]["clf"].coef_[0]
        results['lr_coefficients'] = {
            'coefficients': logistic_reg_coeff,
            'feature_names': train_features.columns.tolist(),
            'model_name': lr_model['name']
        }

        plot_logistic_regression_coefficients(
            logistic_reg_coeff,
            train_features.columns,
            os.path.join(plots_dir, "global", "LR_Coefficients.pdf"),
            top_n=top_n
        )

        if verbose:
            print(f"  ✓ Plotted LR coefficients")
    else:
        if verbose:
            print("  ⚠ No Logistic Regression model found")

    # 2. Tree Model Feature Importance
    if verbose:
        print("\n2. Analyzing tree-based model feature importance...")

    tree_models = []
    for model in trained_models:
        if hasattr(model["model"]["clf"], "feature_importances_"):
            tree_models.append({
                "name": model["name"],
                "fi": model["model"]["clf"].feature_importances_
            })
            results['tree_feature_importance'].append({
                'model_name': model['name'],
                'feature_importance': model["model"]["clf"].feature_importances_,
                'feature_names': train_features.columns.tolist()
            })

    if tree_models:
        plot_tree_model_feature_importance(
            tree_models,
            train_features.columns,
            os.path.join(plots_dir, "global", "TreeModels_FeatureImportance.pdf"),
            top_n=top_n
        )

        if verbose:
            print(f"  ✓ Plotted feature importance for {len(tree_models)} tree models")
    else:
        if verbose:
            print("  ⚠ No tree-based models found")

    # 3. LIME Explanations for Test Instance
    if verbose:
        print(f"\n3. Generating LIME explanations for test instance {test_data_index}...")

    test_instance = test_features.iloc[test_data_index].values
    lime_data_explanations = []
    lime_explanation_time = []
    lime_metrics = []

    for i, model in enumerate(trained_models):
        if verbose:
            print(f"  Processing model {i+1}/{len(trained_models)}: {model['name']}")

        result = explain_test_instance(
            model,
            train_features,
            train_labels,
            test_instance,
            top_n
        )

        lime_data_explanations.append(result['importances'])
        lime_explanation_time.append({
            'time': result['time'],
            'model': model['name']
        })
        lime_metrics.append({
            **result['metrics'],
            'model': model['name']
        })

        # Store in results
        results['lime_explanations'].append({
            'model_name': model['name'],
            'importances': result['importances'],
            'time': result['time']
        })
        results['lime_metrics'].append({
            'model_name': model['name'],
            **result['metrics']
        })
        results['runtime_metrics'].append({
            'model_name': model['name'],
            'time': result['time']
        })

    if verbose:
        print(f"  ✓ Generated LIME explanations for {len(trained_models)} models")

    # 4. Plot LIME Explanations
    if verbose:
        print("\n4. Creating LIME visualization plots...")

    plot_lime_explanations(
        lime_data_explanations,
        trained_models,
        train_features.columns,
        os.path.join(plots_dir, "local", "lime", "LIME_results_example.pdf"),
        top_n=top_n
    )

    plot_lime_runtime(
        lime_explanation_time,
        os.path.join(plots_dir, "local", "lime", "LIME_runtime.pdf")
    )

    plot_lime_quality_check(
        lime_metrics,
        os.path.join(plots_dir, "local", "lime", "LIME_QC.pdf")
    )

    if verbose:
        print("  ✓ All LIME plots created")

    # Summary statistics
    if verbose:
        print("\n" + "="*60)
        print("Global LIME Analysis Complete")
        print("="*60)
        print(f"Models analyzed: {len(trained_models)}")
        if lime_explanation_time:
            avg_time = np.mean([m['time'] for m in lime_explanation_time])
            print(f"Average LIME explanation time: {avg_time:.3f}s")
        if lime_metrics:
            avg_r2 = np.mean([m['r2_score'] for m in lime_metrics])
            print(f"Average LIME R² score: {avg_r2:.4f}")

    return results


if __name__ == "__main__":
    """
    Example usage of global_lime.py as a standalone script.
    """
    import json
    from utils import read_subject_ids, load_data, train_model

    print("Running Global LIME Analysis Example")
    print("="*60)

    # Configuration
    DATA_DIR = '../data/SaVAD_data/bound_with-mci-qc'
    DATASET_PATH = os.path.join(DATA_DIR, 'dataset.csv')
    SPLIT_NAME = '103'
    TRAIN_SUBJECTS_FILE = os.path.join(DATA_DIR, f'{SPLIT_NAME}_train_subjects_adni.txt')

    # Load data
    print("\nLoading data...")
    train_subject_ids = read_subject_ids(TRAIN_SUBJECTS_FILE)
    train_features, train_labels, test_features, test_labels = load_data(
        train_subject_ids=train_subject_ids,
        dataset_path=DATASET_PATH,
    )

    print(f"Train: {len(train_features)} samples, Test: {len(test_features)} samples")

    # Load best parameters and train models
    print("\nTraining models...")
    with open('../models/best_model_params_all_seeds.json', 'r') as f:
        all_params = json.load(f)

    trained_models = []
    for model_name, param_info in all_params.items():
        model_details = train_model(
            model_name,
            param_info['best_params'],
            train_features,
            train_labels,
            test_features,
            test_labels
        )
        trained_models.append(model_details)

    print(f"Trained {len(trained_models)} models")

    # Perform global LIME analysis
    results = perform_global_lime_analysis(
        trained_models=trained_models,
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        test_labels=test_labels,
        plots_dir='../plots',
        split_name=SPLIT_NAME,
        test_data_index=0,
        top_n=10,
        verbose=True
    )

    print("\n✓ Global LIME analysis complete!")
    print(f"Results saved to: ../plots/split_{SPLIT_NAME}/")
