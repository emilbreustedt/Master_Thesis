"""
Parameter Optimizer Module

Finds the best parameters for each seed and saves the parameters that perform best
on average across all seeds.
"""

from utils import *
import time
import json
import os
import sys
import glob
import pickle
from tqdm.auto import tqdm
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, make_scorer
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from scipy.stats import uniform, randint
import warnings
import numpy as np
import pandas as pd
from collections import Counter

# Suppress all warnings
warnings.filterwarnings("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'

from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# Define categorical and integer parameters for aggregation
CATEGORICAL_PARAMS = {
    'penalty', 'solver', 'criterion', 'kernel', 'activation',
    'learning_rate', 'class_weight', 'max_features', 'bootstrap',
    'hidden_layer_sizes', 'gamma'
}

INTEGER_PARAMS = {
    'n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf',
    'degree'
}


def get_model_configs():
    """
    Get optimized model configurations with parameter grids.

    Returns:
    --------
    list : List of model configuration dictionaries
    """
    model_configs = [
        {
            "name": "Naive Bayes",
            "clf": GaussianNB(),
            "params": {
                'clf__var_smoothing': [1e-12]
            },
            "search_type": "grid"
        },
        {
            "name": "Logistic Regression",
            "clf": LogisticRegression(max_iter=1000, random_state=42),
            "params": {
                'clf__C': np.logspace(-2, -0.75, 15),
                'clf__penalty': ['elasticnet', 'l2', 'l1'],
                'clf__solver': ['saga'],
                'clf__class_weight': ['balanced'],
                'clf__l1_ratio': [0.1, 0.3, 0.5, 0.7]
            },
            "search_type": "random",
            "n_iter": 40
        },
        {
            "name": "Decision Tree",
            "clf": DecisionTreeClassifier(random_state=42),
            "params": {
                'clf__max_depth': [3, 10, 15, 20],
                'clf__min_samples_split': [2, 20, 50],
                'clf__min_samples_leaf': [10, 20],
                'clf__max_features': [None],
                'clf__class_weight': ['balanced', None],
                'clf__criterion': ['gini', 'entropy']
            },
            "search_type": "random",
            "n_iter": 30
        },
        {
            "name": "Random Forest",
            "clf": RandomForestClassifier(random_state=42),
            "params": {
                'clf__n_estimators': [100, 150, 200],
                'clf__max_depth': [10, 15, 20],
                'clf__min_samples_split': [2, 10, 20],
                'clf__min_samples_leaf': [5, 10, 15],
                'clf__max_features': ['sqrt'],
                'clf__class_weight': [None],
                'clf__bootstrap': [True]
            },
            "search_type": "random",
            "n_iter": 40
        },
        {
            "name": "Gradient Boosting",
            "clf": GradientBoostingClassifier(random_state=42),
            "params": {
                'clf__n_estimators': [50, 100, 150],
                'clf__learning_rate': np.logspace(-2, -0.7, 15),
                'clf__max_depth': [3, 5, 7],
                'clf__min_samples_split': [10, 20, 50],
                'clf__min_samples_leaf': [5, 10, 20],
                'clf__subsample': [0.7, 0.8, 0.9],
                'clf__max_features': ['sqrt', None]
            },
            "search_type": "random",
            "n_iter": 50
        },
        {
            "name": "MLP Classifier",
            "clf": MLPClassifier(max_iter=1000, random_state=42, early_stopping=True),
            "params": {
                'clf__hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50)],
                'clf__activation': ['relu', 'tanh'],
                'clf__alpha': np.logspace(-5, 1, 15),
                'clf__learning_rate': ['constant', 'adaptive'],
                'clf__learning_rate_init': [0.001, 0.01, 0.1],
                'clf__solver': ['sgd', 'adam']
            },
            "search_type": "random",
            "n_iter": 40
        },
        {
            "name": "SVC",
            "clf": SVC(probability=True, random_state=42),
            "params": {
                'clf__C': np.logspace(-2, 3, 15),
                'clf__kernel': ['rbf', 'poly', 'sigmoid'],
                'clf__gamma': ['scale', 'auto'] + list(np.logspace(-4, 0, 8)),
                'clf__class_weight': ['balanced', None],
                'clf__degree': [2, 3, 4]
            },
            "search_type": "random",
            "n_iter": 40
        }
    ]

    return model_configs


def optimize_model_params(model_config, train_features, train_labels,
                         test_features, test_labels, cv=5, verbose=True):
    """
    Optimize hyperparameters using GridSearchCV or RandomizedSearchCV.

    Parameters:
    -----------
    model_config : dict
        Dictionary containing model name, classifier, params, and search type
    train_features : array-like
        Training features
    train_labels : array-like
        Training labels
    test_features : array-like
        Test features
    test_labels : array-like
        Test labels
    cv : int
        Number of cross-validation folds
    verbose : bool
        Whether to print detailed progress

    Returns:
    --------
    dict : Best parameters and performance metrics
    """
    if verbose:
        print(f"  Optimizing {model_config['name']}...", end=" ")

    # Create pipeline
    pipe = Pipeline([
        ('scaler', RobustScaler()),
        ('clf', model_config['clf'])
    ])

    # Define AUC scorer
    auc_scorer = make_scorer(roc_auc_score, response_method='predict_proba')

    # Choose search method
    if model_config['search_type'] == 'grid':
        search = GridSearchCV(
            pipe,
            model_config['params'],
            cv=cv,
            scoring=auc_scorer,
            n_jobs=-1,
            verbose=0,
            return_train_score=True
        )
    else:  # random search
        search = RandomizedSearchCV(
            pipe,
            model_config['params'],
            n_iter=model_config.get('n_iter', 50),
            cv=cv,
            scoring=auc_scorer,
            n_jobs=-1,
            verbose=0,
            random_state=42,
            return_train_score=True
        )

    # Perform hyperparameter search
    start_time = time.time()
    search.fit(train_features, train_labels)
    train_time = time.time() - start_time

    # Get best model based on median CV score instead of mean
    cv_results = pd.DataFrame(search.cv_results_)

    # Calculate median test score for each parameter combination
    test_score_cols = [col for col in cv_results.columns if col.startswith('split') and col.endswith('_test_score')]
    cv_results['median_test_score'] = cv_results[test_score_cols].median(axis=1)

    # Select best parameters based on median
    best_idx = cv_results['median_test_score'].idxmax()
    best_params = cv_results.loc[best_idx, 'params']
    best_cv_median = cv_results.loc[best_idx, 'median_test_score']

    # Retrain with best parameters
    pipe.set_params(**best_params)
    pipe.fit(train_features, train_labels)
    best_pipe = pipe

    # Calculate metrics
    test_probabilities = best_pipe.predict_proba(test_features)[:, 1]
    test_auc = roc_auc_score(test_labels, test_probabilities)

    train_probabilities = best_pipe.predict_proba(train_features)[:, 1]
    train_auc = roc_auc_score(train_labels, train_probabilities)

    # Extract best parameters and remove 'clf__' prefix
    best_params_clean = {
        k.replace('clf__', ''): v
        for k, v in best_params.items()
    }

    if verbose:
        print(f"CV AUC (median): {best_cv_median:.4f}, Test AUC: {test_auc:.4f} ({train_time:.1f}s)")

    return {
        "best_params": best_params_clean,
        "cv_auc": best_cv_median,
        "test_auc": test_auc,
        "train_auc": train_auc,
        "train_time": train_time
    }


def convert_to_json_serializable(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    return obj


def save_best_params(all_results, model_configs, iteration_name, output_file='best_model_params_all_seeds.json'):
    """
    Save the aggregated parameters across all seeds, including custom parameters.

    For numerical parameters: calculates median across all splits and rounds if integer-type.
    For categorical parameters: uses majority voting (most common value).

    Parameters:
    -----------
    all_results : dict
        Dictionary with model names as keys and lists of results per seed as values
    model_configs : list
        List of model configuration dictionaries (to extract custom params)
    iteration_name : str
        Name of the iteration to organize parameters in subfolders
    output_file : str
        Output filename for saved parameters
    """
    output_dict = {}

    # Create a mapping from model name to its config
    config_map = {config['name']: config for config in model_configs}

    for model_name, results_list in all_results.items():
        # Calculate median metrics instead of mean
        median_cv_auc = np.median([r['cv_auc'] for r in results_list])
        median_test_auc = np.median([r['test_auc'] for r in results_list])
        std_cv_auc = np.std([r['cv_auc'] for r in results_list])
        std_test_auc = np.std([r['test_auc'] for r in results_list])

        # Collect all parameters across all splits
        param_values = {}
        for result in results_list:
            for param, value in result['best_params'].items():
                if param not in param_values:
                    param_values[param] = []
                param_values[param].append(value)

        # Aggregate each parameter using median or majority voting
        averaged_params = {}
        param_stats = {}  # Store statistics for transparency

        for param, values in param_values.items():
            if param in CATEGORICAL_PARAMS:
                # Categorical: use majority voting
                hashable_values = [str(v) if isinstance(v, (list, tuple)) else v for v in values]
                value_counts = Counter(hashable_values)
                most_common_str, count = value_counts.most_common(1)[0]

                # Convert back to original type if it was a list/tuple
                if param == 'hidden_layer_sizes':
                    for v in values:
                        if str(v) == most_common_str:
                            most_common_value = v
                            break
                else:
                    most_common_value = most_common_str

                averaged_params[param] = most_common_value

                # Store voting distribution
                param_stats[param] = {
                    'type': 'categorical',
                    'mode': str(most_common_value),
                    'distribution': {str(k): v for k, v in value_counts.items()},
                    'mode_frequency': count / len(values)
                }
            else:
                # Numerical: compute median instead of mean
                numeric_vals = [v for v in values if v is not None]

                if len(numeric_vals) == 0:
                    averaged_params[param] = None
                    param_stats[param] = {
                        'type': 'numerical',
                        'median': None,
                        'std': None,
                        'none_count': len(values)
                    }
                else:
                    try:
                        numeric_vals = [float(v) for v in numeric_vals]
                        median_val = np.median(numeric_vals)
                        std_val = np.std(numeric_vals)

                        # Round if integer parameter
                        if param in INTEGER_PARAMS:
                            median_val = int(round(median_val))

                        averaged_params[param] = median_val

                        # Store statistics
                        param_stats[param] = {
                            'type': 'numerical',
                            'median': float(median_val),
                            'std': float(std_val),
                            'min': float(min(numeric_vals)),
                            'max': float(max(numeric_vals))
                        }

                        if len(numeric_vals) < len(values):
                            param_stats[param]['none_count'] = len(values) - len(numeric_vals)
                    except (ValueError, TypeError):
                        # Values are not numeric, treat as categorical
                        hashable_values = [str(v) if isinstance(v, (list, tuple)) else v for v in values]
                        value_counts = Counter(hashable_values)
                        most_common_str, count = value_counts.most_common(1)[0]

                        averaged_params[param] = most_common_str

                        param_stats[param] = {
                            'type': 'categorical',
                            'mode': str(most_common_str),
                            'distribution': {str(k): v for k, v in value_counts.items()},
                            'mode_frequency': count / len(values)
                        }

        # Extract custom parameters from the classifier instance
        custom_params = {}
        if model_name in config_map:
            clf = config_map[model_name]['clf']
            clf_params = clf.get_params()

            # Extract relevant custom parameters
            param_keys_to_extract = ['max_iter', 'early_stopping', 'probability']
            for key in param_keys_to_extract:
                if key in clf_params:
                    custom_params[key] = clf_params[key]

            # Always add random_state = 42 for reproducibility
            if 'random_state' in clf_params:
                custom_params['random_state'] = 42

        output_dict[model_name] = {
            'best_params': averaged_params,
            'param_stats': param_stats,
            'custom_params': custom_params,
            'median_cv_auc': float(median_cv_auc),
            'median_test_auc': float(median_test_auc),
            'std_cv_auc': float(std_cv_auc),
            'std_test_auc': float(std_test_auc),
            'n_splits': len(results_list)
        }

    # Create iteration-specific directory
    iteration_dir = os.path.join('..', 'models', iteration_name)
    os.makedirs(iteration_dir, exist_ok=True)

    # Save to iteration-specific path
    output_path = os.path.join(iteration_dir, output_file)

    output_dict_serializable = convert_to_json_serializable(output_dict)

    with open(output_path, 'w') as f:
        json.dump(output_dict_serializable, f, indent=4)

    print(f"\n✓ Aggregated parameters (using median) saved to {output_path}")
    return output_dict


def run_parameter_optimization(iteration_name, data_dir, max_splits=None, gradients=False):
    """
    Run parameter optimization across all splits.

    Parameters:
    -----------
    iteration_name : str
        Name for this optimization iteration (e.g., "gradient", "no_gradient")
    data_dir : str
        Path to the data directory containing train subject files
    max_splits : int or None
        Maximum number of splits to process (None for all)
    gradients : bool
        Whether to use gradients for optimization

    Returns:
    --------
    dict : Dictionary containing all optimization results
    """
    print(f"\n{'='*80}")
    print("PARAMETER OPTIMIZATION")
    print(f"{'='*80}")
    print(f"Iteration: {iteration_name}")
    print(f"Data directory: {data_dir}")
    print(f"Use gradients: {gradients}")
    print(f"Max splits: {max_splits if max_splits else 'All'}")
    print(f"{'='*80}\n")

    # Get dataset path
    dataset_path = os.path.join(data_dir, 'dataset.csv')

    # Get all train subject files
    all_train_files = sorted(glob.glob(os.path.join(data_dir, '*_train_subjects_adni.txt')))

    # Select splits based on configuration
    if max_splits is not None and max_splits < len(all_train_files):
        import random
        train_files = random.sample(all_train_files, max_splits)
        train_files = sorted(train_files)
        print(f"Randomly selected {max_splits} splits out of {len(all_train_files)}")
    else:
        train_files = all_train_files
        print(f"Using all {len(train_files)} splits")

    # Get model configurations
    model_configs = get_model_configs()

    # Store results for all models across all splits
    all_results = {config['name']: [] for config in model_configs}

    print(f"\nRunning sequential optimization...")
    print("="*80)

    for idx, train_file in enumerate(tqdm(train_files, desc="Optimizing splits", unit="split"), 1):
        # Extract split name from filename
        basename = os.path.basename(train_file)
        split_name = basename.replace('_train_subjects_adni.txt', '')

        tqdm.write(f"\n[{idx}/{len(train_files)}] Processing split: {split_name}")
        tqdm.write("-"*80)

        # Read train subject IDs
        train_subject_ids = read_subject_ids(train_file)

        # Load data
        train_features, train_labels, test_features, test_labels = load_data(
            train_subject_ids=train_subject_ids,
            dataset_path=dataset_path,
            gradients=gradients
        )

        # Optimize each model
        for model_config in model_configs:
            result = optimize_model_params(
                model_config,
                train_features,
                train_labels,
                test_features,
                test_labels,
                cv=5,
                verbose=True
            )

            # Store result with split information
            result['split'] = split_name
            all_results[model_config['name']].append(result)

    print("\n" + "="*80)
    print(f"✓ Completed parameter optimization for {len(train_files)} splits")
    print("="*80)

    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY OF PARAMETER OPTIMIZATION ACROSS ALL SPLITS")
    print("="*80)
    print(f"{'Model':<25} {'Median CV AUC':<15} {'Median Test AUC':<15} {'Std CV AUC':<15} {'Std Test AUC':<15}")
    print("-"*80)

    summary_data = []
    for model_name, results_list in all_results.items():
        median_cv_auc = np.median([r['cv_auc'] for r in results_list])
        median_test_auc = np.median([r['test_auc'] for r in results_list])
        std_cv_auc = np.std([r['cv_auc'] for r in results_list])
        std_test_auc = np.std([r['test_auc'] for r in results_list])

        summary_data.append({
            'model': model_name,
            'median_cv_auc': median_cv_auc,
            'median_test_auc': median_test_auc,
            'std_cv_auc': std_cv_auc,
            'std_test_auc': std_test_auc
        })

    # Sort by median test AUC
    summary_data.sort(key=lambda x: x['median_test_auc'], reverse=True)

    for row in summary_data:
        print(f"{row['model']:<25} {row['median_cv_auc']:<15.4f} {row['median_test_auc']:<15.4f} "
              f"{row['std_cv_auc']:<15.4f} {row['std_test_auc']:<15.4f}")

    # Save the best parameters
    saved_params = save_best_params(all_results, model_configs, iteration_name)

    print("\n" + "="*80)
    print("Aggregated Parameters Across All Splits (Using Median):")
    print("="*80)
    for model_name, info in saved_params.items():
        print(f"\n{model_name}:")
        print(f"  Aggregated Parameters: {info['best_params']}")
        if info['custom_params']:
            print(f"  Custom Parameters: {info['custom_params']}")
        print(f"  Median CV AUC: {info['median_cv_auc']:.4f} ± {info['std_cv_auc']:.4f}")
        print(f"  Median Test AUC: {info['median_test_auc']:.4f} ± {info['std_test_auc']:.4f}")

    print("\n✓ Parameter optimization complete!")

    # Save detailed results
    iteration_dir = os.path.join('..', 'models', iteration_name)
    detailed_results_path = os.path.join(iteration_dir, 'detailed_optimization_results.json')

    detailed_results_serializable = convert_to_json_serializable(all_results)

    with open(detailed_results_path, 'w') as f:
        json.dump(detailed_results_serializable, f, indent=4)

    print(f"✓ Detailed results saved to {detailed_results_path}")

    return {
        'all_results': all_results,
        'summary_data': summary_data,
        'saved_params': saved_params
    }
