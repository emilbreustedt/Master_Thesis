from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
import time
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
import pickle
import json
import shap
from lime.lime_tabular import LimeTabularExplainer

# Helping Functions

# Setting up the plot config
def setup_plot():
    sns.set(font_scale=1.4)
    plt.rcParams["axes.grid.axis"] = "y"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["legend.fontsize"] = 14
    plt.rc("grid", linestyle="dashed", color="lightgrey", linewidth=1)
    plt.rcParams["xtick.labelsize"] = 15
    plt.rcParams["ytick.labelsize"] = 15  


'''
Data and Models
'''

def read_subject_ids(txt_file):
    with open(txt_file, 'r') as f:
        # Read lines, strip whitespace, and filter out empty lines
        subject_ids = [line.strip() for line in f if line.strip()]
    return subject_ids

# Function to load the data into train and test sets
def load_data(train_subject_ids, dataset_path, gradients=True, adni=True):
    """
    Load and preprocess train and test data based on subject IDs.

    Parameters:
    -----------
    train_subject_ids : list
        List of subject IDs (PTID) for training set
    dataset_path : str
        Path to the dataset.csv file
    gradients : bool, default=True
        Whether to include gradient features (calculated from z-score_delta).
        If True: returns 58 features (29 baseline + 29 gradients)
        If False: returns 29 features (baseline only)
    adni : bool, default=True
        Whether to filter for ADNI source only

    Returns:
    --------
    train_features, train_labels, test_features, test_labels
    """

    # Load the full dataset
    df = pd.read_csv(dataset_path)

    if adni:
        df = df[df['source']=="ADNI"]

    # Split into train and test based on subject IDs
    train_df = df[df['PTID'].isin(train_subject_ids)]
    test_df = df[~df['PTID'].isin(train_subject_ids)]

    # Get all brain region features (29 regions)
    # These are all columns ending with 'z-score_out'
    baseline_cols = [col for col in df.columns if col.endswith('z-score_out')]

    # Extract the feature names (brain regions) by removing the suffix
    decline_features = [col.replace('_z-score_out', '') for col in baseline_cols]

    # Select baseline features for both train and test
    train_features = train_df[baseline_cols].copy()
    test_features = test_df[baseline_cols].copy()

    # If gradients are requested, calculate scaled gradients
    if gradients:
        # Calculate scaled gradients for train set
        for key in decline_features:
            delta_col = f'{key}_z-score_delta'
            gradient_col = f'{key}_scaled_gradient'

            train_features[gradient_col] = (
                train_df[delta_col] / train_df["days_since_baseline_delta"].apply(
                    lambda delta_t: (
                        .25 * np.tanh(delta_t - 1) + 1
                    ) if delta_t <= 1 else (
                        .25 * np.tanh(2 * (delta_t - 1)) + 1
                    )
                )
            )

        # Calculate scaled gradients for test set
        for key in decline_features:
            delta_col = f'{key}_z-score_delta'
            gradient_col = f'{key}_scaled_gradient'

            test_features[gradient_col] = (
                test_df[delta_col] / test_df["days_since_baseline_delta"].apply(
                    lambda delta_t: (
                        .25 * np.tanh(delta_t - 1) + 1
                    ) if delta_t <= 1 else (
                        .25 * np.tanh(2 * (delta_t - 1)) + 1
                    )
                )
            )

    # Clean up column names - remove suffixes and underscores
    train_features.columns = [
        col.replace("_z-score_out", "")
           .replace("_scaled_gradient", " gradient")
           .replace("_", " ")
           .strip()
        for col in train_features.columns
    ]
    test_features.columns = [
        col.replace("_z-score_out", "")
           .replace("_scaled_gradient", " gradient")
           .replace("_", " ")
           .strip()
        for col in test_features.columns
    ]

    # Convert labels: 'pMCI' -> True, 'sMCI' -> False
    train_labels = train_df['diagnosis_group'].map({'pMCI': True, 'sMCI': False})
    test_labels = test_df['diagnosis_group'].map({'pMCI': True, 'sMCI': False})

    return train_features, train_labels, test_features, test_labels


def train_model(model_name, params, train_features, train_labels, test_features, test_labels):
    """
    Train a model with given parameters and return model details with metrics.

    Parameters:
    -----------
    model_name : str
        Name of the model to train
    params : dict
        Model parameters. Can contain:
        - 'best_params': Optimized hyperparameters (without 'clf__' prefix)
        - 'custom_params': Custom parameters like max_iter, early_stopping, probability, random_state
        Or just a flat dict of parameters (for backward compatibility)
    train_features : pd.DataFrame
        Training features
    train_labels : pd.Series
        Training labels
    test_features : pd.DataFrame
        Test features
    test_labels : pd.Series
        Test labels

    Returns:
    --------
    dict : Model details including pipeline and metrics
    """
    # Map model names to classifier instances
    model_map = {
        "Naive Bayes": GaussianNB,
        "Logistic Regression": LogisticRegression,
        "Decision Tree": DecisionTreeClassifier,
        "Random Forest": RandomForestClassifier,
        "Gradient Boosting": GradientBoostingClassifier,
        "MLP Classifier": MLPClassifier,
        "SVC": SVC
    }

    if model_name not in model_map:
        raise ValueError(f"Unknown model name: {model_name}")

    # Create classifier with parameters
    clf_class = model_map[model_name]

    # Handle both old format (flat dict) and new format (with best_params and custom_params)
    if 'best_params' in params:
        # New format: extract optimized and custom parameters separately
        model_params = {**params['best_params']}
        if 'custom_params' in params and params['custom_params']:
            model_params.update(params['custom_params'])
    else:
        # Old format: use params as-is
        model_params = {**params}

        # Add default custom parameters for backward compatibility
        if model_name in ["Logistic Regression", "Decision Tree", "Random Forest",
                          "Gradient Boosting", "MLP Classifier", "SVC"]:
            if 'random_state' not in model_params:
                model_params['random_state'] = 42

        # Special handling for specific models
        if model_name == "MLP Classifier":
            if 'max_iter' not in model_params:
                model_params['max_iter'] = 1000
            if 'early_stopping' not in model_params:
                model_params['early_stopping'] = True
        elif model_name == "Logistic Regression":
            if 'max_iter' not in model_params:
                model_params['max_iter'] = 1000
        elif model_name == "SVC":
            if 'probability' not in model_params:
                model_params['probability'] = True

    clf = clf_class(**model_params)

    # Create pipeline with scaler and classifier
    pipe = Pipeline([
        ('scaler', RobustScaler()),
        ('clf', clf)
    ])

    # Train the model
    pipe.fit(train_features, train_labels)

    # Evaluate the model
    model_details = evaluate_model(pipe, model_name, train_features, train_labels,
                                   test_features, test_labels)

    return model_details


def load_trained_models(models_file, params_file):
    """
    Load all trained models and their parameters.
    """
    # Load the trained model pipelines
    with open(models_file, 'rb') as f:
        loaded_models = pickle.load(f)
    
    # Load the parameters and metrics
    with open(params_file, 'r') as f:
        params_info = json.load(f)
    
    print(f"Loaded {len(loaded_models)} trained models from {models_file}")
    print(f"Loaded parameters from {params_file}")
    
    return loaded_models, params_info

def evaluate_model(model_pipeline, model_name, train_features, train_labels,
                   test_features, test_labels):
    """
    Calculates metrics and probabilities for a model
    """
    # Calculate accuracies
    train_accuracy = model_pipeline.score(train_features, train_labels)
    test_accuracy = model_pipeline.score(test_features, test_labels)
    
    # Calculate AUC scores
    test_probabilities = model_pipeline.predict_proba(test_features)[:, 1]
    test_auc = roc_auc_score(test_labels, test_probabilities)
    
    train_probabilities = model_pipeline.predict_proba(train_features)[:, 1]
    train_auc = roc_auc_score(train_labels, train_probabilities)
    
    model_details = {
        "name": model_name,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "test_auc": test_auc,
        "train_auc": train_auc,
        "model": model_pipeline
    }
    
    return model_details

'''
Lime and Global
'''

def get_lime_explainer(model, data, labels):
    """Create LIME explainer with scaled training data."""
    cat_feat_ix = [i for i, c in enumerate(data.columns) 
                   if pd.api.types.is_categorical_dtype(data[c])]
    
    scaled_data = model["model"]["scaler"].transform(data)
    
    return LimeTabularExplainer(
        scaled_data,
        feature_names=list(data.columns),
        class_names=list(labels.unique()),
        categorical_features=cat_feat_ix,
        mode="classification",
    )

def explain_test_instance(model, train_features, train_labels, test_instance, num_features):
    """Generate LIME explanation for a single test instance."""
    start_time = time.time()
    
    # Create explainer and generate explanation
    explainer = get_lime_explainer(model, train_features, train_labels)
    scaler = model["model"]["scaler"]
    clf = model["model"]["clf"]
    
    scaled_instance = scaler.transform(test_instance.reshape(1, -1))[0]
    explanation = explainer.explain_instance(
        scaled_instance, 
        clf.predict_proba, 
        num_features=num_features
    )
    
    elapsed_time = time.time() - start_time
    
    # Extract and sort feature importances
    feature_importances = {
        train_features.columns[feat_idx]: importance 
        for feat_idx, importance in explanation.as_map()[1]
    }
    feature_importances = dict(sorted(
        feature_importances.items(), 
        key=lambda x: abs(x[1]), 
        reverse=True
    ))
    
    # Calculate prediction metrics
    actual_pred = clf.predict_proba(scaled_instance.reshape(1, -1))
    pred_diff = abs(actual_pred[0][1] - explanation.local_pred[0])
    
    return {
        'importances': feature_importances,
        'time': elapsed_time,
        'metrics': {
            'lime_class1': explanation.local_pred[0],
            'actual_class1': actual_pred[0][1],
            'class_diff': round(pred_diff, 3),
        }
    }

'''
Shapley-Values
'''

def get_shaps(current_model, scaled_train_data, scaled_test_data):
    model_name = current_model["name"]
    clf = current_model["model"]["clf"]
    
    # Try Tree-based explainer first (with probability output)
    try:
        explainer = shap.TreeExplainer(
            clf, 
            scaled_train_data, 
            model_output='probability'
        )
        print(f"TreeExplainer used for {model_name}")
        shap_values_train = explainer.shap_values(scaled_train_data)
        shap_values_test = explainer.shap_values(scaled_test_data)
        expected_value = explainer.expected_value
    
    except:
        # Use Permutation Explainer for all other models (naturally works with probabilities)
        print(f"Permutation Explainer used for {model_name}")
        explainer = shap.Explainer(clf.predict_proba, scaled_train_data)
        shap_values_train = explainer.shap_values(scaled_train_data)
        shap_values_test = explainer.shap_values(scaled_test_data)
        expected_value = getattr(explainer, 'expected_value', 
                                clf.predict_proba(scaled_train_data).mean(axis=0)[-1])
    
    # Handle multi-class output
    if isinstance(shap_values_train, list):
        shap_values_train = shap_values_train[-1]
        shap_values_test = shap_values_test[-1]
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[-1]
    elif isinstance(shap_values_train, np.ndarray) and len(shap_values_train.shape) > 2:
        shap_values_train = shap_values_train[:, :, -1]
        shap_values_test = shap_values_test[:, :, -1]
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[-1]
    
    # Ensure expected_value is scalar
    if isinstance(expected_value, np.ndarray):
        expected_value = expected_value.item() if expected_value.size == 1 else expected_value[-1]
    
    return shap_values_train, shap_values_test, expected_value

'''
Clusters
'''

def get_scaled_medians(data_scaled, clusters):
    """
    TODO
    """
    cluster_medians = []
    for i in range(len(np.unique(clusters))):
        cluster_points = data_scaled[clusters == i]
        median = np.median(cluster_points, axis=0)
        cluster_medians.append(median)
    return cluster_medians


# Get Data, Shaps and Clusters for CM Quadrant
def get_cm_data(setting, scaled_data, shaps, prediction, labels, gmm=None, shap_idxs=None):
    """
    Returns idx, values, shaps and cluster for a specific quadrant in the confusion matrix.
    Handles cases where no samples exist for a particular quadrant.
    """
    # Get indices and feature values depending on setting
    idxs = (prediction == setting[0]) & (labels == setting[1])

    values = scaled_data[idxs]

    # Get corresponding shap values
    shaps = shaps[idxs]

    # Get corresponding clusters
    # If no samples exist for this quadrant, return empty array
    if len(shaps) == 0 or gmm is None:
        cluster = np.array([], dtype=int)
    else:
        cluster = gmm.predict(shaps[:, shap_idxs])

    return idxs, values, shaps, cluster

# Custom Separation Score
def cluster_separation_score(tp_clusters, fp_clusters):
    """
    Score is highest when TP and FP are in opposite clusters.
    Returns value between 0 and 1, where 1 = perfect separation.
    Returns NaN if either cluster array is empty (cannot evaluate separation).
    """
    # Handle empty arrays - cannot evaluate separation without both groups
    if len(tp_clusters) == 0 or len(fp_clusters) == 0:
        return np.nan

    total_samples = len(tp_clusters) + len(fp_clusters)

    # Count distribution across clusters
    tp_in_cluster_0 = (tp_clusters == 0).sum()
    tp_in_cluster_1 = (tp_clusters == 1).sum()
    fp_in_cluster_0 = (fp_clusters == 0).sum()
    fp_in_cluster_1 = (fp_clusters == 1).sum()

    # Calculate separation for both possible alignments
    # Alignment 1: TP mainly in cluster 0, FP mainly in cluster 1
    separation_1 = (tp_in_cluster_0 + fp_in_cluster_1) / total_samples

    # Alignment 2: TP mainly in cluster 1, FP mainly in cluster 0
    separation_2 = (tp_in_cluster_1 + fp_in_cluster_0) / total_samples

    # Return the best separation
    return max(separation_1, separation_2)