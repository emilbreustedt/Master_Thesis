from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
import time
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
import pickle
import json
import shap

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

# Function to load the data into train and test sets
def load_data(seed, filter, data_path, gradients = True, identifier = False):
    """
    TODO
    """
    # Load the CSV files into dataframes
    train_df = pd.read_csv(os.path.join(data_path, f'seed-{seed}-ADNI-train_{filter}.csv'))
    test_df = pd.read_csv(os.path.join(data_path, f'seed-{seed}-ADNI-test_{filter}.csv'))

    # Identify columns that end with 'z-score_scaled_gradient'
    if identifier:
        if gradients: 
            z_score_columns_train = [col for col in train_df.columns if (col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out') or col.endswith('UIID_out')) ]# and "right" not in col]
            z_score_columns_test = [col for col in test_df.columns if (col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out') or col.endswith('UIID_out')) ] # and "right" not in col] 
        else:
            z_score_columns_train = [col for col in train_df.columns if (col.endswith('z-score_out') or col.endswith('UIID_out'))] # and "right" not in col]
            z_score_columns_test = [col for col in test_df.columns if (col.endswith('z-score_out') or col.endswith('UIID_out'))] # and "right" not in col]    
    else:
        if gradients:
            z_score_columns_train = [col for col in train_df.columns if (col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out')) ]# and "right" not in col]
            z_score_columns_test = [col for col in test_df.columns if (col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out')) ] # and "right" not in col]
        else:    
            z_score_columns_train = [col for col in train_df.columns if col.endswith('z-score_out')] # and "right" not in col]
            z_score_columns_test = [col for col in test_df.columns if col.endswith('z-score_out')] # and "right" not in col]    
    
    # Extract these columns from both dataframes
    train_features = train_df[z_score_columns_train]
    test_features = test_df[z_score_columns_test]

    train_features.columns = [col.replace("z-score_out", "").replace("z-score_scaled_gradient", "gradient").replace("_", " ").strip() for col in train_features.columns]
    test_features.columns = [col.replace("z-score_out", "").replace("z-score_scaled_gradient", "gradient").replace("_", " ").strip() for col in test_features.columns]

    # Convert 'pMCI' to 1 and 'sMCI' to 0 in the 'diagnosis_group' column
    train_df['diagnosis_group'] = train_df['diagnosis_group'].map({'pMCI': True, 'sMCI': False})
    test_df['diagnosis_group'] = test_df['diagnosis_group'].map({'pMCI': True, 'sMCI': False})

    # Extract the 'diagnosis_group' column from both dataframes
    train_labels = train_df['diagnosis_group']
    test_labels = test_df['diagnosis_group']
    
    return train_features, train_labels, test_features, test_labels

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

def evaluate_loaded_model(model_pipeline, model_name, train_features, train_labels, 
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

def get_shaps(current_model, scaled_train_data, scaled_test_data):
    """
    Loads cached shap values if possible or calculates and saves them.
    """
    
    # Create shap directory if it doesn't exist
    shap_dir = os.path.join('..', 'shaps')
    os.makedirs(shap_dir, exist_ok=True)

    # Create filename based on model name
    shap_train_file = os.path.join(shap_dir, f'shap_values_train_{current_model['name']}')
    shap_test_file = os.path.join(shap_dir, f'shap_values_test_{current_model['name']}')

    # Check if SHAP values already exist
    if os.path.exists(shap_train_file) and os.path.exists(shap_test_file):
        print(f"Loading cached SHAP values for {current_model['name']}...")
        
        # Load SHAP values using pickle
        with open(shap_train_file, 'rb') as f:
            shap_values_train = pickle.load(f)
        
        with open(shap_test_file, 'rb') as f:
            shap_values_test = pickle.load(f)
        
        print(f"✓ Loaded SHAP values from cache")

    else:
        print(f"Calculating SHAP values for {current_model['name']}...")
        
        # Create explainer and get shap values 
        try:
            explainer = shap.Explainer(current_model["model"]["clf"])
            shap_values_train = explainer.shap_values(scaled_train_data)
            shap_values_test = explainer.shap_values(scaled_test_data)
        except: 
            explainer = shap.Explainer(current_model["model"]["clf"].predict_proba, scaled_train_data)
            shap_values_train = explainer.shap_values(scaled_train_data)[:,:,1]
            shap_values_test = explainer.shap_values(scaled_test_data)[:,:,1]
        
        # Save SHAP values using shap
        print(f"Saving SHAP values to cache...")
        with open(shap_train_file, 'wb') as f:
            pickle.dump(shap_values_train, f)
        
        with open(shap_test_file, 'wb') as f:
            pickle.dump(shap_values_test, f)
        
        print(f"SHAP values calculated and saved to {shap_dir}")
        
    return shap_values_train, shap_values_test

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
def get_cm_data(setting, scaled_data, shaps, prediction, labels, gmm, shap_idxs):
    """
    Returns idx, values, shaps and cluster for a specific quadrant in the confusion matrix.
    """
    # Get indices and feature values depending on setting
    idxs = (prediction == setting[0]) & (labels == setting[1]) 
    
    values = scaled_data[idxs]
        
    # Get corresponding shap values
    shaps = shaps[idxs]
    
    # Get corresponding clusters
    cluster = gmm.predict(shaps[:, shap_idxs])
    
    return idxs, values, shaps, cluster

# Custom Separation Score
def cluster_separation_score(tp_clusters, fp_clusters):
    """
    Score is highest when TP and FP are in opposite clusters.
    Returns value between 0 and 1, where 1 = perfect separation.
    """
    # Count distribution across clusters
    tp_in_cluster_0 = (tp_clusters == 0).sum()
    tp_in_cluster_1 = (tp_clusters == 1).sum()
    fp_in_cluster_0 = (fp_clusters == 0).sum()
    fp_in_cluster_1 = (fp_clusters == 1).sum()
    
    # Calculate separation for both possible alignments
    # Alignment 1: TP mainly in cluster 0, FP mainly in cluster 1
    separation_1 = (tp_in_cluster_0 + fp_in_cluster_1) / (len(tp_clusters) + len(fp_clusters))
    
    # Alignment 2: TP mainly in cluster 1, FP mainly in cluster 0
    separation_2 = (tp_in_cluster_1 + fp_in_cluster_0) / (len(tp_clusters) + len(fp_clusters))
    
    # Return the best separation
    return max(separation_1, separation_2)