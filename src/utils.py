from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
import time
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np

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
def load_data(seed, filter, data_path):
    
    # Load the CSV files into dataframes
    train_df = pd.read_csv(os.path.join(data_path, f'seed-{seed}-ADNI-train_{filter}.csv'))
    test_df = pd.read_csv(os.path.join(data_path, f'seed-{seed}-ADNI-test_{filter}.csv'))
    subtypes = pd.read_csv( os.path.join("..", "data", 'subtypes.csv'))

    # Append subtypes to data 
    train_df['subtype'] = pd.merge(train_df, subtypes, on='UIID_out', how='left')['subtype']
    test_df['subtype'] = pd.merge(test_df, subtypes, on='UIID_out', how='left')['subtype']

    # Identify columns that end with 'z-score_scaled_gradient'
    z_score_columns_train = [col for col in train_df.columns if (col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out')) ]# and "right" not in col]
    z_score_columns_test = [col for col in test_df.columns if (col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out')) ] # and "right" not in col] 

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

# Function to train single model on Data
def train_model(model, train_features, train_labels, test_features, test_labels): 
    pipe = Pipeline([('scaler', RobustScaler()),('clf', model["clf"])])
    start_time = time.time()
    pipe.fit(train_features, train_labels)
    train_time = time.time() - start_time

    train_accuracy =  pipe.score(train_features, train_labels)
    test_accuracy = pipe.score(test_features, test_labels) 
    
    test_probabilities = pipe.predict_proba(test_features)[:, 1]
    test_auc = roc_auc_score(test_labels, test_probabilities)
    
    train_probabilities = pipe.predict_proba(train_features)[:, 1]
    train_auc = roc_auc_score(train_labels, train_probabilities)

    model_details = {"name": model["name"], 
                     "train_accuracy":train_accuracy, 
                     "test_accuracy":test_accuracy, 
                     "test_auc": test_auc, 
                     "train_auc": train_auc, 
                     "train_time": train_time, 
                     "model": pipe}
    return model_details


def get_scaled_medians(data_scaled, clusters):
    cluster_medians = []
    for i in range(len(np.unique(clusters))):
        cluster_points = data_scaled[clusters == i]
        median = np.median(cluster_points, axis=0)
        cluster_medians.append(median)
    return cluster_medians


# Get Data, Shaps and Clusters for CM Quadrant
def get_cm_data(setting, scaled_data, shaps, prediction, labels, gmm, shap_idxs):
    # Get indices and feature values depending on setting
    idxs = (prediction == setting[0]) & (labels == setting[1]) 
    values = scaled_data[idxs]
        
    # Get corresponding shap values
    shaps = shaps[idxs]
    
    # get corresponding cluster to the shap values
    # cluster = pd.Series([gmm_to_ad_subtype_mapping.get(item, item) for item in gmm.predict(shaps[:, shap_idxs])])
    
    cluster = gmm.predict(shaps[:, shap_idxs])
    
    # Normalize values (for feature vs. shap plot)
    # values = (values - values.min()) / (values.max() - values.min())
    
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
