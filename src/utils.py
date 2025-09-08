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

def get_scaled_medians(data_scaled, clusters):
    cluster_medians = []
    for i in range(len(np.unique(clusters))):
        cluster_points = data_scaled[clusters == i]
        median = np.median(cluster_points, axis=0)
        cluster_medians.append(median)
    return cluster_medians