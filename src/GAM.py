import pandas as pd
import os
from pygam import LogisticGAM, s

data_path = os.path.join("..", "data", "smci-pmci-data_two-seeds")

# Load the CSV files into dataframes
train_df = pd.read_csv(os.path.join(data_path, 'seed-366-ADNI-train_bound-qc.csv'))
test_df = pd.read_csv(os.path.join(data_path, 'seed-366-ADNI-test_bound-qc.csv'))

# Identify columns that end with 'z-score_scaled_gradient'
z_score_columns_train = [col for col in train_df.columns if col.endswith('z-score_scaled_gradient')]
z_score_columns_test = [col for col in test_df.columns if col.endswith('z-score_scaled_gradient')]

# Extract these columns from both dataframes
train_features = train_df[z_score_columns_train].to_numpy()
test_features = test_df[z_score_columns_test].to_numpy()

# Convert 'pMCI' to 1 and 'sMCI' to 0 in the 'diagnosis_group' column
train_df['diagnosis_group'] = train_df['diagnosis_group'].map({'pMCI': 1, 'sMCI': 0})
test_df['diagnosis_group'] = test_df['diagnosis_group'].map({'pMCI': 1, 'sMCI': 0})

# Extract the 'diagnosis_group' column from both dataframes
train_labels = train_df['diagnosis_group'].to_numpy()
test_labels = test_df['diagnosis_group'].to_numpy()

# Display the resulting features and labels
gam = LogisticGAM(s(0) + s(1) + s(2) + s(3) + s(4) + s(5) + s(6) + s(7) + s(8) + s(9)
                  + s(10) + s(11) + s(12) + s(13) + s(14) + s(15) + s(16) + s(17) + s(18) + s(19)
                  + s(20) + s(21) + s(22) + s(23) + s(24) + s(25) + s(26) + s(27) + s(28)).gridsearch(train_features, train_labels)

print(f'Train Accuracy: {gam.accuracy(train_features, train_labels)}')
print(f'Test Accuracy: {gam.accuracy(test_features, test_labels)}')
print(gam.summary())