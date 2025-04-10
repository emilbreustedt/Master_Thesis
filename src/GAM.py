import pandas as pd
import os
from pygam import LogisticGAM, s
from sklearn.metrics import roc_auc_score


data_path = os.path.join("..", "data", "smci-pmci-data_two-seeds")
results = []

for seed in ['366', '867']:
    for filter in ['unbound-qc', 'bound-no-qc', 'bound-qc']:
 
        # Load the CSV files into dataframes
        train_df = pd.read_csv(os.path.join(data_path, f'seed-{seed}-ADNI-train_{filter}.csv'))
        test_df = pd.read_csv(os.path.join(data_path, f'seed-{seed}-ADNI-test_{filter}.csv'))

        # Identify columns that end with 'z-score_scaled_gradient'
        z_score_columns_train = [col for col in train_df.columns if col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out')]
        z_score_columns_test = [col for col in test_df.columns if col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out')] 

        # Extract these columns from both dataframes
        train_features = train_df[z_score_columns_train].to_numpy()
        test_features = test_df[z_score_columns_test].to_numpy()

        # Convert 'pMCI' to 1 and 'sMCI' to 0 in the 'diagnosis_group' column
        train_df['diagnosis_group'] = train_df['diagnosis_group'].map({'pMCI': 1, 'sMCI': 0})
        test_df['diagnosis_group'] = test_df['diagnosis_group'].map({'pMCI': 1, 'sMCI': 0})

        # Extract the 'diagnosis_group' column from both dataframes
        train_labels = train_df['diagnosis_group']
        test_labels = test_df['diagnosis_group']

        # Display the resulting features and labels
        gam = LogisticGAM(
s(0) +
s(1) +
s(2) +
s(3) +
s(4) +
s(5) +
s(6) +
s(7) +
s(8) +
s(9) +
s(10) +
s(11) +
s(12) +
s(13) +
s(14) +
s(15) +
s(16) +
s(17) +
s(18) +
s(19) +
s(20) +
s(21) +
s(22) +
s(23) +
s(24) +
s(25) +
s(26) +
s(27) +
s(28) +
s(29) +
s(30) +
s(31) +
s(32) +
s(33) +
s(34) +
s(35) +
s(36) +
s(37) +
s(38) +
s(39) +
s(40) +
s(41) +
s(42) +
s(43) +
s(44) +
s(45) +
s(46) +
s(47) +
s(48) +
s(49) +
s(50) +
s(51) +
s(52) +
s(53) +
s(54) +
s(55) +
s(56) +
s(57)).gridsearch(train_features, train_labels)

        predictions = gam.predict(test_features)*1

        print(f'Train Accuracy: {gam.accuracy(train_features, train_labels)}')
        print(f'Test Accuracy: {gam.accuracy(test_features, test_labels)}')
        print(f"AUC: {roc_auc_score(test_labels, predictions)}")
        results.append(roc_auc_score(test_labels, predictions))
print(results)
        # print(gam.summary())