import pandas as pd
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

data_path = os.path.join("..", "data", "smci-pmci-data_two-seeds")
results = []
importances = pd.read_csv(os.path.join("..", "results", "feature_importance.csv"))

for seed in ['366', '867']:
    for filter in ['unbound-qc', 'bound-no-qc', 'bound-qc']:
        # Load the CSV files into dataframes
        train_df = pd.read_csv(os.path.join(data_path, f'seed-{seed}-ADNI-train_{filter}.csv'))
        test_df = pd.read_csv(os.path.join(data_path, f'seed-{seed}-ADNI-test_{filter}.csv'))

        # Identify columns that end with 'z-score_scaled_gradient'
        z_score_columns_train = [col for col in train_df.columns if col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out')]
        z_score_columns_test = [col for col in test_df.columns if col.endswith('z-score_scaled_gradient') or col.endswith('z-score_out')] 

        # Extract these columns from both dataframes
        train_features = train_df[z_score_columns_train]
        test_features = test_df[z_score_columns_test]

        # Convert 'pMCI' to 1 and 'sMCI' to 0 in the 'diagnosis_group' column
        train_df['diagnosis_group'] = train_df['diagnosis_group'].map({'pMCI': 1, 'sMCI': 0})
        test_df['diagnosis_group'] = test_df['diagnosis_group'].map({'pMCI': 1, 'sMCI': 0})

        # Extract the 'diagnosis_group' column from both dataframes
        train_labels = train_df['diagnosis_group']
        test_labels = test_df['diagnosis_group']

        # Initialize the logistic regression model
        model = LogisticRegression(random_state=42)

        # Define the parameter grid to search over
        param_grid = {
            'C': [0.01, 0.1, 1, 10, 100],  # Inverse of regularization strength
            'solver': ['newton-cg', 'lbfgs', 'liblinear'],  # Algorithm to use in the optimization problem
            'penalty': ['l2'],  # Penalty norm (only 'l2' is supported for 'newton-cg', 'lbfgs', and 'sag')
            'max_iter': [500, 800, 1000],  # Maximum number of iterations for the solvers to converge
            'class_weight': [None, 'balanced']
        }

        # Initialize GridSearchCV with the model and parameter grid
        grid_search = GridSearchCV(estimator=model, param_grid=param_grid,
                                cv=5, n_jobs=-1, verbose=2, scoring='roc_auc')

        # Fit GridSearchCV to the training data
        grid_search.fit(train_features, train_labels)

        # Train the final model with the best parameters
        model = grid_search.best_estimator_

        #model.fit(train_features, train_labels)

        # Make predictions on the test set
        predictions = model.predict(test_features)

        # Evaluate the model
        accuracy = accuracy_score(test_labels, predictions)
        report = classification_report(test_labels, predictions)
        conf_matrix = confusion_matrix(test_labels, predictions)

        # Print the results
        print(f"Accuracy: {accuracy}")
        print(f"AUC: {roc_auc_score(test_labels, predictions)}")
        print("Classification Report:")
        print(report)
        print("Confusion Matrix:")
        print(conf_matrix)
        results.append(roc_auc_score(test_labels, predictions))
        importances[f'log_reg_{seed}-{filter}'] = [feature for feature, _ in sorted(zip(train_features, np.array(np.std(train_features, 0))*model.coef_[0]), 
                                                         key=lambda x: x[1], 
                                                         reverse=True)]

importances.to_csv(os.path.join("..", "results", "feature_importance.csv"), index = False)   
     
print(results)
print(grid_search.best_params_)
'''
for feature, importance in sorted(zip(train_features, np.array(np.std(train_features, 0))*model.coef_[0]), 
                                  key=lambda x: x[1], 
                                  reverse=True):
    print(feature, importance)
'''