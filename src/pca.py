"""
PCA Analysis Module

This module performs PCA analysis on scaled data and compares it with SHAP values.
It creates visualizations showing the relationship between PCA loadings and Shapley importance.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from plotting import plot_pca_shap_comparison, plot_pca_loadings_comparison, plot_pca_shap_comparison_signed


def perform_pca_analysis(
    scaled_train_data,
    shap_values_test,
    feature_names,
    plots_dir='../plots',
    split_name=None,
    n_components=6,
    n_top_features=10,
    verbose=True
):
    """
    Perform PCA analysis on scaled data and compare with SHAP values.

    Parameters:
    -----------
    scaled_train_data : np.ndarray
        Scaled training data
    shap_values_test : np.ndarray
        SHAP values for test set
    feature_names : list or pd.Index
        Names of features
    plots_dir : str
        Base directory to save plots
    split_name : str, optional
        Name of the split (used to create split-specific subfolders)
    n_components : int
        Number of principal components to compute (default: 6)
    n_top_features : int
        Number of top features to highlight in plots (default: 10)
    verbose : bool
        Whether to print progress information

    Returns:
    --------
    dict : Dictionary containing:
        - 'pca_model': Fitted PCA model
        - 'pc_loadings': PCA loadings array
        - 'explained_variance': Explained variance ratio
        - 'comparison_df': DataFrame comparing Shapley and PCA metrics
        - 'top_shapley_features': Top features by Shapley importance
        - 'top_pc1_features': Top features by PC1 loading
    """

    if verbose:
        print("="*60)
        print("Starting PCA Analysis")
        print("="*60)

    # Create split-specific subdirectories if split_name is provided
    if split_name:
        plots_dir = os.path.join(plots_dir, f"split_{split_name}")
        if verbose:
            print(f"Saving plots to: {plots_dir}")

    # Create PCA subdirectory
    pca_plots_dir = os.path.join(plots_dir, "pca")
    os.makedirs(pca_plots_dir, exist_ok=True)

    # Fit PCA on training data only
    if verbose:
        print("\nFitting PCA on training data...")

    pca = PCA()
    pca.fit(scaled_train_data)

    # Get PCA loadings for specified number of components
    pc_loadings = pca.components_[:n_components, :]
    explained_var = pca.explained_variance_ratio_[:n_components]

    if verbose:
        print(f"\nExplained variance by component:")
        for i, var in enumerate(explained_var):
            print(f"  PC{i+1}: {var:.3f} ({var*100:.1f}%)")
        print(f"  Total (PC1-{n_components}): {explained_var.sum():.3f} ({explained_var.sum()*100:.1f}%)")

    # Create comparison dataframe
    if verbose:
        print("\nCreating comparison metrics...")

    comparison_df = pd.DataFrame({
        'Feature': feature_names,
        'Shapley': np.abs(shap_values_test).mean(axis=0),
    })

    # Add PC loadings to dataframe
    for i in range(n_components):
        comparison_df[f'PC{i+1}_Loading'] = np.abs(pc_loadings[i, :])

    # Calculate rankings
    comparison_df['Shapley_Rank'] = comparison_df['Shapley'].rank(ascending=False)
    comparison_df['PC1_Rank'] = comparison_df['PC1_Loading'].rank(ascending=False)
    comparison_df['Rank_Difference'] = comparison_df['PC1_Rank'] - comparison_df['Shapley_Rank']

    # Get top features
    top_shapley_features = comparison_df.nlargest(n_top_features, 'Shapley')
    top_pc1_features = comparison_df.nlargest(n_top_features, 'PC1_Loading')

    if verbose:
        print(f"\nTop {n_top_features} features by Shapley importance (test set):")
        print(top_shapley_features[['Feature', 'Shapley']].to_string(index=False))

        print(f"\nTop {n_top_features} features by PC1 loading (train set):")
        print(top_pc1_features[['Feature', 'PC1_Loading']].to_string(index=False))

        print("\nFeatures important for model but not for variance (high Shapley, low PC1):")
        high_shapley_low_pc1 = comparison_df.nsmallest(5, 'Rank_Difference')
        print(high_shapley_low_pc1[['Feature', 'Shapley', 'PC1_Loading', 'Rank_Difference']].to_string(index=False))

        print("\nFeatures high variance but low importance (high PC1, low Shapley):")
        high_pc1_low_shapley = comparison_df.nlargest(5, 'Rank_Difference')
        print(high_pc1_low_shapley[['Feature', 'Shapley', 'PC1_Loading', 'Rank_Difference']].to_string(index=False))

    # Generate plots
    if verbose:
        print("\nGenerating plots...")

    # Plot 1: PCA vs Shapley comparison
    plot_pca_shap_comparison(
        pc_loadings=pc_loadings,
        shap_values=shap_values_test,
        feature_names=feature_names,
        n_components=n_components,
        n_top_features=n_top_features,
        save_path=os.path.join(pca_plots_dir, "pca_shap_comparison.pdf")
    )

    # Plot 2: Loadings comparison
    plot_pca_loadings_comparison(
        comparison_df=comparison_df,
        n_components=min(3, n_components),
        save_path=os.path.join(pca_plots_dir, "pca_loadings_comparison.pdf")
    )

    # Plot 3: Signed PCA vs Shapley comparison
    plot_pca_shap_comparison_signed(
        pc_loadings=pc_loadings,
        shap_values=shap_values_test,
        feature_names=feature_names,
        n_components=n_components,
        n_top_features=n_top_features,
        save_path=os.path.join(pca_plots_dir, "pca_shap_comparison_signed.pdf")
    )

    if verbose:
        print("\n" + "="*60)
        print("PCA Analysis Complete")
        print("="*60)

    return {
        'pca_model': pca,
        'pc_loadings': pc_loadings,
        'explained_variance': explained_var,
        'comparison_df': comparison_df,
        'top_shapley_features': top_shapley_features,
        'top_pc1_features': top_pc1_features
    }
