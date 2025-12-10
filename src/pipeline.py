"""
Main Analysis Pipeline

This module contains the main pipeline for processing all train/test splits:
- Trains models on each split
- Performs Global LIME analysis
- Performs SHAP analysis
- Performs clustering analysis
- Performs PCA analysis
- Saves all results to the results folder

Can be run as a standalone script or imported and called from a notebook.
"""

import os
import glob
import json
import pickle
import pandas as pd
from tqdm.auto import tqdm
from utils import read_subject_ids, load_data, train_model
from global_lime import perform_global_lime_analysis
from shap_analysis import perform_shap_analysis
from clustering import perform_clustering
from pca import perform_pca_analysis


def get_global_best_model_name(params_file):
    """
    Load best_model_params and return the model with highest median_test_auc.

    Parameters:
    -----------
    params_file : str
        Path to the JSON file with optimized model parameters

    Returns:
    --------
    str : Name of the model with highest median test AUC across all splits
    """
    with open(params_file, 'r') as f:
        all_params = json.load(f)

    # Find model with highest median_test_auc
    best_model_name = max(all_params.items(),
                         key=lambda x: x[1]['median_test_auc'])[0]

    return best_model_name


def run_pipeline(
    data_dir='../data/SaVAD_data/bound_with-mci-qc',
    results_dir='../results',
    plots_dir='../plots',
    params_file='../models/best_model_params_all_seeds.json',
    use_gradients=True,
    max_splits=None,
    model=None,
    verbose=True
):
    """
    Run the complete analysis pipeline on all train/test splits.

    Parameters:
    -----------
    data_dir : str
        Directory containing the dataset and train subject files
    results_dir : str
        Directory to save results
    plots_dir : str
        Directory to save plots
    params_file : str
        Path to the JSON file with optimized model parameters
    use_gradients : bool
        Whether to use gradient features (default=True)
        If True: 58 features (29 baseline + 29 gradients)
        If False: 29 features (baseline only)
    max_splits : int, optional
        Maximum number of splits to process (for testing)
    model : str, optional
        Model name to use for SHAP/clustering/PCA analysis. If None, uses the
        global best model (highest median test AUC across all splits)
    verbose : bool
        Whether to print progress information

    Returns:
    --------
    dict : Dictionary containing all results:
        - 'model_metrics': List of model performance metrics
        - 'lime_results': List of global LIME analysis results
        - 'clustering_scores': List of clustering scores
        - 'shap_results': List of SHAP analysis results
        - 'pca_results': List of PCA analysis results
    """
    # Setup paths
    dataset_path = os.path.join(data_dir, 'dataset.csv')

    # Get all train subject files
    train_files = sorted(glob.glob(os.path.join(data_dir, '*_train_subjects_adni.txt')))

    if max_splits is not None:
        train_files = train_files[:max_splits]

    # Load best parameters from optimization
    with open(params_file, 'r') as f:
        all_params = json.load(f)

    # Determine global best model for SHAP/clustering/PCA analysis
    if model is not None:
        # Use user-specified model
        global_best_model_name = model
    else:
        # Use global best model (highest median test AUC)
        global_best_model_name = get_global_best_model_name(params_file)

    # Initialize result storage
    all_model_metrics = []
    all_lime_results = []
    all_clustering_scores = []
    all_clustering_results = []  # Store actual cluster assignments
    all_shap_results = []
    all_pca_results = []

    if verbose:
        print(f"Found {len(train_files)} splits to process")
        if model is not None:
            print(f"Using user-specified model for SHAP/clustering/PCA: {global_best_model_name}")
        else:
            print(f"Using global best model for SHAP/clustering/PCA: {global_best_model_name}")
        print("="*60)

    # Iterate through each train file with progress bar
    iterator = enumerate(tqdm(train_files, desc="Processing splits", unit="split"), 1)

    for idx, train_file in iterator:
        # Extract split name from filename
        basename = os.path.basename(train_file)
        split_name = basename.replace('_train_subjects_adni.txt', '')

        if verbose:
            tqdm.write(f"\n[{idx}/{len(train_files)}] Processing split: {split_name}")

        # Read train subject IDs
        train_subject_ids = read_subject_ids(train_file)

        # 1. Load and scale data
        train_features, train_labels, test_features, test_labels = load_data(
            train_subject_ids=train_subject_ids,
            dataset_path=dataset_path,
            gradients=use_gradients
        )

        # Train all models with optimized parameters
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

            # Store metrics for this model
            all_model_metrics.append({
                'model_name': model_name,
                'test_auc': model_details['test_auc'],
                'test_accuracy': model_details['test_accuracy'],
                'train_auc': model_details['train_auc'],
                'train_accuracy': model_details['train_accuracy'],
                'split': split_name
            })

        # Get global best model for SHAP, clustering, and PCA analysis
        # (same model used across all splits for consistency)
        best_model = next((m for m in trained_models if m['name'] == global_best_model_name), trained_models[0])

        if verbose:
            
            if model is not None:
                tqdm.write(f"  Training complete. Using user-specified model: {best_model['name']} "
                       f"(AUC={best_model['test_auc']:.4f}, Acc={best_model['test_accuracy']:.4f})")
            else:
                tqdm.write(f"  Training complete. Using global best model: {best_model['name']} "
                       f"(AUC={best_model['test_auc']:.4f}, Acc={best_model['test_accuracy']:.4f})")
        
        # Store feature column names in best_model for downstream use
        best_model['feature_names'] = train_features.columns.tolist()

        # Scale data once for all analyses
        scaler = best_model["model"]["scaler"]
        scaled_train_data = scaler.transform(train_features)
        scaled_test_data = scaler.transform(test_features)

        # 2. Perform Global LIME analysis
        lime_result = perform_global_lime_analysis(
            trained_models=trained_models,
            train_features=train_features,
            train_labels=train_labels,
            test_features=test_features,
            test_labels=test_labels,
            plots_dir=plots_dir,
            split_name=split_name,
            test_data_index=0,
            top_n=10,
            verbose=False
        )

        if verbose:
            tqdm.write(f"  ✓ Global LIME analysis complete for {len(trained_models)} models")

        # Store LIME result with split info
        lime_result['split'] = split_name
        all_lime_results.append(lime_result)

        # 3. Perform SHAP analysis with scaled data
        shap_result = perform_shap_analysis(
            best_model=best_model,
            train_labels=train_labels,
            test_labels=test_labels,
            plots_dir=plots_dir,
            split_name=split_name,
            scaled_train_data=scaled_train_data,
            scaled_test_data=scaled_test_data,
            verbose=False
        )

        if verbose:
            tqdm.write(f"  ✓ SHAP analysis complete for {best_model['name']}")

        # Store SHAP result with split info
        shap_result['split'] = split_name
        shap_result['model'] = best_model['name']
        all_shap_results.append(shap_result)

        # 4. Perform clustering analysis with SHAP values and scaled data
        clustering_result = perform_clustering(
            shap_values_train=shap_result['shap_values_train'],
            shap_values_test=shap_result['shap_values_test'],
            train_labels=train_labels,
            test_labels=test_labels,
            train_features=train_features,
            scaled_train_data=scaled_train_data,
            scaled_test_data=scaled_test_data,
            train_predictions=shap_result['train_predictions'],
            test_predictions=shap_result['test_predictions'],
            plots_dir=plots_dir,
            split_name=split_name,
            verbose=False
        )

        if verbose:
            tqdm.write(f"  ✓ Clustering analysis complete")
            tqdm.write(f"    - BIC score: {clustering_result['best_score']:.4f}")
            tqdm.write(f"    - Number of clusters: {clustering_result['best_n_clusters']}")

        # Store clustering scores
        all_clustering_scores.append({
            'split': split_name,
            'model': best_model['name'],
            'bic_score': clustering_result['best_score'],
            'n_clusters': clustering_result['best_n_clusters'],
            'score_positive': clustering_result['bic_positive'],
            'score_negative': clustering_result['bic_negative'],
            'score_combined': clustering_result['bic_combined']
        })

        # Store clustering results with cluster assignments
        all_clustering_results.append({
            'split': split_name,
            'model': best_model['name'],
            'clusters_test': clustering_result['clusters_test'],
            'n_clusters': clustering_result['best_n_clusters']
        })

        # 5. Perform PCA analysis with scaled data and SHAP values
        pca_result = perform_pca_analysis(
            scaled_train_data=scaled_train_data,
            shap_values_test=shap_result['shap_values_test'],
            feature_names=best_model['feature_names'],
            plots_dir=plots_dir,
            split_name=split_name,
            n_components=6,
            n_top_features=10,
            verbose=False
        )

        if verbose:
            tqdm.write(f"  ✓ PCA analysis complete")

        # Store PCA result with split info
        pca_result['split'] = split_name
        pca_result['model'] = best_model['name']
        all_pca_results.append(pca_result)

    if verbose:
        print(f"\n{'='*60}")
        print(f"✓ Completed analysis for all {len(train_files)} splits")
        print(f"{'='*60}")

    # Save all results to files
    save_results(
        all_model_metrics=all_model_metrics,
        all_lime_results=all_lime_results,
        all_clustering_scores=all_clustering_scores,
        all_clustering_results=all_clustering_results,
        all_shap_results=all_shap_results,
        all_pca_results=all_pca_results,
        results_dir=results_dir,
        verbose=verbose
    )

    return {
        'model_metrics': all_model_metrics,
        'lime_results': all_lime_results,
        'clustering_scores': all_clustering_scores,
        'clustering_results': all_clustering_results,
        'shap_results': all_shap_results,
        'pca_results': all_pca_results
    }


def save_results(
    all_model_metrics,
    all_lime_results,
    all_clustering_scores,
    all_clustering_results,
    all_shap_results,
    all_pca_results,
    results_dir='../results',
    verbose=True
):
    """
    Save all pipeline results to files.

    Parameters:
    -----------
    all_model_metrics : list
        List of model performance metrics
    all_lime_results : list
        List of global LIME analysis results
    all_clustering_scores : list
        List of clustering scores
    all_clustering_results : list
        List of clustering results with cluster assignments
    all_shap_results : list
        List of SHAP analysis results
    all_pca_results : list
        List of PCA analysis results
    results_dir : str
        Directory to save results
    verbose : bool
        Whether to print progress information
    """
    # Create results directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)

    if verbose:
        print("\n" + "="*60)
        print("Saving All Results to Results Folder")
        print("="*60)

    # 1. Save model metrics as CSV
    metrics_df = pd.DataFrame(all_model_metrics)
    metrics_path = os.path.join(results_dir, 'all_model_metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)
    if verbose:
        print(f"✓ Saved model metrics to {metrics_path}")
        print(f"  Shape: {metrics_df.shape}")

    # 2. Save Global LIME results as pickle (contains dictionaries and complex data structures)
    lime_path = os.path.join(results_dir, 'all_global_lime.pkl')
    with open(lime_path, 'wb') as f:
        pickle.dump(all_lime_results, f)
    if verbose:
        print(f"✓ Saved Global LIME results to {lime_path}")
        print(f"  Number of splits: {len(all_lime_results)}")

    # 3. Save clustering scores as CSV
    clustering_df = pd.DataFrame(all_clustering_scores)
    clustering_path = os.path.join(results_dir, 'all_clustering_scores.csv')
    clustering_df.to_csv(clustering_path, index=False)
    if verbose:
        print(f"✓ Saved clustering scores to {clustering_path}")
        print(f"  Shape: {clustering_df.shape}")

    # 4. Save clustering results with cluster assignments as pickle
    clustering_results_path = os.path.join(results_dir, 'all_clustering_results.pkl')
    with open(clustering_results_path, 'wb') as f:
        pickle.dump(all_clustering_results, f)
    if verbose:
        print(f"✓ Saved clustering results to {clustering_results_path}")
        print(f"  Number of splits: {len(all_clustering_results)}")

    # 5. Save SHAP results as pickle (contains arrays and complex data structures)
    shap_path = os.path.join(results_dir, 'all_shap_results.pkl')
    with open(shap_path, 'wb') as f:
        pickle.dump(all_shap_results, f)
    if verbose:
        print(f"✓ Saved SHAP results to {shap_path}")
        print(f"  Number of splits: {len(all_shap_results)}")

    # 6. Save PCA results as pickle (contains arrays and complex data structures)
    pca_path = os.path.join(results_dir, 'all_pca_results.pkl')
    with open(pca_path, 'wb') as f:
        pickle.dump(all_pca_results, f)
    if verbose:
        print(f"✓ Saved PCA results to {pca_path}")
        print(f"  Number of splits: {len(all_pca_results)}")

    if verbose:
        print("\n" + "="*60)
        print("Summary of Saved Results:")
        print("="*60)
        print(f"1. Model Metrics:       {len(all_model_metrics)} records")
        print(f"2. Global LIME:         {len(all_lime_results)} splits")
        print(f"3. Clustering Scores:   {len(all_clustering_scores)} records")
        print(f"4. Clustering Results:  {len(all_clustering_results)} splits")
        print(f"5. SHAP Results:        {len(all_shap_results)} splits")
        print(f"6. PCA Results:         {len(all_pca_results)} splits")
        print("="*60)


def load_results(results_dir='../results'):
    """
    Load all pipeline results from files.

    Parameters:
    -----------
    results_dir : str
        Directory containing the results files

    Returns:
    --------
    dict : Dictionary containing all results:
        - 'model_metrics': DataFrame of model performance metrics
        - 'lime_results': List of global LIME analysis results
        - 'clustering_scores': DataFrame of clustering scores
        - 'clustering_results': List of clustering results with cluster assignments
        - 'shap_results': List of SHAP analysis results
        - 'pca_results': List of PCA analysis results
    """
    # Load CSVs
    metrics_df = pd.read_csv(os.path.join(results_dir, 'all_model_metrics.csv'))
    clustering_df = pd.read_csv(os.path.join(results_dir, 'all_clustering_scores.csv'))

    # Load pickles
    with open(os.path.join(results_dir, 'all_global_lime.pkl'), 'rb') as f:
        lime_results = pickle.load(f)

    # Load clustering results
    with open(os.path.join(results_dir, 'all_clustering_results.pkl'), 'rb') as f:
        clustering_results = pickle.load(f)

    with open(os.path.join(results_dir, 'all_shap_results.pkl'), 'rb') as f:
        shap_results = pickle.load(f)

    with open(os.path.join(results_dir, 'all_pca_results.pkl'), 'rb') as f:
        pca_results = pickle.load(f)

    return {
        'model_metrics': metrics_df,
        'lime_results': lime_results,
        'clustering_scores': clustering_df,
        'clustering_results': clustering_results,
        'shap_results': shap_results,
        'pca_results': pca_results
    }


if __name__ == '__main__':
    """
    Run pipeline as standalone script.
    """
    import argparse

    parser = argparse.ArgumentParser(description='Run the main analysis pipeline')
    parser.add_argument('--data-dir', type=str,
                        default='../data/SaVAD_data/bound_with-mci-qc',
                        help='Directory containing the dataset')
    parser.add_argument('--results-dir', type=str, default='../results',
                        help='Directory to save results')
    parser.add_argument('--plots-dir', type=str, default='../plots',
                        help='Directory to save plots')
    parser.add_argument('--params-file', type=str,
                        default='../models/best_model_params_all_seeds.json',
                        help='Path to optimized model parameters JSON file')
    parser.add_argument('--max-splits', type=int, default=None,
                        help='Maximum number of splits to process (for testing)')
    parser.add_argument('--no-gradients', action='store_true',
                        help='Do not use gradient features')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress progress output')

    args = parser.parse_args()

    # Run pipeline
    results = run_pipeline(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        plots_dir=args.plots_dir,
        params_file=args.params_file,
        use_gradients=not args.no_gradients,
        max_splits=args.max_splits,
        verbose=not args.quiet
    )

    print("\n✓ Pipeline completed successfully!")
