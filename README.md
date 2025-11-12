TODO:
Subtypen nochmal: 
- Vergleich mit PCA (indices) --> TP/FN indices --> Wo sind sie in den PCAs ?
- Ohne Quality Control


Gemacht:
- Beweis
- Classification TP/FP auf Shapley-Values
- Clustering TP/FP + FN/TN auf Shapley-Values
- PCA-Shap Comparison
- PCA ohne Gradienten -- Einzelne Datenpunkte statt averages



# Coden

Optional: 
QC finden ? --> Wo liegen Predictions für non-qc samples in dem classifier ? 
Shapley Klassifizierung für ursprüngliche LabelPa

Can you change pca_single.ipynb so it does the same as pca.py but for a single split ? Analog to shap_analysis_single.ipynb and shap analysis.py

Gradienten einbauen: 
In utils.py, can you restructure the function load_data, so that if gradient is True (defautl), the gradient is calculated via the z-score_delta column and the following function: 
for key in decline_features:
     df_features[key + '_scaled_gradient'] = (
         df_features[key + '_delta'] / (df_features["days_since_baseline_delta"] / 365).apply(
                        lambda delta_t: (
                            .25 * np.tanh(delta_t - 1) + 1
                        ) if delta_t <= 1 else (
                            .25 * np.tanh(2 * (delta_t - 1)) + 1
                        )
                    )
                )
it should be calculated for all 29 areas. 
The gradient is replacing the delta, so we don't need it anymore as a seperate feature. 
Therfore if gradient is true we have 58 features and if not 29.
You can also remove the identifier parameter and ID column. 
Please check where the function is called and change the function calls accordingly. 


Plot Fix
Clustering Score checken
Voting ?

Shapley-Problem again?



Optional: 
Clustering for subsamples ? 
QC finden ? --> Wo liegen Predictions für non-qc samples in dem classifier ? 
Shapley Klassifizierung für ursprüngliche LabelPa

# Schreiben
Prüfungsordnung Masterarbeit 

# Fragen
 Generalization ? 