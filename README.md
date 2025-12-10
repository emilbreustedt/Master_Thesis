Fokus halten auf einzelne Prediction.

# Coden

Check again in plotting.py that whenever shapley values are aggregated the mean is used. 
In shap_value_comparison.pdf for example the top plot uses mean and bottom median. 
Or in pc_shap_subtype_analysis.pdf the median is reported. 
I want median for model performance (AUC, Accuracy) and mean for shapley value aggregation. 

In pc_shap_subtype_analysis.pdf, remove the right column and instead use signed values in the middle column. Then switch the columns, so the Loading vs. importance comes left/first. Please split it then in 3 plots: pc_shap_subtype_1-2.pdf (first 2 rows/components) pc_shap_subtype_3-4.pdf and pc_shap_subtype_5-6.pdf. 

I need you to split some lots and safe them seperatly:
split global.pdf in global_log.pdf and global_trees.pdf
split auc_vs_shap_deviation.pdf in auc_vs_shap_correlation.pdf (both top plots), auc_vs_shap_quartiles.pdf and auc_vs_shap_distributon.pdf
split shap_value_comparison.pdf in shap_value_comparison_heat.pdf and shap_value_comparison.pdf
split pca_analysis_comparison.pdf in pca_analysis_variance.pdf, pca_analysis_consistency.pdf and pca_analysis_imortance.pdf

In shap_value_comparison_heat.pdf, can you also reflect negative values ? The sorting should still be average absolute value. 

I analysis.ipynb, for the clustering, please print the average of the best number of clusters. 
For that please also save the number of best clusters in pipeline.py

Please redo the clustering_model_performance.pdf plot. 
You can just eit the corresponding function in plotting.py
Do one plot that shows the Performance Distribution over all splits (similar to the one before, but in a single plot)
Do one plot that somehoe compares positives and negatives. 
And finally I want to check for subtypes. 
So please add a third one that shows which shapley values are most present in each cluster. 
Save all 3 seperatly. 

Use different iteration names for optimization and pipeline. 



Do Shapley deviation for single subjects, not runs. --> Decision plots Abweichungen
Dann Top 10 Vergleich (SHAP und Feature values)

Evtl. Modellvergleich 2 Modelle, gleiche Prediciton ?

Fokus halten auf einzelne Prediction.




# Run: 

# Machen
Flowchart,

# Schreiben
3 Analyse Teile genauer festlegen & beschreiben.

# Fragen
Generalization ? 
Welche Decision Plots nutzen ? 
91 runs ?
Referenz julius?


Additional stuff:
Lime ? 
Comparison Plots ?
CM
Post-Classification