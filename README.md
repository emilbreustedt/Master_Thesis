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

Do Shapley deviation for single subjects, not runs. --> Decision plots Abweichungen
Dann Top 10 Vergleich (SHAP und Feature values)

Evtl. Modellvergleich 2 Modelle, gleiche Prediciton ?

Fokus halten auf einzelne Prediction.

Clustering Score checken

Optional: 
Clustering for subsamples ? 
Shapley Klassifizierung für ursprüngliche LabelPa

In plot_shap_violin() in plotting.py, can you change the x axis range ? Since I am working with probabilities, and right now the shapley value range is -4 to 4, which is way to large.
Also can you add a normalization in plot_shap_violin() ? Because the features are differently scaled (different brain area sizes) but to compare them in the violin plot I need them to be normalized.  

Sortierschlüssel.

# Run: 

# Machen
Flowchart,

# Schreiben
3 Analyse Teile genauer festlegen & beschreiben.

Cluster: 
Clustering Score checken

# Fragen
Generalization ? 
Welche Decision Plots nutzen ? 
91 runs ?


Additional stuff:
Lime ? 
Comparison Plots ?
CM
Post-Classification