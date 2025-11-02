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
Akkut: Shapley Expected Value fixen --> Logink bei Gradboost

Andere Datensätze
1. Train/Test IO
2. Wie generalisieren ? 
 --> Training auf einem Seed (366), Kontrolle mit allen anderen

Optional: 
QC finden ? --> Wo liegen Predictions für non-qc samples in dem classifier ? 
Shapley Klassifizierung für ursprüngliche Labels

# Schreiben
Prüfungsordnung Masterarbeit 


# Fragen: 
Unterschiedliche Anzahl 366?
Gradients fehlen
