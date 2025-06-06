ToDo: 
- AUC mit probabilities? 
- Alzheimer Subtypen (Hirnbereiche)
- Captum mit Model agnostishchen erklärbarkeitsmethoden zum besseren Vergleichen 
- features left gegen rechts?
- Visulaisierung
- Verschiedene Seeds 

- Scaling pro feature ? 
Verschiedenen Scaler ausprobieren


TP, FP, FN Violin Plots ?
FP, FN einzeichnen in forceplot
Andere SHAP Plot

training und test forceplot ?


Forschungsfrage:
1. Which features contribute to a certain probability of progression.
2. How high the performance of the interpreted models compared to the previous
study is

--> Erklärungen für die jeweiligen Klassen 

Performance verbessern ? -- andere/weitere Features ?
Weitere Modelle testen ? -- LIME, GAMi, KANs
Feature importance vertiefen -- Probabilities ?, SVM analysieren ?

Offene Fragen: 
Nur Gradient ähnliche importances ?

Todo:
Pair Shapley values with ceteris paribus or ICE plots to get a sense of local sensitivity to feature changes.


Feature value scaling gleich setzen, X-Achse gleich setzen
Hippocampi rausschmeißen, nur rechts/nur links und/oder große Shapley Values
Welche Labels ohne H. machen unterschied bzw. sind prediktiv, welche Samples sind dann positive/negativ ? 
Shapley Value Vorzeichen Voting: bei 50/50 ?
Evtl. Trainingsdtensatz predicten & Anschauen 

Subtypen recherche --> Welche Labels könnten wichtig sein ?
