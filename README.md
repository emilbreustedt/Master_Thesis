ToDo: 
- AUC mit probabilities? 
- Alzheimer Subtypen (Hirnbereiche)
- Captum mit Model agnostishchen erklärbarkeitsmethoden zum besseren Vergleichen 
- features left gegen rechts?
- Visulaisierung
- Verschiedene Seeds 

- Scaling pro feature ? 
Verschiedenen Scaler ausprobieren


Forschungsfrage:
1. Which features contribute to a certain probability of progression.
2. How high the performance of the interpreted models compared to the previous
study is

--> Erklärungen für die jeweiligen Klassen 

Performance verbessern ? -- andere/weitere Features ?
Weitere Modelle testen ? -- LIME, GAMi, KANs
Feature importance vertiefen -- Probabilities ?, SVM analysieren ?

Pair Shapley values with ceteris paribus or ICE plots to get a sense of local sensitivity to feature changes.

Todo:

2. Hippocampi rausschmeißen & nur rechts/nur links & nur große Shapley Values
    - Welche Labels ohne H. machen unterschied bzw. sind prediktiv -- Done
    --> Links besser, vollständig ausschlaggebend
    - welche Samples sind dann positiv/negativ ? 
    - Sampledetails anschauen ? 

3. Shapley Value Vorzeichen Voting: bei 50/50 ?
4. Trainingsdtensatz predicten & Anschauen -- Done
5. Subtypen recherche --> Welche Labels könnten wichtig sein ? ---> Done
6. Wie kriege ich Subtypen auf die Labels
--> Clustering 
