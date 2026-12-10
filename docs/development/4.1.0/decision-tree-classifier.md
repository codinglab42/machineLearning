# Versione 4.1.0: Decision Tree Classifier

Ricostruzione retrospettiva e non esaustiva dal tag `v4.1.0` e dal commit
che introduce il modello.

## Scelte e caratteristiche verificabili

- Introduzione di `DecisionTreeClassifier` come `Estimator`, con
  implementazione C++, binding Python, serializzazione e test dedicati.
- API con `fit`, `predict`, `predict_proba`, `score` e classi esposte
  mediante `classes`; i nodi foglia conservano probabilità di classe.
- Configurazione della profondità massima e delle dimensioni minime per
  split e foglia. Le estensioni successive agli alberi sono documentate nella
  [4.2.0](../4.2.0/alberi-decisionali.md), non attribuite alla 4.1.0.
- Benchmark sintetici dedicati e confronto Tree–Dense sullo stesso dataset;
  il risultato riguarda solo configurazioni e dati misurati.

## Fonti

- [Modello e release, ae1abbc](https://github.com/codinglab42/machineLearning/commit/ae1abbc).
- [Header al tag v4.1.0](https://github.com/codinglab42/machineLearning/blob/v4.1.0/include/models/decision_tree_classifier.h).
- [Riepilogo dei benchmark](../../performance_results/2026-12-02-head-to-head/summary.md).
