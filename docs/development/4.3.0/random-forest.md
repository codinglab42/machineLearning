# Versione 4.3.0: Random Forest

Ricostruzione retrospettiva e non esaustiva dal tag `v4.3.0` e dai commit
tra 4.2.0 e 4.3.0.

## Scelte e caratteristiche verificabili

- Introduzione di `RandomForestClassifier` e `RandomForestRegressor` come
  ensemble costruiti sugli alberi decisionali esistenti, con C++, binding
  Python, serializzazione e test.
- Configurazione di numero di alberi, bootstrap, rapporto di campionamento,
  sottoinsiemi di feature e seed; supporto ai pesi dei campioni.
- Il classificatore espone `predict_proba` e le classi; il regressore espone
  predizioni continue. Entrambi espongono importanze delle feature.
- Stime out-of-bag e parallelismo del training sono estensioni della
  [4.4.0](../4.4.0/random-forest-oob.md), non della prima API 4.3.0.

## Fonti

- [Implementazione Random Forest, 7ca74e3](https://github.com/codinglab42/machineLearning/commit/7ca74e3).
- [Release 4.3.0, c1fc529](https://github.com/codinglab42/machineLearning/commit/c1fc529).
- [Header del classificatore al tag v4.3.0](https://github.com/codinglab42/machineLearning/blob/v4.3.0/include/models/random_forest_classifier.h).
