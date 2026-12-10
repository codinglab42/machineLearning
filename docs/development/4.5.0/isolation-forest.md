# Versione 4.5.0: Isolation Forest

Ricostruzione retrospettiva e non esaustiva dai commit del motore che
introducono `IsolationForest` e aggiornano la versione a 4.5.0.

## Scelte e caratteristiche verificabili

- Modello non supervisionato con alberi di isolamento dedicati:
  `fit(X)` non richiede etichette; `anomaly_score(X)` restituisce uno score
  continuo più alto per osservazioni più anomale.
- Il modello deriva da `SerializableModel`, non da `Estimator`, il cui
  contratto richiede un target supervisionato. La scelta della soglia
  operativa resta all'applicazione.
- Campionamento senza rimpiazzo, fino a 256 righe per albero di default;
  input finiti e almeno due righe di training. Disponibili seed e `n_jobs`.
- Integrazione con binding Python, serializzazione e test C++/Python.
- Prima dell'aggiornamento alla 4.5.0 sono stati rafforzati bootstrap e
  predizioni delle Random Forest; i benchmark specifici della manutenzione
  predittiva sono stati spostati nel progetto applicativo.

## Fonti

- [Hardening Random Forest, 58caee0](https://github.com/codinglab42/machineLearning/commit/58caee0).
- [Spostamento benchmark applicativi, e94edf2](https://github.com/codinglab42/machineLearning/commit/e94edf2).
- [Isolation Forest, 46bac7d](https://github.com/codinglab42/machineLearning/commit/46bac7d).
- [Aggiornamento alla 4.5.0, f9d955b](https://github.com/codinglab42/machineLearning/commit/f9d955b).
