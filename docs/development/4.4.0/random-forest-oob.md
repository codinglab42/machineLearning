# Versione 4.4.0: Random Forest, OOB e parallelismo

Ricostruzione retrospettiva e non esaustiva dal tag `v4.4.0`.

## Scelte e caratteristiche verificabili

- Estensione delle foreste con `n_jobs` e stime out-of-bag (OOB) opzionali,
  in C++ e Python, con test dedicati.
- Il classificatore espone probabilità, predizioni e accuracy OOB; le righe
  senza voti OOB sono rappresentate con NaN. Il regressore espone predizioni
  e score OOB.
- Il training parallelo ripartisce gli alberi tramite `std::async`; un seed
  derivato per albero consente di rendere il lavoro riproducibile senza
  dipendere dall'ordine di scheduling.
- La serializzazione delle foreste include i dati necessari alle nuove
  funzionalità; verificare il formato e i limiti della versione specifica
  prima di assumere compatibilità con altre release.

## Fonti

- [OOB, parallelismo e release, 4984f64](https://github.com/codinglab42/machineLearning/commit/4984f64).
- [Header al tag v4.4.0](https://github.com/codinglab42/machineLearning/blob/v4.4.0/include/models/random_forest_classifier.h).
- [Helper di parallelismo al tag v4.4.0](https://github.com/codinglab42/machineLearning/blob/v4.4.0/include/models/random_forest_common.h).
