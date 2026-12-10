# Versione 4.0.0: rete neurale e riproducibilità

Ricostruzione retrospettiva e non esaustiva dal tag `v4.0.0`, dalla
documentazione e dai commit precedenti. Non attribuisce motivazioni non
registrate agli autori.

## Scelte e modifiche verificabili

- Stato dell'optimizer separato per layer addestrabile; la serializzazione
  della rete conserva tipo e stato degli optimizer per la ripresa del training.
- Gestione della regolarizzazione applicata ai pesi dei layer e conservazione
  della relativa configurazione nei nuovi salvataggi.
- Inizializzazione e training della rete resi riproducibili tramite seed;
  i nuovi salvataggi includono anche stati casuali e ricorrenti supportati.
  La documentazione limita la riproducibilità allo stesso ambiente di build.
- Correzioni ai layer ricorrenti, ai binding Eigen, a BatchNorm e
  all'addestramento multiclasse, con test di regressione.
- La 4.0.0 modifica l'ABI C++ e parte dell'API rispetto alla 3.0.0: i client
  C++ devono essere ricompilati. La compatibilità dei vecchi salvataggi
  della rete è soggetta ai limiti descritti nel README storico.

## Fonti

- [Optimizer per layer, 152dd5d](https://github.com/codinglab42/machineLearning/commit/152dd5d).
- [Regolarizzazione, aa017e7](https://github.com/codinglab42/machineLearning/commit/aa017e7).
- [Riproducibilità, 493b43a](https://github.com/codinglab42/machineLearning/commit/493b43a).
- [BatchNorm e multiclasse, 18a6c84](https://github.com/codinglab42/machineLearning/commit/18a6c84).
- [README al tag v4.0.0](https://github.com/codinglab42/machineLearning/blob/v4.0.0/README.md).
