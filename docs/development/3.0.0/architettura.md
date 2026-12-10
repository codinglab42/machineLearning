# Versione 3.0.0: architettura e binding

Ricostruzione retrospettiva e non esaustiva dal tag `v3.0.0` e dalla
cronologia Git. Le motivazioni originali non sono interamente documentate.

## Architettura osservata

- La build richiede C++17 e può costruire i binding Python separatamente
  dalla libreria C++.
- Il modulo Python `ml_core`, basato su pybind11, registra modelli, layer,
  funzioni di loss, optimizer, regolarizzatori e utility.
- I binding sono organizzati per componente; la cronologia precedente al
  tag documenta un refactoring verso file di binding separati.
- Il progetto comprende regressione lineare e logistica, reti neurali,
  layer ricorrenti e convoluzionali e relative funzioni di loss.

## Fonti

- [Refactoring dei binding, 57ec674](https://github.com/codinglab42/machineLearning/commit/57ec674).
- [Avanzamento alla 3.0.0, f237ef0](https://github.com/codinglab42/machineLearning/commit/f237ef0).
- [Sorgenti al tag v3.0.0](https://github.com/codinglab42/machineLearning/tree/v3.0.0).
