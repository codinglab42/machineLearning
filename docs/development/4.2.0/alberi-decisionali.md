# Versione 4.2.0: alberi decisionali

Ricostruzione retrospettiva e non esaustiva dal tag `v4.2.0` e dai commit
tra 4.1.0 e 4.2.0.

## Scelte e caratteristiche verificabili

- Aggiunta di `DecisionTreeRegressor` con binding Python e ampliamento del
  classificatore, mantenendo il contratto `Estimator`.
- Supporto a pesi dei campioni, feature categoriche, pruning e strumenti di
  ispezione; la documentazione della release descrive anche i valori mancanti.
- Test C++ e Python per i due alberi e per la coerenza del pruning.
- Aggiunta della modalità `--dev` di `build.sh` per velocizzare la build di
  sviluppo; i dettagli di build rimangono soggetti alla versione utilizzata.

## Fonti

- [Alberi e build di sviluppo, d735c06](https://github.com/codinglab42/machineLearning/commit/d735c06).
- [Versione e documentazione, b3509db](https://github.com/codinglab42/machineLearning/commit/b3509db).
- [Header del regressore al tag v4.2.0](https://github.com/codinglab42/machineLearning/blob/v4.2.0/include/models/decision_tree_regressor.h).
- [Documentazione al tag v4.2.0](https://github.com/codinglab42/machineLearning/blob/v4.2.0/docs/README.md).
