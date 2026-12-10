# Gradient Boosting: decisioni progettuali per 4.6.0

Stato: progettazione concordata, implementazione dei modelli non ancora iniziata.
La release 4.6.0 è prevista, non ancora pubblicata.

## Obiettivo e perimetro

Introdurre nel motore C++17 `GradientBoostingRegressor` e
`GradientBoostingClassifier` binario, con binding Python. Il boosting sarà
implementato internamente riusando `DecisionTreeRegressor` come albero base,
senza nuove dipendenze obbligatorie. Un adapter per una libreria matura resta
un'alternativa futura: la scelta interna non è dimostrata superiore senza
benchmark.

Per la prima versione sono previsti `n_estimators=100`, `learning_rate=0.1`,
`max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1` e `sample_weight`
opzionale in `fit`. Validazione e default devono coincidere in C++ e Python.

Sono rimandati multiclasse, early stopping, `class_weight`, `n_jobs`, pruning,
selezione casuale delle feature e categoriche esplicite. Non esporre un seed
se non è introdotta casualità: l'albero esistente considera tutte le feature
senza shuffle quando `max_features=0`.

## Algoritmo

Entrambi i modelli usano boosting di primo ordine:

```text
F(x) = F0 + learning_rate * sum(h_m(x))
```

Gli alberi `h_m` vengono addestrati sequenzialmente sui pseudo-residui; le
foglie rappresentano la loro media pesata. Non si tratta di un aggiornamento
Newton; Hessiani e regolarizzazione L2 delle foglie sono rimandati.

### Regressione

- Loss `0.5 * (y - F)^2`, inizializzazione `F0` alla media pesata di `y`.
- Pseudo-residui `y - F`; `predict` restituisce `F`.
- `score` segue la convenzione R² del regressore esistente.

### Classificazione binaria

- Classi ordinate `c0 < c1`, con codifica interna `z` in `{0, 1}`.
- Log-loss, pseudo-residui `z - sigmoid(F)` e inizializzazione
  `F0 = log(W1) - log(W0)`, dove `W0` e `W1` sono le masse dei pesi di
  classe. Entrambe devono essere positive.
- `classes_` è ordinato; `predict_proba` restituisce `(n, 2)` con colonne
  `[1-p, p]`. `predict` usa l'argmax delle probabilità, con pareggio a `c0`.
  Non assumere che il confronto di `F` con zero coincida sempre con quello
  delle probabilità arrotondate.
- Rifiutare una sola classe, più di due classi e una classe con peso effettivo
  nullo.

## Validazione, stabilità e stato

- Usare una sigmoid stabile per rami, senza clamp artificiale dei logit o del
  prior. Calcolare somme e medie pesate in modo robusto e controllare
  esplicitamente overflow e valori non finiti negli intermedi e nelle
  predizioni.
- Consentire NaN in `X` come missing, delegando il routing ai singoli alberi;
  rifiutare Inf in `X`, target o pesi non finiti, pesi negativi e peso totale
  non positivo. Validare input vuoti e dimensioni secondo le convenzioni
  esistenti.
- Le righe di peso zero possono contare per `min_samples_*`: non sono
  necessariamente equivalenti a righe rimosse.
- Un `fit` o `load` fallito deve preservare il modello precedente.
  Serializzare con formato versionato e validazione del payload, degli alberi
  annidati e dei marker; verificare round-trip e corruzione.
- Richiedere riproducibilità a parità di build e dati, senza promettere
  identità bit-per-bit tra piattaforme.

## Estimator e compatibilità

`Estimator` espone metodi per learning rate e optimizer. Il refactoring
preparatorio rende virtuale `get_learning_rate`, mantenendo il comportamento
degli altri modelli. Questa modifica riguarda l'ABI C++: i client compilati
contro versioni precedenti devono essere ricompilati.

I booster dovranno ridefinire getter e setter del learning rate, rifiutare
esplicitamente `set_optimizer` e impedire cambiamenti del learning rate dopo il
`fit`, evitando modifiche retroattive alle predizioni. Verificare anche le
chiamate tramite `Estimator&` e i binding Python.

## Test e benchmark

- Test C++ e Python per formule, pesi e classi degeneri, pareggi, NaN/Inf,
  overflow, determinismo, input invalidi, conservazione dello stato dopo
  errori, serializzazione fitted/unfitted e payload corrotti. Verificare
  forme degli array, `score` e dispatch tramite classe base.
- Confronti generici separati per regressione e classificazione con
  Random Forest e baseline; includere scikit-learn e XGBoost come riferimenti
  esterni quando disponibili. Non introdurli come dipendenze del motore.
- Usare dati e split comparabili, scegliere gli iperparametri su validation
  separata e riservare il test alla valutazione finale. Rispettare tempo e
  gruppi quando necessario; misurare qualità, training e inferenza.
- Non usare soglie temporali rigide nei test unitari. I risultati sintetici
  non dimostrano prestazioni industriali; i benchmark applicativi restano nel
  progetto `predictive_maintenance`.
