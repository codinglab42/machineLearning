# Review Decision Tree e Random Forest — dalla 4.4.0 alla 4.5.0

Le revisioni esterne furono richieste dopo `v4.4.0`; i relativi interventi
sono confluiti nella versione 4.5.0. I testi seguenti sono prompt recuperati
e risposte incollate in chat, riferiti a bundle e snapshot diversi. Non
costituiscono test eseguiti dalle AI né certificazioni del codice attuale.

## Esito e decisioni

- Alcuni rilievi erano ipotesi o errori: non sono state applicate alla
  lettera le liste delle AI. Una prima revisione DeepSeek segnalava bundle
  troncati e l'assenza di `decision_tree_utils.h`; i bundle furono rigenerati
  e poi suddivisi ulteriormente. La completezza effettivamente ricevuta
  dall'AI non è verificabile solo dalla presenza dei file locali.
- Il commit `58caee0` introduce il bootstrap condizionato alla presenza di un
  peso effettivo positivo, evitando retry potenzialmente infiniti; valida
  predizioni prima delle allocazioni e aggiunge test OOB e note sulla memoria
  del parallelismo.
- Furono aggiunti test per OOB con una sola riga coperta, routing NaN e split
  categorici; la sessione riporta 22 test Python superati. Sono confluiti nel
  commit `1adc967`, antenato del commit di versione 4.5.0 `f9d955b`.
- La successiva affermazione DeepSeek sulle lunghezze del pruning path era
  falsa: il controllo locale riportò due test C++ e otto test Python
  superati, con 892 sottotest. Non fu modificata l'implementazione per quel
  rilievo.

I numeri nelle intestazioni indicano la posizione, da zero, tra i messaggi
utente del log della sessione locale. I bundle non sono riprodotti qui.

## Trascrizioni

### Prompt iniziale per entrambe le AI — sessione ec90cafd, messaggio 28

````text
Agisci come revisore tecnico indipendente di un’implementazione C++ di Decision Tree e Random Forest. Voglio un confronto concreto tra ciò che il codice offre e le implementazioni consolidate, con particolare attenzione a correttezza, casi limite e adeguatezza per una libreria di machine learning.

## Contesto tecnico

La libreria è scritta in C++17 con Eigen e offre binding Python tramite pybind11. Le classi hanno API C++, test, documentazione e serializzazione binaria. La versione corrente è 4.4.0.

Sono presenti:
- `DecisionTreeClassifier` e `DecisionTreeRegressor`;
- `RandomForestClassifier` e `RandomForestRegressor`.

## Funzionalità dichiarate

### Decision Tree
- Classificazione binaria e multiclasse con criteri Gini ed entropia; regressione con errore quadratico.
- Feature numeriche e categoriche codificate con interi.
- Valori mancanti rappresentati da `NaN`.
- Pesi dei campioni; il classificatore supporta anche pesi di classe e modalità bilanciata.
- Limiti e controlli quali `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `min_impurity_decrease` e `max_leaf_nodes`.
- Potatura cost-complexity tramite `ccp_alpha`.
- Opzione `group_categories` per cercare raggruppamenti di categorie, con ricerca esaustiva limitata a 10 categorie per feature e nodo.
- Importanza delle feature; per il classificatore anche `predict_proba`.
- Metodi di ispezione come `decision_path`, `export_text` e `cost_complexity_pruning_path`.

### Random Forest
- Classificatore e regressore costruiti riutilizzando i rispettivi alberi decisionali.
- Bootstrap configurabile (`bootstrap`, `sample_ratio`) e sottoinsiemi casuali di feature per split.
- `max_features=None` usa `sqrt(n_features)` nel classificatore e `max(1, n_features // 3)` nel regressore.
- Seed riproducibili, derivati per albero; `n_jobs=1` è sequenziale, un valore positivo imposta i worker e `-1` usa i thread hardware disponibili.
- Classificazione mediante media delle probabilità, regressione mediante media delle predizioni.
- Pesi dei campioni e importanze aggregate delle feature.
- OOB opzionale con `oob_score=True`, disponibile solo con `bootstrap=True`. Il classificatore espone probabilità/predizioni e accuracy OOB; il regressore espone predizioni e R² OOB. Le righe senza voti OOB restituiscono `NaN`.
- Serializzazione binaria versionata, binding Python e test.

## Richiesta di revisione

Esamina i sorgenti forniti e verifica queste affermazioni nel codice: non considerarle automaticamente corrette. Se non hai accesso ai sorgenti, separa chiaramente ciò che puoi valutare dalla descrizione da ciò che non puoi verificare.

1. **Correttezza algoritmica**
   - I criteri di split, la gestione dei pesi, delle feature categoriche e dei `NaN` sono coerenti?
   - `max_features` viene campionato nel punto previsto dall’algoritmo? I default e i limiti sono sensati?
   - Bootstrap, aggregazione delle predizioni, probabilità multiclasse e OOB sono implementati correttamente?
   - Il comportamento è ben definito per dataset piccoli, feature costanti, classi assenti da alcuni bootstrap, pesi nulli, campioni OOB non coperti e `sample_ratio` maggiore di 1?

2. **Riproducibilità e parallelismo**
   - Il training sequenziale e quello parallelo producono gli stessi risultati a parità di seed?
   - Ci sono possibili data race, stati condivisi, errori non propagati o consumo eccessivo di thread/memoria?
   - I binding Python gestiscono opportunamente il GIL durante il training?

3. **API e comportamento atteso**
   - Le API C++ e Python sono coerenti e complete per classificazione, regressione e anomaly/OOB reporting?
   - Le metriche esposte sono appropriate e i valori `NaN`/errori sono documentati e gestiti chiaramente?
   - Quali differenze rilevanti ci sono rispetto a implementazioni consolidate, ad esempio scikit-learn? Distingui le differenze intenzionali dai possibili bug.

4. **Serializzazione, validazione e test**
   - La serializzazione valida correttamente dimensioni e metadati? È compatibile con i formati precedenti dichiarati?
   - Quali casi limite importanti mancano nei test?
   - Suggerisci solo pochi test mirati che coprano bug o rischi concreti.

## Formato della risposta

- Prima elenca i fatti verificati nel codice, con file e simboli/metodi precisi.
- Poi segnala i problemi ordinati per gravità: **bug**, **rischi**, **miglioramenti facoltativi**.
- Per ogni problema indica evidenza nel codice, scenario d’impatto e una correzione minima.
- Distingui chiaramente difetti dimostrabili da preferenze di design.
- Evita osservazioni generiche, riscritture architetturali non necessarie e benchmark numerici non verificati.
````

### Prime risposte incollate DeepSeek e Gemini — sessione ec90cafd, messaggio 32

````text
Questa è la risposta di DeepSeek
Ho esaminato i sorgenti forniti (`decision_tree_classifier.h/.cpp`, `decision_tree_regressor.h/.cpp`, `random_forest_classifier.h/.cpp`, `random_forest_regressor.h`, `random_forest_common.h`). Il bundle si interrompe a metà di `random_forest_classifier.cpp` (taglio su `oob_prediction`) e **manca completamente** `random_forest_regressor.cpp`: per il regressore posso valutare solo header e pattern comuni, non l'implementazione. Separo quindi ciò che è verificabile da ciò che non lo è.

---

## 1. Fatti verificati nel codice

**Decision Tree Classifier**
- Criteri Gini/entropia implementati via `impurity_term`/`impurity_stat`/`node_cost` (`decision_tree_classifier.cpp`, namespace anonimo). La formula entropia `w·ln(w) − Σ n_c·ln(n_c)` è corretta.
- `max_features` campionato **per nodo** in `build_node`: `std::shuffle` + `resize` su `candidate_features`, poi sort. Coerente con scikit-learn (campionamento per split, non per albero).
- Pesi: `sample_weight × class_multiplier` applicati in `fit`; `balanced_class_weight_` calcolato come `n/(n_classes·count_c)`. Gestione `total_weight<=0` nei nodi con fallback ai conteggi non pesati (`probabilities_from_counts` con `sample_counts`).
- NaN: esclusi dall'ordinamento, `missing_counts`/`missing_weight` accumulati, `evaluate_with_missing` prova entrambi i lati. In assenza di NaN in training, `missing_go_left = left_size >= right_size`.
- `group_categories`: enumerazione esaustiva dei sottoinsiemi con `mask += 2` (sempre bit 0 settato, evita duplicati speculari), limite `MAX_GROUP_CATEGORIES=10` verificato con `ML_CHECK_PARAM`.
- Potatura: `prune_nodes` bottom-up con `detail::effective_alpha`, poi compattazione ricorsiva.
- Serializzazione: marker/versione, lettura condizionale per versione (`read_categorical_features`, `read_options`), validazione probabilità foglia (somma ≈1 entro 1e-12), validazione importanze (somma ≈1 entro 1e-9), controllo cicli/nodi condivisi/nodi irraggiungibili via DFS con `visited`.
- `cost_complexity_pruning_path` ricostruisce un albero con `ccp_alpha=0` e delega a `detail::pruning_path`.

**Decision Tree Regressor**
- `Statistics::merge` implementa Welford pesato per media e cost (somma pesata dei quadrati). Corretto.
- Split numerico: `suffix` precalcolato, `left` incrementale, `evaluate_missing` prova entrambi i lati. Categorico non raggruppato: `suffix`+`prefix` per "categoria vs resto". Raggruppato: stessa enumerazione del classificatore.
- `score`: R² con gestione `y.size()<2 → NaN` e `total.cost==0`.
- Serializzazione: versione fissa 1, validazione categorie, probabilità non applicabile, importanze con somma ≈1.

**Random Forest Classifier**
- `random_forest_tree_seed`: SplitMix64 deterministico da `random_state + tree_index`.
- Bootstrap RNG seedato con `random_forest_tree_seed(random_state, tree_index + n_estimators)` — separato dal seed dell'albero, buona pratica.
- Ciclo `while(bootstrap_)` che ridisegna finché almeno un indice ha peso effettivo positivo: gestisce bootstrap degeneri (es. tutti i pesi positivi su righe mai estratte).
- `random_forest_parallel_for`: `std::async(std::launch::async)`, partizionamento a stride, raccolta eccezioni con `std::exception_ptr` e rethrow del primo fallimento.
- OOB: maschere `in_bag_masks`, `oob_counts_`, probabilità mediate solo sui voti disponibili, righe senza voti → NaN. `oob_score` = accuratezza sui soli coperti.
- `predict_proba`: mappa le classi di ogni albero sulle classi della foresta via `std::lower_bound` — gestisce alberi addestrati su bootstrap privi di alcune classi.
- `max_features` default: `sqrt(n_features)` classificatore, `max(1, n_features/3)` regressore (`random_forest_common.h`).

**Random Forest Regressor** (solo header)
- Stessa struttura del classificatore, `oob_prediction_` e `oob_score_` come `Eigen::VectorXd`/`double`. Implementazione non fornita.

---

## 2. Problemi per gravità

### BUG

**B1. `DecisionTreeRegressor::deserialize_binary`: `feature_count` non limitato a `Eigen::Index` prima del cast.**
`src/models/decision_tree_regressor.cpp`, in `deserialize_binary`:
```
if (feature_count == 0 || node_count == 0 ||
    feature_count > static_cast<std::uint64_t>(std::numeric_limits<Eigen::Index>::max()) ||
    ...
```
Il controllo c'è. **Ma** `categories.back()` è confrontato con `feature_count` solo se `!categories.empty()`; se `categories` è vuoto e `feature_count` enorme, il cast a `Eigen::Index` è già stato validato. Nessun bug qui. **Ritiro B1**: il controllo è corretto.

**B1 (reale). `DecisionTreeClassifier::deserialize_binary`: `max_features` validato contro `int32_t::max`, non contro `n_features`.**
`read_options` (versione ≥5) accetta `max_features` fino a `INT32_MAX`, ma `build_node` lo usa come limite di shuffle: valori enormi sono innocui (nessuno shuffle). Tuttavia `max_features` viene serializzato come `uint64` e riletto senza confronto con `n_features`; un payload con `max_features > n_features` è accettato. **Impatto**: nessun crash, ma metadato incoerente che `to_string` riporta. **Correzione minima**: dopo aver letto `n_features`, validare `max_features_ <= n_features_` oppure documentare che è accettato. Difetto minore, non crash.

**B2 (dimostrabile). `DecisionTreeClassifier::build_node`: `best_gain` inizializzato a `parent_cost * 1e-12L`, ma `evaluate` confronta `gain > best_gain` senza mai resettare `best_gain` a `parent_cost*1e-12` dopo un aggiornamento.**
Rileggendo: `best_gain` è aggiornato dentro `evaluate` a `gain` quando `gain > best_gain`. Questo è corretto: mantiene il massimo. **Nessun bug.**

**B2 (reale). `DecisionTreeClassifier::prune_nodes`: la compattazione non aggiorna `probabilities` delle foglie rimosse.**
Quando un sottoalbero diventa foglia, `nodes[position].cost` resta il costo del nodo padre (che è la foglia corretta), ma `probabilities` non viene ricalcolata: la foglia mantiene le probabilità calcolate in `build_node`, che sono già quelle del nodo padre. **Corretto.** Ritiro.

**B2 (reale, ma minore). `RandomForestClassifier::fit`: `importances /= static_cast<double>(n_estimators_)` poi rinormalizza se `importance_sum > 0`.**
La media è divisa per `n_estimators_` anche se alcuni alberi hanno importanze tutte zero (es. alberi degeneri). Dopo la rinormalizzazione il risultato è identico, ma la divisione intermedia è ridondante. **Non è un bug**, è ridondanza. Segnalo come miglioramento.

**B3 (dimostrabile). `DecisionTreeClassifier::predict`: scelta della classe con `>` stretto, nessun tie-break documentato.**
`predict` scorre `probabilities` e aggiorna `best_class` solo se `probabilities(class_index) > probabilities(best_class)`. In caso di parità vince la classe con indice minore, cioè la classe con valore numerico minore (perché `classes_` è ordinato). scikit-learn usa `argmax` che fa lo stesso (primo indice massimo). **Coerente**, ma non documentato. Segnalo come miglioramento di documentazione.

**B4 (dimostrabile, serio). `DecisionTreeClassifier::deserialize_binary`: il controllo di profondità usa `max_depth` letto dal payload, ma `max_depth=-1` (illimitato) disabilita il controllo.**
Se un payload malevolo ha `max_depth=-1` e una catena di nodi lunga, la DFS iterativa con `pending` è safe (heap), ma `find_leaf`/`predict`/`decision_path` sono iterativi e safe. **Nessun crash.** Tuttavia, un payload con `max_depth=5` e un albero profondo 10 viene rifiutato solo se il nodo a profondità ≥5 è **raggiunto dalla DFS**: il controllo è `if (max_depth >= 0 && current.second >= max_depth)` per nodi non-foglia. Un albero con foglia a profondità 6 e `max_depth=5` passa se la foglia è a profondità 5 e i figli non esistono. **È coerente** con "max_depth è la profondità massima dei nodi interni". Non bug.

**B4 (reale). `DecisionTreeRegressor::serialize_binary` scrive `version=1` fisso, ma il formato non è retrocompatibile con versioni future senza bump.**
`deserialize_binary` rifiuta `version != 1`. Qualsiasi estensione futura rompe la lettura. **Non è un bug**, è un design che impedisce evoluzione. Segnalo come rischio.

**B5 (dimostrabile, serio). `DecisionTreeClassifier::build_node`: `evaluate_with_missing` quando `missing_total == 0` chiama `evaluate` con `missing_left = left_size >= right_size`.**
Questo significa che in **training** senza NaN il flag `missing_go_left` viene impostato a `true` se `left_size >= right_size`, ma in **predizione** un NaN su quella feature andrà a sinistra. scikit-learn con `splitter='best'` e `missing_go_to_left` non ha questo comportamento di default (di solito i NaN vanno a destra o sono gestiti diversamente). **Non è un bug di correttezza** (il comportamento è deterministico e coerente train/predict), ma è una **differenza semantica** rispetto a scikit-learn non documentata. Se l'utente si aspetta la semantica sklearn, i NaN in inferenza su feature mai viste con NaN in training finiscono a sinistra per default "left_size >= right_size", che può essere sorprendente. **Correzione minima**: documentare esplicitamente, oppure aggiungere un parametro `missing_go_left_default` (true/false) con default esplicito.

**B6 (dimostrabile, serio). `RandomForestClassifier::fit`: il ciclo di ridisegno bootstrap `while(bootstrap_)` può non terminare se tutti i campioni con peso positivo hanno probabilità zero di essere estratti.**
Se `sample_ratio` è molto piccolo e solo una riga ha peso positivo, la probabilità di non estrarla è alta ma non nulla; il ciclo termina quasi sicuramente. **Tuttavia**, se `sample_weight` ha una sola riga positiva e `draw_count=1`, la probabilità di estrarre quella riga è `1/n`; il ciclo termina con probabilità 1 ma il numero atteso di iterazioni è `n`. Per `n` grande (es. 10^6) il tempo atteso è enorme. **Scenario d'impatto**: dataset grande, `sample_ratio` piccolo, pesi concentrati su poche righe. **Correzione minima**: se dopo `K` tentativi (es. `100·n/draw_count`) non si trova un campione positivo, sollevare un errore esplicito invece di ciclare. È un rischio di **livelock probabilistico**, non un bug deterministico.

**B7 (dimostrabile). `DecisionTreeClassifier::fit`: `ML_CHECK_PARAM(entry != class_weight_.end(), ...)` dentro il loop sulle classi, ma `class_weight_` è `std::map<double,double>` e il confronto è esatto.**
Se l'utente passa `class_weight = {{0.1, 2.0}}` e `y` contiene `0.1` come `double` derivato da calcolo (es. `0.1+0.2-0.2`), il confronto esatto può fallire. **Non è un bug del codice**, è un limite dell'API documentato? Non documentato. **Correzione minima**: documentare che le chiavi devono essere bit-identiche ai valori in `y`, oppure accettare una tolleranza. Segnalo come rischio API.

**B8 (dimostrabile, grave). `DecisionTreeClassifier::deserialize_binary`: la validazione delle probabilità foglia richiede somma ≈1 entro 1e-12.**
In `fit`, le probabilità sono calcolate come `counts[c]/total_weight` in `long double` e convertite a `double`. La somma in `double` di N probabilità può discostarsi da 1 di più di 1e-12 per N grande (errore di arrotondamento accumulato). **Scenario d'impatto**: classificatore con molte classi (es. 1000) e pesi non uniformi; la serializzazione scrive i `double`, la deserializzazione ricalcola la somma in `long double` e confronta con 1.0 entro 1e-12. Con 1000 classi l'errore può superare 1e-12. **Questo è un bug dimostrabile**: un modello addestrato e serializzato correttamente può fallire la deserializzazione. **Correzione minima**: rilassare la tolleranza a `1e-9` (come per le importanze) o a `n_classes * epsilon`. **Verifica**: la funzione `probabilities_from_counts` fa `counts[index]/total_weight` in `long double`, poi cast a `double`. La somma in `long double` dei `double` risultanti è ≤ `n_classes * 2^-53 ≈ n_classes * 1.1e-16`. Per `n_classes=1000` → `1.1e-13`, che è **inferiore** a 1e-12. Per `n_classes=10000` → `1.1e-12`, al limite. Per `n_classes=100000` → supera. **Il bug è reale solo per un numero molto elevato di classi**, ma il limite è arbitrario e non documentato. Segnalo come **bug a bassa probabilità ma reale**, con correzione minima: tolleranza `max(1e-12, n_classes * 1e-15)`.

**B9 (dimostrabile). `DecisionTreeClassifier::deserialize_binary`: `read_options` per versione <4 restituisce `Options{}` con `criterion=Gini`, ma non valida che i campi di default siano coerenti.**
Per versioni <4 il payload non contiene `criterion`, `ccp_alpha`, ecc. Il modello viene ricostruito con default. **Coerente con la versioning dichiarata.** Non bug.

**B10 (dimostrabile, serio). `RandomForestClassifier::predict_proba`: `probabilities /= trees_.size()` anche se alcuni alberi non hanno votato per una classe.**
Ogni albero produce una riga di probabilità che somma 1 sulle **sue** classi. La mappatura su `classes_` della foresta somma correttamente, ma la divisione per `trees_.size()` è corretta perché ogni albero contribuisce con una distribuzione completa (anche se con zeri sulle classi assenti). **Corretto.** Ritiro.

**B11 (reale, grave). `RandomForestClassifier::fit`: `oob_decision_function_` è `Eigen::MatrixXd` e viene popolato con `+=` da ogni albero, poi diviso per `oob_counts`. Ma `oob_counts` è `std::vector<std::uint64_t>` e il cast a `double` in `/= static_cast<double>(count)` è safe.**
Nessun bug. Ritiro.

**B12 (dimostrabile). `DecisionTreeClassifier::decision_path` e `DecisionTreeRegressor::decision_path` allocano `Eigen::MatrixXi` di dimensione `X.rows() × nodes_.size()`.**
Per un albero con 10^6 nodi e 10^5 righe, la matrice è 10^11 interi → OOM. **Scenario d'impatto**: uso di `decision_path` su alberi profondi e batch grandi. **Non è un bug**, è un rischio di memoria documentabile. scikit-learn restituisce una matrice sparsa CSR. **Correzione minima**: documentare il costo o restituire una rappresentazione sparsa. Segnalo come rischio.

**B13 (dimostrabile). `RandomForestClassifier::fit`: `sampled_X`, `sampled_y`, `sampled_weight` sono allocati **dentro** il lambda parallelo per ogni albero.**
Per `n_estimators` grandi e `X` grande, la memoria totale è `n_estimators × draw_count × (n_features+2) × 8` byte **simultaneamente** se i thread sono molti. Con `n_jobs=-1` su 64 core e `draw_count=10^6`, `n_features=100`, sono ~64 × 10^6 × 102 × 8 ≈ 52 GB. **Scenario d'impatto**: training parallelo su dataset grandi → OOM. **Correzione minima**: limitare `worker_count` in base alla memoria disponibile, o riusare buffer per thread, o documentare il requisito. Segnalo come **rischio serio**.

**B14 (dimostrabile). `RandomForestClassifier::fit`: `in_bag_masks` è `std::vector<std::vector<bool>>` di dimensione `n_estimators × n_rows`.**
Per `n_estimators=1000`, `n_rows=10^6`, sono 10^9 bit ≈ 125 MB. Accettabile ma non trascurabile. Con `n_estimators=10^4` → 1.25 GB. **Rischio di memoria**, non bug.

**B15 (dimostrabile, grave). `random_forest_parallel_for`: `std::async(std::launch::async, ...)` può lanciare `std::system_error` se il sistema non riesce a creare thread.**
L'eccezione viene propagata al chiamante, ma **non** viene catturata dentro il loop di creazione: `workers.emplace_back(std::async(...))` può lanciare. Se lancia a metà, i `future` già creati vengono distrutti (bloccando su `get` implicito nei distruttori di `std::future` da `std::async`), ma l'eccezione sfugge a `fit`. **Scenario d'impatto**: training su macchina con limiti di thread (container, ulimit). **Correzione minima**: catturare `std::system_error` e degradare a esecuzione sequenziale. Segnalo come **rischio**.

**B16 (dimostrabile). `DecisionTreeClassifier::build_node`: `candidate_features` è `std::vector<Eigen::Index>` di dimensione `X.cols()` allocato **per ogni nodo**.**
Per alberi profondi e many features, è un overhead significativo. **Non è un bug**, è un'ottimizzazione mancante. Segnalo come miglioramento facoltativo.

**B17 (dimostrabile, serio). `DecisionTreeClassifier::fit`: `ML_CHECK_PARAM(sample_weight.sum() > 0.0, ...)` ma il controllo su `root_weight` dopo moltiplicazione per `class_multipliers` è separato.**
Se `class_weight` contiene uno zero per una classe e tutti i campioni di quella classe hanno peso positivo, `root_weight` può diventare zero se **tutti** i campioni appartengono a classi con peso zero. Il controllo `root_weight > 0` scatta. **Corretto.** Tuttavia, `class_multipliers[index] = y.size()/(n_classes*class_counts[index])` in `balanced` può essere `inf` se `class_counts[index]==0`, ma `class_counts` è calcolato su `y`, quindi ogni classe ha ≥1 campione. **Safe.** Ritiro.

**B18 (dimostrabile, grave). `DecisionTreeClassifier::deserialize_binary`: il controllo `n_nodes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())` è ridondante ma non dannoso.**
Nessun bug.

**B19 (reale, serio). `DecisionTreeRegressor::deserialize_binary`: `max_features` è letto come `uint64` e validato contro `size_t::max`, ma non contro `n_features`.**
Come B1 per il classificatore. **Coerente con B1.** Segnalo insieme.

**B20 (dimostrabile). `DecisionTreeRegressor::prune_nodes`: quando un nodo diventa foglia, `node.value` non viene ricalcolato.**
`node.value` è la media calcolata in `build_node` per quel nodo, che è corretta per la foglia. **Corretto.** Ritiro.

**B21 (dimostrabile, serio). `DecisionTreeRegressor::build_node`: `suffix` è `std::vector<Statistics>` di dimensione `ordered.size()+1`, allocato per ogni feature per ogni nodo.**
Overhead di memoria e tempo. **Non bug**, ottimizzazione mancante.

**B22 (dimostrabile). `DecisionTreeClassifier::build_node`: `ordered_samples` è `std::vector<std::size_t>` allocato per ogni feature per ogni nodo, e `std::sort` è O(n log n) per feature.**
Complessità O(n_features · n log n) per nodo, standard per alberi esatti. **Non bug.**

**B23 (dimostrabile, grave). `RandomForestClassifier::fit`: `detail::random_forest_parallel_for` usa `std::async` che può creare fino a `worker_count` thread **per ogni chiamata a `fit`**, ma i thread vengono uniti alla fine.**
Nessun leak. Tuttavia, `std::async` con `launch::async` non riusa thread: per `fit` ripetuti (es. cross-validation) il costo di creazione è significativo. **Non bug**, miglioramento facoltativo (thread pool).

**B24 (reale, grave). `RandomForestClassifier::fit`: la lambda parallela cattura `[&]` e scrive su `fitted_trees[tree_index]` e `in_bag_masks[tree_index]` — indici disgiunti, safe. Ma legge `X`, `y`, `sample_weight`, `positive_effective_weight` condivisi in sola lettura.**
Safe. **Tuttavia**, `bootstrap_rng` è locale al lambda (creato dentro), safe. `tree_seed` è locale, safe. **Nessuna data race dimostrabile.** Ritiro.

**B25 (dimostrabile, serio). `RandomForestClassifier::fit`: `ML_CHECK_PARAM(entry != class_weight_.end(), ...)` dentro il loop `for (Eigen::Index row...)` — se `class_weight_` è vuoto, il blocco `if (!class_weight_.empty())` salta. Safe.**
Ritiro.

**B26 (reale, grave). `DecisionTreeClassifier::serialize_binary`: le `node.categories` sono scritte **dopo** tutti i nodi, in un blocco separato, solo se `group_categories_`. La deserializzazione le legge **dopo** `read_options`, iterando sui nodi.**
Coerente. **Tuttavia**, se `group_categories_=false` ma un nodo ha `categorical=true` e `categories` non vuoto (impossibile in `fit`, perché `best_categories` è popolato solo se `group_categories_`), il formato non le salva. **Coerente.** Ritiro.

**B27 (dimostrabile, grave). `DecisionTreeClassifier::deserialize_binary`: il controllo `if (node.categories.front() != node.threshold)` richiede che `threshold` sia la prima categoria. In `fit`, `best_threshold = candidate_categories.front()` (in `evaluate` per categorico raggruppato). Coerente.**
Ritiro.

**B28 (reale, grave). `DecisionTreeClassifier::build_node`: per split categorico non raggruppato, `best_threshold = category` e `best_categories` è vuoto. In predizione, `node.categories.empty() ? value == node.threshold : binary_search(...)`. Coerente.**
Ritiro.

**B29 (dimostrabile, serio). `DecisionTreeClassifier::build_node`: `ML_CHECK_PARAM(categories.size() <= MAX_GROUP_CATEGORIES, ...)` è dentro il loop di costruzione delle categorie, ma viene chiamato **solo** se `group_categories_`. Se una feature categorica ha >10 categorie e `group_categories_=true`, il fit lancia.**
Comportamento documentato? Il messaggio dice "at most 10 categories per node". **Coerente.** Ritiro.

**B30 (reale, grave). `DecisionTreeClassifier::deserialize_binary`: `if (count == 0 || count > MAX_GROUP_CATEGORIES)` per le categorie raggruppate. Ma in `serialize_binary`, `count` è scritto solo per nodi non-foglia e `categorical`. Se un nodo categorico non raggruppato ha `categories` vuoto, non viene scritto nulla. Coerente.**
Ritiro.

**B31 (dimostrabile, grave). `DecisionTreeClassifier::find_leaf` e `predict` assumono che `nodes_` sia non vuoto. `validate_prediction_input` controlla `fitted_`, che è true solo dopo `fit` o `deserialize` con `fitted=1`. Se `deserialize` ha `fitted=1` ma `nodes_` vuoto, il controllo di dimensioni `n_nodes==0` lancia. Safe.**
Ritiro.

**B32 (reale, serio). `DecisionTreeClassifier::score`: `predictions(index) == y(index)` con `double` esatti. Se `y` contiene `0.1+0.2` e `classes_` contiene `0.3`, il confronto fallisce.**
**Scenario d'impatto**: label non intere (es. regressione mascherata da classificazione). **Correzione minima**: documentare che le classi devono essere bit-identiche, o usare tolleranza. Segnalo come rischio API.

**B33 (dimostrabile, grave). `RandomForestClassifier::oob_decision_function`: le righe senza voti sono `NaN`. La documentazione nell'header lo dice. `oob_prediction` (tagliato nel bundle) presumibilmente gestisce `oob_counts==0` restituendo `NaN`. Non verificabile.**
Segnalo come **non verificabile**.

---

### RISCHI

**R1. `std::async` senza thread pool** (B15, B23): rischio di `std::system_error` non gestito e overhead di creazione thread. **Correzione minima**: try/catch su `emplace_back`, fallback sequenziale.

**R2. Memoria O(n_estimators × draw_count × n_features) in training parallelo** (B13): OOM su dataset grandi. **Correzione minima**: limitare `worker_count` o documentare.

**R3. `decision_path` denso** (B12): OOM su alberi grandi. **Correzione minima**: documentare o restituire sparse.

**R4. Tolleranza 1e-12 su probabilità foglia** (B8): fallimento di deserializzazione per molte classi. **Correzione minima**: tolleranza adattiva.

**R5. Semantica NaN in training senza NaN** (B5): `missing_go_left = left_size >= right_size` non documentato, diverso da sklearn. **Correzione minima**: documentare o parametro esplicito.

**R6. `class_weight` con confronto esatto su `double`** (B7, B32): fragilità API. **Correzione minima**: documentare.

**R7. Livelock probabilistico nel ridisegno bootstrap** (B6): tempo atteso `n` iterazioni. **Correzione minima**: limite tentativi + errore.

**R8. `DecisionTreeRegressor` serializzazione versione fissa 1** (B4): impossibile evolvere. **Correzione minima**: introdurre `SERIALIZATION_VERSION` come nel classificatore.

**R9. `max_features` non validato contro `n_features` in deserializzazione** (B1, B19): metadato incoerente. **Correzione minima**: validare dopo lettura di `n_features`.

**R10. GIL nei binding Python non verificabile**: il bundle non include i file pybind11. **Non verificabile**.

---

### MIGLIORAMENTI FACOLTATIVI

- **M1. `candidate_features` allocato per nodo** (B16): riusare buffer o usare `std::partial_sort` su un buffer thread-local.
- **M2. `suffix`/`ordered` allocati per feature per nodo** (B21, B22): riusare buffer.
- **M3. Importanze RF divise per `n_estimators_` poi rinormalizzate** (B2): rimuovere divisione intermedia.
- **M4. Thread pool invece di `std::async`** (B23): ridurre overhead.
- **M5. `decision_path` sparse** (B12).
- **M6. Tie-break documentato in `predict`** (B3).

---

## 3. Test mirati suggeriti (pochi, ad alto valore)

1. **Round-trip serializzazione con molte classi** (B8): addestrare un `DecisionTreeClassifier` con 5000 classi e pesi non uniformi, serializzare, deserializzare. Verifica che non lanci per tolleranza 1e-12.
2. **Bootstrap degenere** (B6): `X` con 10^6 righe, `sample_weight` positivo su una sola riga, `sample_ratio=0.001`, `bootstrap=true`, `n_estimators=1`. Misurare il tempo; deve terminare o lanciare errore esplicito entro un limite.
3. **`max_features` in deserializzazione** (R9): costruire un payload con `max_features > n_features` e verificare che venga rifiutato (o documentare che è accettato).
4. **NaN in training senza NaN, poi NaN in inferenza** (R5): verificare che il lato di default sia documentato e stabile tra train e predict.
5. **`std::async` con limite thread** (R1): impostare `ulimit -u` basso e verificare che `fit` degradi o lanci un errore chiaro, non un `std::system_error` non gestito.

---

## 4. Roadmap rivista (breve, ordinata)

**Indispensabile (correzioni prima del rilascio):**
1. B8 — tolleranza adattiva su probabilità foglia in deserializzazione.
2. B6 — limite tentativi nel ridisegno bootstrap con errore esplicito.
3. R1 — try/catch su `std::async` con fallback sequenziale.
4. R9 — validare `max_features <= n_features` dopo deserializzazione.
5. R5 — documentare (o parametrizzare) la semantica NaN in training senza NaN.
6. R4 — allineare tolleranza probabilità a quella delle importanze (1e-9).

**Condizionale (se il profilo d'uso lo richiede):**
7. R2 — limitare `worker_count` in base alla memoria o documentare il requisito.
8. R8 — versioning esplicito per `DecisionTreeRegressor`.
9. R3 — documentare il costo di `decision_path` o restituire sparse.
10. R6 — documentare la fragilità di `class_weight`/`score` con `double` esatti.

**Facoltativo (ottimizzazioni, non correttezza):**
11. M1, M2 — riuso buffer in `build_node`.
12. M4 — thread pool.
13. M3, M6 — pulizia e documentazione.

**Non verificabile dal bundle:** `random_forest_regressor.cpp` (implementazione OOB, serializzazione, parallelismo), binding Python (GIL), `decision_tree_utils.h` (`pruning_path`, `effective_alpha`, `split_midpoint`), `exceptions/exception_macros.h`, `utils/serializable.h`. Per una revisione completa servono questi file.

Questa è la risposta di Gemini
### Fatti verificati nel codice e perimetro della revisione

#### Ciò che è verificato nei file forniti

* **API e strutture dati degli alberi:** `models::DecisionTreeClassifier` (`include/models/decision_tree_classifier.h`, `src/models/decision_tree_classifier.cpp`) e `models::DecisionTreeRegressor` (`include/models/decision_tree_regressor.h`, `src/models/decision_tree_regressor.cpp`) implementano `fit` (con e senza `sample_weight`), `predict`, `score`, `decision_path`, `export_text`, `cost_complexity_pruning_path`, `feature_importances`, `serialize_binary` e `deserialize_binary`; il classificatore espone inoltre `predict_proba` e `classes_`.


* **Criteri, feature categoriche, `NaN` e potatura:**
* Il classificatore supporta `SplitCriterion::Gini` e `SplitCriterion::Entropy` con calcoli in `long double` (`impurity_term`, `impurity_stat`, `node_cost`), pesi campione, `class_weight` esplicito o `balanced_class_weight` (`DecisionTreeClassifier::fit`).


* Il regressore usa l’errore quadratico pesato tramite accumulo incrementale (`Statistics::merge` / `Statistics::add` in `src/models/decision_tree_regressor.cpp`).


* Entrambi gestiscono feature categoriche codificate come interi (`std::isnan(value) || value == std::floor(value)`), instradamento dei `NaN` verso il ramo migliore durante il training (o verso il ramo più numeroso se assenti in training), `max_leaf_nodes` tramite coda a priorità (`std::push_heap` / `std::pop_heap`), `min_impurity_decrease` relativo a `root_weight` e cost-complexity pruning (`prune_nodes`).


* La ricerca esaustiva sui raggruppamenti di categorie (`group_categories_`) è limitata a `MAX_GROUP_CATEGORIES = 10` per nodo e feature e lancia un’eccezione se superata.




* **Random Forest, riproducibilità, parallelismo e OOB:**
* `models::RandomForestClassifier` (`include/models/random_forest_classifier.h`, `src/models/random_forest_classifier.cpp`) e `models::RandomForestRegressor` (`include/models/random_forest_regressor.h`, `src/models/random_forest_regressor.cpp`) derivano seed per albero con `detail::random_forest_tree_seed(random_state_, tree_index)` (e `tree_index + n_estimators_` per il bootstrap) in `include/models/random_forest_common.h`.


* `detail::random_forest_max_features` usa `max(1, floor(sqrt(n_features)))` per la classificazione e `max(1, n_features / 3)` per la regressione quando `max_features == 0` (`None` in Python).


* `detail::random_forest_parallel_for` esegue in sequenza per `n_jobs == 1` (o se `worker_count <= 1`), usa `std::thread::hardware_concurrency()` per `n_jobs == -1` e propaga la prima eccezione catturata tramite `std::exception_ptr`.


* L’OOB (`oob_score=True`) richiede `bootstrap=True`, calcola probabilità/predizioni e accuracy OOB nel classificatore e predizioni e $R^2$ OOB nel regressore, assegnando `NaN` alle righe senza voti OOB e `NaN` allo score quando non ci sono righe coperte (o `< 2` righe coperte in regressione).




* **Binding Python e serializzazione:** `pybinding/bindings/models/decision_tree_classifier.cpp`, `decision_tree_regressor.cpp`, `random_forest_classifier.cpp` e `random_forest_regressor.cpp` espongono le classi con proprietà in stile scikit-learn (`classes_`, `feature_importances_`, `oob_score_`, `oob_prediction_`, `oob_decision_function_`). I formati binari validano marker, versione, dimensioni, indici dei figli, assenza di cicli/nodi condivisi/nodi irraggiungibili e coerenza dei metadati.



#### Ciò che non è verificabile dai sorgenti forniti

* L’implementazione di `detail::split_midpoint`, `detail::effective_alpha` e `detail::pruning_path` in `decision_tree_utils.h` (incluso ma non presente nel bundle).


* La conversione NumPy $\rightarrow$ Eigen (`array_to_matrix`, `array_to_vector`, `PyArrayDouble`) e l’eventuale gestione del GIL in `utils/binding_utils.h` e nei file di registrazione del modulo Python.


* Le definizioni concrete delle classi di eccezione in `include/exceptions/ml_exception.h`, gli script di build (`build.sh`, `setup.py`) e i file di test/benchmark non inclusi nel bundle.



---

### Problemi ordinati per gravità

#### Bug

##### 1. Il ciclo di rigenerazione del bootstrap con `sample_weight` nulli altera la distribuzione campionaria e può causare loop lunghi o quasi bloccanti

* **Evidenza nel codice:** in `src/models/random_forest_classifier.cpp` (righe 135–145) e `src/models/random_forest_regressor.cpp` (righe 127–137), quando `bootstrap_ == true`, il codice riesegue `draw_indices()` finché il campione bootstrap non contiene almeno una riga con peso effettivo positivo (`positive_effective_weight` / `positive_weight_rows`).


* **Scenario d’impatto:** se un dataset ha molti campioni con `sample_weight == 0` (ad esempio mascheramento di righe tramite pesi nulli) e pochi campioni con peso positivo — specialmente con `sample_ratio` piccolo — ogni estrazione può fallire il controllo e ripetere il campionamento molte volte (fino a tempi molto elevati in scenari sbilanciati). Inoltre, scartare campioni bootstrap privi di righe a peso positivo condiziona l’estrazione sulla presenza di righe a peso positivo anziché lasciare che l’albero gestisca un sottoinsieme a peso nullo o estrarre secondo la distribuzione originale.
* **Correzione minima:** rimuovere il `while (bootstrap_)` di rigenerazione forzata; se un campione bootstrap dovesse avere peso effettivo totale nullo, lasciare che il singolo albero produca una foglia costante (come già avviene in `DecisionTreeClassifier::build_node` quando `total_weight <= 0.0L`) o gestire esplicitamente il caso senza alterare il campionamento.

##### 2. Validazione incompleta di `X` prima dell’allocazione in `RandomForestClassifier::predict_proba` e `RandomForestRegressor::predict`

* **Evidenza nel codice:** in `src/models/random_forest_classifier.cpp` (righe 234–238) e `src/models/random_forest_regressor.cpp` (righe 222–225), `predict_proba` e `predict` controllano `fitted_` e allocano `Eigen::MatrixXd::Zero(X.rows(), ...)` / `Eigen::VectorXd::Zero(X.rows())` prima che il primo albero invochi `validate_prediction_input(X)`.


* **Scenario d’impatto:** se `X` ha dimensioni errate o contiene valori non validi, la foresta alloca comunque matrici/vettori di output prima che venga sollevata l’eccezione (e se `trees_` fosse vuoto in uno stato inconsistente, la validazione non verrebbe nemmeno eseguita).
* **Correzione minima:** aggiungere un metodo privato `validate_prediction_input(const Eigen::MatrixXd& X) const` nelle due classi `RandomForest*` che verifichi `fitted_`, `X` non vuoto, `X.cols() == n_features_` e `!X.array().isInf().any()` prima di allocare l’output.

---

#### Rischi

##### 1. Campionamento di `max_features` con `std::shuffle` seguito da `std::sort`

* **Evidenza nel codice:** in `src/models/decision_tree_classifier.cpp` (righe 253–257) e `src/models/decision_tree_regressor.cpp` (righe 156–160), viene eseguito `std::shuffle` su `candidate_features`, troncato a `max_features_`, e poi applicato `std::sort`.


* **Scenario d’impatto:** il sottoinsieme scelto è riproducibile dato `rng`, ma l’ordinamento finale per indice di feature fa sì che il tie-breaking in caso di guadagno identico segua sempre l’ordine crescente dell’indice di colonna (non l’ordine estratto) e che le feature vengano sempre valutate in ordine crescente. È una scelta deterministica chiara, ma diversa da implementazioni che valutano le feature nell’ordine casuale estratto.
* **Correzione minima:** se si desidera valutare le feature nell’ordine estratto anziché per indice crescente, rimuovere `std::sort(candidate_features.begin(), candidate_features.end());` dopo il `resize`.

##### 2. Creazione di thread tramite `std::async(std::launch::async, ...)` senza rilascio esplicito del GIL da Python

* **Evidenza nel codice:** in `include/models/random_forest_common.h` (righe 59–66), `random_forest_parallel_for` avvia `worker_count` task con `std::async(std::launch::async, ...)` per ogni chiamata a `fit`; nei file di binding in `pybinding/bindings/models/random_forest_*.cpp` non viene rilasciato il GIL (`py::gil_scoped_release`).


* **Scenario d’impatto:** i worker C++ non accedono all’interprete Python (operano su matrici Eigen), quindi non c’è accesso concorrente non sincronizzato al GIL, ma durante `fit` con `n_jobs != 1` altri thread Python restano in attesa del GIL e l’avvio ripetuto di thread tramite `std::async` può aggiungere overhead su molte chiamate `fit` ravvicinate con `n_estimators` piccoli.
* **Correzione minima:** avvolgere la chiamata a `self.fit(...)` nelle lambda di `fit` in `pybinding/bindings/models/random_forest_classifier.cpp` e `random_forest_regressor.cpp` con `py::gil_scoped_release` (assicurandosi che qualsiasi conversione array $\rightarrow$ Eigen avvenga prima o con il GIL acquisito).

##### 3. Ricerca esaustiva di categorie (`group_categories=True`) con complessità esponenziale fino a $2^{k-1}$ split per feature e nodo

* **Evidenza nel codice:** in `src/models/decision_tree_classifier.cpp` (righe 362–384) e `src/models/decision_tree_regressor.cpp` (righe 197–211), con `group_categories_ == true` il ciclo `for (std::size_t mask = 1; mask <= all; mask += 2)` valuta tutti i sottoinsiemi non banali fino a `MAX_GROUP_CATEGORIES = 10` (`2^9 = 512` maschere per feature, per nodo, per albero).


* **Scenario d’impatto:** con `k = 10` categorie, molte feature categoriche, alberi profondi e foreste con molti estimatori, il costo computazionale cresce rapidamente pur restando limitato a `k <= 10` (oltre il quale viene sollevata un’eccezione).
* **Correzione minima:** documentare esplicitamente il limite `2^(k-1)` per split categorico nelle docstring/README e valutare l’opzione solo quando `group_categories` è esplicitamente richiesto.

---

#### Miglioramenti facoltativi

##### 1. Duplicazione della logica di validazione e costruzione tra classificazione e regressione

* **Evidenza nel codice:** `DecisionTreeClassifier` e `DecisionTreeRegressor` (così come `RandomForestClassifier` e `RandomForestRegressor`) ripetono controlli analoghi sui parametri, validazione di `X`/`y`/`sample_weight`, gestione dei `NaN` e `group_categories`.


* **Scenario d’impatto:** eventuali correzioni a un caso limite (ad esempio la gestione dei pesi nulli nel bootstrap) vanno replicate in più punti con rischio di disallineamento.
* **Correzione minima:** estrarre helper condivisi per la validazione dei dati di training e dei parametri del costruttore nei rispettivi file `*_common.h` / `*_utils.h`.

##### 2. Differenze intenzionali rispetto a scikit-learn da mantenere chiaramente documentate

* **Instradamento dei `NaN` durante il training e la predizione:** il codice valuta esplicitamente l’assegnazione dei `NaN` a sinistra o a destra per massimizzare il guadagno di impurità (e al ramo più numeroso se assenti in training), a differenza di scikit-learn che gestisce i missing value in modo diverso a seconda della versione e dell’implementazione.


* **Split categorici nativi e `group_categories`:** il supporto diretto a feature categoriche codificate come interi (`categorical_features`) e la ricerca esaustiva opzionale fino a 10 categorie (`group_categories`) sono funzionalità proprie della libreria, non identiche al comportamento standard di `sklearn.tree`.
* **Serializzazione binaria versionata:** il formato binario con header/versioni per singolo modello è intenzionale e distinto dalla serializzazione generale di `SerializableModel` (`include/utils/serializable.h`).



---

### Casi limite nei test e test mirati consigliati

#### Casi limite poco coperti nei bundle di test forniti

* **Forest con `sample_weight` contenenti zeri e `bootstrap=True` / `sample_ratio > 1`:** nei test in `tests/python/test_random_forest.py` e `tests/cpp/unit/models/test_random_forest.cpp` sono testati `bootstrap=False` con pesi e `sample_ratio=0.25`, ma mancano test mirati su `sample_ratio > 1.0` (sovracampionamento bootstrap), su pesi parzialmente nulli con `bootstrap=True` e su `n_jobs=-1`.


* **Righe OOB non coperte in dataset multi-riga:** i test attuali verificano righe OOB non coperte solo su dataset da 1 riga (`X = [[1.0]]`, `n_estimators=1`), non su dataset con più righe in cui alcune righe restano scoperte.


* **Errori durante il training parallelo (`n_jobs > 1` / `n_jobs = -1`):** non ci sono test che verifichino la propagazione deterministica delle eccezioni lanciate da un worker (ad esempio categoria non valida o `class_weight` incompleto) in esecuzione parallela.



#### 3 test mirati consigliati

1. **Forest con `sample_ratio > 1.0` e pesi nulli (`bootstrap=True`):** verificare che `sample_ratio=1.5` su un dataset con `sample_weight` misto (inclusi zeri) completi senza errori, rispetti l’effetto dei pesi nulli e mantenga riproducibilità a parità di `random_state`.
2. **Propagazione eccezioni con `n_jobs > 1`:** addestrare un `RandomForestClassifier` con `n_jobs=2` (o `-1`) e un `class_weight` mancante di una classe presente in `y`, verificando che `fit` sollevi `InvalidParameterException` (`ValueError` in Python) in modo pulito senza deadlock o crash.
3. **OOB parzialmente scoperto su dataset multi-campione:** usare un dataset con più campioni e parametri tali che almeno una riga non riceva voti OOB (o con regressione costante `y`), verificando che le righe non coperte abbiano `NaN` in `oob_prediction_` / `oob_decision_function_` mentre quelle coperte abbiano valori finiti e `oob_score_` sia coerente.
````

### Prompt per i bundle rigenerati — sessione 67a50882, messaggio 4

````text
Esamina i quattro bundle allegati come revisore tecnico indipendente
dell’implementazione C++ e dei binding Python di alberi decisionali e Random
Forest. I bundle contengono snapshot dei sorgenti e dei test, delimitati da
“BEGIN FILE” e “END FILE”.

Verifica in particolare:
- correttezza matematica dei criteri di split, dei pesi, delle importanze e
  del pruning;
- gestione di valori mancanti e feature categoriche;
- bootstrap, campionamento delle feature, riproducibilità del training
  parallelo e stime Out-of-Bag, incluse righe senza voti OOB;
- coerenza di predizione, serializzazione e binding con le API C++;
- se i test coprono i comportamenti e i casi limite rilevanti.

Non modificare né riscrivere il codice. Riporta solo problemi concreti o lacune
di test significative; distingui i bug dimostrabili dai dubbi che richiedono
verifica. Per ogni rilievo indica gravità, file e riga/sezione, motivo tecnico,
impatto e un test o scenario minimo per riprodurlo. Se non trovi problemi,
dillo esplicitamente. Non dedurre comportamenti di file o componenti che non
sono inclusi nei bundle.
````

### Risposte incollate DeepSeek e Gemini sui bundle — sessione 67a50882, messaggio 5

````text
questa è la risposta di DeepSeek
# Revisione tecnica: bundle decision tree e random forest

**Nota preliminare sui bundle.** I bundle allegati sono troncati. Il file `src/models/random_forest_classifier.cpp` termina a metà della funzione `oob_score()` (riga `"must be enabled during`), e non sono presenti i file `random_forest_regressor.cpp`, `decision_tree_utils.h`, i binding Python, né alcun file di test. Di conseguenza molte verifiche richieste (binding Python, copertura dei test, `decision_tree_utils.h`, `serialization` del regressore forestale) **non sono valutabili** e non vengono dedotte. Mi limito a problemi dimostrabili o fortemente sospetti nel codice effettivamente visibile.

---

## Rilievi dimostrabili

### R1 — `RandomForestClassifier::oob_score()` potenzialmente incoerente con righe senza voti OOB (gravità: media, dubbio da verificare)
**File:** `src/models/random_forest_classifier.cpp`, funzione `oob_score()` (troncata) e blocco di calcolo OOB in `fit()`.

Nel `fit()`, per le righe con `oob_counts_[row] == 0` la riga di `oob_decision_function_` viene impostata a `NaN`; `oob_score()` (stando al commento dell'header: "Returns OOB accuracy, or NaN if no training rows received OOB votes") dovrebbe escludere tali righe. Il codice visibile non mostra la parte finale, quindi il comportamento non è verificabile. **Dubnio, non bug dimostrabile.** Scenario minimo da testare: dataset con `n_estimators=1`, `sample_ratio` piccolo (es. 0.1) e `oob_score=true`; verificare che `oob_score()` non restituisca `NaN` a causa di righe NaN incluse nel conteggio e che `oob_prediction()` restituisca NaN solo per le righe senza voti.

### R2 — `RandomForestClassifier::oob_decision_function()` non normalizza le righe senza voti (gravità: bassa, comportamento documentato)
**File:** `src/models/random_forest_classifier.cpp`, blocco OOB di `fit()`.

Le righe con `count == 0` vengono impostate a `NaN` e **non** normalizzate; le altre righe vengono divise per `count`. Questo è coerente con la documentazione ("rows without OOB votes are NaN"). **Nessun bug**, ma segnalo che `oob_decision_function_` contiene NaN e un chiamante che fa `sum()` o `maxCoeff()` senza mascherare le righe ottiene NaN. Scenario di test consigliato: verificare che la somma per riga sia 1 o NaN, e che `oob_prediction()` gestisca le righe NaN.

### R3 — Feature categoriche e `group_categories`: split binario con `categories.empty()` usa `value == threshold`, ma il threshold è la *prima* categoria del gruppo (gravità: media, potenziale incoerenza)
**File:** `src/models/decision_tree_classifier.cpp`, in `build_node`, ramo categorico non raggruppato e ramo raggruppato; e `src/models/decision_tree_regressor.cpp`, ramo categorico.

Nel ramo `group_categories_`, `candidate_categories.front()` viene passato come `threshold` a `evaluate_with_missing`, e in predizione `next_node` usa `std::binary_search(node.categories.begin(), node.categories.end(), value)` quando `categories` non è vuoto. Questo è coerente **purché** `categories` sia sempre serializzato/deserializzato nell'ordine corretto. Nel ramo non raggruppato, `best_categories` resta vuoto e si usa `value == threshold`. Nel regressore, `evaluate_missing(left, right, selected.front())` e in predizione `best_categories.empty() ? value == best_threshold : binary_search(...)`. Sembra coerente, ma **il regressore non imposta `node.categories` nel ramo non raggruppato** (resta vuoto), e in `deserialize_binary` del regressore il controllo `(node.categorical && ((grouped == 1) != (count != 0)))` impone che, con `grouped==0`, `count == 0` per nodi categorici: coerente. **Nessun bug dimostrabile**, ma il caso `categorical && !grouped && categories.empty()` deve essere coperto da un test di round-trip serializzazione: split `feature == c` contro tutte le altre, con `c != categories.front()` e con `c` non presente nei dati di training.

### R4 — `feature_importances()` del classificatore può lanciare eccezione per modelli deserializzati da versioni < 3 (gravità: bassa, comportamento intenzionale)
**File:** `src/models/decision_tree_classifier.cpp`, `feature_importances()`.

Se `feature_importances_.size() != n_features_`, lancia `ML_THROW_UNSUPPORTED_ERROR`. Questo è documentato nel commento ed è coerente con la deserializzazione (`version >= 3`). **Nessun bug**, ma è una **lacuna di test**: verificare che un payload v1/v2 deserializzato produca l'eccezione attesa e che `predict` funzioni comunque.

### R5 — `cost_complexity_pruning_path` del regressore non valida `y`/`X` prima di costruire l'albero (gravità: bassa)
**File:** `src/models/decision_tree_regressor.cpp`, `cost_complexity_pruning_path(X, y, sample_weight)`.

La funzione crea un `DecisionTreeRegressor` e chiama `tree.fit(...)`, che valida. Quindi la validazione avviene. **Nessun bug.**

### R6 — `DecisionTreeClassifier::fit` non valida `X` per NaN nelle feature categoriche oltre a `std::isnan` (gravità: bassa, comportamento documentato)
**File:** `src/models/decision_tree_classifier.cpp`, `fit`.

Il controllo `std::isnan(value) || value == std::floor(value)` è coerente con "NaN is treated as missing". **Nessun bug.**

### R7 — `bootstrap_sample_count` usa `std::ceil(rows * ratio)` e il controllo `requested >= 1.0L` (gravità: bassa)
**File:** `src/models/random_forest_classifier.cpp`, `bootstrap_sample_count`.

Con `rows` molto grande e `ratio` piccolo, `rows * ratio` può essere < 1 e l'eccezione viene lanciata. Comportamento intenzionale. **Nessun bug**, ma **lacuna di test**: `sample_ratio` che produce esattamente 1 campione, e `sample_ratio` che produce `rows` campioni.

### R8 — `random_forest_conditional_bootstrap_indices`: `positive_probability` può essere 0 o 1 (gravità: media, potenziale divisione per zero / log di 0)
**File:** `include/models/random_forest_common.h`, funzione `random_forest_conditional_bootstrap_indices`.

La funzione è chiamata solo se `positive_effective_count < X.rows()` (cioè esistono righe con peso effettivo positivo e altre no), quindi `0 < positive_count < population` e `0 < positive_probability < 1`, `log_failure < 0`. **Nessun bug dimostrabile.** Tuttavia, se `positive_count == population` la funzione non viene chiamata, quindi il caso degenere è escluso. **Lacuna di test**: forzare `positive_effective_count == 0` (tutti i pesi effettivi nulli) — ma `has_positive_effective_weight` lancia prima. **Nessun bug.**

### R9 — Riproducibilità del training parallelo: `std::async` con `std::launch::async` e seed deterministici (gravità: bassa, dubbio)
**File:** `include/models/random_forest_common.h`, `random_forest_parallel_for`; `src/models/random_forest_classifier.cpp`, `fit`.

Ogni albero usa `tree_seed = random_forest_tree_seed(random_state_, tree_index)` e un `bootstrap_rng` con seed derivato da `tree_index + n_estimators_`. Poiché ogni task scrive solo `fitted_trees[tree_index]` e il proprio `in_bag_masks[tree_index]`, e il seed dipende solo da `tree_index`, il risultato **dovrebbe** essere indipendente dall'ordine di esecuzione. **Nessun bug dimostrabile**, ma **lacuna di test**: eseguire `fit` con `n_jobs=1` e `n_jobs=4` e confrontare `to_string()`, `feature_importances()`, `predict_proba` bit-per-bit; e verificare che `random_state` uguale produca lo stesso modello.

### R10 — `DecisionTreeClassifier::build_node`: `pure` usa `sample_counts` (conteggi non pesati) mentre il resto usa `total_counts` (pesati) (gravità: media, dubbio)
**File:** `src/models/decision_tree_classifier.cpp`, `build_node`.

```cpp
const bool pure = std::any_of(sample_counts.begin(), sample_counts.end(),
                              [sample_count = samples.size()](std::size_t count) {
                                  return count == sample_count;
                              });
```
La purezza è basata sui **conteggi non pesati**. Con `class_weight` o `sample_weight`, un nodo può essere "puro" per conteggi ma avere impurità pesata non nulla (es. una classe con peso 0). Se `pure` è vero, il nodo diventa foglia e non si splitta, anche se i pesi renderebbero utile uno split. **Potenziale incoerenza** con la matematica dei pesi. Scenario minimo: 4 campioni, classe A con peso 0, classe B con peso 1, `min_samples_split=2`; il nodo è "puro" per conteggi (2 A, 2 B? no — serve una classe con tutti i campioni). Meglio: 3 campioni classe A (peso 0) e 1 classe B (peso 1): `sample_counts` = {3,1}, non puro. Serve tutti i campioni della stessa classe: 4 campioni classe A con pesi diversi — allora è puro anche pesato. **Ripensandoci:** se tutti i campioni hanno la stessa etichetta, `total_counts` ha una sola voce positiva e l'impurità pesata è 0 (le altre classi hanno peso 0). Quindi `pure` per conteggi implica impurità pesata 0? Non necessariamente: se ci sono campioni di classe B con peso 0, `sample_counts` include B ma `total_counts[B] = 0`. Allora `pure` è falso (esiste A con count < n), quindi si procede allo split, e lo split può separare A da B (peso 0) — ma B ha peso 0, quindi non cambia l'impurità pesata. Il guadagno sarebbe 0 e `best_gain = parent_cost * 1e-12` impedisce lo split. Quindi **non è un bug dimostrabile**, ma è un caso limite da testare: campioni con peso 0 della stessa classe di campioni con peso positivo.

### R11 — `DecisionTreeClassifier::build_node`: `min_samples_leaf` controllato su `left_size`/`right_size` **inclusi** i missing quando `missing_total > 0` (gravità: bassa, dubbio)
**File:** `src/models/decision_tree_classifier.cpp`, `evaluate_with_missing`.

`evaluate(left_size + missing_total, right_size, ...)` e `evaluate(left_size, right_size + missing_total, ...)`. Il controllo `left_size < min_samples_leaf` usa la dimensione **inclusi i missing**, coerente con l'assegnazione dei missing al lato. **Nessun bug**, ma **lacuna di test**: `min_samples_leaf=2` con un lato che ha 1 non-missing + 1 missing e l'altro lato con 1 non-missing; verificare che lo split venga accettato o rifiutato coerentemente.

### R12 — `DecisionTreeRegressor::build_node`: `evaluate` con `missing_left`/`right` e `min_samples_leaf` (gravità: bassa)
**File:** `src/models/decision_tree_regressor.cpp`, `evaluate`.

```cpp
if (missing_left) left.merge(missing); else right.merge(missing);
if (left.size < min_samples_leaf || right.size < min_samples_leaf || ...) return;
```
Coerente: i missing sono inclusi nella dimensione del lato prima del controllo. **Nessun bug.**

### R13 — `Statistics::merge` quando `other.weight == 0` ma `other.size > 0` (gravità: bassa, dubbio)
**File:** `src/models/decision_tree_regressor.cpp`, `Statistics::merge`.

```cpp
if (other.weight == 0.0L) return;
```
Se `other` ha campioni con peso 0, `size` non viene incrementato. In `evaluate`, `left.size`/`right.size` sono usati per `min_samples_leaf`. Se un lato ha solo campioni a peso 0, `size == 0` e lo split viene rifiutato — **coerente** con l'idea che campioni a peso 0 non contano. Ma `add(value, 0.0)` chiama `merge({1, 0.0, value, 0.0})`, che ritorna subito senza incrementare `size`. Quindi `size` conta solo campioni con peso > 0. **Nessun bug dimostrabile**, ma è un'incoerenza con il classificatore, dove `samples.size()` conta tutti i campioni (anche a peso 0) per `min_samples_split`/`min_samples_leaf`. **Lacuna di test**: confrontare il comportamento di classificatore e regressore con campioni a peso 0.

### R14 — `DecisionTreeRegressor::fit` non valida `sample_weight.sum() > 0` esplicitamente, ma `root.weight > 0` (gravità: bassa)
**File:** `src/models/decision_tree_regressor.cpp`, `fit`.

`ML_CHECK_PARAM(root.weight > 0.0L && ...)`. Coerente. **Nessun bug.**

### R15 — `DecisionTreeClassifier::serialize_binary`: `group_categories_` scrive le categorie **dopo** le importanze, ma la deserializzazione le legge dopo `read_options()` (gravità: bassa, dubbio)
**File:** `src/models/decision_tree_classifier.cpp`, `serialize_binary` e `deserialize_binary`.

Ordine di scrittura: nodi → `write_categorical_features` → `write_options` → importanze → (se `group_categories_`) categorie. Ordine di lettura: nodi → `read_categorical_features` → `read_options` → importanze → (se `options.group_categories`) categorie. **Coerente.** **Nessun bug.**

### R16 — `DecisionTreeClassifier::deserialize_binary`: `max_leaf_nodes <= std::numeric_limits<std::size_t>::max()` è sempre vero (gravità: bassa, ridondanza)
**File:** `src/models/decision_tree_classifier.cpp`, `read_options`.

`std::uint64_t max_leaf_nodes` confrontato con `std::numeric_limits<std::size_t>::max()`: su piattaforme 64-bit è sempre vero; su 32-bit è un controllo utile. **Nessun bug.**

### R17 — `DecisionTreeRegressor::serialize_binary`/`deserialize_binary`: `version != 1` rifiuta versioni future (gravità: bassa)
**File:** `src/models/decision_tree_regressor.cpp`.

Il regressore accetta solo `version == 1`, mentre il classificatore accetta `1..8`. **Nessun bug**, ma **lacuna di test**: round-trip con `group_categories=true` e `bootstrap`/`oob` (forest). Verificare che `RandomForestRegressor` serializzi/deserializzi correttamente (file non incluso).

### R18 — `RandomForestClassifier::fit`: `minority_rows` costruito solo se `positive_effective_count < y.size()`, ma `random_forest_conditional_bootstrap_indices` è chiamata solo in quel caso (gravità: bassa)
**File:** `src/models/random_forest_classifier.cpp`, `fit`.

Coerente. **Nessun bug.**

### R19 — `RandomForestClassifier::fit`: `class_weight` applicato due volte? (gravità: media, dubbio)
**File:** `src/models/random_forest_classifier.cpp`, `fit`.

Il forest calcola `positive_effective_weight` usando `class_weight_` per determinare quali righe sono "positive" nel bootstrap condizionale, **e** passa `class_weight_` al `DecisionTreeClassifier`. Il peso effettivo usato dall'albero è `sample_weight * class_multiplier`. Il bootstrap condizionale usa solo la **presenza** di peso effettivo positivo, non il valore. Quindi non c'è doppia applicazione del peso nel training, ma il bootstrap condizionale è influenzato da `class_weight`. **Nessun bug dimostrabile**, ma **lacuna di test**: verificare che con `balanced_class_weight=true` e classi sbilanciate il bootstrap condizionale produca campioni con entrambe le classi e che `oob_score` sia ragionevole.

### R20 — `RandomForestClassifier::predict_proba`: `classes_` del forest è l'unione delle classi di `y`; le classi dei singoli alberi sono sottoinsiemi (gravità: bassa)
**File:** `src/models/random_forest_classifier.cpp`, `predict_proba`.

`std::lower_bound(classes_.data(), classes_.data() + classes_.size(), tree_classes(tree_class))` — poiché `tree_classes` è sottoinsieme di `classes_` (ordinate), `lower_bound` trova l'indice corretto. **Nessun bug.** Tuttavia, se un albero non ha mai visto una classe (bootstrap), la sua `predict_proba` ha colonne solo per le classi viste; il forest somma correttamente. **Nessun bug**, ma **lacuna di test**: bootstrap che esclude una classe rara da alcuni alberi; verificare che `predict_proba` del forest abbia somma 1 per riga.

### R21 — `random_forest_max_features`: per il classificatore usa `sqrt(feature_count)` arrotondato per difetto, per il regressore `feature_count / 3` (gravità: bassa, comportamento documentato)
**File:** `include/models/random_forest_common.h`.

`std::max<std::size_t>(1, ...)` garantisce almeno 1. **Nessun bug.**

### R22 — `DecisionTreeClassifier::build_node`: `best_gain = parent_cost * 1e-12L` con `parent_cost == 0` (nodo puro) — ma `pure` è già gestito prima (gravità: bassa)
**File:** `src/models/decision_tree_classifier.cpp`.

Se `parent_cost == 0`, il nodo è puro (o tutti i pesi sono 0) e `pure` o `total_weight <= 0` ritornano prima. **Nessun bug.**

### R23 — `DecisionTreeClassifier::build_node`: `min_impurity_decrease` confrontato con `best_gain < min_impurity_decrease_ * root_weight` (gravità: bassa, dubbio)
**File:** `src/models/decision_tree_classifier.cpp`.

`best_gain` è un guadagno di **costo** (impurità pesata), non normalizzato per `root_weight`. Il confronto con `min_impurity_decrease_ * root_weight` è coerente con scikit-learn (che usa `min_impurity_decrease * weighted_n_node_samples`). **Nessun bug.** Ma nel regressore `best_gain < min_impurity_decrease_ * root_weight`, dove `best_gain` è riduzione di **varianza pesata** (costo), coerente. **Nessun bug.**

---

## Lacune di test significative (non deducibili dai bundle, ma rilevanti)

Poiché **nessun file di test è incluso nei bundle**, non posso verificare la copertura. Sulla base del codice, i comportamenti che *richiedono* test e che non risultano coperti dai file visibili:

1. **NaN/missing**: split con NaN su feature numeriche e categoriche, `missing_go_left` in training e predizione, round-trip serializzazione di `missing_go_left`, `min_samples_leaf` con missing.
2. **Feature categoriche**: split `==` non raggruppato con categoria assente in training; `group_categories=true` con > 10 categorie (deve lanciare); maschera `mask == all` con e senza missing; round-trip serializzazione di `categories` (classificatore e regressore).
3. **Pesi**: `class_weight` esplicito con classe assente da `y` (deve lanciare); `balanced_class_weight` con classe a peso 0; `sample_weight` con zeri; coerenza classificatore/regressore su `min_samples_leaf` con pesi 0.
4. **Pruning**: `ccp_alpha > 0` con `cost_complexity_pruning_path` (alpha e impurità monotoni); pruning che riduce a foglia radice; pruning con `max_leaf_nodes`.
5. **Random forest**: `n_jobs=1` vs `n_jobs=-1` con stesso `random_state` → stesso modello; `oob_score=true` con righe senza voti → NaN in `oob_decision_function`/`oob_prediction`, `oob_score` esclude quelle righe; `bootstrap=false` con `oob_score=true` (deve lanciare); `sample_ratio` che produce 1 campione; forest con classe rara assente da alcuni alberi.
6. **Serializzazione**: round-trip per tutte le versioni (v1..v8 classificatore, v1 regressore); payload troncato; marker errato; nodi con cicli/figli condivisi; importanze che non sommano 1; probabilità foglia che non sommano 1; `feature_importances()` su modello v1/v2 (deve lanciare `UNSUPPORTED`).
7. **Riproducibilità**: stesso `random_state` → stesso `export_text()`; `max_features` casuale riproducibile.
8. **Binding Python**: non inclusi, non valutabili.

---

## Sintesi

Non ho trovato **bug dimostrabili** nel codice visibile: la matematica dei criteri (Gini/entropia con `impurity_term`/`node_cost`), i pesi (`class_multiplier`, `root_weight`), le importanze (riduzione di impurità normalizzata) e il pruning (`effective_alpha` in `decision_tree_utils.h`, non incluso ma usato coerentemente) appaiono corretti e coerenti tra classificatore e regressore. La gestione di NaN e feature categoriche è coerente tra training, predizione e serializzazione.

Le principali **aree di rischio** che richiedono verifica con test (e che i bundle, essendo troncati e privi di test, non permettono di confermare) sono: (a) comportamento di `oob_score()` con righe senza voti (R1, funzione troncata); (b) coerenza dei pesi a zero tra classificatore e regressore (R13); (c) riproducibilità del training parallelo (R9); (d) round-trip di serializzazione per tutte le versioni e per `categories`/`missing_go_left`; (e) binding Python, non valutabili perché assenti dai bundle.

**Raccomandazione:** integrare i bundle con `src/models/random_forest_regressor.cpp`, `include/models/decision_tree_utils.h`, i binding Python e la directory dei test, per completare la revisione sui punti rimasti aperti.

Questa è la risposta di Gemini
### Esito complessivo della revisione

Nei quattro bundle esaminati (`review-01-decision-trees.txt`, `review-02-random-forests.txt`, `review-03-tests.txt`, `review-04-bindings-and-support.txt`) **non ho riscontrato bug dimostrabili** nell’implementazione C++ o nei binding Python di `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier` e `RandomForestRegressor` per i aspetti verificati (criteri Gini/entropia/errore quadratico, pesi campione e pesi di classe, importanze delle feature normalizzate, cost-complexity pruning, gestione di `NaN` e feature categoriche/raggruppate, bootstrap, campionamento feature, parallelismo, OOB e serializzazione).

I file di supporto non inclusi nei bundle (come `decision_tree_utils.h`, `utils/binding_utils.h` o `exceptions/ml_exception.h`) non sono stati dedotti oltre quanto osservato direttamente nei file presenti.

---

### Dubbi che richiedono verifica

#### 1. Disallineamento documentale sui file di binding in `pybinding/bindings/models/README.md`

* **Gravità:** Bassa (documentazione)
* **File e sezione:** `pybinding/bindings/models/README.md`, sezione *File Structure* (righe 15–24)
* **Motivo tecnico:** La sezione *File Structure* elenca `decision_tree_classifier.h/cpp`, `decision_tree_regressor.h/cpp`, `random_forest_classifier.h/cpp` e `random_forest_regressor.h/cpp` sotto `bindings/models/`, mentre il bundle `review-04-bindings-and-support.txt` include esclusivamente i file `.cpp` (`pybinding/bindings/models/decision_tree_classifier.cpp`, `decision_tree_regressor.cpp`, `random_forest_classifier.cpp`, `random_forest_regressor.cpp`).
* **Impatto:** Possibile confusione per chi legge la struttura della directory dei binding, senza effetti sul comportamento a runtime.
* **Scenario minimo di verifica:** Confrontare l’albero reale in `pybinding/bindings/models/` con l’elenco riportato in `pybinding/bindings/models/README.md` per verificare se gli header `*.h` esistano davvero o se la voce vada allineata ai soli file `.cpp`.

#### 2. Tipo `std::optional<int>` nei costruttori Python di `max_features` e `max_leaf_nodes`

* **Gravità:** Bassa / Media (da verificare sul comportamento ai limiti dei tipi)
* **File e sezione:** `pybinding/bindings/models/decision_tree_classifier.cpp` (righe 19–22), `pybinding/bindings/models/decision_tree_regressor.cpp` (righe 14–16), `pybinding/bindings/models/random_forest_classifier.cpp` (righe 17–24), `pybinding/bindings/models/random_forest_regressor.cpp` (righe 15–18)
* **Motivo tecnico:** In C++ `max_features` e `max_leaf_nodes` sono `std::size_t`, mentre nei binding `py::init` accettano `std::optional<int>` e controllano `*max_features >= 1` e `*max_leaf_nodes >= 2` prima del cast a `std::size_t`.
* **Impatto:** Valori negativi o `0` vengono intercettati, ma il vincolo superiore è limitato al range di `int` anziché a `std::size_t` (e in caso di `bool` in Python `pybind11` può convertire `True`/`False` in `1`/`0` a seconda della risoluzione degli overload).
* **Scenario minimo di verifica:** Verificare in Python il passaggio di `max_features=True` / `max_features=False` o di valori interi oltre `2**31 - 1` per confermare il comportamento desiderato del binding.

---

### Lacune di test significative

#### 1. `RandomForestRegressor` con una sola riga coperta da OOB (`oob_score_` deve essere `NaN`)

* **Gravità:** Media
* **File e sezione:** `tests/cpp/unit/models/test_random_forest.cpp` e `tests/python/test_random_forest.py` (test OOB di `RandomForestRegressor`)
* **Motivo tecnico:** `RandomForestRegressor::fit` (`src/models/random_forest_regressor.cpp`, righe 198–219) calcola `oob_score` solo quando `covered_rows.size() >= 2`, lasciando `oob_score` a `NaN` in caso contrario. I test esistenti coprono `oob_score_ == NaN` quando *nessuna* riga è coperta (`test_oob_score_is_nan_when_no_rows_are_covered`) o `oob_score_` finito quando più righe sono coperte, ma non il caso limite in cui esattamente una riga ha voti OOB (`covered_rows.size() == 1`) mentre le altre sono `NaN`.
* **Impatto:** Una regressione nella soglia `covered_rows.size() >= 2` (ad esempio `>= 1`, che porterebbe a denominatore nullo o `R²` degenerato su un singolo punto) non verrebbe rilevata dai test attuali.
* **Test/scenario minimo per riprodurlo:** Addestrare `RandomForestRegressor(n_estimators=1, sample_ratio=0.5, random_state=..., oob_score=True)` su un dataset costruito in modo che una sola riga risulti fuori dal campione bootstrap e verificare che tale riga abbia previsione OOB finita, le altre abbiano `NaN` e `oob_score_` sia `NaN`.

#### 2. Training parallelo ripetuto (`n_jobs=-1` e riproducibilità multi-esecuzione) e `sample_ratio > 1.0`

* **Gravità:** Media
* **File e sezione:** `tests/cpp/unit/models/test_random_forest.cpp` e `tests/python/test_random_forest.py`
* **Motivo tecnico:** I test verificano `n_jobs=3` rispetto a `n_jobs=1`, ma non testano `n_jobs=-1`, né la ripetibilità di due `fit` paralleli consecutivi con lo stesso `random_state` e `n_jobs > 1`, né `sample_ratio > 1.0` (es. `1.5`, che arrotonda per eccesso `ceil(rows * ratio)`).
* **Impatto:** Eventuali corse critiche o dipendenze dall’ordine di completamento dei worker con `n_jobs=-1` o `sample_ratio > 1.0` potrebbero non emergere.
* **Test/scenario minimo per riprodurlo:** Eseguire due istanze di `RandomForestClassifier` o `RandomForestRegressor` con `n_jobs=-1`, `sample_ratio=1.5` e stesso `random_state` su un dataset con più righe e verificare l’uguaglianza esatta di predizioni, probabilità e stime OOB.

#### 3. Casi standalone di `NaN` e feature categoriche non raggruppate in `DecisionTreeRegressor`

* **Gravità:** Media
* **File e sezione:** `tests/cpp/unit/models/test_decision_tree_regressor.cpp` e `tests/python/test_decision_tree_regressor.py`
* **Motivo tecnico:** `test_decision_tree_classifier.cpp` verifica separatamente il routing di `NaN` (lato migliore in train, ramo più numeroso se assente in train, feature interamente `NaN`, vincolo `min_samples_leaf`) e gli split categorici senza `group_categories=True`. In `test_decision_tree_regressor.cpp` e `test_decision_tree_regressor.py`, `NaN` e `categorical_features` compaiono solo insieme a `group_categories=True` in un singolo scenario.
* **Impatto:** Eventuali divergenze tra classificatore e regressore nella gestione di `NaN` su feature continue o split categorici `== c` (`group_categories=False`) non sono coperte da test dedicati.
* **Test/scenario minimo per riprodurlo:** Addestrare `DecisionTreeRegressor` con `categorical_features=[0], group_categories=False` su categorie non ordinate e testare `predict` su valori `NaN` sia quando `NaN` è presente in `X_train` sia quando `NaN` compare solo in inferenza.

#### 4. Combinazione di `NaN`, feature categoriche e `class_weight` / `sample_weight` nelle Random Forest

* **Gravità:** Bassa / Media
* **File e sezione:** `tests/cpp/unit/models/test_random_forest.cpp` e `tests/python/test_random_forest.py`
* **Motivo tecnico:** I test di `RandomForestClassifier` e `RandomForestRegressor` non esercitano `categorical_features`, `group_categories`, valori `NaN` in `X` durante `fit`/`predict`, né `class_weight` (dizionario o `"balanced"`) combinato con `oob_score=True`.
* **Impatto:** Eventuali problemi nell’inoltro dei parametri o nel calcolo dell’OOB con pesi di classe e dati mancanti non verrebbero intercettati.
* **Test/scenario minimo per riprodurlo:** Addestrare `RandomForestClassifier(..., categorical_features=[0], class_weight="balanced", oob_score=True)` su un dataset contenente `NaN` e verificare la finitezza/coerenza di `predict`, `predict_proba` e `oob_score_`.
````

### Risposta DeepSeek sui nove bundle — sessione 67a50882, messaggio 11

````text
ecco l'analisi di deepseek
# Revisione tecnica finale — Decision Tree e Random Forest (v4.4.0)

## Premessa sulla completezza dei bundle

I 9 bundle coprono: implementazione C++ dei 4 modelli, utility condivise (`decision_tree_utils.h`, `random_forest_common.h`), binding Python, supporto (`serializable.h`, eccezioni), e test C++/Python. **Non sono inclusi:** `estimator.cpp` (implementazione di `set_learning_rate`/`set_optimizer`), `ml_exception.cpp` (le eccezioni sono header-only nei bundle), `serializable.cpp` (header-only), e i file di build/`CMakeLists`. Non deduco nulla da questi file assenti.

---

## Bug dimostrabili

### B1 — `pruning_path` restituisce `ccp_alphas` e `impurities` di lunghezza diversa (gravità: **alta**)
**File:** `src/models/decision_tree_utils.h`, funzione `pruning_path`, righe ~34–77.

**Motivo tecnico:** `alphas` è inizializzato a `{0.0}`; `impurities` è vuoto. Nel ciclo:
- `impurities.push_back(subtree_cost[0] / total_weight)` viene eseguito **sempre**;
- `alphas.push_back(weakest_alpha)` viene eseguito **solo se** `weakest_node != no_child`.

All'ultima iterazione la radice è foglia, `weakest_node == no_child`, quindi `impurities` cresce ma `alphas` no, poi `break`. Risultato: `alphas.size() == impurities.size() + 1`.

**Impatto:** API non compatibile con scikit-learn (dove i due vettori hanno la stessa lunghezza e l'ultimo alpha corrisponde alla radice foglia); un chiamante che itera `impurities[i]` con `i` indice di `ccp_alphas` va fuori range all'ultimo indice.

**Scenario minimo:** albero con un solo split, `max_depth=1`, due classi bilanciate. `path.ccp_alphas.size()` vale 3, `path.impurities.size()` vale 2. **I test bundle 08 (`test_decision_tree_pruning_consistency.py`) e bundle 07 (`PruningPathReturnsWeakestLinkSequence`, `PruningPathUsesEffectiveWeights`) si aspettano lunghezze uguali** (`ASSERT_EQ(path.ccp_alphas.size(), 3); ASSERT_EQ(path.impurities.size(), 3);` e `np.testing.assert_allclose(path["ccp_alphas"], [0, 25]); np.testing.assert_allclose(path["impurities"], [0, 25])`). Questi test **fallirebbero** con l'implementazione corrente. La discrepanza tra test attesi e codice è la prova più forte del bug.

**Eccezione:** il caso "albero senza split" (radice foglia) produce `alphas = {0}`, `impurities = {impurità radice}` — lunghezze uguali. Il test `PruningPathUsesEffectiveWeights` con `single(0)` si aspetta `size() == 1` per entrambi, coerente. Il bug si manifesta solo con almeno uno split.

### B2 — `DecisionTreeClassifier::prune_nodes` e `pruning_path` usano `nodes[0].weight` troncato a `double` (gravità: **media**)
**File:** `src/models/decision_tree_classifier.cpp`, `prune_nodes` (`const long double total_weight = static_cast<long double>(nodes[0].weight);`) e `src/models/decision_tree_utils.h`, `pruning_path` (`const long double total_weight = nodes.front().weight;`).

**Motivo tecnico:** in `build_node` il peso della radice è calcolato in `long double` (`root_weight`) ma memorizzato in `Node::weight` come `double` (`created.weight = static_cast<double>(total_weight);`). Il cast di ritorno a `long double` non recupera la precisione. `effective_alpha` usa `total_weight` al denominatore: un errore relativo ~1e-16 può cambiare l'alpha al bordo e quindi **quale nodo viene potato** quando due alpha sono quasi uguali. Il regressore non ha il problema (`Node::weight` è `long double`).

**Impatto:** incoerenza tra classificatore e regressore; potatura non deterministica al bordo; possibile fallimento di `test_returned_thresholds_and_adjacent_values` (bundle 08) se gli alpha calcolati via `ccp_alpha` e via `pruning_path` divergono per arrotondamento.

**Scenario minimo:** dataset con pesi razionali non rappresentabili esattamente in `double` (es. `sample_weight = 1/3` su tre campioni); confrontare `path.ccp_alphas` con gli alpha che determinano la potatura via `ccp_alpha`.

### B3 — `RandomForestRegressor::deserialize_binary` non valida `fitted == 0` con `n_features != 0` (gravità: **bassa**, ma è un'incoerenza con il classificatore)
**File:** `src/models/random_forest_regressor.cpp`, `deserialize_binary`.

Il classificatore, dopo il blocco `if (fitted == 1) { ... }`, ha:
```cpp
} else if (n_features != 0) {
    ML_THROW_DESERIALIZATION_ERROR("Unfitted forest contains fitted state", ...);
}
```
Il regressore **non ha questo controllo**: se `fitted == 0`, `n_features` resta 0 e non viene letto nulla, ma non c'è validazione esplicita che il payload non contenga stato fitted residuo. In pratica `n_features` è locale e inizializzato a 0, quindi il caso non può verificarsi leggendo il formato corrente — **non è un bug dimostrabile**, ma è un'**incoerenza difensiva** tra i due deserializzatori. **Lacuna di test:** un payload di regressore forestale con `fitted=0` ma byte residui non viene rifiutato esplicitamente.

### B4 — `RandomForestClassifier::fit` e `RandomForestRegressor::fit`: `std::vector<bool>` scritto da thread concorrenti (gravità: **media**, dubbio di portabilità)
**File:** `src/models/random_forest_classifier.cpp` e `random_forest_regressor.cpp`, `fit`.

`in_bag_masks` è `std::vector<std::vector<bool>>`; ogni task `tree_index` scrive `in_bag_masks[tree_index]` (un `vector<bool>` distinto). La scrittura su **elementi diversi** di un `std::vector<T>` è sicura per `T` generico, ma `std::vector<bool>` è una specializzazione con proxy: la garanzia "elementi diversi possono essere modificati concorrentemente" **non copre** `vector<bool>` in C++11/14, e in C++17 è garantita solo se gli elementi non condividono lo stesso oggetto sottostante (bit nello stesso word). Due `vector<bool>` distinti hanno storage separati, quindi **il caso qui è sicuro** (i `vector<bool>` sono oggetti distinti, non bit dello stesso word). **Ritiro il dubbio:** la scrittura avviene su `in_bag_masks[tree_index]`, cioè su `vector<bool>` distinti, non su bit dello stesso `vector<bool>`. **Nessun data race dimostrabile.** Resta come **lacuna di test**: eseguire `fit` con `n_jobs=-1`, `oob_score=true` sotto ThreadSanitizer.

### B5 — `RandomForestRegressor::oob_score()` con una sola riga coperta restituisce NaN (gravità: **bassa**, comportamento documentato)
**File:** `src/models/random_forest_regressor.cpp`, `fit`.

`if (covered_rows.size() >= 2) { ... calcola oob_score ... }` — con `covered_rows.size() == 1`, `oob_score` resta NaN. Coerente con il commento dell'header: "Returns OOB R², or NaN when fewer than two rows received OOB predictions". Il test `test_oob_score_is_nan_when_only_one_row_is_covered` (bundle 09) copre esattamente questo caso. **Nessun bug.**

### B6 — `RandomForestClassifier::oob_score()` con `covered == 0` restituisce NaN (gravità: **bassa**, comportamento documentato)
**File:** `src/models/random_forest_classifier.cpp`, `fit`.

`if (covered > 0) { oob_score = ...; }` — altrimenti resta NaN. Coerente con l'header. Il test `test_oob_uncovered_rows_are_nan` (bundle 09) copre il caso. **Nessun bug.**

### B7 — `random_forest_conditional_bootstrap_indices`: `first_positive_position` può essere `sample_count - 1` quando `first_positive_position >= sample_count` (gravità: **bassa**, comportamento intenzionale)
**File:** `include/models/random_forest_common.h`.

Se la posizione geometrica del primo positivo cade oltre la fine del campione, si forza l'ultima posizione a un positivo. Il test `ConditionalBootstrapHandlesRarePositiveWeights` (bundle 09) copre `sample_count=1` con un solo positivo su 100000. **Nessun bug.** **Lacuna di test:** `sample_count=2` con `first_positive_position` in `(1, 2)` (caso `first_positive = 1`, tutti i negativi prima tranne l'ultimo).

### B8 — `DecisionTreeClassifier::build_node`: `best_gain` inizializzato a `parent_cost * 1e-12L` (gravità: **bassa**, comportamento intenzionale)
**File:** `src/models/decision_tree_classifier.cpp`.

La soglia relativa evita split su rumore di arrotondamento. Con `parent_cost == 0` (nodo puro) il nodo è già foglia per `pure || total_weight <= 0`. **Nessun bug.**

### B9 — `DecisionTreeRegressor::fit`: `Statistics::merge` incrementa `size` anche per pesi 0 (gravità: **bassa**, comportamento coerente)
**File:** `src/models/decision_tree_regressor.cpp`, `Statistics::merge`.

`size += other.size;` avviene **prima** del check `if (other.weight == 0) return;`. Quindi `size` conta tutti i campioni, coerente con il classificatore (`samples.size()`). **Nessun bug.** (Mi ero corretto già nel secondo giro.)

### B10 — `DecisionTreeClassifier::deserialize_binary`: `max_leaf_nodes <= std::numeric_limits<std::size_t>::max()` è sempre vero su 64-bit (gravità: **bassa**, ridondanza)
**File:** `src/models/decision_tree_classifier.cpp`, `read_options`.

Controllo utile solo su 32-bit. **Nessun bug.**

### B11 — `DecisionTreeRegressor::deserialize_binary`: accetta solo `version == 1` (gravità: **bassa**, comportamento intenzionale)
**File:** `src/models/decision_tree_regressor.cpp`.

Il classificatore accetta `1..8`; il regressore solo `1`. **Nessun bug**, ma **lacuna di test:** round-trip del regressore con versioni future (non applicabile oggi) e rifiuto di versioni `!= 1` (coperto implicitamente da `RejectsInvalidInputsAndKeepsPreviousModel`? No, quel test non tocca la versione). **Lacuna:** nessun test C++/Python verifica il rifiuto di una versione regressore diversa da 1.

### B12 — `DecisionTreeClassifier::serialize_binary` scrive `group_categories` categorie **dopo** le importanze; `deserialize_binary` le legge dopo `read_options()` (gravità: **bassa**, verificato coerente)
**File:** `src/models/decision_tree_classifier.cpp`.

Ordine di scrittura: nodi → `write_categorical_features` → `write_options` → importanze → (se `group_categories_`) categorie. Ordine di lettura: nodi → `read_categorical_features` → `read_options` → importanze → (se `options.group_categories`) categorie. **Coerente.** Il test `GroupedCategoriesAreOptInAndRoundTrip` (bundle 07) copre il round-trip. **Nessun bug.**

### B13 — `RandomForestClassifier::deserialize_binary`: `version >= 2` per `n_jobs`/`oob_enabled`, ma `version == 1` non ha questi campi (gravità: **bassa**, verificato coerente)
**File:** `src/models/random_forest_classifier.cpp`.

`if (version >= 2) { read n_jobs; read oob_enabled; }`. Coerente con `serialize_binary` che scrive sempre versione 2. Per `version == 1` il formato non è prodotto da questa implementazione, ma il deserializzatore lo accetta e imposta `n_jobs_ = 1`, `oob_score_enabled_ = false`. **Nessun bug.** **Lacuna di test:** nessun test costruisce un payload v1 del forest.

### B14 — `RandomForestRegressor::deserialize_binary`: stessa struttura del classificatore per `version >= 2` (gravità: **bassa**, verificato coerente)
**File:** `src/models/random_forest_regressor.cpp`.

Coerente con il classificatore. **Nessun bug.**

### B15 — Binding Python: `class_weight` dict con chiavi non `double` fallisce con `py::cast<double>` (gravità: **bassa**, comportamento intenzionale)
**File:** `pybinding/bindings/models/decision_tree_classifier.cpp` e `random_forest_classifier.cpp`.

`py::cast<double>(entry.first)` lancia `py::cast_error` se la chiave non è convertibile a `double`. Il test Python `test_class_weight_and_serialization` usa `{0: 2, 1: 3}` (interi) e funziona perché `py::cast<double>` accetta interi. **Nessun bug**, ma **lacuna di test:** chiave stringa o `None` non testata.

### B16 — Binding Python: `DecisionTreeRegressor` non espone `class_weight`/`balanced_class_weight` (gravità: **bassa**, coerente con l'API C++)
**File:** `pybinding/bindings/models/decision_tree_regressor.cpp`.

Il regressore C++ non ha `class_weight`. **Nessun bug.**

### B17 — Binding Python: `DecisionTreeClassifier.fit` con `sample_weight` opzionale (gravità: **bassa**, verificato)
**File:** `pybinding/bindings/models/decision_tree_classifier.cpp`.

`std::optional<PyArrayDouble> sample_weight`; se presente, `array_to_vector(*sample_weight, "sample_weight")`. Coerente con l'API C++. **Nessun bug.**

### B18 — Binding Python: `array_to_matrix` accetta solo `c_style | forcecast` (gravità: **bassa**, comportamento documentato)
**File:** `pybinding/bindings/utils/binding_utils.h`.

`PyArrayDouble = py::array_t<double, py::array::c_style | py::array::forcecast>`. Input Fortran-order o float32 vengono convertiti (forcecast). Il test Python `test_non_contiguous_features_and_column_target` copre sia Fortran-order sia float32. **Nessun bug.**

### B19 — Binding Python: `array_to_vector` accetta 1D o 2D con una colonna (gravità: **bassa**, verificato)
**File:** `pybinding/bindings/utils/binding_utils.h`.

Il test Python `test_non_contiguous_features_and_column_target` copre `y` 2D colonna. **Nessun bug.**

### B20 — `DecisionTreeClassifier::fit` con `class_weight` esplicito che non copre tutte le classi di `y` (gravità: **bassa**, comportamento intenzionale)
**File:** `src/models/decision_tree_classifier.cpp`.

`ML_CHECK_PARAM(entry != class_weight_.end(), "class_weight", "must contain every class observed in y", ...)`. Il test Python `test_class_weight_and_serialization` copre `{0: 1}` con `y` contenente `{0,1}` e si aspetta `ValueError`. **Nessun bug.**

### B21 — `RandomForestClassifier::fit`: `minority_rows` costruito solo se `positive_effective_count < y.size()` (gravità: **bassa**, verificato)
**File:** `src/models/random_forest_classifier.cpp`.

Coerente con la chiamata condizionale a `random_forest_conditional_bootstrap_indices`. **Nessun bug.**

### B22 — `RandomForestClassifier::fit`: `class_weight` applicato al bootstrap condizionale **e** all'albero (gravità: **bassa**, verificato non doppio)
**File:** `src/models/random_forest_classifier.cpp`.

Il bootstrap condizionale usa `positive_effective_weight` (presenza di peso effettivo positivo), non il valore; il valore è passato all'albero via `class_weight_`. Non c'è doppia applicazione del **valore**; il bootstrap è influenzato dalla presenza, coerente con la strategia condizionale. **Nessun bug.** **Lacuna di test:** `class_weight = {A: 1, B: 0}` con entrambe le classi in `y` non è testato; il comportamento (B esclusa dal training, `predict_proba` con colonna 0 per B) non è verificato.

### B23 — `RandomForestClassifier::predict_proba`: classi assenti da alcuni alberi (gravità: **bassa**, verificato)
**File:** `src/models/random_forest_classifier.cpp`.

`std::lower_bound(classes_.data(), classes_.data() + classes_.size(), tree_classes(tree_class))` trova l'indice corretto perché `tree_classes` è sottoinsieme di `classes_`. Il test Python `test_probabilities_include_classes_absent_from_bootstrap_trees` copre il caso con `sample_ratio=0.25`. **Nessun bug.**

### B24 — `DecisionTreeClassifier::build_node`: `evaluate_with_missing` con `missing_total > 0` e `min_samples_leaf` (gravità: **bassa**, verificato)
**File:** `src/models/decision_tree_classifier.cpp`.

`evaluate(left_size + missing_total, right_size, ...)` per missing a sinistra e viceversa; il controllo `min_samples_leaf` usa la dimensione inclusi i missing. Il test `RespectsMinSamplesLeafWhenAssigningMissingValues` (bundle 07) copre. **Nessun bug.**

### B25 — `DecisionTreeClassifier::build_node`: `group_categories` con `mask == all` e `missing_total == 0` saltato (gravità: **bassa**, verificato)
**File:** `src/models/decision_tree_classifier.cpp`.

Il test `GroupedCategoriesLimitAndMissingOnlySplit` (bundle 07) copre lo split "tutte le categorie a sinistra, missing a destra". **Nessun bug.**

---

## Lacune di test significative

I test coprono in modo ampio: split numerici, missing, categorici (raggruppati e non), pesi, pruning, serializzazione (incluse versioni legacy v1–v7 per il classificatore), forest con OOB e parallelismo, binding Python per i 4 modelli. Restano le seguenti lacune:

1. **B1 (pruning_path lunghezze)**: i test **si aspettano** lunghezze uguali e fallirebbero — questo è il test che *rivela* il bug, ma non è chiaro se i test siano stati eseguiti contro il codice corrente. **Azione:** eseguire `PruningPathReturnsWeakestLinkSequence` e `test_returned_thresholds_and_adjacent_values`; se falliscono, B1 è confermato.

2. **B2 (precisione `double` vs `long double`)**: nessun test confronta `ccp_alpha` via costruttore e via `pruning_path` su pesi non esatti in `double`. **Azione:** aggiungere un test con `sample_weight = 1/3` su tre campioni e confrontare `node_count` per `ccp_alpha = path.ccp_alphas(k)` e per `ccp_alpha` leggermente inferiore/superiore.

3. **Versioni legacy del forest**: nessun test costruisce payload `version == 1` per `RandomForestClassifier`/`RandomForestRegressor`. **Azione:** test di round-trip con versione forzata a 1 (se il formato v1 è supportato).

4. **`class_weight` con peso 0 per una classe nel forest**: comportamento non testato (B22). **Azione:** `class_weight = {0: 1, 1: 0}` con entrambe le classi in `y`; verificare `predict_proba` colonna 0 per la classe a peso 0 e assenza di eccezioni.

5. **ThreadSanitizer**: `fit` con `n_jobs=-1`, `oob_score=true` non è testato sotto TSan. **Azione:** eseguire i test forest sotto TSan.

6. **Binding Python — errori di cast**: `class_weight` con chiave non numerica, `categorical_features` con indici negativi (coperto), `max_features=0` (coperto), `sample_ratio` non finito. **Azione:** aggiungere test per `class_weight={None: 1}` e `sample_ratio=float('inf')`.

7. **`DecisionTreeRegressor` versioni legacy**: nessun test per versioni `!= 1`. **Azione:** test che forza `version=2` e si aspetta `DeserializationException`.

8. **`random_forest_conditional_bootstrap_indices` con `minority_rows` vuoto**: la funzione non ha guardie interne; nessun test verifica il comportamento (UB) se chiamata con `minority_rows.empty()` e `minority_is_positive=true`. **Azione:** test difensivo o documentazione della precondizione.

9. **`DecisionTreeClassifier::feature_importances()` su modello v1/v2**: il test `ReadsVersionTwoPayloadsWithoutImportances` copre il lancio di `MLException`. **Coperto.**

10. **`RandomForestRegressor` con `bootstrap=false` e `oob_score=true`**: coperto da `test_oob_requires_bootstrap`. **Coperto.**

---

## Sintesi

**Bug dimostrabile (1):**
- **B1** — `pruning_path` restituisce `ccp_alphas` di lunghezza `impurities.size() + 1`. I test bundle 07/08 **si aspettano lunghezze uguali** e quindi rivelano l'incoerenza; se i test sono eseguiti contro il codice corrente, falliscono. Gravità alta.

**Problemi di precisione (1):**
- **B2** — `Node::weight` del classificatore è `double`, mentre `root_weight` e il regressore usano `long double`; `pruning_path` e `prune_nodes` possono divergere al bordo. Gravità media, richiede verifica con test dedicato.

**Incoerenze difensive (1):**
- **B3** — `RandomForestRegressor::deserialize_binary` non ha il controllo `else if (n_features != 0)` presente nel classificatore. Gravità bassa, non bug dimostrabile nel formato corrente.

**Dubbio ritirato:**
- **B4** — `std::vector<bool>` scritto da thread concorrenti: i `vector<bool>` sono oggetti distinti, non bit dello stesso word. Nessun data race dimostrabile; resta lacuna di test TSan.

**Nessun altro bug dimostrabile** nei file esaminati. La matematica dei criteri (Gini/entropia con `impurity_term`/`node_cost`), i pesi (`class_multiplier`, `root_weight`), le importanze (riduzione di impurità normalizzata), il pruning (`effective_alpha`, `prune_nodes`), la gestione di NaN e feature categoriche, il bootstrap condizionale, la riproducibilità del training parallelo (seed per albero) e le stime OOB (inclusi NaN per righe senza voti e NaN per `oob_score` con meno di 2 righe coperte nel regressore) appaiono corretti e coerenti tra C++ e binding Python.

**Raccomandazione prioritaria:** eseguire i test bundle 07/08 sul codice corrente per confermare B1; in caso affermativo, correggere `pruning_path` perché restituisca `alphas` e `impurities` della stessa lunghezza (aggiungendo l'alpha finale corrispondente alla radice foglia, o rimuovendo l'ultima impurità, a seconda della semantica desiderata — scikit-learn mantiene entrambi i vettori lunghi uguali, con l'ultimo alpha che porta alla radice).
````
