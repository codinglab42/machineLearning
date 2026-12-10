# Consultazione progettuale Isolation Forest — 4.5.0

Questa consultazione di DeepSeek e Gemini precede l'implementazione: non è
una revisione esterna del codice Isolation Forest già realizzato. Seguono il
prompt recuperato e le due risposte come incollate in chat; le loro proposte
non sono da considerare automaticamente corrette o adottate.

## Scelte conseguenti

Dopo il confronto e la verifica locale si è scelto un modello autonomo con
alberi dedicati, `fit(X)` e score continuo crescente con l'anomalia, senza
soglia binaria nel motore. La soglia è responsabilità dell'applicazione.
Previsti campionamento senza rimpiazzo, seed per albero, serializzazione
versionata e rifiuto di input non validi. Sono stati corretti, tra l'altro,
assunti delle risposte sulla profondità, sulle feature costanti e su soglie
fisse di test. Implementazione nel commit `46bac7d` e versione 4.5.0 nel
commit `f9d955b`; dettagli in [Isolation Forest](isolation-forest.md).

I numeri nelle intestazioni indicano la posizione, da zero, tra i messaggi
utente del log della sessione locale.

## Trascrizioni

### Prompt di progettazione — sessione 67a50882, messaggio 35

````text
Devo aggiungere Isolation Forest a una libreria di machine learning C++17
con binding Python 3.11. La libreria è il motore; un progetto separato di
manutenzione predittiva la utilizza e gestisce dati e valutazione.

Esistono già Decision Tree e Random Forest per classificazione e regressione,
con seed, serializzazione e test C++/Python. Per le anomalie è disponibile
un benchmark sintetico con una baseline z-score e una baseline senza allarmi.

Proponi un progetto tecnico per Isolation Forest, senza assumere dettagli
dell'implementazione attuale che non puoi verificare. In particolare:

1. Descrivi l'algoritmo e la formula dello score, inclusi campionamento,
   costruzione degli alberi e casi limite.
2. Proponi API C++ e Python: parametri, fit, score continuo, stato del
   modello ed errori. Specifica il verso dello score.
3. Valuta cosa conviene riutilizzare degli alberi esistenti e cosa invece
   richiede strutture dedicate.
4. Discuti riproducibilità, parallelismo, valori mancanti, feature costanti,
   dataset piccoli, serializzazione e compatibilità futura.
5. Separa lo score del motore dalla scelta della soglia nell'applicazione.
   Come imposteresti la validazione con un budget di falsi allarmi?
6. Proponi test C++/Python e un confronto riproducibile con le baseline,
   distinguendo eventi sintetici noti da etichette proxy.
7. Indica complessità, rischi, alternative e un ordine di implementazione.

Per ogni scelta importante spiega pro, contro e assunzioni. Distingui ciò che
puoi stabilire dal testo da ciò che richiede l'esame del codice; non inventare
API o comportamenti esistenti.
````

### Risposte incollate DeepSeek e Gemini — sessione 67a50882, messaggio 36

````text
questa è la risposta di DeepSeek
Il progetto che propongo si basa su un principio: **il motore C++ deve produrre uno score continuo e riproducibile, non una decisione binaria**. La soglia appartiene all'applicazione di manutenzione predittiva, perché dipende dal budget di falsi allarmi e dal costo operativo, non dalla matematica dell'algoritmo.

Non posso verificare l'implementazione esistente dei vostri Decision Tree e Random Forest. Distinguo quindi esplicitamente ciò che è stabilito dalla letteratura e ciò che richiede un esame del vostro codice.

---

## 1. Algoritmo e score

### Costruzione degli alberi

Isolation Forest isola osservazioni tramite partizioni casuali ricorsive. Per ogni albero:

1. Si estrae un sotto-campione di dimensione `ψ` (tipicamente 256) **senza rimpiazzo** dal training set .
2. Si seleziona casualmente una feature `q`.
3. Si seleziona casualmente un valore di split `p` uniformemente tra `min(q)` e `max(q)` nel nodo corrente .
4. Si partiziona ricorsivamente finché: il nodo contiene un solo punto, oppure tutti i punti nel nodo hanno lo stesso valore per la feature selezionata (o per tutte le feature) .

Il sotto-campionamento è essenziale: riduce la complessità e mitiga gli effetti di *swamping* e *masking* .

### Formula dello score

Per un punto `x`, sia `h(x)` la lunghezza del percorso (numero di archi) dalla radice alla foglia in un albero. Lo score è:

**s(x, ψ) = 2^{ -E[h(x)] / c(ψ) }**

dove:
- `E[h(x)]` è la media di `h(x)` sugli alberi della foresta.
- `c(ψ) = 2H(ψ-1) - 2(ψ-1)/ψ`, con `H(i) ≈ ln(i) + 0.5772156649` (costante di Eulero) .

**Verso dello score:** `s` è vicino a 1 per anomalie, vicino a 0.5 per punti normali, vicino a 0 per punti molto normali . Questo è il verso della definizione originale di Liu et al.

### Casi limite

- **Nodo con più punti identici:** si termina con una foglia multipla. La lunghezza del percorso va aggiustata con `c(size)` per stimare il percorso medio che si sarebbe ottenuto continuando a partizionare . Questo aggiustamento è cruciale per feature costanti o duplicati.
- **Training set più piccolo di `ψ`:** si usa tutto il dataset; nessun sotto-campionamento .
- **`ψ = 1`:** `c(1)` non è definito. Il motore deve rifiutare la configurazione o forzare `ψ ≥ 2`.
- **Profondità massima:** alcuni implementazioni impongono un limite di altezza pari a `ceil(log2(ψ))` per evitare alberi patologici; il valore di ritorno per nodi non espansi va aggiustato con `c(size)` . Questa è una scelta implementativa, non parte della definizione originale.

---

## 2. API C++ e Python

Non assumo nomi o firme esistenti nella vostra libreria. Propongo una interfaccia che si allinea ai principi già presenti (seed, serializzazione) senza inventare che esistano.

### Parametri del modello

| Parametro | Tipo | Default proposto | Note |
|---|---|---|---|
| `n_estimators` | int | 100 | Numero di alberi  |
| `max_samples` | int o "auto" | "auto" → `min(256, n)` | Dimensione `ψ` del sotto-campione  |
| `max_features` | int o float | 1.0 | Sotto-campionamento delle feature per albero; 1.0 = tutte |
| `random_seed` | uint64 | obbligatorio o default fisso | Riproducibilità |
| `n_jobs` | int | 1 | Parallelismo (vedi §4) |

**Contaminazione:** non includerla nel motore. La proporzione attesa di anomalie è una scelta dell'applicazione, non un parametro dell'algoritmo.

### C++

```cpp
class IsolationForest {
public:
    struct Params {
        int n_estimators = 100;
        int max_samples = 0;      // 0 = auto (min(256, n))
        int max_features = 0;     // 0 = tutte
        uint64_t random_seed = 42;
        int n_jobs = 1;
    };

    explicit IsolationForest(const Params& p);

    // Fit: input n x d, row-major.
    // Ritorna void; eccezioni per input invalido.
    void fit(const double* X, size_t n, size_t d);

    // Score continuo: per ogni riga, valore in (0,1), più alto = più anomalo.
    // L'output ha dimensione n.
    void score(const double* X, size_t n, size_t d, double* out) const;

    // Stato
    bool is_fitted() const;
    size_t n_features() const;

    // Serializzazione (formato versionato, vedi §4)
    void save(std::ostream& os) const;
    static IsolationForest load(std::istream& is);
};
```

**Errori:** eccezioni C++ standard (`std::invalid_argument` per dimensioni errate, `std::runtime_error` per fit non eseguito). Il binding Python le traduce in eccezioni Python corrispondenti.

### Python

```python
class IsolationForest:
    def __init__(self, n_estimators=100, max_samples="auto",
                 max_features=1.0, random_seed=42, n_jobs=1): ...
    def fit(self, X: np.ndarray) -> "IsolationForest": ...
    def score(self, X: np.ndarray) -> np.ndarray:
        """Score continuo in (0,1). Più alto = più anomalo."""
```

Nessun metodo `predict` che restituisce 0/1. La soglia è compito dell'applicazione. Se si vuole offrire comodità, un metodo separato `threshold_from_quantile(scores, q)` può vivere nel layer applicativo, non nel motore.

**Differenza dal `score_samples` di scikit-learn:** sklearn restituisce il negativo dello score originale, quindi valori più bassi = più anomali . Per evitare confusione, il motore deve documentare esplicitamente il verso e usare `score` (non `score_samples`) per il valore originale con verso "alto = anomalo".

---

## 3. Cosa riutilizzare dagli alberi esistenti

Questa sezione richiede **esame del codice**. Non posso stabilire se i vostri Decision Tree e Random Forest siano riutilizzabili. Distinguo:

### Riutilizzabile con probabilità alta (da verificare)

- **Meccanismi di seed e riproducibilità:** se avete già un PRNG deterministico e una convenzione per derivare seed per strutture parallele, riutilizzatela.
- **Serializzazione:** se avete un formato versionato per i modelli, estendetelo con un tipo `IsolationForest` e una sezione per i parametri e gli alberi.
- **Binding Python:** l'infrastruttura di conversione array NumPy ↔ C++ e la gestione delle eccezioni dovrebbero essere riutilizzabili.
- **Utilità di validazione input:** controllo dimensioni, NaN, tipi.

### Richiede strutture dedicate

- **Nodo dell'albero:** un albero di isolamento ha un nodo interno con `(feature_index, split_value, left, right)` e una foglia con `(size, depth)`. Se i vostri alberi decisionali usano criteri di split basati su impurità (Gini, MSE), il nodo è diverso. Non forzate un riuso che confonderebbe due semantiche.
- **Costruzione:** il criterio di split è **uniforme casuale**, non basato su guadagno di informazione. Il ciclo di addestramento non condivide logica con CART.
- **Valutazione:** il percorso di un punto è una discesa binaria pura; non c'è predizione aggregata di foglie. Il codice di scoring è specifico.
- **Aggiustamento `c(size)` per foglie multiple:** non esiste in un albero decisionale standard.

**Raccomandazione:** riutilizzate l'infrastruttura (seed, serializzazione, binding), ma implementate `IsolationTree` e `IsolationForest` come strutture separate. Il costo di duplicazione è basso; il costo di un'astrazione forzata è alto.

---

## 4. Riproducibilità, parallelismo, casi sporchi

### Riproducibilità

Il seed deve controllare:
- Quali righe entrano in ogni sotto-campione.
- Quale feature viene scelta a ogni nodo.
- Quale valore di split viene scelto.

**Assunzione da verificare:** se il vostro PRNG è thread-safe o se ogni thread ha il proprio stato. Per riproducibilità bit-a-bit indipendente dal numero di thread, derivate un seed per albero: `seed_albero = hash(seed_globale, indice_albero)`. Ogni albero è costruito con il proprio PRNG. In questo modo, `n_jobs` non altera il risultato.

**Contro:** questo approccio non è bit-identico a un'esecuzione seriale che consuma un singolo flusso PRNG. È una scelta deliberata: la riproducibilità rispetto a `n_jobs` è più importante della riproducibilità rispetto a una modalità seriale "storica". Documentatelo.

### Parallelismo

- **Fit:** parallelizzare sugli alberi. Ogni thread costruisce un albero con il proprio seed derivato. Nessuna condivisione di stato mutabile.
- **Score:** parallelizzare sulle righe. Ogni thread legge gli alberi (immutabili dopo il fit) e scrive su indici disgiunti dell'output.

**Rischio:** se usate OpenMP e fork insieme, possono verificarsi deadlock . Se il progetto di manutenzione predittiva usa `fork` (es. joblib), documentate che il motore non deve essere usato in un processo figlio dopo che il padre ha eseguito una regione OpenMP. Preferite `std::thread` o un pool esplicito.

### Valori mancanti

Isolation Forest standard non gestisce NaN. Le opzioni:

1. **Rifiutare NaN nel fit e nello score** (eccezione). È la scelta più sicura per un motore.
2. **Imputazione a monte:** l'applicazione gestisce i NaN prima di chiamare il motore.

**Non implementate** una gestione implicita dei NaN nel motore senza una specifica esplicita: introdurrebbe comportamento non documentato e difficile da testare. Se in futuro servisse, aggiungete un parametro esplicito `missing_value_policy` con default `reject`.

### Feature costanti

Se una feature è costante nel sotto-campione di un albero, lo split casuale su quella feature produce due rami con gli stessi valori. Il criterio di terminazione "tutti i valori uguali" deve scattare e creare una foglia. Assicuratevi che il codice non entri in loop infinito. Testate esplicitamente un dataset con una colonna costante.

### Dataset piccoli

Se `n < ψ`, usate tutto il dataset. Se `n = 1`, l'albero è una singola foglia. `c(1)` non è definito; lo score per un singolo punto è degenere. Il motore dovrebbe rifiutare `fit` con `n < 2` o documentare che lo score non è significativo. Per `n` molto piccolo (es. 10), `c(ψ)` con `ψ = n` è comunque calcolabile, ma lo score avrà bassa risoluzione. Non è un errore, ma va documentato.

### Serializzazione

Proponete un formato **versionato** con:
- Magic number e versione del formato.
- Tipo di modello (`IsolationForest`).
- Parametri (incluso seed).
- Numero di alberi e struttura di ciascuno.
- Dimensione attesa delle feature.

**Compatibilità futura:** se aggiungete parametri (es. gestione NaN), la versione del formato deve incrementare. Il loader deve rifiutare versioni sconosciute con un errore chiaro, non tentare un parsing parziale. Non promettete compatibilità all'indietro tra versioni major; promettete che il loader rifiuta esplicitamente.

---

## 5. Score del motore vs soglia dell'applicazione

### Separazione

Il motore produce `score(x) ∈ (0,1)`, più alto = più anomalo. L'applicazione:
1. Riceve gli score su un insieme di calibrazione (dati nominali, senza anomalie note o con anomalie trascurabili).
2. Sceglie una soglia `τ` in base a un budget di falsi allarmi.
3. Applica `score(x) ≥ τ` come allarme.

**Non mettete `contamination` nel motore.** La proporzione attesa di anomalie è una credenza a priori, non un fatto misurato. Incorporarla nel fit introduce un bias circolare: il modello "impara" che una certa frazione è anomala e aggiusta la soglia di conseguenza. Per la manutenzione predittiva, questo è pericoloso perché la frazione reale di guasti è ignota e variabile.

### Validazione con budget di falsi allarmi

Il budget va espresso in **eventi di allarme per unità di tempo operativo**, non in proporzione di punti . Questo perché:
- Gli allarmi vengono raggruppati, dilatati, filtrati con cooldown.
- Un punto isolato che supera la soglia può non generare un ticket; una raffica sì.

**Procedura proposta:**

1. **Finestra di calibrazione:** un periodo di dati nominali (es. 30 giorni) sufficientemente lungo. Calcolate gli score del motore su questi dati.
2. **Definite il budget `B`** in falsi allarmi/ora (es. 0.1/ora = 2.4/giorno). Questo è un requisito operativo, non un parametro tecnico.
3. **Calcolate la soglia `τ`** come il più basso valore tale che la frequenza di eventi di allarme (dopo post-processing: merge, minimum duration, cooldown) sui dati di calibrazione non superi `B` .
4. **Valutate su dati trattenuti** (periodo diverso, possibilmente con guasti noti o proxy).

**Attenzione alla contaminazione della finestra di calibrazione:** se nella finestra di calibrazione finiscono anche anomaly non etichettate, la soglia si alza e il budget reale viene violato silenziosamente. La letteratura mostra che anche l'1% di traffico anomalo nella finestra può dimezzare il budget effettivo . Per la manutenzione predittiva, questo significa: usate un periodo in cui sapete che l'impianto era in condizioni nominali, non un periodo generico "senza guasti segnalati".

---

## 6. Test e confronto con le baseline

### Test C++

| Test | Cosa verifica |
|---|---|
| Determinismo | Stesso seed, stesso input → score identici bit-a-bit |
| Invarianza a `n_jobs` | Score identici con `n_jobs=1` e `n_jobs=4` (con seed derivati per albero) |
| Punto banale | Un punto chiaramente isolato in un dataset sintetico ha score > 0.7; un punto al centro ha score ≈ 0.5 |
| Feature costante | Nessun crash, nessun loop infinito, score finiti |
| Dataset piccolo | `n=2` funziona; `n=1` rifiutato o documentato |
| Serializzazione | Save/load → score identici; versione sconosciuta rifiutata |
| Input invalido | NaN rifiutato; dimensioni errate rifiutate |

### Test Python

- Round-trip: fit in C++, score in Python via binding, confronto con score C++ diretti.
- Tipo di output: `float64`, shape corretto, nessun valore NaN/inf.
- Eccezioni: input con NaN solleva `ValueError` con messaggio chiaro.
- Coerenza del verso: su un dataset sintetico con anomalie evidenti, gli score delle anomalie sono maggiori di quelli dei normali.

### Confronto riproducibile con le baseline

Il benchmark sintetico esiste già. Strutturate il confronto distinguendo:

**Eventi sintetici noti (ground truth vera):**
- Anomalie iniettate con posizione e tempo noti.
- Metriche: precisione, recall, F1 a livello di **evento** (non di punto), con la soglia calibrata sul budget.
- Baseline: z-score (soglia calibrata sullo stesso budget), nessun allarme (prestazioni di riferimento nulle).

**Etichette proxy:**
- Se usate etichette derivate da regole o da ispezione parziale, non sono ground truth. Riportate le metriche separatamente e non confrontatele direttamente con quelle su eventi sintetici.
- La letteratura recente usa "proxy-anomaly" con protocolli di verificabilità . Se il progetto di manutenzione predittiva ha etichette proxy, trattatele come un secondo esperimento.

**Riproducibilità del confronto:**
- Fissate seed, split temporale (non casuale), e parametri del motore prima dell'esecuzione.
- Riportate media e intervallo su più seed (es. 5 seed) per la variabilità.
- Non fare tuning della soglia sui dati di test; la soglia si calibra solo sulla finestra nominale.

**Cosa aspettarsi:** con budget di falsi allarmi realistici e anomalie sintetiche isolate (spike), Isolation Forest dovrebbe recuperare una frazione significativa. La baseline z-score può essere competitiva su anomalie univariate estreme. Il confronto è informativo proprio perché mostrerà dove i due approcci divergono.

---

## 7. Complessità, rischi, alternative, ordine

### Complessità

- **Training:** `O(t · ψ · log ψ)` in media per la costruzione (ogni albero partiziona `ψ` punti in profondità `log ψ`). Caso peggiore `O(t · ψ²)` se gli split sono molto sbilanciati .
- **Score:** `O(n · t · log ψ)` per `n` punti.
- **Memoria:** `O(t · ψ)` nodi totali.

### Rischi

| Rischio | Mitigazione |
|---|---|
| Score non riproducibile tra piattaforme | Usare PRNG deterministico (es. `std::mt19937_64`) e specificare la versione nella serializzazione |
| Deadlock con fork + OpenMP | Documentare; preferire `std::thread`; testare il caso d'uso del progetto di manutenzione |
| Interpretazione errata del verso | Documentazione esplicita; nome `score` non `score_samples`; test di verso |
| Contaminazione della calibrazione | Procedura documentata; l'applicazione deve fornire una finestra nominale |
| Riutilizzo forzato degli alberi esistenti | Strutture separate; riutilizzo solo dell'infrastruttura |

### Alternative

- **Extended Isolation Forest:** split obliqui invece che per asse. Migliore su dati con correlazioni, ma più complesso. Non necessario per una prima versione.
- **LOF / One-Class SVM:** già disponibili in altre librerie. Non è chiaro dal testo se il progetto di manutenzione li abbia valutati. Il vantaggio di Isolation Forest è la scalabilità lineare e l'assenza di assunzioni di densità.
- **Baseline z-score robusta (mediana/MAD):** semplice, interpretabile. Se il benchmark mostra che z-score performa bene quanto Isolation Forest sul vostro dominio, la complessità aggiuntiva potrebbe non essere giustificata. Questo è un esito possibile e va accettato.

### Ordine di implementazione

1. **Struttura `IsolationTree` e `IsolationForest`** con costruzione e score, senza parallelismo né serializzazione. Test unitari su dataset sintetici piccoli.
2. **Binding Python** e test di round-trip.
3. **Serializzazione versionata** e test di compatibilità.
4. **Parallelismo** (fit e score) con seed derivati per albero; test di invarianza a `n_jobs`.
5. **Gestione casi limite** (feature costanti, dataset piccoli, NaN) e test dedicati.
6. **Confronto con baseline** sul benchmark sintetico, con calibrazione della soglia a budget.
7. **Documentazione** per il progetto di manutenzione: verso dello score, procedura di calibrazione, limiti noti.

---

## Cosa richiede l'esame del codice (non stabilito dal testo)

- Se il vostro PRNG è adatto a essere derivato per albero e se è thread-safe.
- Se il formato di serializzazione esistente è estendibile senza rompere la compatibilità.
- Se il binding Python esistente gestisce array con stride non contigui o solo array C-contigui.
- Se gli alberi esistenti hanno una struttura di nodo che potete condividere o se dovete duplicarla.
- Se il progetto di manutenzione usa `fork` (joblib) e se il motore deve funzionare in quel contesto.
- Quali sono le convenzioni di naming e le eccezioni già usate nella vostra libreria.

Queste verifiche vanno fatte prima di finalizzare le firme delle API.

Questa è la risposta di Gemini
Questo documento definisce un progetto tecnico per integrare **Isolation Forest** nel motore C++17 con binding Python 3.11, mantenendo la separazione tra motore numerico e applicazione di manutenzione predittiva.

### Premessa su perimetro e verifica del codice

* **Ciò che si può stabilire dal testo:** esistono già `Decision Tree` e `Random Forest` (classificazione e regressione) con gestione del `seed`, serializzazione e test C++/Python; esiste un progetto separato di manutenzione predittiva che consuma il motore e gestisce dati, soglie e valutazione; è disponibile un benchmark sintetico con baseline *z-score* e baseline *senza allarmi*.
* **Ciò che richiede l'esame del codice:** nomi esatti di classi, namespace, tipi di input/output, firma dei metodi `fit`/`predict`, formato e versione della serializzazione, convenzioni di gestione errori/eccezioni, meccanismo di generazione numeri casuali e struttura dei test esistenti. Nel seguito non si assumono API o comportamenti già esistenti se non verificati nel repository.

---

## 1. Algoritmo, formula dello score e casi limite

### Principio e campionamento

Isolation Forest isola le anomalie anziché profilare la densità normale: punti rari e isolati richiedono meno partizioni casuali per essere separati dal resto del campione.

1. **Sottocampionamento (subsampling):** per ciascuno dei $T$ alberi (`n_estimators`), si estrae senza rimpiazzo (assunzione standard di Liu, Ting e Zhou) un sottoinsieme di dimensione $\psi = \min(N, \text{max\_samples})$ dove $N$ è il numero di righe del training set. Il sotto-campionamento riduce il costo computazionale e mitiga l'*effetto masking* (anomalie multiple vicine che si mascherano a vicenda se $\psi$ è troppo grande).
2. **Costruzione degli iTree:** a partire dal sottoinsieme, a ogni nodo interno si sceglie casualmente una feature $q \in \{0, \dots, d-1\}$ e un valore di soglia $p$ uniformemente in $[\min(x_{\cdot, q}), \max(x_{\cdot, q})]$ del sottoinsieme corrente. Si divide in figlio sinistro ($x_q < p$) e destro ($x_q \ge p$) e si procede ricorsivamente fino a:
* raggiungimento della profondità limite $l_{\max} = \lceil \log_2(\psi) \rceil$,
* cardinalità del nodo uguale a $1$,
* tutti i valori della feature selezionata nel nodo sono uguali ($\min == \max$).



### Lunghezza del cammino e formula dello score

Per un'osservazione $x$, la lunghezza del cammino $h(x)$ nell'albero è la profondità del nodo foglia raggiunto più una correzione $c(m)$ per i nodi terminati per limite di profondità o dimensione $m > 1$ (dove $m$ è il numero di campioni del sottoinsieme che terminano in quel nodo):

$$h(x) = e(x) + c(m)$$

dove $e(x)$ è il numero di archi attraversati dalla radice alla foglia e $c(m)$ è la lunghezza media di ricerca in un albero binario di ricerca (BST) costruito su $m$ elementi:

$$c(m) = \begin{cases} 2 H(m - 1) - \frac{2(m - 1)}{m} & \text{se } m > 2 \\ 1 & \text{se } m = 2 \\ 0 & \text{se } m \le 1 \end{cases}$$

con numero armonico $H(k) = \sum_{i=1}^{k} \frac{1}{i} \approx \ln(k) + \gamma$ ($\gamma \approx 0.5772156649$).

Mediando $h(x)$ su tutti i $T$ alberi si ottiene $\mathbb{E}[h(x)]$. Lo score di anomalia normalizzato in $[0, 1]$ è:

$$s(x, \psi) = 2^{-\frac{\mathbb{E}[h(x)]}{c(\psi)}}$$

* **Interpretazione:** valori vicini a $1$ indicano cammini brevi (forte anomalia); valori vicini a $0.5$ indicano assenza di deviazione marcata rispetto alla media attesa; valori molto più bassi di $0.5$ indicano regioni dense/profonde.

### Casi limite

* **$N = 0$ o $d = 0$:** input vuoto o privo di feature; deve essere rifiutato con errore esplicito in `fit` (e in `score` se il modello non è addestrato o le dimensioni non coincidono).
* **$N = 1$:** un solo campione; nessun split possibile, $c(1) = 0$. Va gestito esplicitamente senza divisioni per zero o `NaN`.
* **Feature costante sul sottoinsieme ($\min == \max$):** non produce split su quella feature. Se tutte le feature sono costanti nel nodo, il nodo diventa foglia e applica $c(m)$.
* **Valori non finiti (`NaN`, `±inf`):** se non gestiti o vietati, corrompono `min`/`max` e i confronti `<` / `>=`.
* **$\text{max\_samples} > N$:** va normalizzato a $\psi = N$ (oppure validato secondo politica esplicita) e documentato chiaramente.

---

## 2. Proposta API C++ e Python

*(Da verificare nel codice: stile di naming, tipi di contenitori/matrici, gestione eccezioni, convenzioni di stato dei modelli esistenti).*

### Verso dello score

* **Convenzione scelta:** score **continuo in $[0, 1]$** dove **valori più alti indicano maggiore anomalia** ($s \to 1$ = più anomalo, $s \to 0.5$ = normale/indifferente, $s < 0.5$ = molto compatto/profondo).
* **Pro:** allineamento diretto con la formula standard $2^{-\mathbb{E}[h(x)] / c(\psi)}$ e con la logica di allarme ("score > soglia" $\implies$ allarme).
* **Contro:** chi proviene da librerie che invertono o centrano lo score attorno a $0$ deve fare attenzione al verso.
* **Assunzione:** il motore restituisce solo lo score continuo; la conversione in allarme binario tramite soglia avviene nel livello applicativo.

### Parametri e stato del modello

* **Parametri principali:**
* `n_estimators` (intero $> 0$, es. default `100`): numero di isolation tree.
* `max_samples` (intero $> 0$ o frazione in $(0, 1]$ o `"auto"`/equivalente: dimensione del sotto-campione $\psi$; se non specificato, tipicamente $\min(N, 256)$).
* `max_depth` (opzionale / automatico: default derivato da $\lceil \log_2(\psi) \rceil$ quando non fissato).
* `seed` (intero / opzionale): seme per la riproducibilità.


* **Stato del modello:** flag `is_fitted` (o stato equivalente), dimensioni attese (`n_features`), iperparametri configurati, collezione di alberi addestrati e costante normalizzatrice $c(\psi)$.

### API C++ (concettuale)

```cpp
// Assunzione: tipi concreti (es. matrici/vettori o span) e namespace da allineare al codice esistente.
struct IsolationForestConfig {
    std::size_t n_estimators = 100;
    std::optional<std::size_t> max_samples = std::nullopt; // se nullopt: min(n_samples, 256)
    std::optional<std::size_t> max_depth = std::nullopt;   // se nullopt: ceil(log2(psi))
    std::optional<std::uint64_t> seed = std::nullopt;
};

class IsolationForest {
public:
    explicit IsolationForest(IsolationForestConfig config = {});

    // Addestra sul dataset (righe = campioni, colonne = feature).
    // Lancia std::invalid_argument su dimensioni/valori non validi.
    void fit(/* matrice/buffer n_samples x n_features */);

    // Calcola score continuo in [0, 1] per ciascun campione.
    // Lancia std::logic_error se non addestrato o std::invalid_argument se n_features errato.
    /* vettore di double di lunghezza n_samples */ score(/* matrice/buffer m_samples x n_features */) const;

    bool is_fitted() const noexcept;
    std::size_t n_features() const noexcept;

    // Serializzazione / deserializzazione allineata al meccanismo del motore.
    void save(/* stream o percorso */) const;
    static IsolationForest load(/* stream o percorso */);
};

```

### API Python 3.11 (concettuale)

```python
class IsolationForest:
    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int | float | None = None,
        max_depth: int | None = None,
        seed: int | None = None,
    ) -> None: ...

    def fit(self, X) -> "IsolationForest":
        """Valida l'input, addestra gli alberi e restituisce self."""
        ...

    def score(self, X) -> "np.ndarray":
        """Restituisce array 1D float64 con score in [0, 1] (più alto = più anomalo)."""
        ...

    @property
    def is_fitted(self) -> bool: ...

    @property
    def n_features(self) -> int: ...

    def save(self, path: str | os.PathLike) -> None: ...

    @classmethod
    def load(cls, path: str | os.PathLike) -> "IsolationForest": ...

```

### Errori

* **Input non addestrato (`score` o `save` prima di `fit`):** eccezione dedicata/standard (`RuntimeError` / `ValueError` in Python mappata da `std::logic_error` in C++).
* **Parametri non validi (`n_estimators <= 0`, `max_samples <= 0`, `max_depth == 0`):** errore in costruzione o `fit` (`std::invalid_argument` $\to$ `ValueError`).
* **Shape incompatibile o `NaN`/`inf` (se non supportati):** `std::invalid_argument` $\to$ `ValueError`.
* **File corrotto o versione incompatibile in `load`:** errore esplicito di I/O o formato (`std::runtime_error` / `std::invalid_argument`).

---

## 3. Riutilizzo degli alberi esistenti vs strutture dedicate

*(Da verificare nel codice: come sono rappresentati i nodi in Decision Tree e Random Forest, se usano impurità/Gini/MSE, indici di riga/colonna e quale tipo di serializzazione adottano).*

### Cosa conviene riutilizzare

* **Infrastruttura trasversale:** gestione del `seed`/RNG, validazione base delle dimensioni, binding Python, formato/cornice di serializzazione e harness di test C++/Python.
* **Struttura dati minimale di nodo (solo se generica o disaccoppiata da Gini/MSE):** un nodo di split con `feature_index`, `threshold`, `left_child`, `right_child` e una foglia con conteggio/profondità possono condividere idee o helper, **ma** non servono impurità, classi predette, valori di regressione o criteri di best-split.

### Cosa richiede strutture dedicate

* **Selezione casuale di feature e soglia:** Isolation Forest non valuta candidati per minimizzare impurità o varianza; estrae una feature casuale e un taglio uniforme tra $\min$ e $\max$ locali.
* **Informazione foglia per la correzione $c(m)$:** in fase di inferenza occorre conoscere la dimensione $m$ del sottoinsieme finale nel nodo (o la profondità raggiunta) per applicare $c(m)$, non un valore target di classe/regressione.
* **Costruzione per profondità massima:** il criterio di arresto principale è la profondità limite $\lceil \log_2(\psi) \rceil$ e la dimensione $1$, non `min_samples_split` o soglie di impurità tipiche di CART.

| Scelta | Pro | Contro | Assunzione |
| --- | --- | --- | --- |
| **Struttura `IsolationTree` dedicata riusando infrastruttura e test** | Codice pulito, zero campi superflui (Gini/MSE), massima chiarezza e velocità in `fit` | Qualche duplicazione nella traversal logic rispetto ai tree supervisionati | I tree attuali sono specializzati per classificazione/regressione e non astraggono già un albero generico |
| **Forzare il riuso diretto delle classi `DecisionTree`/`RandomForest**` | Meno classi nuove da esporre inizialmente | Rischio di accoppiamento a concetti supervisionati, campi inutili e logica condizionale fragile | Da verificare nel codice quanto siano accoppiati i nodi attuali |

---

## 4. Aspetti operativi e robustezza del motore

1. **Riproducibilità:**
* Dato lo stesso `seed`, stessi dati e stessi parametri, `fit` deve produrre identico stato interno e `score` identici output.
* Generare in modo deterministico un seed derivato per ciascun albero $t \in \{0, \dots, T-1\}$ (es. tramite generatore/split deterministici) evita che l'ordine di completamento dei thread alteri i risultati.


2. **Parallelismo:**
* Gli alberi sono statisticamente indipendenti durante `fit`, e i campioni sono indipendenti durante `score`.
* **Pro:** ottima scalabilità quasi lineare sul numero di alberi/campioni con *zero* lock condivisi per albero.
* **Contro:** in ambienti con thread pool o vincoli di CPU/container, l'over-subscription può degradare le prestazioni su dataset piccoli.
* **Assunzione:** il parallelismo (se abilitato) non deve alterare la deterministica assegnazione del seed per albero; occorre verificare nel codice se il motore usa già thread/OpenMP/std::thread o è single-thread.


3. **Valori mancanti (`NaN`):**
* **Scelta raccomandata per v1:** rifiutare `NaN` e `±inf` con errore esplicito (`ValueError` / `std::invalid_argument`), demandando eventuale imputazione al pipeline dati a monte.
* **Pro:** semantica chiara, assenza di ambiguità o bias silenziosi; allineamento con la separazione tra motore e gestione dati.
* **Contro:** richiede che il chiamante gestisca i missing prima di chiamare `fit`/`score`.
* **Assunzione:** il progetto di manutenzione predittiva pre-elabora già i segnali/feature prima dell'inferenza.


4. **Feature costanti:**
* Se in un nodo $\min == \max$ sulla feature scelta, non si può dividere su quel taglio: si tenta un'altra feature o si arresta il ramo come foglia. Se tutte le feature sono costanti nell'intero dataset, tutti gli alberi avranno radice-foglia con dimensione $\psi$, restituendo score omogenei/stabili senza errori.


5. **Dataset piccoli ($N$ ridotto, es. $N < 10$ o $N = 1$):**
* $\psi = \min(N, \text{max\_samples})$ si adatta automaticamente a $N$. Per $N = 1$, $c(1) = 0$ e $\mathbb{E}[h(x)] = 0$: va definita una regola esplicita (es. score `0.5` o `0.0` documentato) evitando divisioni per zero.


6. **Serializzazione e compatibilità futura:**
* Salvare esplicitamente: versione del formato schema, iperparametri (`n_estimators`, `max_samples`, `max_depth`), `n_features`, `c_psi` (o $\psi$ da cui ricalcolarlo) e la struttura di ciascun albero.
* **Pro:** `load` può validare la versione e rilevare file troncati o incompatibili.
* **Contro:** richiede disciplina nell'aggiornare la versione del formato quando cambia la rappresentazione interna.
* **Assunzione:** si riutilizza il formato/meccanismo di serializzazione già adottato per Decision Tree / Random Forest (da verificare nel codice).



---

## 5. Separazione tra score del motore e soglia nell'applicazione

### Ruoli distinti

* **Motore (`IsolationForest.score`):** produce esclusivamente un punteggio continuo $s_t \in [0, 1]$ per ciascun istante/finestra temporale $t$. Non conosce costi di fermo impianto, turni, SLA o budget di falsi allarmi.
* **Applicazione di manutenzione predittiva:** applica una funzione di decisione $\text{allarme}_t = \mathbb{I}(s_t \ge \tau)$ (o regole su finestre/persistenza) dove la soglia $\tau$ è calibrata sul dominio.

### Validazione con budget di falsi allarmi

Per calibrare $\tau$ rispettando un budget di falsi allarmi (es. al più $k$ falsi allarmi per settimana/giorno o tasso di falsi positivi $\le \alpha$ su periodi sani):

1. **Split temporale rigoroso:** separare dati di training (idealmente periodi operativi normali/sani), un **validation set** dedicato alla calibrazione della soglia e un **test set** finale mai usato per scegliere $\tau$. Evitare leakage temporale tra finestre adiacenti.
2. **Stima della soglia su dati sani/validazione:** calcolare gli score sul validation set (o sulle porzioni marcate come assenza di guasto) e scegliere $\tau$ come quantile superiore (es. $1 - \alpha$) o in modo da rispettare il numero massimo atteso di superamenti di soglia per unità di tempo.
3. **Valutazione fuori campione:** sul test set, misurare falsi allarmi per unità di tempo, precisione/recall o lead time sugli eventi noti, verificando la stabilità della soglia tra regimi operativi diversi.

| Scelta | Pro | Contro | Assunzione |
| --- | --- | --- | --- |
| **Soglia fuori dal motore, calibrata su validation set temporale** | Riutilizzabilità del motore, trasparenza operativa, controllo diretto del budget falsi allarmi | Richiede un validation set rappresentativo del regime normale | Il dataset di validazione include periodi senza anomalie reali per stimare il tasso di falsi allarmi |
| **Soglia fissa hardcodata nel motore** | Semplice da invocare in un singolo passaggio | Non adattabile a diversi asset, frequenze di campionamento o costi di allarme | Non appropriata per un motore generico |

---

## 6. Test C++/Python e confronto riproducibile con le baseline

### Test C++

* **Unit test matematici e strutturali:** verifica di `c(m)` per valori piccoli ($m = 1, 2, 3, 10$), intervallo dello score in $[0, 1]$, profondità massima rispettata, gestione di feature costanti e $N = 1$.
* **Determinismo e errori:** stesso `seed` $\implies$ output identici; input non valido (`n_estimators = 0`, `NaN`, feature mismatch, `score` prima di `fit`) $\implies$ eccezione attesa.
* **Round-trip serializzazione:** `save` seguito da `load` produce identici score su un set di test.

### Test Python 3.11

* **Contratto API e tipi:** forma e dtype (`float64`) dell'array restituito da `score`, concatenazione di `fit(...).score(...)`, compatibilità con array contigui e non contigui.
* **Integrazione:** serializzazione su file temporaneo, comportamento con `seed` fissato vs diverso, coerenza con i test esistenti del repository.

### Confronto riproducibile con le baseline (sintetico, z-score, no-alarm)

* **Fissare seed globali** per generazione dati sintetici, addestramento Isolation Forest e calcolo baseline, salvando configurazione e metriche in modo riproducibile.
* **Distinzione fondamentale tra fonti di verità:**
* **Eventi sintetici noti:** anomalie iniettate o generate con timestamp/indici certi nel benchmark sintetico. Consentono metriche esatte (precision, recall, F1, tempo di rilevazione rispetto all'inizio dell'evento, numero di falsi allarmi al di fuori delle finestre anomale).
* **Etichette proxy:** segnali derivati indirettamente (es. superamento di una soglia fisica/statistica, guasti a valle, o regole euristiche). Vanno trattate come *approssimazioni* soggette a rumore e ritardo: utile riportare l'accordo con le etichette proxy separatamente dagli eventi sintetici noti, senza spacciarle per ground truth assoluta.


* **Confronto con le baseline:**
* **Baseline "nessun allarme":** fissa il limite inferiore (0 falsi allarmi, 0 anomalie rilevate).
* **Baseline z-score:** calcola lo z-score univariato o aggregato rispetto a media/deviazione standard su baseline sana; utile come riferimento semplice e veloce per anomalie su singole variabili, mentre Isolation Forest può catturare deviazioni multivariate o non gaussiane.



---

## 7. Complessità, rischi, alternative e ordine di implementazione

### Complessità

* **Addestramento (`fit`):** per $T$ alberi e sotto-campione di dimensione $\psi = \min(N, \text{max\_samples})$ con profondità media $O(\log \psi)$, il costo è circa $O(T \cdot \psi \cdot \log \psi)$ (con eventuale costo aggiuntivo per scansione feature/min-max a ciascun livello).
* **Inferenza (`score`):** per $M$ campioni di valutazione, circa $O(M \cdot T \cdot \log \psi)$.
* **Memoria:** $O(T \cdot \psi)$ nodi al più per l'insieme degli alberi (poiché ogni albero ha al più $2\psi - 1$ nodi), oltre al buffer di lavoro temporaneo.

### Rischi principali

1. **Disallineamento con convenzioni del repository esistente** (tipi, errori, serializzazione): mitigare ispezionando prima il codice esistente.
2. **Inquinamento del training set con molte anomalie:** se il training set contiene un'alta percentuale di anomalie, lo score può sottostimarle (effetto *swamping*/*masking*); mitigare controllando $\psi$ e la composizione del set di addestramento.
3. **Confusione tra score del motore e soglia operativa:** mitigare mantenendo `score` puro in $[0, 1]$ e calibrando la soglia nel progetto di manutenzione predittiva.

### Alternative architetturali

* **Extended Isolation Forest (EIF):** usa iperpiani casuali inclinati anziché tagli assiali.
* *Pro:* riduce artefatti lungo gli assi coordinati su dati correlati. *Contro:* maggiore complessità algoritmica e di implementazione rispetto all'Isolation Forest standard.


* **Libreria esterna Python (es. scikit-learn) lato applicazione:** *Pro:* rapido da prototipare. *Contro:* non popola il motore C++17 né offre uniformità di runtime/deploy con il resto della libreria.

### Ordine di implementazione consigliato

1. **Ispezione del codebase:** verificare convenzioni di `DecisionTree`/`RandomForest`, gestione errori, serializzazione e test.
2. **Nucleo algoritmico C++:** implementare `c(m)`, costruzione `iTree`, calcolo `score` in $[0, 1]$ e casi limite.
3. **Stato, `seed` e serializzazione:** integrare riproducibilità deterministica e `save`/`load`.
4. **Binding Python 3.11:** esporre classe, parametri, `fit`, `score` e mappatura errori.
5. **Test C++ e Python:** coprire casi limite, determinismo, serializzazione ed errori.
6. **Benchmark e calibrazione soglia:** confrontare Isolation Forest, baseline z-score e baseline senza allarmi sul benchmark sintetico, distinguendo eventi sintetici noti ed etichette proxy, e definire la validazione con budget falsi allarmi nell'applicazione.

Adesso fai le tue valutazioni e decidi una linea implementativa del nuovo modello
````
