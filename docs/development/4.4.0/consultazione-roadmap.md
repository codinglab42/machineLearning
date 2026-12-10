# Consultazione sulla roadmap — dopo la 4.4.0

Dopo la 4.4.0 furono raccolti pareri di DeepSeek e Gemini sulle famiglie di
modelli e poi una revisione della roadmap proposta. È una consultazione
strategica, non un audit del codice; le prestazioni o le fonti citate dalle
AI non furono verificate come risultati applicabili al progetto.

## Decisioni

Prima di ampliare il catalogo si è scelto di definire valutazioni e baseline
riproducibili, distinguendo split temporali e per asset, leakage e metriche.
Gradient Boosting e Isolation Forest coprono entrambi bisogni previsti, non
sono una scelta esclusiva per un singolo dataset. Successivamente sono
stati affrontati il protocollo di valutazione e Isolation Forest nella
4.5.0; Gradient Boosting è progettato per la 4.6.0. Modelli temporali e
autoencoder restano subordinati a requisiti e verifiche.

Il prompt che ha prodotto la prima coppia di risposte non è stato recuperato;
quello della revisione della roadmap è riportato sotto. I numeri indicano la
posizione, da zero, tra i messaggi utente del log della sessione locale.

## Trascrizioni

### Proposte iniziali incollate DeepSeek e Gemini, messaggio 20

````text
questo è quello che consiglia deepseek per una libreria di machine learnig per la manutenzione predittiva:
Per una libreria C++ destinata alla manutenzione predittiva, la scelta dei modelli deve coprire tre compiti fondamentali: **classificazione dei guasti**, **stima della vita utile residua (RUL)** e **rilevamento di anomalie**. La letteratura recente mostra un chiaro compromesso: i modelli classici (Random Forest, Gradient Boosting) sono leggeri, interpretabili e adatti all'edge computing; i modelli deep learning (LSTM, CNN-LSTM) offrono prestazioni superiori sui dati temporali ma richiedono più risorse .

Ecco i modelli che una libreria C++ per manutenzione predittiva dovrebbe prioritariamente includere, organizzati per ruolo.

### Modelli classici e ensemble (baseline e produzione su edge)

Questi modelli sono il fondamento per la maggior parte dei casi industriali reali, grazie alla bassa latenza e all'interpretabilità.

| Modello | Compito principale | Note basate sulla letteratura |
| :--- | :--- | :--- |
| **Random Forest** | Classificazione guasti, RUL (regressione) | Ampiamente validato. In uno studio su dati IoT industriali ha raggiunto un'accuratezza di **0.98**, superando SVM e KNN . In un benchmark su dataset NASA C-MAPSS ha ottenuto un'accuratezza del **91.4%** . |
| **Gradient Boosting (XGBoost / LightGBM)** | Classificazione guasti | Spesso la scelta migliore per dati tabellari. LightGBM ha raggiunto un'accuratezza di **0.965** prima dell'ottimizzazione, e **0.985** dopo tuning su un dataset di fresatura . XGBoost è stato usato per la classificazione dei guasti in un'implementazione industriale su larga scala . |
| **Support Vector Machine (SVM)** | Classificazione guasti | Buona alternativa per dataset di piccole/medie dimensioni. Meno performante di RF sui dati IoT industriali (accuratezza inferiore a 0.98) , ma utile come modello di confronto o per problemi a margini netti. |
| **K-Nearest Neighbors (KNN)** | Classificazione guasti | Incluso in framework IIoT per il rilevamento di guasti, sebbene generalmente superato da RF e SVM in accuratezza . Utile per la sua semplicità e come baseline veloce. |

### Modelli per serie temporali e RUL (deep learning)

La manutenzione predittiva industriale si basa su sensori che generano serie temporali (vibrazioni, temperatura, pressione). I modelli sequenziali sono cruciali per catturare il degrado graduale.

| Modello | Compito principale | Note basate sulla letteratura |
| :--- | :--- | :--- |
| **LSTM (Long Short-Term Memory)** | Stima RUL, classificazione sequenziale | Standard de facto per dati temporali. In un confronto su dati CNC, LSTM ha superato Random Forest e SVM nel modellare le dinamiche temporali . In un benchmark su turbofan, LSTM puro ha raggiunto un'accuratezza del **95.8%** . |
| **CNN-LSTM (ibrido)** | Classificazione guasti, RUL, rilevamento anomalie | Attualmente lo stato dell'arte in molti benchmark. Ha raggiunto un'accuratezza del **96.3%** su dati di degrado . In un deployment industriale multi-sito, ha ottenuto un F1 di **0.962** per la classificazione e un RMSE di **14.8 ore** per la RUL, con una riduzione del **68.4%** dei fermi non pianificati . |
| **Autoencoder (AE)** | Rilevamento anomalie (non supervisionato) | Essenziale quando non si hanno etichette di guasto. Addestrato solo su dati "sani", rileva deviazioni tramite errore di ricostruzione. Studi lo usano per determinare la gravità delle anomalie . |

### Modelli per rilevamento anomalie (non supervisionato)

In molti contesti industriali i guasti sono rari e non etichettati. Questi modelli permettono di iniziare a monitorare senza un dataset supervisionato.

| Modello | Compito principale | Note basate sulla letteratura |
| :--- | :--- | :--- |
| **Isolation Forest** | Rilevamento anomalie | Citato in un'architettura di produzione per il rilevamento di anomalie su dati di sensori industriali, con un F1 di **0.918** . Leggero e adatto all'edge. |
| **Autoencoder (AE)** | Rilevamento anomalie | Come sopra, la ricostruzione dell'errore è una tecnica classica per identificare deviazioni in dati non etichettati . |

### Considerazioni architetturali per la libreria

1. **Gerarchia di modelli**: partire dai modelli classici (RF, GB) per la produzione su edge e come baseline; offrire LSTM/CNN-LSTM per chi ha potenza computazionale o dati sequenziali abbondanti; includere AE/Isolation Forest per la fase di avvio senza etichette.
2. **Interpretabilità**: modelli come Random Forest e XGBoost offrono `feature_importance`, fondamentali per la diagnosi industriale e per la fiducia degli operatori.
3. **Serializzazione e deployment**: i modelli classici sono facilmente serializzabili e caricabili su dispositivi edge; i modelli deep learning richiedono formati come ONNX per l'inferenza in C++.
4. **Online learning**: alcune architetture industriali prevedono l'aggiornamento dinamico dei modelli in produzione . Sebbene non sia un "modello" in sé, la libreria dovrebbe supportare il fine-tuning incrementale o il retraining periodico.

In sintesi, una libreria C++ completa per manutenzione predittiva dovrebbe avere come **pilastri**: **Random Forest e Gradient Boosting** per la classificazione tabellare e l'edge computing, **LSTM e CNN-LSTM** per la modellazione temporale e la RUL, e **Autoencoder/Isolation Forest** per il rilevamento anomalie non supervisionato.

Questo è quello che consiglia Gemini
In **manutenzione predittiva** non esiste un unico tipo di problema: a seconda dei dati disponibili (serie storiche di sensori, log di guasto, etichette di degrado o solo funzionamento sano) servono famiglie di modelli diverse.

Una libreria in C++ pensata per questo ambito — soprattutto se deve girare sia in addestramento/batch sia in **inferenza a bassa latenza** su edge o servizi — dovrebbe coprire cinque aree principali.

---

### 1. Rilevamento anomalie (quando mancano etichette di guasto)

Nella pratica industriale i guasti reali sono rari o poco etichettati: si dispone soprattutto di dati di funzionamento normale.

* **Isolation Forest:** molto efficace su feature tabulari derivate da sensori (vibrazioni, temperature, correnti, pressioni) e relativamente leggero in inferenza.
* **One-Class SVM / Support Vector Data Description (SVDD):** utile su spazi di feature compatti e ben normalizzati quando il dataset è di dimensioni contenute-medie.
* **Autoencoder (Dense / MLP o su finestre temporali):** impara a ricostruire i pattern sani; un errore di ricostruzione elevato segnala un comportamento anomalo. Utile anche per isolare anomalie multivariate dove nessun singolo sensore supera la soglia da solo.

---

### 2. Stima della Remaining Useful Life (RUL) e regressione del degrado

Quando hai uno storico del degrado progressivo (es. usura, deriva termica, cicli fino a guasto), il modello stima quanto tempo o quanti cicli restano prima del guasto o calcola un indice di salute (*Health Index*).

* **Random Forest Regressor e Gradient Boosted Trees (GBDT / XGBoost-like):** eccellenti su feature ingegnerizzate (statistiche mobili, RMS, picco-picco, kurtosis, FFT/bande di frequenza, trend) con relazioni non lineari e poca necessità di tuning estremo.
* **Ridge / Lasso / ElasticNet e SVR:** ottimi come baseline veloci, interpretabili e stabili quando il numero di feature derivate è alto o i campioni sono limitati.
* **Modelli sequenziali per serie temporali (LSTM / GRU / 1D-CNN):** utili quando la dinamica temporale grezza o a finestre su più sensori conta più delle sole statistiche riassuntive, a fronte di un costo computazionale maggiore in C++.

---

### 3. Classificazione dei guasti e diagnosi (Fault Classification)

Quando il sistema rileva un'anomalia o un problema noto, serve identificare **quale** componente o modalità di guasto è coinvolta (es. squilibrio rotore, disallineamento, difetto cuscinetto, surriscaldamento, perdita di pressione).

* **Decision Tree e Random Forest Classifier:** facili da ispezionare, robusti a feature eterogenee e veloci in inferenza.
* **Gradient Boosted Decision Trees (multiclasse):** spesso tra i più accurati su dati tabulari di diagnostica.
* **Logistic Regression / MLP (rete feed-forward):** utili per frontiere di decisione lisce o come livello finale su feature già estratte.

---

### 4. Analisi di serie temporali e previsione dei segnali

Prima ancora di classificare un guasto, spesso conviene prevedere l'evoluzione di una grandezza fisica o rilevare cambi di regime nel segnale.

* **Modelli autoregressivi / lineari su finestre (es. AR / Ridge su lag):** molto rapidi in C++ per previsioni a breve orizzonte su singoli canali.
* **LSTM / GRU / TCN (Temporal Convolutional Network):** adatti a dipendenze temporali più lunghe su segnali multicanale sincronizzati.

---

### 5. Cosa fa la differenza in C++ per la manutenzione predittiva

Oltre all'elenco degli algoritmi, in C++ contano molto alcuni aspetti architetturali:

* **Separazione netta tra training e inferenza:** in produzione spesso serve un runtime snello, deterministico e senza allocazioni dinamiche nel ciclo di inferenza (es. per campionamenti ad alta frequenza su vibrazioni o correnti).
* **Supporto a batch e singolo campione:** l'inferenza *real-time* valuta un campione (o una finestra) alla volta con latenza minima; la valutazione storica o multi-asset lavora su matrici contigue in memoria.
* **Calibrazione, soglie e incertezza:** in manutenzione predittiva una previsione puntuale vale meno se non è accompagnata da probabilità/punteggi di anomalia o intervalli, così da tarare il compromesso tra **falsi allarmi** (costosi per fermi inutili) e **mancati allarmi** (costosi per rotture improvvise).
* **Priorità pratica per iniziare:** se devi costruire la libreria a step, partire da **Linear/Ridge Regression**, **Decision Tree / Random Forest** (classificazione e regressione), **Isolation Forest** e **MLP/Autoencoder** copre già la maggior parte dei casi d'uso reali con complessità gestibile.
````

### Prompt di revisione della roadmap, messaggio 24

````text
Agisci da revisore tecnico indipendente. Valuta criticamente la roadmap seguente per una libreria C++ di machine learning destinata alla manutenzione predittiva. Non limitarti a riassumerla o approvarla: segnala priorità discutibili, dipendenze, rischi e alternative motivate.

## Contesto della libreria
La libreria esistente include:
- Decision Tree e Random Forest per classificazione e regressione;
- reti Dense e modelli sequenziali LSTM/GRU;
- binding Python, serializzazione e test.

L’obiettivo è ampliare la libreria in modo utile per casi industriali reali, senza aggiungere algoritmi solo per aumentare il catalogo. Non sono stati specificati dataset, sensori o vincoli hardware precisi; evita quindi di assumere prestazioni o risultati numerici.

## Roadmap proposta
1. **Prima consolidare la valutazione**, prima di aggiungere altri modelli:
   - definire split temporali e per macchina/asset, per ridurre il leakage;
   - valutare classificazione guasti con precision, recall, F1 ed eventualmente PR-AUC;
   - valutare anomalie con falsi allarmi e ritardo di rilevamento;
   - valutare la RUL con MAE/RMSE e considerare metriche asimmetriche solo se motivate;
   - confrontare le baseline già disponibili usando split e protocollo riproducibili.

2. **Aggiungere Isolation Forest** per il rilevamento di anomalie quando le etichette dei guasti sono poche o assenti. Esporre un punteggio di anomalia e calibrare la soglia sui dati di validazione, invece di fissarla arbitrariamente nel modello.

3. **Aggiungere Gradient Boosting per classificazione e regressione**, mirato soprattutto a dati tabellari con feature ingegnerizzate e alla stima RUL. Confrontarlo con Random Forest sulle metriche definite al punto 1.

4. **Scegliere una sola estensione avanzata in base ai risultati**:
   - Autoencoder se il caso prioritario è rilevare anomalie usando dati “sani”;
   - CNN 1D/TCN se i segnali grezzi a finestre dimostrano valore rispetto alle feature ingegnerizzate e alle LSTM/GRU.
   Non implementare automaticamente entrambe senza evidenza dai dati.

SVM, KNN e online learning restano a priorità inferiore e andrebbero introdotti solo se benchmark o requisiti operativi ne mostrano la necessità.

## Cosa ti chiedo
1. La sequenza proposta è sensata? Cambieresti l’ordine? Spiega perché.
2. Quali assunzioni sono rischiose o mancanti, soprattutto per RUL, anomalie e validazione tra asset?
3. Quali metriche e protocolli minimi consiglieresti per il primo passo?
4. Quali difficoltà tecniche vedi nell’implementare Isolation Forest e Gradient Boosting in una libreria C++ esistente con API, serializzazione e binding Python?
5. Quali criteri oggettivi useresti per decidere tra Autoencoder e CNN 1D/TCN?

Non trattare risultati numerici pubblicati come garanzie trasferibili: cita le fonti solo se puoi identificarle con precisione. Concludi con una roadmap rivista, breve e ordinata per priorità, distinguendo ciò che è indispensabile da ciò che è condizionale.
````

### Risposte incollate DeepSeek e Gemini, messaggio 25

````text
Questa è la risposta di DeepSeek:
La roadmap che hai proposto è **nel complesso sensata e ben ordinata**, ma presenta alcuni punti che, da revisore indipendente, ritengo discutibili o che richiederebbero una precisazione. La sequenza "prima consolidare la valutazione, poi aggiungere modelli" è corretta e va mantenuta. Tuttavia, ci sono assunzioni implicite rischiose, soprattutto sulla validazione tra asset e sulla natura della RUL, e alcune scelte tecniche (Isolation Forest prima di Gradient Boosting) meritano una giustificazione più esplicita.

### 1. Sequenza proposta: sensata, con una riserva sull'ordine

L'ordine **1 (valutazione) → 2 (Isolation Forest) → 3 (Gradient Boosting) → 4 (estensione condizionale)** è difendibile. Mettere la valutazione al primo posto è l'unica scelta corretta: senza split temporali e per asset, qualsiasi metrica successiva sarebbe inquinata da leakage. La letteratura metodologica è esplicita sul fatto che split casuali su serie temporali producono stime ottimistiche perché il training contiene informazione "dal futuro" .

La riserva riguarda **l'ordine tra Isolation Forest e Gradient Boosting**. La roadmap mette Isolation Forest al punto 2, prima di Gradient Boosting. Questo ha senso se il caso d'uso prioritario è l'avvio in assenza di etichette. Ma se la libreria ha già Random Forest funzionante, allora **Gradient Boosting è l'estensione più naturale e a minor rischio tecnico**: condivide la stessa famiglia di modelli (alberi), beneficia degli stessi split e delle stesse metriche di valutazione, e si confronta direttamente con Random Forest. Isolation Forest, invece, introduce un paradigma diverso (scoring non supervisionato, calibrazione della soglia) che richiede un protocollo di validazione separato. Se l'obiettivo è ottenere valore industriale rapidamente e le etichette di guasto esistono anche in numero limitato, **Gradient Boosting andrebbe prima di Isolation Forest**. Se invece il contesto operativo è "zero etichette disponibili", allora Isolation Forest prima è giustificato. La roadmap non esplicita questa dipendenza dal contesto.

### 2. Assunzioni rischiose o mancanti

**Sulla RUL.** La roadmap cita "MAE/RMSE e metriche asimmetriche solo se motivate". Questo è troppo timido. Nella manutenzione predittiva, **sovrastimare la RUL è strutturalmente più pericoloso che sottostimarla**: una sovrastima può portare a un guasto catastrofico, mentre una sottostima porta a manutenzione anticipata . La metrica PHM08 (o equivalenti asimmetriche) non è un'opzione "da motivare caso per caso": è parte integrante della definizione stessa di qualità per un sistema prognostico safety-oriented. L'assunzione rischiosa è che MAE/RMSE siano sufficienti come metriche primarie. Non lo sono, se il modello deve essere usato per decisioni di manutenzione. La roadmap dovrebbe trattare le metriche asimmetriche come **requisito minimo per la RUL**, non come extra.

**Sulla validazione tra asset.** La roadmap menziona "split per macchina/asset" ma non affronta il problema della **generalizzazione a un asset mai visto**. Uno split che tiene separati gli asset tra train e test misura una cosa (capacità di generalizzare a una macchina nuova); uno split temporale sullo stesso asset misura un'altra (capacità di prevedere il degrado futuro sulla stessa macchina). Entrambi sono validi, ma rispondono a domande diverse. La roadmap non distingue questi due protocolli. Per una libreria destinata a contesti industriali reali, la distinzione è cruciale: un modello che funziona bene sullo stesso asset ma fallisce su un asset nuovo è inutile in produzione, e viceversa. **Manca un'esplicita dichiarazione di quale generalizzazione si intende misurare.**

**Sulle anomalie.** La roadmap dice di "calibrare la soglia sui dati di validazione". È corretto, ma incompleto. La letteratura recente su calibrazione di soglie per anomaly detection mostra che le regole classiche del tipo μ + kσ possono essere **eccessivamente conservative** quando la distribuzione degli score sui dati sani ha code pesanti, portando a recall nulla a fronte di budget di falsi allarmi fissati . La calibrazione basata su quantili (es. p90, p95) produce operating point più prevedibili e controllabili in termini di volume di allarmi. La roadmap dovrebbe esplicitare che la calibrazione va fatta **in funzione del budget operativo di falsi allarmi**, non con una regola euristica fissa. Inoltre, manca una metrica cruciale per le anomalie industriali: il **ritardo di rilevamento** (quanto tempo passa tra l'insorgenza del degrado e il primo allarme). Valutare solo F1 o falsi allarmi senza il ritardo significa non valutare la tempestività, che è il valore primario della manutenzione predittiva.

**Sulla fattibilità predittiva.** Un'assunzione implicita è che i segnali disponibili contengano effettivamente struttura predittiva stabile. Il framework Predictive Feasibility Assessment distingue tra sistemi con segnali operativamente vitali, parzialmente recuperabili e strutturalmente non vitali . La roadmap non include un passo esplicito per **verificare che il problema sia predittivo prima di aggiungere modelli**. Se i dati non supportano una mappatura stabile tra segnali e degrado, nessun modello — Isolation Forest, Gradient Boosting o altro — colmerà quel divario. Questo è un rischio da segnalare esplicitamente.

### 3. Metriche e protocolli minimi per il primo passo

Per il punto 1 (valutazione), il protocollo minimo dovrebbe includere:

- **Split temporale con embargo**: separare train, validation e test in ordine cronologico, con un intervallo di embargo tra la fine del training e l'inizio del test pari almeno all'orizzonte di predizione (se si predice RUL a 24 ore, l'embargo deve essere ≥ 24 ore). Questo evita che feature e label si sovrappongano tra split .
- **Split per asset come controllo separato**: se i dati lo consentono, addestrare su un sottoinsieme di asset e testare su asset mai visti. Riportare entrambe le metriche (stesso asset e asset nuovo) separatamente.
- **Classificazione guasti**: precision, recall, F1 e PR-AUC. Se le classi sono sbilanciate (tipico in manutenzione), PR-AUC è più informativa di ROC-AUC.
- **RUL**: MAE, RMSE e **PHM08 (o equivalente asimmetrico)** come metrica primaria di qualità operativa. Riportare anche la distribuzione degli errori (sovrastime vs sottostime), non solo la media.
- **Anomalie**: F1, falsi allarmi per unità di tempo (es. per giorno per asset) e **ritardo mediano di rilevamento**. La soglia va calibrata sui dati di validazione in funzione di un budget di falsi allarmi esplicito.
- **Riproducibilità**: seed, versione dei dati, definizione esatta degli split e parametri di preprocessing (es. normalizzazione) vanno registrati e resi riproducibili. La normalizzazione va fittata solo sul training di ogni split, mai sull'intero dataset .

### 4. Difficoltà tecniche nell'implementare Isolation Forest e Gradient Boosting

**Isolation Forest in C++.** L'algoritmo in sé è relativamente semplice: costruzione di alberi casuali, scoring basato sulla lunghezza del path. La difficoltà non è l'algoritmo ma **l'integrazione con l'infrastruttura esistente**. Random Forest nella libreria già gestisce alberi; Isolation Forest usa una struttura ad albero diversa (split casuali, non basati su un criterio di impurità) e produce un punteggio continuo, non una predizione. Questo significa che l'API di `predict` esistente (che presumibilmente restituisce classi o valori) non è direttamente riutilizzabile. Serve un'API separata per lo scoring e la calibrazione della soglia. La serializzazione deve gestire un tipo di modello diverso. I binding Python devono esporre il punteggio, non solo la decisione binaria. Un riferimento utile è l'implementazione in cuML, che ha dovuto affrontare problemi di esportazione degli indici dei campioni per albero e di compatibilità con scikit-learn . La difficoltà principale è quindi **architetturale, non algoritmica**: mantenere coerenza dell'API e della serializzazione tra modelli supervisionati e non supervisionati.

**Gradient Boosting in C++.** Qui la difficoltà è **sostanziale, non banale**. A differenza di Random Forest (alberi indipendenti, facilmente parallelizzabili), Gradient Boosting è **sequenziale per costruzione**: ogni albero dipende dai residui del precedente. Implementare un algoritmo corretto ed efficiente richiede:
- calcolo esatto del gradiente e dell'hessiano per la funzione obiettivo scelta;
- gestione degli split con istogrammi o ordinamento esatto, con impatto significativo su velocità e memoria;
- regolarizzazione (L1/L2), shrinkage, subsampling;
- gestione delle feature categoriche (se rilevanti per il dominio);
- serializzazione del modello completo (non solo alberi isolati, ma la sequenza e i parametri di boosting).

Un'alternativa pragmatica, data l'esistenza di Random Forest, è **non implementare Gradient Boosting da zero**, ma valutare l'integrazione di una libreria matura come LightGBM o XGBoost tramite la loro C API, esponendo un wrapper nella libreria . Questo ridurrebbe drasticamente il rischio tecnico e il tempo di sviluppo, al costo di una dipendenza esterna. La roadmap non menziona questa opzione, che meriterebbe di essere valutata esplicitamente: **implementare da zero è giustificato solo se c'è un requisito stringente di zero dipendenze o di controllo completo dell'implementazione**.

### 5. Criteri oggettivi per scegliere tra Autoencoder e CNN 1D/TCN

La scelta non dovrebbe essere basata sulla preferenza architetturale, ma su **evidenza empirica e vincoli operativi**. I criteri oggettivi che userei:

1. **Disponibilità di etichette di guasto.** Se non ci sono etichette (nemmeno parziali) e il caso d'uso è rilevare deviazioni da comportamento sano, l'**Autoencoder è la scelta obbligata**, perché è addestrabile solo su dati sani. La CNN 1D/TCN richiede esempi etichettati di guasto o di non-guasto per essere addestrata in modo supervisionato (o almeno per validare che le feature apprese siano discriminative). Se le etichette esistono, la CNN 1D/TCN è candidata.
2. **Natura del segnale.** Se il segnale è una serie temporale grezza a finestre (vibrazioni, corrente, temperatura ad alta frequenza) e si sospetta che i pattern locali (transienti, impulsi) contino, la **CNN 1D/TCN ha un vantaggio strutturale** rispetto a un Autoencoder denso o LSTM: le convoluzioni catturano pattern locali in modo efficiente. Se invece il segnale è già feature ingegnerizzate o a bassa frequenza, l'Autoencoder (o anche Isolation Forest) è più appropriato.
3. **Requisito di interpretabilità del punteggio.** L'Autoencoder produce un errore di ricostruzione che è intrinsecamente un punteggio di anomalia continuo, facilmente calibrabile. La CNN 1D/TCN supervisionata produce una probabilità di classe, che richiede calibrazione separata. Se l'operatore ha bisogno di un punteggio interpretabile come "distanza dal normale", l'Autoencoder è più diretto.
4. **Costo di training e inferenza.** Se il deployment è su edge device con risorse limitate, un Autoencoder denso o 1D-CNN leggero può essere più gestibile di un TCN profondo. Ma questo va misurato, non assunto.

**Criterio decisionale sintetico**: se ci sono etichette di guasto sufficienti per un training supervisionato e si sospetta che i pattern locali nel segnale grezzo contino, prova CNN 1D/TCN. Se non ci sono etichette o si vuole un punteggio di anomalia continuo da calibrare operativamente, prova Autoencoder. **Non implementare entrambi in parallelo**; implementa quello che il caso d'uso prioritario richiede e valuta l'altro solo se i risultati mostrano un limite chiaro del primo.

### Roadmap rivista

**Indispensabile (prerequisito per qualsiasi modello aggiuntivo):**

1. **Protocollo di valutazione completo.** Split temporale con embargo e split per asset come controlli separati. Metriche: PR-AUC e F1 per classificazione; MAE, RMSE e **PHM08 per RUL**; F1, falsi allarmi/tempo e **ritardo di rilevamento** per anomalie. Normalizzazione e preprocessing fittati solo sul training di ogni split. Valutare la fattibilità predittiva prima di procedere: se i segnali non mostrano struttura stabile, fermarsi e riportarlo.

2. **Gradient Boosting (o integrazione di LightGBM/XGBoost via C API).** Prima di Isolation Forest, se le etichette di guasto esistono in misura sufficiente. Confronto diretto con Random Forest sugli stessi split e metriche. Se si implementa da zero, pianificare il costo tecnico della natura sequenziale del boosting; valutare l'integrazione di una libreria matura come alternativa a rischio ridotto.

**Condizionale (dipende dal contesto operativo):**

3. **Isolation Forest.** Solo se il caso d'uso richiede rilevamento di anomalie in assenza di etichette o come complemento non supervisionato. API separata per lo scoring, calibrazione della soglia basata su quantili e budget di falsi allarmi, non su regole sigma fisse. Valutazione con ritardo di rilevamento incluso.

4. **Estensione avanzata (Autoencoder *oppure* CNN 1D/TCN).** Decidere in base ai criteri sopra: Autoencoder se mancano etichette o serve un punteggio continuo; CNN 1D/TCN se ci sono etichette e il segnale grezzo a finestre mostra valore rispetto alle feature esistenti. **Non entrambe.** Valutare solo dopo che i punti 1–2 (e eventualmente 3) hanno prodotto risultati riproducibili.

**Bassa priorità (solo su evidenza):** SVM, KNN, online learning. La roadmap originale li esclude giustamente, ma aggiungerei una nota: l'online learning potrebbe diventare rilevante se il contesto operativo richiede adattamento aderente al drift, ma è una complessità significativa e va affrontata solo con una necessità operativa dimostrata.

Questa è la risposta di GEmini:
### 1. Valutazione della sequenza e proposte di riordino

La sequenza è nel complesso solida perché mette al primo posto il protocollo di validazione e la disciplina sperimentale prima di espandere la superficie del codice. Tuttavia, presenta **due punti deboli nell'ordine**:

* **Rischio di "consolidamento a vuoto" sul punto 1:** oggi la libreria non dispone di un rilevatore di anomalie nativo non supervisionato (al di là di eventuale ricostruzione/soglia su reti già esistenti o modelli supervisionati). Consolidare oggi le metriche per le anomalie (falsi allarmi e ritardo di rilevamento) va benissimo come definizione concettuale, ma la misurazione effettiva del flusso di allarme su dati non etichettati o debolmente etichettati diventa concreta solo quando esiste un modello dedicato o un meccanismo di *scoring* di anomalia ben definito.
* **Gradient Boosting vs. Isolation Forest (ordine discutibile):** mettere **Gradient Boosting** prima di **Isolation Forest** può essere più coerente se il caso d'uso dominante è la stima RUL o la diagnosi di guasto su feature tabulari, perché hai già Random Forest sullo stesso spazio di feature e puoi fare un confronto diretto e pulito. Al contrario, se il collo di bottiglia operativo del progetto è la mancanza di etichette di guasto (caso frequentissimo in manutenzione predittiva), **Isolation Forest** sblocca subito un caso d'uso non coperto.
* **SVM, KNN, online learning:** la bassa priorità è sensata. In particolare, KNN su finestre temporali o matrici di feature in C++ diventa rapidamente costoso in memoria e latenza in inferenza, e l'online learning senza un solido rilevamento di *concept drift* e *data leakage* rischia di adattarsi a guasti incipenti trattandoli come normalità.

---

### 2. Assunzioni rischiose o mancanti

* **Stima della RUL (Remaining Useful Life):**
* *Censura e run-to-failure:* la roadmap non chiarisce se i dataset includono serie *run-to-failure* complete o serie troncate (censurate a destra, dove la macchina viene fermata o sostituita prima del guasto). Ignorare la censura distorce l'addestramento e la valutazione.
* *Definizione operativa di "guasto":* la RUL dipende da come viene definita la soglia di fine vita (rottura catastrofica, superamento di una soglia fisica, manutenzione preventiva programmata). Un'etichetta RUL costruita con regole euristiche (es. countdown lineare fisso dagli ultimi `K` cicli) impone un'assunzione forte sul profilo di degrado.
* *Trasferibilità tra asset:* un modello addestrato su macchine che si degradano in modo simile può fallire su asset con ore di funzionamento, carichi o condizioni ambientali diverse.


* **Anomalie:**
* *Assunzione di "dati sani":* etichettare un periodo come "sano" non garantisce l'assenza di degrado latente o micro-difetti già in corso.
* *Stazionarietà e regimi operativi:* macchine industriali lavorano spesso a regimi multipli (RPM, carico, temperatura ambiente). Un modello di anomalia che non condiziona sul regime operativo o non separa i regimi produrrà falsi allarmi ogni volta che cambia il punto di lavoro.
* *Indipendenza temporale:* trattare finestre o campioni come indipendenti ignora l'autocorrelazione e trasforma il rilevamento di un evento prolungato in una serie di scatti discontinui.


* **Validazione tra asset:**
* *Group split non basta da solo:* dividere per `asset_id` (es. *GroupKFold* o *Leave-One-Asset-Out*) riduce il leakage tra serie della stessa macchina, ma se il numero di macchine è piccolo, la varianza tra fold è alta e la prestazione dipende fortemente da quale macchina finisce nel test set.
* *Shift di distribuzione e sensori:* differenze di calibrazione, montaggio sensori, firmware o *duty cycle* tra macchine possono creare un *covariate shift* o *label shift* che lo split per gruppo da solo non cattura se i test non includono asset con condizioni operative diverse.



---

### 3. Metriche e protocolli minimi per il primo passo

Prima di aggiungere nuovi modelli, conviene fissare un protocollo minimo riproducibile e verificabile nei test:

1. **Strategia di split esplicita e bloccata:**
* **Split temporale** quando si valuta la capacità di proiettare nel futuro sullo stesso asset (rispettando l'ordine cronologico, con eventuale *gap*/embargo tra train e test per evitare sovrapposizione di finestre scorrevoli o orizzonti RUL).
* **Split per gruppo (`asset_id` / `unit_id`)** quando si valuta la generalizzazione a macchine mai viste in addestramento.
* Salvataggio o generazione deterministica degli indici di split (con seed esplicito) così ogni modello viene valutato sugli esatti stessi sottoinsiemi.


2. **Classificazione guasti:**
* **Precision, Recall e F1** (macro o per classe, mai solo accuracy globale se le classi di guasto sono sbilanciate).
* **PR-AUC** (*Precision-Recall Area Under Curve*) quando la classe positiva/guasto è rara, perché la ROC-AUC può risultare ottimistica con forte sbilanciamento.


3. **Anomalie (a livello di flusso / finestra, non solo punto isolato):**
* **Tasso di falsi allarmi** (es. falsi allarmi per unità di tempo o per finestra su segmenti nominalmente sani).
* **Ritardo di rilevamento** (*detection delay* / *time-to-detection*): distanza temporale o in numero di finestre tra l'inizio effettivo del segmento anomalo (o della fase di pre-guasto) e il primo allarme sopra soglia, affiancando la percentuale di eventi mancati.


4. **RUL:**
* **MAE** e **RMSE** come metriche base leggibili e comparabili.
* **Metriche asimmetriche** solo se il costo operativo di sottostimare o sovrastimare la vita residua è diverso (es. sovrastimare la RUL porta a guasto in esercizio; sottostimarla porta a fermo anticipato e scarto di vita utile) e se la penalità è formalizzata prima dell'esperimento.


5. **Baseline e riproducibilità:**
* Confrontare sempre i modelli esistenti (Decision Tree, Random Forest, Dense, LSTM/GRU) con una baseline banale (es. media/ultima osservazione per RUL, classe maggioritaria o regola semplice per classificazione) usando lo stesso preprocessing (calcolato **solo** sul training set di ciascun fold per evitare data leakage).



---

### 4. Difficoltà tecniche in C++, serializzazione e binding Python

Implementare **Isolation Forest** e **Gradient Boosting** in una libreria C++ già strutturata con API, serializzazione e binding Python introduce criticità architetturali precise:

* **Disallineamento con il `DecisionTree` esistente:**
* Un albero di *Isolation Forest* non ottimizza impurità (Gini/MSE) su etichette: seleziona casualmente feature e soglie di split e usa la lunghezza del percorso (*path length*) fino all'isolamento (normalizzata in base alla dimensione del sotto-campione). Forzare un albero supervisionato a fare isolamento spesso peggiora leggibilità e prestazioni.
* Un albero di *Gradient Boosting* per regressione/classificazione tipicamente adatta i residui o i gradienti/hessiani del primo/secondo ordine (es. *leaf weights* calcolati dai gradienti, non semplici medie/voti di etichette originali), e richiede una struttura di addestramento sequenziale (stadio per stadio) anziché indipendente come in Random Forest.


* **API e contratto dei modelli:**
* Uniformare `fit`, `predict`, `predict_proba` e `score_samples` / `decision_function` (per le anomalie) senza riempire le classi base di metodi che lanciano eccezioni a runtime per i modelli che non li supportano.
* Gestire coerentemente tipi numerici (`float` vs `double`), layout di memoria (row-major vs column-major) e valori non finiti (`NaN`/`Inf`) che nei sensori industriali compaiono più spesso che nei dataset sintetici.


* **Serializzazione e retrocompatibilità:**
* Aggiungere nuovi tipi di modelli e nuovi parametri di nodo (es. *path length* o *subsampling* / *learning rate* / *shrinkage*) richiede un formato di serializzazione con **versionamento esplicito** e validazione all'atto del caricamento, evitando che file salvati in versioni precedenti diventino illeggibili o vengano caricati con campi non inizializzati.


* **Binding Python e controllo del GIL:**
* Esporre i nuovi parametri, i punteggi di anomalia e gli eventuali metodi di ispezione tramite i binding Python mantenendo chiara la proprietà della memoria (copy vs view/buffer protocol).
* Nei loop di addestramento o inferenza in C++, rilasciare il GIL durante i tratti computazionalmente pesanti (se il runtime lo consente in sicurezza) evita di bloccare altri thread Python, mentre occorre prestare attenzione al determinismo quando si usa il parallelismo.



---

### 5. Criteri oggettivi per scegliere tra Autoencoder e CNN 1D/TCN

La scelta tra **Autoencoder** e **CNN 1D/TCN** non deve basarsi sull'interesse per l'architettura, ma su criteri verificabili sul dataset e sul protocollo del punto 1:

* **Quando scegliere l'Autoencoder:**
* L'obiettivo prioritario è il **rilevamento di anomalie** in assenza o scarsità di etichette di guasto, addestrando su finestre o feature considerate sane.
* Il criterio oggettivo a favore è che l'errore di ricostruzione (o uno score combinato su più canali) riduca il tasso di falsi allarmi e/o accorci il ritardo di rilevamento rispetto a *Isolation Forest* e alle baseline già presenti, mantenendo stabilità al variare del regime operativo.


* **Quando scegliere CNN 1D / TCN:**
* Il caso d'uso richiede di estrarre pattern temporali locali o multi-scala direttamente da **segnali grezzi o serie a finestre** (es. forme d'onda, transitori, correlazioni tra canali nel tempo) per classificazione guasti, RUL o anomalie.
* Il criterio oggettivo a favore è un miglioramento consistente (oltre la varianza tra split temporali/per asset) sulle metriche target rispetto a **Random Forest / Gradient Boosting su feature ingegnerizzate** e rispetto a **LSTM/GRU** già in libreria, **tenendo conto del costo computazionale** (tempo di addestramento, dimensione del modello e latenza di inferenza in C++).


* **Regola di arresto / non adozione:** se nessuna delle due batte in modo netto e riproducibile i modelli più semplici già disponibili (a parità di split e costo), è preferibile non aggiungere complessità alla libreria.

---

### Roadmap rivista (ordinata per priorità)

#### Indispensabile (fondamenta e casi core)

1. **Consolidare protocollo di valutazione e baseline:** definire split temporali e per `asset_id` (con gestione del leakage e del preprocessing dentro i fold), fissare le metriche (precision, recall, F1, PR-AUC per guasti; falsi allarmi e ritardo di rilevamento per anomalie; MAE/RMSE e metriche asimmetriche solo se motivate per RUL) e benchmarkare i modelli già presenti.
2. **Aggiungere Gradient Boosting (classificazione e regressione):** utile per dati tabulari/feature ingegnerizzate e RUL, confrontandolo direttamente con Random Forest sullo stesso protocollo.
3. **Aggiungere Isolation Forest:** utile per anomalie con poche o assenti etichette, esponendo punteggio di anomalia e calibrando la soglia sulla validazione; integrarlo con cura in API, serializzazione versionata e binding Python.

#### Condizionale (solo su evidenza sperimentale e requisiti)

4. **Estensione neurale mirata (al massimo una, solo se batte le baseline):**
* **Autoencoder** se la priorità è il rilevamento anomalie su dati sani e supera *Isolation Forest* / baseline sulle metriche di allarme e ritardo.
* **CNN 1D / TCN** se i segnali grezzi a finestre superano *Gradient Boosting* su feature ingegnerizzate e *LSTM/GRU* esistenti, giustificando il costo computazionale.


5. **SVM, KNN e online learning:** introdurre solo se benchmark specifici o vincoli operativi chiari (es. drift documentato, dimensioni/latenza compatibili) lo richiedono.
````
