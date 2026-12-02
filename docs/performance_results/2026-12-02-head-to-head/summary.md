# Benchmark aggiornati con confronto controllato - 2 dicembre 2026

## Confronto Decision Tree–Dense sullo stesso dataset

Questo confronto usa un solo dataset generato una volta e uno split fisso,
riutilizzati da entrambi i modelli. Sono riportate le mediane di tre
esecuzioni; tra parentesi, minimo e massimo.

| Modello | Configurazione | Training | Accuracy test | Baseline |
|---|---|---:|---:|---:|
| Decision Tree Classifier | `max_depth=6`, `min_samples_split=2`, `min_samples_leaf=5` | 92,46 ms (82,62-127,59) | 83,60% | 51,30% |
| Dense | `10-32-16-1`, Adam, lr 0,01, batch 32, 100 epoche | 2.311,91 ms (2.296,54-2.400,83) | 87,50% | 51,30% |

Il tempo mediano del fit dell'albero è circa 25 volte inferiore in queste
configurazioni, con accuracy inferiore di 3,9 punti percentuali. Poiché dati,
split e baseline sono gli stessi, questo è un confronto descrittivo più equo
per questo task sintetico; non dimostra uno speedup generale dell'albero su
una rete neurale. Sono confrontati un fit CART con profondità limitata e 100
epoche Dense.

Il dataset ha 10.000 righe e 10 feature; 8.000 sono usate per il training e
2.000 per il test. Il generatore deterministico usa seed 42 e le etichette sono
ottenute da `sin(x0) + 0.5*x1*x2 + 0.3*x3 + rumore`, con soglia zero. Lo split
usa shuffle con seed 42, non è stratificato. La baseline è la classe
maggioritaria nel test set. I tempi misurano il solo `fit`: generazione,
split, costruzione/configurazione dei modelli e valutazione sono fuori
dall'intervallo cronometrato. La generazione dei dati e lo split sono
riproducibili; l'inizializzazione dei pesi Dense usa `random_device`, quindi
le tre esecuzioni non variano solo per il rumore temporale.

## Altri benchmark sintetici

Questi risultati sono benchmark individuali, su task e generatori propri;
non vanno letti come una classifica incrociata.

| Modello | Configurazione | Training mediano (min-max) | Qualità su test |
|---|---|---:|---:|
| Regressione lineare | 100.000 campioni, 10 feature | 1.538,75 ms (1.535,39-1.669,09) | R² 0,9988 |
| Regressione logistica | 100.000 campioni, 10 feature | 13.151,92 ms (13.131,77-13.976,53) | Accuracy 94,72% |
| Decision Tree Classifier | 10.000 campioni, 10 feature, profondità massima 6, foglia minima 5 | 112,07 ms (100,57-115,57) | Accuracy 83,65%; baseline 50,1% |
| Rete Dense | 10.000 campioni, 10 feature, 100 epoche | 2.208,61 ms (2.152,59-2.629,12) | Accuracy 87,5%; baseline 51,3% |

Il benchmark indipendente dell'albero varia anche campioni, feature e
profondità. Nel punto ripetuto a 5.000 campioni, 10 feature e profondità 6,
le mediane dei tre scenari sono 48,64, 53,80 e 51,88 ms. Il codice usa lo
stesso dataset, seed, split e parametri per questi punti; la differenza
osservata è quindi variabilità temporale tra misure, non un cambio del
generatore.

## Sequenze e checkpoint

Il benchmark ricorrente usa 256 sequenze di training, 64 sequenze test distinte,
8 passi e 20 epoche. Il predittore costante zero ha MSE test 0,15209.

| Modello | Training mediano (min-max) | MSE test |
|---|---:|---:|
| SimpleRNN | 47,80 ms (35,04-68,77) | 0,03529 |
| LSTM | 147,70 ms (122,75-158,33) | 0,01248 |
| GRU | 95,91 ms (91,30-102,73) | 0,01000 |

Il checkpoint GRU con regolarizzazione L2 (15.763 byte) è salvato e caricato
in memoria, senza I/O su disco: salvataggio mediano 0,039 ms e caricamento
27,195 ms. Il benchmark verifica predizioni identiche e prosecuzione del
training identica dopo il ripristino.

## Inferenza e limiti

`inference.csv` riporta cinque misurazioni per modello, in microsecondi per
elemento ammortizzati su batch (1.024 per modelli matriciali, 64 sequenze da
8 passi per i ricorrenti). Non sono latenze di richieste singole. I dati
mostrano outlier importanti, per esempio DecisionTree arriva a 0,304 us per
elemento contro una mediana di circa 0,0098; questi tempi non sono adatti a
conclusioni fini di throughput.

- Intel Core 5 120U, 1 CPU logica disponibile; GCC 14.4.1, Release
  (`-O3 -DNDEBUG`), OpenMP disabilitato.
- Tre esecuzioni sequenziali per i benchmark di training; i dataset e gli
  split sono fissati dai seed nei sorgenti. L'inizializzazione della Dense
  può variare in base allo stato casuale interno della libreria.
- I tempi sono misure a parete su macchina condivisa; il carico può influire.
  Sono dati sintetici e non validano prestazioni su dati reali.
- Il confronto Decision Tree–Dense usa lo stesso split, ma una sola
  configurazione per modello: non è una ricerca di iperparametri né una
  valutazione su split multipli.

La revisione Git di base, lo stato del worktree, le opzioni CMake e gli hash
degli eseguibili sono in `metadata.json`. Gli output grezzi, `results.csv`,
`results.json`, `inference.csv` e i grafici documentano le singole misure.
