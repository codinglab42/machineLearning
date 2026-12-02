# Benchmark aggiornati - 2 dicembre 2026

## Sintesi

Tempi mediani di tre esecuzioni sequenziali; tra parentesi, minimo e massimo.
Tutti i modelli sono stati misurati sulla stessa macchina e build Release.

| Modello | Dataset e configurazione | Tempo di training | Qualità su test |
|---|---|---:|---:|
| Regressione lineare | 100.000 campioni, 10 feature | 1.801 ms (1.727-2.023) | R² 0,9988 |
| Regressione logistica | 100.000 campioni, 10 feature | 12.674 ms (12.597-14.208) | Accuracy 94,72% |
| Decision Tree Classifier | 10.000 campioni, 10 feature, profondità massima 6, min. 5 campioni foglia | 122 ms (108-152) | Accuracy 83,65%; baseline 50,1% |
| Rete neurale Dense | 10.000 campioni, 10 feature, 100 epoche | 2.242 ms (2.195-2.710) | Accuracy 87,5%; baseline 51,3% |

I dataset sono sintetici e le metriche non rappresentano prestazioni su dati reali.
Le dimensioni indicate sono il numero totale di campioni: 80% training e 20%
test. Il dataset dell'albero usa un segnale non lineare sintetico e uno split
deterministico 80/20. Per la regressione lineare e logistica le configurazioni e i
generatori restano quelli dei rispettivi benchmark.

## Modelli ricorrenti e checkpoint

| Modello | Configurazione | Training mediano (min-max) | MSE test |
|---|---|---:|---:|
| SimpleRNN | 256 sequenze train, 64 test, 8 passi, 20 epoche | 53,3 ms (32,9-73,6) | 0,03529 |
| LSTM | Come sopra | 218,2 ms (211,7-228,5) | 0,01248 |
| GRU | Come sopra | 122,6 ms (91,9-148,7) | 0,01000 |

Il predittore costante zero ha MSE test 0,15209. Il checkpoint GRU con
regolarizzazione L2 è stato serializzato in memoria, senza I/O su disco:
salvataggio mediano 0,037 ms e caricamento 30,369 ms per 15.763 byte. Dopo il
ripristino sono state verificate predizioni identiche e prosecuzione del
training identica.

## Inferenza C++

`inference.csv` contiene cinque misurazioni per ciascun modello. I tempi sono
microsecondi per elemento, calcolati dividendo il tempo della predizione in
batch per il numero di elementi; **non** sono latenze di richieste singole.
Batch: 1.024 elementi per i modelli matriciali e 64 sequenze di 8 passi per i
modelli ricorrenti.

| Modello | Mediana (min-max), us per elemento |
|---|---:|
| Ridge | 0,00940 (0,00911-0,00996) |
| Logistic | 0,00546 (0,00502-0,00964) |
| DecisionTree | 0,00977 (0,00974-0,01410) |
| MLP | 0,51746 (0,09608-0,63061) |
| SimpleRNN | 1,87162 (0,74221-9,26216) |
| LSTM | 7,09487 (1,99619-15,35528) |
| GRU | 1,52203 (1,11648-13,71295) |

La variabilità delle misure di inferenza, soprattutto per i modelli neurali,
è elevata: leggere questi numeri solo come indicativi, non come una
certificazione di prestazioni.

## Ambiente e limiti

- Esecuzione: 2 dicembre 2026; Intel Core 5 120U, 1 CPU logica disponibile.
- GCC 14.4.1, build Release (`-O3 -DNDEBUG`), OpenMP disabilitato.
- Tre ripetizioni dei benchmark di training, eseguite in sequenza; seed e
  dataset deterministici. I valori riportano mediana, minimo e massimo del
  tempo a parete.
- I tempi si riferiscono al `fit` ed escludono generazione dati, train/test split
  e valutazione; la costruzione/configurazione del modello non è cronometrata in
  modo uniforme fra gli eseguibili. Non riguardano i binding Python.
- Nessun confronto con la baseline di novembre: la suite include ora il nuovo
  benchmark Decision Tree e non è un confronto a workload invariato.
- Il processo può essere influenzato dal carico della macchina condivisa. Le
  misure sintetiche non sostituiscono benchmark applicativi.

La revisione Git di base e lo stato del worktree, le opzioni CMake e gli hash
degli eseguibili sono registrati in `metadata.json`. Gli output grezzi,
`results.csv`, `results.json`, `inference.csv` e i grafici permettono di
verificare e riutilizzare i risultati.
