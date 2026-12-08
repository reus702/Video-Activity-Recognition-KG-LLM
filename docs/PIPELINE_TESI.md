# Riconoscimento di attività robotiche da video, KnowRob e Qwen

**Domanda di ricerca.** Quanto migliora il riconoscimento di quattro azioni di manipolazione quando ai punteggi visivi si aggiungono regole sulle sottoazioni e una revisione con un modello linguistico?

**Risultato principale.** Sul test della telecamera al polso, le regole sulle fasi singole e ordinate portano il Macro-F1 medio dal **50,02% al 68,82%**. La successiva revisione con Qwen, valutata sul seed 0, mantiene tutte le predizioni della pipeline con KnowRob.

## 1. Flusso delle informazioni

```mermaid
flowchart TD
    H["REASSEMBLE HDF5<br/>video hand e timestamp originali"] --> W["Finestre RGB<br/>3 s, passo 1,5 s, 16 fotogrammi"]
    W --> M["R(2+1)D-18 Kinetics-400 congelato<br/>embedding da 512 valori"]
    M --> P["Prototipi 10-shot<br/>quattro punteggi coseno"]
    W --> E["R(2+1)D-18 adattato su hand<br/>due vettori temporali"]
    E --> F["Testa lineare addestrata<br/>nove confidenze per intervallo"]
    F --> K["Matching temporale e bonus"]
    O["Ontologia RDF<br/>export delle query KnowRob"] --> K
    P --> K
    K --> R["Variante 4<br/>ranking e traccia delle evidenze"]
    R --> Q["Revisione offline opzionale<br/>Qwen locale e filtro Python"]
```

| Fase | Dati in ingresso e trasformazione | Dati in uscita |
|---|---|---|
| **Preparazione** | Si estrae il video a colori RGB della camera `hand` dagli HDF5. Si campionano 16 fotogrammi in ordine cronologico per finestra e si conservano i tempi originali della camera. Per misurare le macroazioni si considerano finestre interamente contenute in un segmento annotato di una delle quattro classi. | MP4, timestamp, indici dei frame, ID di registrazione/clip/segmento, etichette e piano dello split. |
| **Macroazioni** | L’encoder video R(2+1)D-18 preaddestrato su Kinetics-400 resta congelato. La media temporale produce un embedding di 512 valori per clip. Per ogni classe si fa la media degli embedding di dieci esempi etichettati di supporto, presi da dieci segmenti distinti. Si confronta l’embedding della clip con i quattro prototipi tramite similarità coseno. | Ranking visivo di `PICK`, `INSERT`, `REMOVE`, `PLACE`. I punteggi coseno non sono probabilità. |
| **Sottoazioni** | Una seconda istanza dello stesso encoder, adattata in precedenza sulle macroazioni di `hand`, resta congelata. Una testa lineare addestrata sulle annotazioni temporali produce nove valori per ciascuno dei due intervalli della finestra. La sigmoid trasforma i valori in confidenze. In valutazione si conservano tutte le fasi con confidenza ≥ 0,65, anche più d’una nello stesso intervallo. | Sottoazioni predette dal video, con confidenza e intervallo temporale. Le annotazioni delle fasi servono a costruire i target di addestramento e validazione della testa. |
| **KnowRob** | KnowRob interroga l’ontologia ed esporta le associazioni. Durante la valutazione, Python abbina le fasi predette alle regole esportate e aggiunge un bonus ai punteggi visivi. | Nuovo ranking e traccia delle regole, con clip, tempi, confidenze e bonus. Il ranking con fasi singole e ordinate è la **variante 4**. |
| **Qwen, opzionale** | Qwen3 4B Instruct quantizzato Q4_K_M gira in locale con Ollama, senza fine-tuning. Riceve il prompt rivisto e un JSON con ranking, punteggi RGB e KG, fasi predette rilevanti e regole abbinate. Può confermare, proporre un cambio citando un’evidenza o dichiarare incertezza. Le annotazioni restano riservate al calcolo delle metriche. | Classe finale, decisione, ID delle evidenze e tempi di risposta. Python verifica la risposta prima di applicare un cambio e compone la breve frase in italiano. |

**Protocollo.** Il piano seleziona 137 registrazioni REASSEMBLE, con 81 di supporto, 20 di validazione e 36 di test, separate a livello di registrazione. Sono state escluse 11 registrazioni con annotazioni sovrapposte. Le valutazioni delle macroazioni usano 2.589 finestre etichettate di validazione e 4.022 di test per seed. Le finestre senza etichetta possono fornire contesto temporale tramite le fasi predette. I risultati riguardano il riconoscimento tra quattro classi in finestre etichettate.

## 2. Regole KnowRob

| Macroazione | Regole su fasi singole | Regole su sequenze |
|---|---|---|
| `PICK` | `Grasp`, `Lift` | `Grasp → Lift` |
| `INSERT` | `Align`, `Push`, `Release` | `Align → Push`, `Align → Release` |
| `REMOVE` | `Grasp`, `Pull` | `Grasp → Pull` |
| `PLACE` | `Release` | — |

- La fase singola o l’ultima fase della sequenza deve essere predetta nella finestra corrente. La prima fase della sequenza può venire dalla stessa finestra o da una precedente della stessa registrazione. Tra fine della prima fase e inizio della seconda devono passare più di 0 e al massimo 6 secondi.
- Per ogni classe si aggiunge al coseno `0,20 × max(0,5 × confidenza della migliore fase singola, confidenza della migliore sequenza)`. La confidenza di una sequenza è la minore tra le confidenze delle sue due fasi. Un’evidenza mancante contribuisce zero.
- Le altre tre fasi predette, `Approach`, `Twist` e `Nudge`, non hanno associazioni attive per il ranking. Il bonus storico sulle macroazioni successive (`PICK → INSERT`, `REMOVE → PLACE`) è escluso dalla variante 4.

## 3. Risultati verificati

### Modelli addestrati

| Modello | Addestramento | Risultato in validazione |
|---|---|---|
| Encoder con addestramento supervisionato su `hand` | Adattamento dell’ultimo blocco di R(2+1)D-18 e della testa a quattro classi su 11.310 finestre. Checkpoint scelto all’epoca 3. | **95,87%** accuracy e **96,16%** Macro-F1 su 2.589 finestre. Nella variante 4 il checkpoint fornisce le feature al ramo delle sottoazioni. |
| Testa delle nove sottoazioni | Strato lineare multi-label con encoder congelato e loss binaria pesata. 2.218 finestre di training e 991 di validazione. Checkpoint scelto all’epoca 11 su 12. | **65,10%** Macro-F1 su 1.977 intervalli annotati, misurato a soglia 0,50. F1 da **32,21%** per `Nudge` a **80,54%** per `Grasp`. |

### Accuracy e Macro-F1 con e senza KnowRob

Media di dieci seed sugli stessi split e con gli stessi punteggi visivi di partenza. L’accuracy misura la quota di finestre classificate correttamente. Il Macro-F1 è la media del F1 delle quattro macroazioni.

| Configurazione | Accuracy validazione | Macro-F1 validazione | Accuracy test | Macro-F1 test |
|---|---:|---:|---:|---:|
| **Senza KG** · RGB e prototipi | 55,05% | 50,52% | 52,74% | 50,02% |
| **Con KG** · Variante 4, regole sulle fasi singole e ordinate predette | 74,73% | 69,07% | **74,38%** | **68,82%** |

- Con le sole regole sulle fasi singole si ottengono 68,92% di accuracy e 63,89% di Macro-F1 in validazione, 67,34% e 63,59% sul test.
- Sul test, il F1 di `REMOVE` sale dal 45,83% al 78,83% rispetto a RGB. Il F1 di `PLACE` passa dal 55,31% con fasi singole al 45,30% con le sequenze. In un caso verificato, una fase `Align` predetta in precedenza si abbina a `Release` e dà un bonus a `INSERT`, che supera il `PLACE` corretto.
- Il replay con fasi annotate forniva a KnowRob gli intervalli del dataset in validazione per misurare l’effetto delle regole in condizioni controllate. Nell’esperimento con prototipi sia per macroazioni sia per sottoazioni, il miglior Macro-F1 di validazione con regole ordinate è stato **53,72%**. I report sono `oracle_validation.json` e `hand_phase_prototype_10shot/validation_comparison.json` sotto `outputs/phase_pilot_20261129/`.

### Revisione con Qwen

| Misura sul test del seed 0 | Variante 4 | Variante 4 con Qwen e filtro |
|---|---:|---:|
| Accuracy su 4.022 finestre | 75,96% | 75,96% |
| Macro-F1 su 4.022 finestre | 68,58% | 68,58% |
| Richieste a Qwen | — | 708 |
| Errori corretti / nuovi errori | — | 0 / 0 |

Il replay seleziona finestre con disaccordo tra RGB e KnowRob o con distacco tra i primi due punteggi KG al massimo di 0,02. Salta quelle in cui tutte le alternative sarebbero bloccate. Il filtro protegge una previsione sostenuta da una sequenza specifica quando il cambio cita soltanto fasi singole condivise. Il test arricchito ha prodotto **698 conferme e 10 risposte non valide**. Il fallback ha mantenuto la classe iniziale in tutti e dieci i casi. Qwen ha selezionato evidenze da citare senza cambiare alcuna classe. Riceve evidenze strutturate già estratte e abbinate, quindi il test misura la sua capacità di revisionare ipotesi, con un effetto nullo sul riconoscimento in questa configurazione.

### Confronto offline con una predizione per azione

Il test usa 1.075 segmenti REASSEMBLE con almeno 16 fotogrammi della
camera `hand`. Il ramo delle macroazioni campiona 16 fotogrammi lungo
l'intero segmento. La testa RGB delle sottoazioni usa finestre da 3 s
interne al segmento, con il campionamento dell'intero segmento come
ripiego quando manca una finestra interna. Il grafo abbina soltanto
evidenze predette all'interno della clip analizzata. Le annotazioni
indicano confini e classi di riferimento. Le informazioni usate per
predire provengono dal video.

| Dataset e configurazione | Clip di test | Evidenze in inferenza | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|
| REASSEMBLE, RGB e prototipi | 1.075 | Video RGB | 49,93% | 49,49% |
| REASSEMBLE, aggiunta di regole singole | 1.075 | Video RGB e fasi predette da RGB | 67,26% | 67,56% |
| REASSEMBLE, aggiunta di regole singole e ordinate | 1.075 | Video RGB e fasi predette da RGB | 83,67% | 82,85% |
| Baxter, RGB e prototipi | 105 | Video RGB | 97,81% | 97,77% |
| Baxter, aggiunta di regole singole con indizi predetti | 105 | Video RGB e indizi predetti da una testa addestrata con telemetria | 98,10% | 98,07% |
| Baxter, aggiunta delle regole con bonus di validazione | 105 | Video RGB e telemetria del robot | 99,05% | 99,05% |

Ogni riga è una media su dieci selezioni di supporto. Per REASSEMBLE il
bonus sulle clip è stato scelto sulle 608 clip di validazione. Le prime
e la quarta riga confrontano lo stesso schema RGB a clip intera. Le
righe con regole usano fonti diverse per gli indizi e misurano il
contributo del grafo all'interno del singolo dataset. I report REASSEMBLE
sono in `outputs/reassemble_whole_clip_20261208/`.

## 4. Dove sono salvati dati e risultati

`$SSD` indica la radice dell’SSD, montato come `E:\` nella configurazione verificata. I percorsi senza prefisso indicano file nella repository locale. I file grandi e i risultati in `outputs/` sono conservati localmente e ignorati da Git.

| Artefatto | Percorso | Contenuto |
|---|---|---|
| Dati originali | `$SSD/Reassemble Dataset/data/*.h5` | Video codificati, timestamp e annotazioni REASSEMBLE. |
| Selezione ufficiale e piano RGB | `outputs/reassemble_plan.json` e `$SSD/outputs/visual_reassemble_hand/plan.json` | Registrazioni incluse ed escluse, split, campionamento e impronte dei metadati. |
| RGB per registrazione | `$SSD/outputs/visual_reassemble_hand/<recording_id>_hand/` | MP4, `*_timestamps.npy`, `clips.json` e `manifest.json`. |
| Encoder con addestramento supervisionato | `$SSD/outputs/experiments/reassemble_hand_finetune/` | `checkpoint.pt`, configurazione del run, `summary.json` e predizioni di validazione. |
| Target delle fasi | `outputs/phase_pilot_20261129/targets.json` | Intervalli annotati, registrazioni, segmenti e ID delle fasi per supporto e validazione. |
| Testa delle fasi | `outputs/phase_pilot_20261129/phase_model_win/` | `checkpoint.pt` della testa e `summary.json` con metriche e finestre selezionate. |
| Embedding per i prototipi | `outputs/phase_pilot_20261129/hand_prototype_10shot/` | Cache di validazione `embeddings.npz` e `embedding_manifest.json`. Gli embedding usati nel test erano stati ricalcolati dai video. |
| Ontologia ed export | `src/datasets/reassemble/ontology/reassemble_phases.ttl` e `outputs/phase_pilot_20261129/phase_rules.json` | Associazioni, query KnowRob positive e impronta dell’ontologia. |
| Confronto RGB–KnowRob | `outputs/phase_pilot_20261129/hybrid_ordered_validation_win.json` e `hybrid_ordered_test_win.json` nella stessa cartella | Metriche, conteggi e matrici di confusione per seed. Per il seed 0 salva ranking e fasi abbinate alle regole, con bonus e tempi. |
| Input arricchito per Qwen | `outputs/phase_pilot_20261129/hybrid_ordered_test_richer_evidence.json` | Ranking di test e migliori abbinamenti singoli e ordinati, separati per candidato. |
| Esito del replay Qwen | `outputs/phase_pilot_20261129/llm_test_richer_evidence_guarded.json` | Input JSON per finestra, risposte verificate, citazioni, latenza e metriche. |

Per riprodurre le fasi, usare `prepare-rgb`, `prepare-phases`, `train-visual`, `train-phases`, `evaluate-hybrid-phases` ed eventualmente `evaluate-llm`. I comandi PowerShell e i parametri sono nel [runbook Windows](PHASES_WINDOWS.md).

Il [confronto Baxter](BAXTER_COMPARISON.md) presenta i risultati del secondo dataset. La modalità video di Baxter riusa il motore delle regole in `src/common/` con gli indizi predetti da una testa RGB. Il confronto con telemetria usa gli indizi estratti dai sensori della stessa clip.
