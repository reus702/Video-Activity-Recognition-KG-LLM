# Baxter–UR5 — confronto RGB, KnowRob, YOLO e audio

## Esperimento

Il pilota contiene **420 clip già segmentate** dalla telecamera sulla testa del Baxter. Le sette classi sono `grasp`, `pick`, `hold`, `shake`, `lower`, `drop` e `push-fast`. Lo split è lo stesso in tutti i confronti. Ci sono 245 clip di supporto, 70 di validazione e 105 di test, con rispettivamente sette, due e tre varianti di contenitore. Ogni variante appartiene a un solo split. Le 12 varianti del pilota sono blu.

| Ramo | Ingresso e uscita |
|---|---|
| RGB | 16 fotogrammi → R(2+1)D-18 → prototipi e punteggi per le sette classi |
| KnowRob | Apertura e forza della pinza, posizione del braccio → indizi di manipolazione → bonus alla classe sostenuta. Le coppie devono essere in ordine nella stessa clip |
| Oggetti | Otto fotogrammi per clip → YOLO11n COCO → presenza e movimento delle box di `cup`, `bottle` e `bowl` → punteggi accessori |
| Audio | WAV → caratteristiche del transiente → rilevatore di `drop` → possibile bonus solo a `drop` |

Il confronto usa le stesse predizioni RGB delle **dieci selezioni 10-shot**. I modelli audio e oggetti usano il supporto. Ogni bonus viene scelto sulla validazione massimizzando il Macro-F1 e preferendo il valore più basso in caso di parità. Le regole usano i dati della clip senza usare l’etichetta del comportamento o l’ordine fisso tra clip. Le osservazioni della telemetria conservano il clock del robot. L’audio conserva il tempo relativo al WAV.

### Introduzione progressiva degli indizi

| Configurazione | Macro-F1 validazione | Accuracy test | Macro-F1 test |
|---|---:|---:|---:|
| RGB + prototipi Kinetics | 98,57% | 97,81% | 97,77% |
| + KG con indizi singoli | 100,00% | **99,05%** | **99,05%** |
| + coppie ordinate | 100,00% | 99,05% | 99,05% |
| + oggetti YOLO | 100,00% | 99,05% | 99,05% |
| + audio di `drop` | 100,00% | 99,05% | 99,05% |

- **Grafo.** L’indizio più utile è la discesa con l’oggetto trattenuto. Il Macro-F1 complessivo sale di **1,28 punti** e l’F1 di `lower` passa da **91,67% a 96,55%**. Ci sono 13 correzioni e zero regressioni su 1.050 predizioni, ossia 105 clip × 10 selezioni di supporto. La telemetria ha attivato 10 associazioni distinte sul test. L’ontologia contiene 19 associazioni. Le rimanenti richiedono altre osservazioni, un diverso contesto temporale o la classe `look`.
- **Coppie, YOLO e audio.** La validazione aveva già raggiunto il 100% con gli indizi singoli e ha selezionato zero per i tre passaggi aggiuntivi. Attivandoli separatamente con un peso positivo di 0,08 per il controllo di sensibilità, le decisioni sono rimaste le stesse anche sul test.
- **YOLO.** Il ramo ha elaborato 3.360 immagini. Tra le tre categorie di contenitori usate, ha emesso tre rilevamenti `cup`, tutti in una sola clip di test. Non ci sono box di riferimento per misurare la precisione del rilevatore. Con questa copertura il modello COCO è troppo poco informativo per la classificazione Baxter.
- **Audio.** Ha rilevato 11 dei 15 `drop` con zero falsi positivi sulle altre 90 clip. Il ramo RGB riconosce già tutti i `drop` del test.

Il miglioramento del KG riguarda un esperimento **RGB + telemetria**. Nel corrispondente esperimento REASSEMBLE gli indizi sono prodotti a partire dai fotogrammi da una testa addestrata sulle sottoazioni. I risultati Baxter riguardano il riconoscimento su clip già isolate.

### Quanto conta l'ordine dei fotogrammi

Ho ricalcolato gli embedding sulle stesse clip con l'encoder Kinetics congelato, conservando lo split e gli ID di supporto per ogni seed. Nei controlli con un fotogramma e con l'inversione su entrambi gli split ho ricostruito i prototipi dai corrispondenti embedding delle clip di supporto.

| Input RGB | Accuracy test | Macro-F1 test |
|---|---:|---:|
| 16 fotogrammi in ordine cronologico | 97,81% | 97,77% |
| Fotogramma centrale ripetuto 16 volte, per supporto e test | 94,67% | 94,66% |
| 16 fotogrammi invertiti solo nel test, con prototipi cronologici | 96,57% | 96,46% |
| 16 fotogrammi invertiti sia nel supporto sia nel test | 97,90% | 97,86% |

Il singolo fotogramma conserva gran parte della capacità di classificazione. `shake` e `push-fast` conservano F1 del 100% anche con questa rappresentazione. Sulle clip già segmentate del pilota è quindi possibile distinguere molte azioni dalla configurazione visibile in un istante del protocollo. Le sequenze complete aiutano alcune classi, ad esempio `pick` passa da 84,42% a 96,81% di F1. Gli hash SHA-256 dei 6.720 JPEG campionati non hanno mostrato file identici tra gli split. Le varianti test condividono comunque famiglie di contenitori, robot e inquadratura con il supporto.

Il report del controllo è `outputs/baxter_comparison_20261207/rgb_motion_diagnostic_20261207.json`.

### Quali pesi iniziali usare

| Encoder e metodo | Macro-F1 validazione | Accuracy test | Macro-F1 test |
|---|---:|---:|---:|
| Kinetics-400 congelato + prototipi | 98,57% | **97,81%** | **97,77%** |
| REASSEMBLE `hand` congelato + prototipi | 91,94% | 92,00% | 91,96% |
| Kinetics-400 → fine-tuning Baxter | 98,57% | **99,68%** | **99,68%** |
| REASSEMBLE `hand` → fine-tuning Baxter | **99,05%** | 99,37% | 99,36% |

I prototipi usano gli stessi ID di supporto per entrambi gli encoder. Nel fine-tuning sono addestrati l’ultimo blocco e una nuova testa Baxter per tre epoche sulle stesse 245 clip. La selezione dell’epoca usa solo la validazione. Le righe di fine-tuning sono medie sui seed 0, 1 e 2. Il Macro-F1 di test per Kinetics è stato 100%, 99,05% e 100%. Per REASSEMBLE è stato 99,05%, 99,05% e 100%.

**Scelta per il pilota.** Con i prototipi conviene partire da Kinetics, con **+5,81 punti** di Macro-F1 sul test rispetto al checkpoint di REASSEMBLE. Con il fine-tuning Baxter, entrambe le inizializzazioni arrivano vicino al 100%. Il piccolo vantaggio Kinetics sul test e il piccolo vantaggio REASSEMBLE in validazione danno indicazioni diverse, con soli tre oggetti di test condivisi tra i seed. Il confronto del KG è eseguito sui prototipi congelati e quello del fine-tuning usa il ramo RGB.

## Come ripetere

Usare una cartella nuova. Per il ramo YOLO installare `ultralytics` nella `.venv` e usare i pesi ufficiali `yolo11n.pt`. Il codice è stato verificato con Ultralytics 8.4.230. Si può usare il report RGB iniziale salvato localmente o ricrearlo dallo ZIP via `main.py baxter prepare-pilot`. Per `--phase-rules` si può usare l’export KnowRob esistente o rigenerarlo con `python3 -m src.knowrob_queries --baxter --output <file>` da un ambiente che importa KnowRob.

```powershell
$Python = '.\.venv\Scripts\python.exe'
$Run = 'outputs/baxter_new_run'
$Archive = 'E:/Baxter Dataset.zip'
$Rules = 'outputs/baxter_audio_kg_20261206_183913/phase_rules.json'
$Weights = 'outputs/baxter_comparison_20261207/yolo11n.pt'
$Checkpoint = 'outputs/experiments/reassemble_hand_finetune/checkpoint.pt'

& $Python -B main.py baxter prepare-pilot --archive $Archive --output-dir "$Run/rgb"
$RGB = "$Run/rgb/result.json"
& $Python -B main.py baxter prepare-media --rgb-report $RGB --archive $Archive --output "$Run/media.zip"
& $Python -B main.py baxter detect-objects --rgb-report $RGB --media "$Run/media.zip" --weights $Weights --output "$Run/yolo.json"
& $Python -B main.py baxter evaluate-baxter-audio --rgb-report $RGB --archive $Archive --phase-rules $Rules --output "$Run/audio.json"
& $Python -B main.py baxter evaluate-ablation --rgb-report $RGB --media "$Run/media.zip" --yolo-report "$Run/yolo.json" --audio-report "$Run/audio.json" --phase-rules $Rules --output "$Run/ablation.json"
foreach ($Seed in 0, 1, 2) {
    & $Python -B main.py baxter compare-transfer --rgb-report $RGB --media "$Run/media.zip" --checkpoint $Checkpoint --seed $Seed --output-dir "$Run/transfer_seed$Seed"
}
```

I risultati verificati sono sotto `outputs/baxter_comparison_20261207/`. `ablation_final.json` contiene le varianti, le griglie di validazione, i conteggi delle regole e i ranking dettagliati per il primo seed. `yolo_detections.json` conserva le box per fotogramma. `transfer_summary.json` riassume i tre seed. Le sottocartelle `transfer`, `transfer_seed1` e `transfer_seed2` conservano embedding, ranking, checkpoint, metriche per epoca e misure sui due split.

## Verifiche dopo lo spostamento dei moduli

- **REASSEMBLE.** Il nuovo comando ha riprodotto esattamente il report di validazione della variante 4, comprese le metriche dei dieci seed e i 2.589 ranking dettagliati. `reassemble_validation_check.json` contiene la nuova esecuzione. Il dry run Qwen individua ancora 708 richieste sulle 4.022 finestre di test.
- **Baxter.** La nuova estrazione dallo ZIP ha riprodotto il manifest, gli ID di supporto e tutti i ranking RGB originali. KnowRob ha riesportato le 19 associazioni. La ripetizione del confronto multimodale ha dato gli stessi risultati. La ripetizione del training con seed 0 ha dato le stesse metriche per epoca e sul test.
- **Test software.** Superati tutti i 36 test della suite.
