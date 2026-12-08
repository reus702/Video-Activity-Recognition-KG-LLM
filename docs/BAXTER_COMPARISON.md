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

### Indizi predetti dal video con supervisione telemetrica

La telemetria delle 245 clip di supporto fornisce sette etichette
indipendenti per clip. Una testa lineare addestrata sugli embedding RGB
del R(2+1)D congelato assegna un punteggio a ogni indizio. Il grafo usa
sei associazioni singole dell'ontologia verificate da KnowRob.

| Indizio | Azione sostenuta |
|---|---|
| `GripperClosing` | `grasp` |
| `HeldObjectRising` | `pick` |
| `StableHeldObject` | `hold` |
| `OscillatingHeldObject` | `shake` |
| `HeldObjectDescending` | `lower` |
| `GripperOpening` | `drop` |

`ObjectHeld` viene predetto ed è disponibile come prefisso nelle
associazioni ordinate dell'ontologia. Il controllo con sensori include
anche le cinque coppie compatibili con gli indizi estratti. Con il ramo
video, gli indizi si riferiscono alla clip intera. Gli scarti misurati
tra l'inizio dei due stream vanno da −17,40 a +41,28 s nello stesso
pilota. Questi scarti e le etichette a livello di clip richiedono un
controllo di sincronizzazione prima di stimare l'ordine degli eventi.

| Configurazione | Macro-F1 validazione | Accuracy test | Macro-F1 test | Decisioni corrette o peggiorate |
|---|---:|---:|---:|---:|
| RGB e prototipi | 98,57% | 97,81% | 97,77% | — |
| RGB + KG con indizi predetti da RGB | 98,71% | **98,10%** | **98,07%** | 3 / 0 |
| RGB + KG con indizi da sensori | 100,00% | **99,05%** | **99,05%** | 13 / 0 |

Il test usa 105 clip e dieci selezioni dei prototipi. La testa è unica
e usa tutto il supporto. Su 70 clip di validazione sono stati fissati
soglia 0,50 per gli indizi, peso 0,02 per le regole singole visive e peso
0,04 per quelle telemetriche. La validazione ha selezionato peso zero
per il contributo incrementale delle coppie telemetriche. La testa ha
ottenuto **97,04% di Macro-F1** sugli indizi rispetto al riferimento dei
sensori. Le tre correzioni corrispondono a due clip `lower`. L'F1 della
classe passa dal 91,67% al 92,86% con il video e al 96,55% con i sensori.

Su 29 clip con una direzione verticale misurata e un oggetto trattenuto,
la testa riconosce 28 direzioni nell'ordine originale. Con i fotogrammi
invertiti conserva 18 direzioni originali e si astiene nelle altre 11.
Con il fotogramma centrale ripetuto si astiene in tutte le clip. Il
controllo mostra sensibilità alla sequenza, con una capacità ancora
insufficiente di distinguere il verso del movimento. Il prossimo
esperimento può usare brevi intervalli sincronizzati e clip di salita e
discesa dello stesso tipo di oggetto. Una verifica su contenitori e
inquadrature più varie aiuterebbe a misurare la generalizzazione.

```powershell
$BaxterRgb = 'outputs/baxter_rgb_pilot_20261206_141314/result.json'
$BaxterMedia = 'outputs/baxter_comparison_20261207/media.zip'
$BaxterCueRun = 'outputs/baxter_visual_cues_rerun'
.\.venv\Scripts\python.exe -B main.py baxter train-visual-cues `
  --rgb-report $BaxterRgb --media $BaxterMedia --output-dir $BaxterCueRun `
  --sensor-report outputs/baxter_comparison_20261207/ablation_final.json
.\.venv\Scripts\python.exe -B main.py baxter check-visual-cue-motion `
  --rgb-report $BaxterRgb --media $BaxterMedia `
  --head (Join-Path $BaxterCueRun 'head.json') --output (Join-Path $BaxterCueRun 'motion_check.json')
```

Gli artefatti verificati sono in `outputs/baxter_visual_cues_20261208/`.
`head.json` contiene i pesi e la soglia, `cue_predictions.json` contiene
gli indizi predetti e misurati, `result.json` registra i confronti e
`motion_check.json` documenta il controllo temporale.

#### Indizi locali e coppie ordinate

L'esperimento successivo aggiunge una testa per tre indizi nelle
finestre RGB di 3 s, con passo di 1,5 s: `ObjectHeld`,
`HeldObjectRising` e `HeldObjectDescending`. Le altre associazioni
singole usano la testa a clip intera. Il ramo temporale può usare le
coppie `ObjectHeld → HeldObjectRising` e `ObjectHeld → HeldObjectDescending`
quando gli indizi provengono da finestre che non si sovrappongono.

Per generare le etichette delle finestre, il ritardo stimato usa la
mediana degli scarti di fine clip nelle altre clip della stessa prova.
Le stime incompatibili con i confini sono scartate. Il bersaglio viene
mantenuto solo se resta invariato spostando l'allineamento di ±0,15 s.
Questa procedura fornisce un allineamento approssimato per il training.
Le clip senza altre registrazioni nella stessa prova sono escluse dalla
supervisione temporale. Il test delle azioni continua a usare tutte le
105 clip e, all'inferenza, esclusivamente RGB.

| Configurazione | Macro-F1 validazione | Accuracy test | Macro-F1 test |
|---|---:|---:|---:|
| RGB e prototipi | 98,57% | 97,81% | 97,77% |
| KG con indizi a clip intera | 98,71% | **98,10%** | **98,07%** |
| KG con singoli indizi locali | 98,71% | 98,00% | 97,97% |
| KG con indizi locali e bonus ordinato selezionato | 98,71% | 98,00% | 97,97% |
| Controllo con bonus ordinato fissato a 0,08 | 98,57% | 96,29% | 96,30% |

Il Macro-F1 dei tre indizi è del 90,52% su 334 finestre di test con
etichetta telemetrica. Per la sola discesa, il modello ne trova 12 su
17. In 14 delle 15 clip `lower` ci sono al massimo due finestre, che
quando sono due si sovrappongono. La coppia per `lower` non si attiva.
La coppia per `pick` si attiva in 15 clip `pick` e 9 clip `shake`.
La telemetria di test registra 27 finestre di salita in clip `shake`.
Con il bonus fisso, 18 predizioni corrette di `shake` passano a `pick`.
La validazione seleziona bonus zero per le coppie. Streamlit continua a
usare la testa a clip intera. Per affinare le coppie serve provare
finestre più brevi e verificare una salita sostenuta insieme a un
controllo esplicito dell'oscillazione.

```powershell
.\.venv\Scripts\python.exe -B main.py baxter train-temporal-cues `
  --rgb-report outputs/baxter_rgb_pilot_20261206_141314/result.json `
  --windows-report outputs/baxter_windows_20261208/result.json `
  --clip-cue-report outputs/baxter_visual_cues_20261208/result.json `
  --media outputs/baxter_comparison_20261207/media.zip `
  --output-dir outputs/baxter_temporal_cues_rerun
```

I report, l'allineamento e la testa sono in
`outputs/baxter_temporal_cues_verified_20261208/`.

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

### Confronto tra clip intere e finestre da 3 secondi

Il comando `baxter compare-windows` confronta il campionamento a clip
intera con finestre complete da 3 s, passo 1,5 s e 16 fotogrammi.
Usa i timestamp originali dei JPEG della camera sulla testa e il
medesimo encoder Kinetics congelato. Le finestre scorrono all'interno
di ciascuna clip etichettata.

Il confronto usa gli stessi oggetti e gli stessi segmenti. Quando un
segmento di supporto storico è troppo breve, il comando seleziona un
rimpiazzo della stessa classe e usa il nuovo segmento in entrambi i
rami. I prototipi delle finestre usano un solo esempio per segmento di
supporto, quello più vicino al centro. La valutazione separa quattro
letture delle finestre, prima finestra, finestra centrale, tutte le
finestre singolarmente e media dei punteggi per clip.

```powershell
.\.venv\Scripts\python.exe -B main.py baxter compare-windows `
  --rgb-report outputs/baxter_rgb_pilot_20261206_141314/result.json `
  --archive 'E:/Baxter Dataset.zip' `
  --output-dir outputs/baxter_windows_rerun
```

Il campionamento a clip intera richiede che sia noto il confine
finale dell'azione. Le finestre permettono di produrre previsioni con
i fotogrammi disponibili quando ciascuna finestra si chiude. Questo
pilota misura la classificazione di finestre già all'interno di
azioni annotate. Per misurare il comportamento su un flusso continuo
servono anche finestre che attraversano i confini delle azioni e
intervalli senza azione.

Il test usa le stesse **102 clip** nelle configurazioni a una risposta
per clip. Restano fuori due clip `hold` e una `lower` perché durano meno
di tre secondi. I rimpiazzi nel supporto sono da uno a cinque per seed
e valgono sia per le clip intere sia per le finestre.

| Configurazione | Unità e numerosità test | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Clip intera, 16 fotogrammi | 102 clip | 98,73% | 98,67% |
| Prima finestra | 102 clip | 85,10% | 82,75% |
| Finestra centrale | 102 clip | 99,12% | 99,05% |
| Tutte le finestre, valutate singolarmente | 409 finestre | 94,43% | 92,62% |
| Media dei punteggi delle finestre | 102 clip | 99,12% | 99,05% |

Le metriche sono medie sulle stesse dieci selezioni di supporto. Su
`shake` l'F1 passa da 40,61% con la prima finestra
a 100% con quella centrale. `shake` produce 195 delle 409 finestre
di test, quindi l'accuracy aggregata sulle finestre ha una diversa
composizione per classe da quella a livello di clip.

La verifica di fattibilità su REASSEMBLE conta 1.075 segmenti con almeno
16 fotogrammi `hand` sui 1.077 segmenti annotati delle quattro macroazioni
nel test. Le metriche Baxter, gli embedding e il piano abbinato sono in
`outputs/baxter_windows_20261208/`.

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
