# Variante 4 su Windows con video della camera hand

## Obiettivo

La variante 4 usa il Prototype Classifier per classificare `PICK`,
`REMOVE`, `INSERT` e `PLACE` a partire dagli embedding Kinetics congelati.
Un secondo encoder R(2+1)D, congelato dopo il fine-tuning su `hand`,
fornisce le feature alla testa delle nove sottoazioni. La testa è uno
strato lineare addestrato sugli intervalli HDF5. In valutazione i due
rami ricevono RGB e KnowRob usa le fasi predette dalla testa.

L’ontologia delle fasi contiene otto associazioni singole e quattro
sequenze ordinate. Un evento nella finestra corrente può dare evidenza
singola. Una fase precedente della stessa registrazione può completare
una sequenza se precede la seconda fase senza sovrapporsi e dista al
massimo 6 s. Il bonus per azione usa il più forte tra metà della confidenza
singola e la confidenza minore nella coppia, moltiplicato per il bonus base.
Le transizioni statiche tra macroazioni appartengono al
[confronto storico](KNOWROB_BASELINE.md).

## Diagnostica storica con sottoazioni annotate

KnowRob ha restituito tutte le 12 associazioni. La diagnostica ha usato
le 2.589 finestre di validazione e le predizioni già salvate del
classificatore al polso. Con bonus base 0,20 e contesto di 6 s ha ottenuto
questi risultati.

| Variante | Accuracy | Correzioni | Regressioni |
|---|---:|---:|---:|
| Video | 95,87% | 0 | 0 |
| Video e fasi singole annotate | 96,18% | 8 | 0 |
| Video e fasi ordinate annotate | 96,29% | 11 | 0 |

Le 11 correzioni riguardano `INSERT` e `REMOVE`. Il replay esplorativo
con bonus 0,40 arriva a 96,52% con 17 correzioni e zero regressioni.
Il replay diagnostico fornisce a KnowRob le fasi lette dagli HDF5. La
valutazione principale più sotto ricava le fasi direttamente dai video.

## File da trasferire

- Con Git trasferisci il codice, l’ontologia, i test e questa guida.
  Controlla `git status --short` prima di fare il commit.
- L’SSD contiene `Reassemble Dataset\data`, la copia dei video con il
  piano in `outputs\visual_reassemble_hand` e il checkpoint delle
  macroazioni in `outputs\experiments\reassemble_hand_finetune`.
  Conserva i file originali del piano e del run. I comandi risolvono il
  percorso dei video accanto a `plan.json` e verificano il suo hash.
- `phase_pilot_20261129.zip` contiene `targets.json`, `phase_rules.json`
  e `oracle_validation.json`. I comandi lo cercano in `outputs` sull’SSD.
  La cartella `outputs` è ignorata da Git. I file grandi e l’ambiente
  virtuale restano sul disco.

## Avvio in PowerShell

Dalla guida alla [preparazione RGB e al fine-tuning](FEW_SHOT_BASELINE.md#train-on-the-wrist-camera-with-rgb-and-labels)
si possono ricostruire il piano `hand` e il checkpoint dell’encoder.

Dalla radice del repository, dopo il pull, usa la `.venv` con Python 3.12
e PyTorch CUDA su Windows. Cambia `E:` in base alla lettera assegnata all’SSD.

```powershell
$Drive = 'E:\'
$Python = '.\.venv\Scripts\python.exe'
$Plan = Join-Path $Drive 'outputs\visual_reassemble_hand\plan.json'
$ActionRun = Join-Path $Drive 'outputs\experiments\reassemble_hand_finetune'
$Bundle = Join-Path $Drive 'outputs\phase_pilot_20261129.zip'
$Pilot = 'outputs\phase_pilot_20261129'
$Targets = Join-Path $Pilot 'targets.json'
$Evidence = Join-Path $Pilot 'phase_rules.json'
$Model = Join-Path $Pilot 'phase_model_win'

& $Python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
if (-not (Test-Path -LiteralPath $Pilot)) {
    Expand-Archive -LiteralPath $Bundle -DestinationPath $Pilot
}
& $Python -B main.py train-phases --plan-file $Plan --action-run $ActionRun --targets $Targets --output-dir $Model --dry-run
```

Il dry run verifica split, campionamento, checkpoint, file RGB e il
forward di due finestre reali. Per addestrare una nuova testa, scegli
una directory `$Model` libera e usa il prossimo comando. Le feature congelate
vengono calcolate una volta e riusate per le 12 epoche.

```powershell
& $Python -B main.py train-phases --plan-file $Plan --action-run $ActionRun --targets $Targets --output-dir $Model
```

Il pilota seleziona fino a 256 finestre per sottoazione in training e
128 in validazione, con deduplica delle finestre condivise. Le opzioni
`--train-per-phase 0` e `--validation-per-phase 0` usano tutte le finestre
utilizzabili. Con 16 fotogrammi per finestra, l’encoder produce due celle
temporali. Ciascuna cella ha nove target binari. Una cella contribuisce
alla loss se contiene almeno quattro fotogrammi coperti dalle annotazioni.
Il report del training contiene precision, recall e F1 per sottoazione.

Se occorre ricostruire i target, il comando legge soltanto support e
validazione dallo split salvato. Per riscrivere il report usa un percorso
di output libero.

```powershell
$Raw = Join-Path $Drive 'Reassemble Dataset\data'
& $Python -B main.py prepare-phases --plan-file $Plan --raw-dir $Raw --output $Targets
```

Il file `phase_rules.json` è l’export live di KnowRob. Si può rigenerare
con `python3 -m src.knowrob_queries --phases --output <file>` in un
ambiente con il binding KnowRob 2. La valutazione usa direttamente questo
export. Al training bastano i target e i video RGB.

## Valutazione principale della variante 4

Il comando verifica i checkpoint, usa dieci esempi di supporto per
macroazione e ripete la valutazione per i seed da 0 a 9. Mantiene uguali
video e punteggi delle macroazioni nei tre confronti. Il risultato
principale è `ordered_phases`. I risultati `video` e `single_phases`
misurano il contributo delle fasi e del loro ordine.

```powershell
$PrototypeCache = Join-Path $Pilot 'hand_prototype_10shot'
$Validation = Join-Path $Pilot 'hybrid_ordered_validation_run_002.json'
& $Python -B main.py evaluate-hybrid-phases --plan-file $Plan --action-run $ActionRun --phase-run $Model --evidence-file $Evidence --prototype-dir $PrototypeCache --output $Validation
```

Senza un archivio di embedding compatibile, ometti `--prototype-dir`.
Il comando li estrarrà dai video. I valori predefiniti sono soglia
`0.65`, bonus base `0.20` e contesto `6` s. Il confronto produce
metriche per seed e conserva le query, i tempi e i bonus del ranking
ordinato per il primo seed. Usa `--partition test` con un nuovo file
di output dopo aver fissato i parametri sulla validazione.
L'archivio di validazione non contiene le finestre di test.

## Pilota LLM in replay

Il comando `evaluate-llm` legge il report esistente della variante 4 e
riesamina il seed con le predizioni dettagliate. Seleziona le finestre in
cui RGB e KnowRob divergono o in cui i due punteggi KnowRob più alti
distano al massimo 0,02. Il campione è riproducibile e di default contiene
fino a 120 finestre. Usa le fasi già salvate nel report e i loro tempi
relativi alla fine della finestra corrente. Le etichette sono usate solo
per calcolare le metriche.

```powershell
$Validation = Join-Path $Pilot 'hybrid_ordered_validation_win.json'
$Preview = Join-Path $Pilot 'llm_validation_preflight_run_002.json'
& $Python -B main.py evaluate-llm --report $Validation --output $Preview --dry-run
```

Il dry run esporta gli input per l'LLM. Per misurare il ragionamento,
avvia il servizio locale Ollama e carica il modello
`qwen3:4b-instruct-2507-q4_K_M`. Esegui lo stesso comando senza
`--dry-run`, con `--timeout 120` per il primo caricamento, e scrivi
su un nuovo file di output. La decisione deve citare
un'evidenza valida per cambiare classe. In caso di incertezza o errore il
comando mantiene la classe della variante 4. Il report registra le
decisioni, le evidenze citate, le correzioni, le regressioni e la latenza.
La frase in italiano è costruita dalle evidenze verificate.

Il reasoner usa il prompt rivisto. Con `--phase-rules $Evidence` il
comando calcola il risultato anche con il filtro, usando le stesse
risposte di Qwen. Il filtro conserva la classe iniziale quando la sostiene
una sequenza specifica e il cambio cita soltanto fasi singole che
sostengono entrambe le azioni.

I report ibridi nuovi salvano separatamente la migliore evidenza singola
e la migliore sequenza per ogni candidato. Con l'export delle regole,
Qwen riceve entrambe e vede quali altre macroazioni sono sostenute da ogni
evidenza. Per un report precedente, la cache delle sottoazioni RGB
compatibile permette di ricostruire le associazioni e verificare i
bonus già salvati.

```powershell
$PhaseCache = Join-Path $Pilot 'wrist_phase_cells_validation_win.json'
$Richer = Join-Path $Pilot 'llm_validation_richer_evidence_run_002.json'
& $Python -B main.py evaluate-llm --report $Validation --output $Richer --phase-rules $Evidence --phase-cache $PhaseCache --limit 120 --timeout 120
```

## Test finale con prompt rivisto e filtro Python

`--guard-only` calcola il risultato del filtro e lo confronta con la
variante 4 già salvata. Sulle 4.022 finestre del seed 0, Qwen riceve solo
le 708 per cui le evidenze disponibili permettono almeno un cambio
accettabile. Le altre finestre mantengono la scelta della variante 4 e
contribuiscono alle metriche. Per avviare il test da PowerShell con Ollama
in esecuzione, usa questo comando dalla radice della repository.

```powershell
$Pilot = 'outputs\phase_pilot_20261129'
$Run = Join-Path $Pilot ('llm_test_guarded_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $Run | Out-Null
& .\.venv\Scripts\python.exe -B main.py evaluate-llm `
    --report (Join-Path $Pilot 'hybrid_ordered_test_richer_evidence.json') `
    --partition test --guard-only `
    --phase-rules (Join-Path $Pilot 'phase_rules.json') `
    --limit 4022 --timeout 120 `
    --output (Join-Path $Run 'risultati.json') 2>&1 |
    Tee-Object -FilePath (Join-Path $Run 'avanzamento.log')
```

Il terminale mostra il numero di richieste completate e il tempo stimato
alla fine. Nella stessa cartella, `avanzamento.log` conserva il testo del
terminale e `risultati.json` contiene le decisioni e le metriche finali.
Il comando usa il report di test arricchito con le evidenze singole e
ordinate. Il [riepilogo per la tesi](PIPELINE_TESI.md) riporta i risultati
verificati e i percorsi degli altri artefatti.

## Classificazione offline su clip REASSEMBLE intere

Il comando restituisce una predizione per segmento annotato. Il ramo
delle macroazioni usa 16 fotogrammi distribuiti lungo l'intero segmento,
Kinetics congelato e i dieci esempi per classe di ciascun seed già usati
per la variante 4. La testa RGB delle sottoazioni usa le finestre da
3 s interamente contenute nel segmento. Quando manca una finestra
contenuta, usa i 16 fotogrammi del segmento. KnowRob abbina le fasi
predette entro lo stesso segmento e il bonus è scelto in validazione.
Il codice legge dagli HDF5 i confini, le etichette e i timestamp video.
Tutte le evidenze di inferenza provengono dai fotogrammi RGB.

```powershell
$Pilot = 'outputs/phase_pilot_20261129'
.\.venv\Scripts\python.exe -B main.py reassemble evaluate-whole-clips `
  --plan-file outputs/visual_reassemble_hand/plan.json `
  --raw-dir 'E:/Reassemble Dataset/data' `
  --action-run outputs/experiments/reassemble_hand_finetune `
  --phase-run (Join-Path $Pilot 'phase_model_win') `
  --phase-rules (Join-Path $Pilot 'phase_rules.json') `
  --output-dir outputs/reassemble_whole_clip_rerun
```

`result.json` riassume i risultati. `validation.json` e `test.json`
contengono i risultati per seed e le predizioni dettagliate del primo
seed. Il comando usa una nuova cartella per ogni esecuzione.

## Confronto opzionale con la telemetria di REASSEMBLE

L'export si genera da un ambiente che importa KnowRob con
`python3 -m src.knowrob_queries --telemetry --output <file>`. Il
confronto legge le predizioni già salvate della variante 4 e allinea
posizione e apertura della pinza al video. Seleziona un bonus per
azione in validazione e lo applica sul test. I report disponibili
contengono i ranking completi per il seed 0.

```powershell
$Pilot = 'outputs/phase_pilot_20261129'
$Telemetry = 'outputs/reassemble_telemetry_20261208'
.\.venv\Scripts\python.exe -B main.py reassemble evaluate-telemetry `
  --plan-file outputs/visual_reassemble_hand/plan.json `
  --raw-dir 'E:/Reassemble Dataset/data' `
  --validation-report (Join-Path $Pilot 'hybrid_ordered_validation_win.json') `
  --test-report (Join-Path $Pilot 'hybrid_ordered_test_win.json') `
  --evidence-file (Join-Path $Telemetry 'phase_rules.json') `
  --output (Join-Path $Telemetry 'result_rerun.json')
```

Il report `result.json` del primo confronto contiene le due regole,
i bonus selezionati, le metriche e i ranking con le evidenze temporali.

Per provare anche la regola di trazione per `REMOVE`, usare un export
generato con `python3 -m src.knowrob_queries --telemetry-remove --output <file>`.
Nel comando precedente usare il nuovo export e un nuovo percorso di
output. Aggiungere `--freeze-bonuses-from outputs/reassemble_telemetry_20261208/result.json`
per riprodurre le predizioni di riferimento con `PLACE` a +0,08 e
calibrare soltanto `REMOVE`. Il confronto eseguito è salvato in
`outputs/reassemble_telemetry_remove_20261208/result.json`.

## Contesto da incollare nella nuova chat

> Leggi AGENTS.md, docs/PROJECT_CONTEXT.md e docs/PHASES_WINDOWS.md.
> Riprendi la variante 4 su `hand`. Usa `evaluate-hybrid-phases` per il
> confronto appaiato con macroazioni a prototipi, sottoazioni predette da
> RGB e regole KnowRob singole e ordinate. Verifica checkpoint e split
> del piano sull’SSD e scegli un nuovo file di output. Valuta prima su
> validazione e conserva il test per il confronto finale.
