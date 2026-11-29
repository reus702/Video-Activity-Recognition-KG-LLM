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

`evaluate-phases` ripete il confronto con il modello addestrato per le
macroazioni. `replay-phases` legge le fasi annotate per la diagnostica
di quel riferimento.

## Prototipi per macroazioni e sottoazioni

Questa variante usa l'encoder R(2+1)D-18 Kinetics-400 congelato per
entrambi i compiti. Per ogni sottoazione costruisce due prototipi da
esempi di supporto, uno con la fase presente e uno con la fase assente.
KnowRob usa le sottoazioni stimate dal video di validazione.

```powershell
$Prototype = Join-Path $Pilot 'hand_phase_prototype_10shot_run_002'
& $Python -B main.py evaluate-phase-prototypes --plan-file $Plan --targets $Targets --evidence-file $Evidence --output-dir $Prototype --seeds 0 1 2 3 4 5 6 7 8 9 --confidences 0.5 0.55 0.6 --bonuses 0.02 0.05 0.1 0.2
```

Il comando richiede una nuova directory di output. Il report
`validation_comparison.json` contiene i confronti appaiati sullo split
di validazione, i supporti selezionati e gli esempi con le tracce delle
regole. Gli embedding temporali sono salvati accanto al report.

## Contesto da incollare nella nuova chat

> Leggi AGENTS.md, docs/PROJECT_CONTEXT.md e docs/PHASES_WINDOWS.md.
> Riprendi la variante 4 su `hand`. Usa `evaluate-hybrid-phases` per il
> confronto appaiato con macroazioni a prototipi, sottoazioni predette da
> RGB e regole KnowRob singole e ordinate. Verifica checkpoint e split
> del piano sull’SSD e scegli un nuovo file di output. Valuta prima su
> validazione e conserva il test per il confronto finale.
