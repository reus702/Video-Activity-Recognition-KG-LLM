# Passaggio a Windows per il training delle sottoazioni

## Obiettivo

La tesi misura il contributo di KnowRob al riconoscimento di `PICK`,
`REMOVE`, `INSERT` e `PLACE` dal video della camera al polso. Il prossimo
esperimento usa le nove sottoazioni annotate in REASSEMBLE. La testa delle
sottoazioni si allena sugli intervalli HDF5. In valutazione riceve solo RGB,
come il classificatore delle macroazioni. Il checkpoint R(2+1)D delle
macroazioni resta congelato.

L’ontologia contiene nove sottoazioni, otto associazioni singole e quattro
sequenze ordinate. Un evento nella finestra corrente può dare evidenza
singola. Un evento precedente della stessa registrazione può rafforzarla
se precede il secondo evento e rientra nel contesto temporale. I bonus
sono positivi e limitati a quello più forte per azione. Il report conserva
query, tempi, confidenze, correzioni e regressioni.

## Risultati verificati sul Mac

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
Sono risultati con fasi annotate. Il training e la valutazione delle
fasi riconosciute da RGB sono i prossimi passaggi. Sul Mac sono passati
il dry run con video reali e i 23 test unitari.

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
Expand-Archive -LiteralPath $Bundle -DestinationPath $Pilot
& $Python -B main.py train-phases --plan-file $Plan --action-run $ActionRun --targets $Targets --output-dir $Model --dry-run
```

Il dry run verifica split, campionamento, checkpoint, file RGB e il
forward di due finestre reali. Se funziona, il prossimo comando avvia
il training della sola testa delle sottoazioni. Le feature congelate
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

## Dopo il training

Valuta su tutte le finestre di validazione, mantenendo uguali video e
punteggi delle macroazioni per tre confronti. Il primo usa solo RGB, il
secondo aggiunge evidenze di fasi singole, il terzo abilita anche l’ordine
delle fasi. Controlla Macro-F1, confusione INSERT/REMOVE, copertura,
correzioni e regressioni. Seleziona soglia e bonus sulla validazione
prima di eseguire `--partition test` in un file diverso.

```powershell
$Validation = Join-Path $Pilot 'rgb_validation_win.json'
& $Python -B main.py evaluate-phases --plan-file $Plan --action-run $ActionRun --phase-run $Model --evidence-file $Evidence --output $Validation
```

Per ripetere la diagnostica con le fasi annotate e gli stessi punteggi
salvati delle macroazioni, usa `replay-phases`. La diagnostica usa solo
le fasi visibili entro ciascuna finestra, senza utilizzare l’ID della
macroazione per selezionarle. La sua misura riguarda annotazioni fornite
al grafo, mentre `evaluate-phases` misura il riconoscimento dal video.

## Contesto da incollare nella nuova chat

> Leggi AGENTS.md, docs/PROJECT_CONTEXT.md e docs/PHASES_WINDOWS.md.
> Riprendi l’esperimento REASSEMBLE sulle sottoazioni. Il codice, l’export
> KnowRob, i target e la diagnostica di validazione sono pronti. Sono su
> Windows. Individua l’SSD, verifica l’ambiente Python e CUDA, estrai il
> pacchetto se necessario ed esegui il dry run. Se il dry run riesce,
> avvia `train-phases` per la testa delle nove sottoazioni sul checkpoint
> wrist congelato. Mantieni PICK, INSERT, REMOVE e PLACE come output finali.
> Valuta prima su validazione, con solo RGB in inferenza, e conserva
> il test per il confronto finale.
