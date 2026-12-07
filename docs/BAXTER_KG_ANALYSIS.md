# Baxter e KnowRob

## Esperimento RGB di riferimento

Il pilota usa le clip già separate del dataset Baxter–UR5 95-Objects e le etichette delle cartelle. Per ogni clip della camera sulla testa campiona 16 fotogrammi e produce un embedding con R(2+1)D-18 e i pesi originali Kinetics-400 congelati. I prototipi sono medie di 10 embedding di supporto per comportamento.

Il test usa 105 clip di tre varianti di contenitore tenute fuori dal supporto. Su dieci selezioni di supporto, il solo RGB ha ottenuto **97,81% di accuracy** e **97,77% di Macro-F1**. Tutti gli errori di test riguardano il comportamento `lower`. Il campione comprendeva 12 varianti di contenitore, tutte blu. Le metriche misurano il riconoscimento su clip già segmentate.

## Relazioni nell'intero archivio

L'audit ha letto entrambe le parti dell'archivio interno. Sono presenti **95 varianti di contenitore, 950 cartelle di prova e 3.800 clip**. Ogni variante ha esattamente cinque esempi di ciascuno degli otto comportamenti. Perciò nell'archivio la frequenza di un comportamento, sapendo quale oggetto viene usato, è **12,5% per ciascuna azione**. Colore, contenuto e peso non cambiano questa frequenza.

Su 475 prove con più comportamenti, **474** seguono l'ordine `look → grasp → pick → hold → shake → lower → drop`, ordinando le clip per timestamp della camera sulla testa. In una prova di `baxter_green-nutsandbolts-150g`, `lower` e `drop` si sovrappongono per quasi 13 s e terminano allo stesso timestamp. Quel passaggio va escluso dalle regole che richiedono un ordine verificato. Le 475 clip `push-fast` sono in altrettante prove separate, con una sola clip per prova.

| Passaggio osservato nella stessa prova | Occorrenze | Distanza mediana tra le clip | Entro 6 s e senza sovrapposizione |
|---|---:|---:|---:|
| `grasp → pick` | 475 | 1,74 s | 475 |
| `shake → lower` | 474 | 5,67 s | 332 |
| `lower → drop` | 474 | 1,94 s | 474 |

## Quanto aiuta la sequenza del protocollo

Ho stimato sul supporto l'azione che segue più spesso ciascun comportamento. Per il replay sul test ho ordinato le clip della stessa prova per timestamp. Ho usato la **predizione RGB della clip precedente** per proporre il successore. Quando la regola non era applicabile, ho mantenuto la predizione RGB corrente.

| Configurazione diagnostica | Accuracy media sulle stesse 105 clip |
|---|---:|
| RGB e prototipi | 97,81% |
| Successore della predizione RGB precedente, con fallback RGB | 98,67% |

Il replay corregge in media 2,3 clip e ne peggiora 1,4 per selezione di supporto. L'ordine imposto nella raccolta rende il comportamento molto prevedibile. Questo confronto misura quanto si può sfruttare il protocollo di Baxter. Per verificare il contributo di regole di manipolazione trasferibili servono evidenze osservate nelle immagini e un controllo separato basato sul solo ordine.

Il limite di 6 secondi usato su REASSEMBLE lascia fuori **142** passaggi validi `shake → lower` dell'archivio Baxter. La durata del contesto va quindi verificata in validazione.

## Evidenze da rappresentare nel grafo

Il grafo può collegare le prove ai contenitori e registrare per ogni osservazione l'intervallo, la confidenza, la fonte e il comportamento candidato. Colore, contenuto e peso sono metadati associati all'oggetto. Durante il test il sistema deve ricavare le evidenze da ciò che osserva.

| Evidenza | Candidato sostenuto |
|---|---|
| La pinza si chiude mentre raggiunge il pezzo | `grasp` |
| Il pezzo resta nella pinza e sale | `pick` |
| Il pezzo resta nella pinza e scende | `lower` |
| La pinza si apre e il pezzo si separa | `drop` |

Una delle clip `lower` più spesso sbagliate mostra il pezzo quasi fermo nei fotogrammi ispezionati. Anche la telemetria di quella clip mostra una variazione verticale contenuta. In questo caso una regola basata sulla discesa ha poca evidenza. La predizione della fase precedente può fornire contesto, e la regola dovrebbe esprimersi come bonus o astenersi quando manca un segnale affidabile.

Ho controllato i segnali di altezza e apertura su 30 clip per comportamento di movimento, da sei varianti di contenitore. In `grasp` l'apertura della pinza diminuisce in 30 casi su 30. In `drop` aumenta in 30 su 30. Con una soglia descrittiva di 2 cm, lo spostamento verticale netto è verso l'alto in 30 `pick` su 30 e verso il basso in 29 `lower` su 30. Anche le 30 clip `shake` salgono in termini netti, quindi per distinguere `pick` serve verificare se il movimento verso l'alto è regolare o alternato. Queste misure provengono dalla telemetria e servono a formulare regole da provare sulle immagini.

## Adattamento della variante 4

1. Riusare il ramo RGB con prototipi. Per il confronto più vicino a REASSEMBLE, definire e verificare due macroazioni di prova, **presa e sollevamento** (`grasp → pick`) e **abbassamento e rilascio** (`lower → drop`). Raggruppare solo clip della stessa prova e conservare timestamp e intervalli tra le clip.
2. Usare le etichette già disponibili per addestrare una testa che predice una fase per clip elementare. Per tornare alla risoluzione di due celle per finestra usata su REASSEMBLE, occorrono confini più precisi. Durante il test, passare al grafo confidenze e tempi delle fasi predette da RGB. Tenere tutte le registrazioni dello stesso oggetto nello stesso split.
3. Riutilizzare il confronto appaiato tra punteggi RGB e punteggi aggiornati dal grafo. Confrontare anche il solo ordine del protocollo e misurare accuracy, Macro-F1, errori corretti ed errori introdotti. Stimare soglia, bonus e durata del contesto in validazione.

Le categorie di macroazione proposte sono definite a partire dal protocollo di Baxter. Il confronto con REASSEMBLE riguarda il contributo del grafo sullo stesso dataset e sulle stesse clip.

I risultati sono salvati in `outputs/baxter_relations_20261206_153538/`. I file principali sono `audit.json` per i conteggi, `episodes.json` per l'inventario delle clip, `protocol_replay.json` per il confronto sui prototipi e `telemetry_verified.json` per il campione con i segnali del robot.

## Regole presenti nell'ontologia Baxter

KnowRob ha verificato ed esportato tutte le 19 associazioni di [baxter_actions.owl](../src/datasets/baxter/ontology/baxter_actions.owl). La freccia indica l'ordine in cui devono essere osservati i due indizi. Ogni associazione sostiene una classe candidata.

| Comportamento | Indizi singoli, applicabili separatamente | Coppie ordinate, applicabili separatamente |
|---|---|---|
| `look` | Pausa di ispezione | Vista orientata verso l'oggetto → pausa di ispezione |
| `grasp` | Chiusura della pinza | Avvicinamento → chiusura della pinza. Chiusura della pinza → oggetto trattenuto |
| `pick` | Oggetto trattenuto in salita | Oggetto trattenuto → oggetto trattenuto in salita |
| `hold` | Oggetto trattenuto e stabile | Oggetto trattenuto in salita → oggetto trattenuto e stabile |
| `shake` | Oggetto trattenuto che oscilla | Oggetto trattenuto → oggetto trattenuto che oscilla |
| `lower` | Oggetto trattenuto in discesa | Oggetto trattenuto → oggetto trattenuto in discesa |
| `drop` | Apertura della pinza. Separazione dell'oggetto dalla pinza. Indizio acustico di impatto | Apertura della pinza → separazione dell'oggetto dalla pinza |
| `push-fast` | Spostamento laterale rapido dell'oggetto | Contatto laterale → spostamento laterale rapido |

Il primo pilota usa la sola associazione acustica. Il successivo [confronto multimodale](BAXTER_COMPARISON.md) usa i segnali della pinza e del braccio per ricavare alcuni indizi e alcune coppie ordinate. Il classificatore RGB fornisce un punteggio per comportamento sull'intera clip. I piloti usano sette classi e lasciano fuori `look` perché ha solo cinque JPEG per clip. L'ordine fisso dei comportamenti imposto dalla raccolta rimane nel confronto diagnostico.

## Pilota audio su `drop`

Il rilevatore prende il transiente più evidente del WAV, ne descrive l'andamento e lo spettro e stima un punteggio `drop` con un modello lineare addestrato sulle 245 clip di supporto. Usa le etichette a livello di clip per l'addestramento. La soglia di rilevamento e il bonus per il punteggio di `drop` sono scelti sulle 70 clip di validazione. Le 105 clip di test provengono da oggetti distinti. Il tempo del transiente è espresso rispetto all'inizio del WAV.

| Misura | Validazione | Test |
|---|---:|---:|
| `drop` riconosciuti dall'audio | 8/10 | 11/15 |
| Falsi positivi audio | 0/60 | 0/90 |
| F1 audio per `drop` | 88,89% | 84,62% |
| Accuracy RGB | 98,57% | 97,81% |
| Accuracy RGB + KG audio | 98,57% | 97,81% |
| Macro-F1 RGB | 98,57% | 97,77% |
| Macro-F1 RGB + KG audio | 98,57% | 97,77% |

La validazione ha dato gli stessi risultati per tutti i bonus provati. In caso di parità il codice sceglie il bonus minore, quindi zero. Il solo RGB riconosce già tutti i `drop` del test del pilota. Il rilevatore è stato valutato sul riconoscimento del comportamento e il dataset non fornisce il timestamp annotato dell'impatto.

Le 19 associazioni sono in `outputs/baxter_audio_kg_20261206_183913/phase_rules.json`. Le caratteristiche delle 420 clip sono in `audio_features.json`. Il report `result.json` conserva la calibrazione, le metriche e i punteggi per clip.

Per esportare le associazioni eseguire `python3 -m src.knowrob_queries --baxter --output <percorso-nuovo.json>` da un ambiente che può importare KnowRob. In PowerShell si può ripetere il confronto con l'export già verificato e le caratteristiche già estratte.

```powershell
$Pilot = 'outputs/baxter_audio_kg_20261206_183913'
.\.venv\Scripts\python.exe -B main.py evaluate-baxter-audio `
  --rgb-report outputs/baxter_rgb_pilot_20261206_141314/result.json `
  --audio-features (Join-Path $Pilot 'audio_features.json') `
  --phase-rules (Join-Path $Pilot 'phase_rules.json') `
  --output (Join-Path $Pilot 'result_rerun.json')
```

In alternativa si possono estrarre le caratteristiche direttamente dall'SSD passando `--archive 'E:/Baxter Dataset.zip'` al posto di `--audio-features`.
