# Analisi video con Streamlit

L'app locale carica un video, permette di scegliere REASSEMBLE o
Baxter e mostra azioni, intervalli, evidenze e punteggi. Qwen via
Ollama può rivedere il risultato e rispondere alla domanda digitata
nella chat. La tabella e il JSON conservano i timestamp prodotti dalla
pipeline.

## Avvio in PowerShell

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
ollama list
.\.venv\Scripts\python.exe -B -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

Il modello locale è `qwen3:4b-instruct-2507-q4_K_M`. Il pulsante di
revisione Qwen si può disattivare. L'app usa gli artefatti degli
esperimenti esistenti in `outputs/`, oltre ai prototipi esportati in
`outputs/video_demo/reassemble_prototypes.json`.

Il comando seguente crea il file dei prototipi REASSEMBLE dal supporto
già selezionato. Usarlo quando il file dei prototipi manca.

```powershell
.\.venv\Scripts\python.exe -B -m src.datasets.reassemble.demo_assets `
  --plan-file 'E:/outputs/visual_reassemble_hand/plan.json' `
  --raw-dir 'E:/Reassemble Dataset/data' `
  --report outputs/reassemble_whole_clip_20261208/result.json `
  --output outputs/video_demo/reassemble_prototypes.json
```

| Profilo | Evidenze disponibili sul file caricato |
|---|---|
| REASSEMBLE | Macroazioni e sottoazioni da RGB. Le fasi predette alimentano il grafo. Usare preferibilmente l'inquadratura al polso. |
| Baxter | Macroazioni e indizi di manipolazione da RGB per una clip con una singola azione. Il rilevatore cerca l'indizio acustico di `drop`. Il bonus audio è 0 e l'indizio può essere citato come osservazione. Usare preferibilmente la camera sulla testa. |

Con **Baxter → Una singola azione**, **Indizi dal video** usa la testa
in `outputs/baxter_visual_cues_20261208/head.json`. **Baseline RGB**
consente il confronto diretto. **Telemetria della clip** accetta i due
JSON originali `robot_end_effector_left_gripper_state.json` e
`robot_limb_left_endpoint_state.json` della stessa clip. Nell'app gli
indizi dei sensori si riferiscono alla clip intera. L'ordine delle
osservazioni deriva dal clock del robot. Nella modalità con più azioni,
il modello Baxter usa RGB e l'eventuale indizio acustico.

Per il confronto delle azioni tra i tre modi, disattivare Qwen.
Vedere i [risultati Baxter con indizi da video](BAXTER_COMPARISON.md#indizi-predetti-dal-video-con-supervisione-telemetrica).

Il video caricato viene decodificato in memoria. Qwen riceve punteggi,
intervalli e osservazioni. La modalità **Una singola azione** classifica
l'intera clip. La modalità **Più azioni** usa finestre da 3 s con passo
1,5 s e unisce finestre adiacenti con la stessa predizione. I confini
sono stime e la modalità è sperimentale, con nessuna classe dedicata
all'inattività.

## Replay Baxter con KnowRob e Qwen

Il replay è un esperimento distinto dall'app. Usa il ranking con
telemetria già salvato, e seleziona i disaccordi RGB–KG o i candidati
con punteggi vicini. Le etichette e i nomi originali delle clip non
sono inclusi nella richiesta a Qwen.

```powershell
.\.venv\Scripts\python.exe -B main.py baxter evaluate-baxter-llm `
  --rgb-report outputs/baxter_rgb_pilot_20261206_141314/result.json `
  --kg-report outputs/baxter_comparison_20261207/ablation_final.json `
  --output outputs/video_demo/baxter_llm_rerun.json
```

`--partition test` ripete il controllo sul test e `--dry-run` salva gli
input della revisione senza contattare Ollama. Nel replay verificato
Qwen ha confermato l'unica clip selezionata in validazione e le due
selezionate nel test. Il test complessivo del seed 0 è rimasto al
99,05% di accuracy e Macro-F1.

## Replay Atlas Dione con Qwen

La pagina **Atlas Dione** legge le predizioni già calcolate sul test
e mostra una registrazione alla volta. Qwen risponde alle domande
usando la timeline, i timestamp originali e le evidenze attivate.
Le etichette di riferimento e gli identificativi delle registrazioni
restano fuori dalla richiesta al modello.

```powershell
.\.venv\Scripts\python.exe -B main.py atlas_dione replay-without-overlap `
  --baseline-dir outputs/atlas_dione_rgb_baseline `
  --action-run outputs/atlas_dione_supervised_fusion `
  --kg-rules outputs/atlas_dione_kg/knowrob_rules.json `
  --motion outputs/atlas_dione_tool_motion_probe/measurements.json `
  --min-overlap-seconds 1 `
  --export-timeline `
  --output-dir outputs/atlas_dione_streamlit_replay
```

Il comando scrive in una nuova directory. La pagina usa
`outputs/atlas_dione_streamlit_replay/reasoner_replay.json`. Per una
nuova prova salva il replay in una directory libera. Il protocollo
`Pull Off` si applica quando la registrazione ha tutti gli intervalli
richiesti e le predizioni soddisfano la sua condizione.

Il profilo Atlas Dione per nuovi video richiede il caricamento dei
prototipi e della testa, YOLO sul video caricato e intervalli ottenuti
dal video o forniti dall'utente. Il replay usa le annotazioni come
confini degli intervalli e serve a verificare il flusso che porta le
evidenze al reasoner.
