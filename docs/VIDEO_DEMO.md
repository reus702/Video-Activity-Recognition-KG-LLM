# Analisi video con Streamlit

L'app locale analizza il video caricato con il profilo REASSEMBLE,
Baxter o Atlas Dione. La chat riporta l'etichetta originale accanto
alla descrizione in italiano e indica i tempi quando la domanda li
chiede. La timeline scaricabile conserva etichette e intervalli stimati.

## Avvio in PowerShell

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
ollama list
.\.venv\Scripts\python.exe -B -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true --browser.gatherUsageStats false
```

Il modello `qwen3:4b-instruct-2507-q4_K_M` risponde automaticamente
alle domande. Per REASSEMBLE e Baxter è attiva anche la revisione
vincolata delle classi. Atlas Dione usa Qwen per descrivere le azioni
decise dalla pipeline. L'app usa gli artefatti in `outputs/`.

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
| Baxter | Indizi di manipolazione predetti dal video su ogni intervallo. L'audio può fornire un indizio di caduta, se presente. Usare preferibilmente la camera sulla testa. |
| Atlas Dione | Prototipi e testa supervisionata riconoscono le azioni. La pipeline usa la sequenza tra azioni e, quando entrambe le alternative riguardano il numero di bracci, misura il movimento delle pinze. |

La ricerca delle azioni parte automaticamente da finestre da 3 s con
passo di 1,5 s. Finestre adiacenti con la stessa predizione si uniscono.
Una clip breve viene classificata interamente quando le finestre
indicano una sola azione. Il numero di azioni e i confini sono stime.
La testa visiva Baxter è in
`outputs/baxter_visual_cues_20261208/head.json`.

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

## Replay offline Atlas Dione

Il replay riproduce le predizioni del test usando gli intervalli annotati.
Esporta le azioni predette, i timestamp e gli indizi associati a ciascuna
registrazione.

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

Il comando salva `reasoner_replay.json` in una nuova directory. Per
ripetere la prova usa un percorso di output libero. Il protocollo
`Pull Off` si applica quando la registrazione ha tutti gli intervalli
richiesti e le predizioni soddisfano la sua condizione.

Il profilo Atlas Dione nella pagina di caricamento stima gli intervalli
dal video. Il replay usa i confini annotati e rende disponibile anche
il protocollo `Pull Off` per gli esercizi completi già segmentati.

### Revisione sperimentale delle azioni Atlas Dione

Per ripetere la validazione, usa il comando di replay sopra con
`--partition validation --output-dir outputs/atlas_dione_reasoner_validation_input`.
Poi esegui il reasoner usando la testa binaria sui ritagli delle pinze.
Il comando accetta anche `--dry-run` per ispezionare i prompt senza
contattare Ollama.

```powershell
.\.venv\Scripts\python.exe -B main.py atlas_dione evaluate-llm `
  --replay outputs/atlas_dione_reasoner_validation_input `
  --baseline-dir outputs/atlas_dione_rgb_baseline `
  --tip-run outputs/atlas_dione_tip_head_pick_pull `
  --output-dir outputs/atlas_dione_reasoner_validation_rerun
```

Il filtro seleziona i disaccordi fra RGB e scelta finale della pipeline.
Consente un cambio solo per la coppia UVA presa e trazione e con una
citazione specifica della testa locale. Il protocollo `Pull Off` mantiene
la propria scelta. Il comando salva in un report il risultato originale
e quello rivisto.
