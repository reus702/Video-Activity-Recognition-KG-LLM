# Video-Activity-Recognition-KG-LLM
A Master Thesis' work regarding the implementation of a Video Activity Recognition Pipeline using Knowledge Graphs and Large Language Models techniques

## Dataset modules

| Location | Responsibility |
|---|---|
| `src/common/` | Shared video encoder, prototype classifier, rule matching, metrics, artifact I/O and Ollama client |
| `src/datasets/reassemble/` | REASSEMBLE HDF5, official splits, RGB and phase training, the REASSEMBLE ontology, and Qwen replay |
| `src/datasets/baxter/` | Baxter–UR5 archive, object split, RGB and transfer experiments, robot telemetry, audio, and the Baxter ontology |
| `src/datasets/atlas_dione/` | ATLAS Dione video archives, interval annotations, RGB prototype evaluation and left/right tool detection |

```powershell
.\.venv\Scripts\python.exe -B main.py reassemble --help
.\.venv\Scripts\python.exe -B main.py baxter --help
.\.venv\Scripts\python.exe -B main.py atlas_dione --help
```

To add a dataset, create a package and a `cli.py` in `src/datasets/` and register its commands in `src/datasets/__init__.py`. Keep the dataset's data reader, split policy, labels and ontology in that package. Import the shared components from `src/common/`.

Use the dataset name in new commands. Baxter's current commands and historical experiments are documented in the [Baxter comparison](docs/BAXTER_COMPARISON.md).

## REASSEMBLE thesis pipeline

The local [Streamlit video demo](docs/VIDEO_DEMO.md) analyzes uploads with REASSEMBLE, Baxter or Atlas Dione and answers questions through Qwen.

The main `hand` experiment uses macroaction prototypes and KnowRob rules
over single and ordered phases predicted from wrist RGB. Run
`evaluate-hybrid-phases` using the [Windows runbook](docs/PHASES_WINDOWS.md#valutazione-principale-della-variante-4).

The [thesis summary](docs/PIPELINE_TESI.md) shows the data flow, models,
evaluation results and locations of the saved artifacts.

## ATLAS Dione RGB baseline

Run the whole-segment comparison from the original archives. The command
matches videos to annotations, splits subjects, extracts 16 frames per
segment, and scores ten prototype selections. Each run uses a new output
directory.

```powershell
$Atlas = 'E:/atlas_dione_studyfull_videos/ATLAS_Dione_StudyFull_Videos'
.\.venv\Scripts\python.exe -B main.py atlas_dione evaluate-rgb `
  --videos (Join-Path $Atlas 'ATLAS_Dione_StudyFull_Videos.tar.gz') `
  --timestamps (Join-Path $Atlas 'ATLAS_Dione_StudyFull_Timestamps.tar.gz') `
  --output-dir outputs/atlas_dione_rgb_rerun
```

Compare the ten-shot classifier with full training support for all
classes or for the two `Pick Up` / `Pull Through` specialist pairs.
The comparison also replays action transitions on the saved RGB
rankings with a fixed bonus.

```powershell
.\.venv\Scripts\python.exe -B main.py atlas_dione compare-prototypes `
  --baseline-dir outputs/atlas_dione_rgb_baseline `
  --output-dir outputs/atlas_dione_prototype_comparison_rerun
```

Add `--no-overlap` and use a new output directory to apply transition
bonuses only when the previous clip ends by the current clip's start.

Atlas Dione graph rules are in
[`atlas_actions.owl`](src/datasets/atlas_dione/ontology/atlas_actions.owl).
Run the export in an environment that can import the KnowRob 2 binding.

```bash
python3 -B -m src.knowrob_queries --atlas-dione --output outputs/atlas_dione_kg/knowrob_rules_rerun.json
```

Pass the export and, optionally, the paired instrument measurements to
the replay from Windows.

```powershell
.\.venv\Scripts\python.exe -B main.py atlas_dione compare-prototypes `
  --baseline-dir outputs/atlas_dione_rgb_baseline `
  --kg-rules outputs/atlas_dione_kg/knowrob_rules.json `
  --motion outputs/atlas_dione_tool_motion_probe/measurements.json `
  --output-dir outputs/atlas_dione_kg/prototype_replay_rerun
```

Evaluate the experimental UVA head on local video crops of the detected
instruments. It reuses the saved YOLO frame coordinates, trains on
the support operators, and always reports the RGB and KG baseline.

```powershell
.\.venv\Scripts\python.exe -B main.py atlas_dione train-tip-head `
  --videos (Join-Path $Atlas 'ATLAS_Dione_StudyFull_Videos.tar.gz') `
  --baseline-dir outputs/atlas_dione_rgb_baseline `
  --kg-rules outputs/atlas_dione_kg/knowrob_rules.json `
  --motion outputs/atlas_dione_tool_motion_probe/measurements.json `
  --pick-pull-only `
  --output-dir outputs/atlas_dione_tip_head_rerun
```

Omit `--pick-pull-only` to include `UVA Tie` in the head. To avoid
decoding the videos again, pass `--crop-cache` with a previous run
that covers the clips required by the new head.

Train a supervised head for all 12 Atlas Dione actions on the cached
RGB embeddings. The command compares the head with a validation-selected
mix of head and prototype scores, then reports the effect of KnowRob
and the offline pull protocol on the same held-out clips.

```powershell
.\.venv\Scripts\python.exe -B main.py atlas_dione train-action-head `
  --baseline-dir outputs/atlas_dione_rgb_baseline `
  --kg-rules outputs/atlas_dione_kg/knowrob_rules.json `
  --motion outputs/atlas_dione_tool_motion_probe/measurements.json `
  --output-dir outputs/atlas_dione_supervised_fusion_rerun
```

Replay the saved model on test clips with no overlapping annotation.
Both clips in an overlapping pair are excluded and break the timeline
used by the rules. The report includes Macro-F1 over the classes
present in the subset and over all 12 classes.

```powershell
.\.venv\Scripts\python.exe -B main.py atlas_dione replay-without-overlap `
  --baseline-dir outputs/atlas_dione_rgb_baseline `
  --action-run outputs/atlas_dione_supervised_fusion `
  --kg-rules outputs/atlas_dione_kg/knowrob_rules.json `
  --motion outputs/atlas_dione_tool_motion_probe/measurements.json `
  --output-dir outputs/atlas_dione_fusion_no_overlap_rerun
```

Replay the additional pull protocol, repeated tying and ring handoff
proxy, both separately and together. The command keeps these experimental
rules separate from the verified ontology.

```powershell
.\.venv\Scripts\python.exe -B main.py atlas_dione compare-sequence-rules `
  --baseline-dir outputs/atlas_dione_rgb_baseline `
  --kg-rules outputs/atlas_dione_kg/knowrob_rules.json `
  --motion outputs/atlas_dione_tool_motion_probe/measurements.json `
  --tip-report outputs/atlas_dione_tip_head_pick_pull/result.json `
  --output-dir outputs/atlas_dione_sequence_ablation_rerun
```

Train the instrument detector using the same subject split as the RGB
report. The command samples 20 annotated frames per clip by default and
evaluates the validation-selected checkpoint on the held-out subjects.
Use local YOLO11n detection weights and a new output directory.

```powershell
$AtlasVOC = 'E:/atlas_dione_objectdetection/ATLAS_Dione_ObjectDetection'
.\.venv\Scripts\python.exe -B main.py atlas_dione train-tools `
  --voc (Join-Path $AtlasVOC 'ATLAS_Dione_ObjectDetection.tar.gz') `
  --action-clips (Join-Path $AtlasVOC 'ATLAS_Dione_ObjectDetection_Study_ActionClips.tar.gz') `
  --rgb-report outputs/atlas_dione_rgb_baseline/result.json `
  --weights outputs/baxter_comparison_20261207/yolo11n.pt `
  --output-dir outputs/atlas_dione_tool_rerun
```
