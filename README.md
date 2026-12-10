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

The local [Streamlit video demo](docs/VIDEO_DEMO.md) analyzes uploaded videos with either dataset profile and can answer questions through Qwen.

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
