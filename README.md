# Video-Activity-Recognition-KG-LLM
A Master Thesis' work regarding the implementation of a Video Activity Recognition Pipeline using Knowledge Graphs and Large Language Models techniques

## Dataset modules

| Location | Responsibility |
|---|---|
| `src/common/` | Shared video encoder, prototype classifier, rule matching, metrics, artifact I/O, and optional YOLO detector |
| `src/datasets/reassemble/` | REASSEMBLE HDF5, official splits, RGB and phase training, the REASSEMBLE ontology, and Qwen replay |
| `src/datasets/baxter/` | Baxter–UR5 archive, object split, RGB and transfer experiments, robot telemetry, audio, and the Baxter ontology |

```powershell
.\.venv\Scripts\python.exe -B main.py reassemble --help
.\.venv\Scripts\python.exe -B main.py baxter --help
```

To add a dataset, create a package and a `cli.py` in `src/datasets/` and register its commands in `src/datasets/__init__.py`. Keep the dataset's data reader, split policy, labels and ontology in that package. Import the shared components from `src/common/`.

The existing flat CLI commands remain available. Baxter's commands, paired results and limitations are documented in the [Baxter comparison](docs/BAXTER_COMPARISON.md).

## REASSEMBLE thesis pipeline

The local [Streamlit video demo](docs/VIDEO_DEMO.md) analyzes uploaded videos with either dataset profile and can answer questions through Qwen.

The main `hand` experiment uses macroaction prototypes and KnowRob rules
over single and ordered phases predicted from wrist RGB. Run
`evaluate-hybrid-phases` using the [Windows runbook](docs/PHASES_WINDOWS.md#valutazione-principale-della-variante-4).

The [thesis summary](docs/PIPELINE_TESI.md) shows the data flow, models,
evaluation results and locations of the saved artifacts.
