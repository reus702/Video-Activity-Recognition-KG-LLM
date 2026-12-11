# Project context — Video Activity Recognition with KG and LLM

## Goal and architecture

Master's thesis: investigate whether structured robotic knowledge (KnowRob) and LLM reasoning improve few-shot robotic activity recognition from video, compared with a visual-only baseline.

1. Video analysis: extract overlapping wrist RGB windows. A trained linear head on a frozen wrist R(2+1)D encoder predicts nine phases learned from timestamped REASSEMBLE annotations.
2. Action recognition: the selected hybrid pipeline ranks PICK, PLACE, INSERT and REMOVE with prototypes built from frozen Kinetics R(2+1)D-18 embeddings. The supervised checkpoint provides a comparison.
3. Knowledge retrieval: variant 4 uses exported KnowRob associations between single phases, ordered phase pairs and macroactions.
4. LLM reasoning: an optional replay pilot passes saved visual candidates and timestamped KnowRob evidence to a Qwen3 model through Ollama. A later experiment can add full recording history.
5. Evaluation: compare video alone, video with single-phase evidence and video with ordered-phase evidence on the same held-out recordings. The LLM pilot starts on validation.

`docs/Pipeline.pdf` documents the original proposal. The active datasets
are REASSEMBLE and Baxter. REASSEMBLE uses phases predicted from wrist RGB.
Baxter compares action recognition on whole clips with cues predicted from
RGB or measured by robot sensors. The [Windows runbook](PHASES_WINDOWS.md)
and the [Baxter comparison](BAXTER_COMPARISON.md) describe their commands.
The [thesis summary](PIPELINE_TESI.md) maps the current data flow, models,
results and saved artifacts. This context also records earlier experiments.

## Current environment and data

- macOS, VS Code, Python 3.12.12 in `.venv`. Use `python -m pip`; standalone pip/pip3 previously pointed to Python 3.10.
- Dependencies used by the active pipeline include torch, torchvision, opencv-python, h5py, numpy, matplotlib and JupyterLab. NumPy 2 ABI warning previously encountered; NumPy <2 and OpenCV <4.12 were suggested as a workaround. Verify installed versions rather than assuming.
- REASSEMBLE HDF5 recordings contain encoded camera video and original frame timestamps. First camera: `hama1`. First recording: `2025-01-09-13-57-17.h5`.
- Initial parameters: 3 s windows, 1.5 s stride, 16 sampled frames per window. These were the initial sampling settings.

## Implemented and observed in chat

- `src/dataset.py`: `extract_video()` writes encoded `hama1` bytes to MP4 and saves original camera timestamps as `.npy`.
- `src/video_processing.py`: `iter_clips()` reads overlapping windows with OpenCV and samples frames in chronological order.
- `src/feature_extraction.py`: `VideoFeatureExtractor` converts BGR to RGB, uses pretrained weights' transforms, replaces the final classifier with `nn.Identity()`, freezes the encoder and returns a `(512,)` NumPy embedding per clip.
- Original `main.py` ran successfully on the first recording: 67 embeddings (`0000`–`0066`) and `outputs/clips.json`.
- In `notebooks/dataset_exploration.ipynb`, HDF5 `segments_info` annotations were inspected and clip labeling tested. Example raw labels: `No action.`, `Pick Ethernet.`, `Insert Ethernet.`. Fields include `start`, `end` (Unix timestamps), `text`, `success`, and low-level annotations.
- Verified labeling result for first recording: IDLE 28, INSERT 24, PICK 7, unlabeled 8 (67 total). No REMOVE or PLACE observed in this recording.
- Labeling converts relative clip times to frame indices using FPS, indexes the original camera timestamps, and assigns a label only when a window is entirely inside an annotated segment. The tested notebook checks frame count and monotonic timestamps. Keep `success=False` as a attempted action, not as a different activity class; preserve success metadata.

## Verified preparation milestone — 2026-11-14

Implemented in the repository, with tests described below:

- `main.py` discovers HDF5 recordings recursively and rejects duplicate recording stems before processing. Default input: `data/raw/reassemble/`. Only copy completed downloads there; use a staging folder for downloads in progress.
- New outputs are isolated under `outputs/visual_baseline/<recording_id>_hama1/`: extracted MP4, original timestamp `.npy`, `embeddings/`, `clips.json` and `manifest.json`. Existing legacy outputs are untouched. Embedding paths in the new JSON are relative to the recording output directory, unlike legacy paths relative to the repository.
- Existing recording directories are reused only when completion, source identity, configuration, clip count, unique IDs and embedding integrity pass checks. Partial or incompatible directories stop the batch; choose a fresh `--output-dir` to rerun without deleting outputs. No automatic migration or partial-run recovery is implemented.
- A completion manifest is written last. It records source relative path, size and modification time (not a content hash), camera, FPS, frame count, encoder weights, preprocessing, sampling and versions. A source modification during processing aborts completion.
- `extract_video()` now refuses to overwrite MP4 or timestamp files, including when called from a notebook.
- Annotation validation checks required fields, finite increasing camera timestamps, nonempty labels, valid intervals, success flags and overlapping segments. Video frame count is checked before model loading. Structural checks do not prove temporal synchronization.
- Clip metadata adds frame bounds, sampled frame indices, relative sampled times, original camera bounds and sampled timestamps, and an explicit flag for the estimated exclusive end at recording termination. Strict full-window labeling is unchanged. `success=False` remains an attempted action of the same class.
- `src/dataset_report.py` reports window counts, represented segment counts by class, and success counts per recording. Segments with no fully contained window are absent; represented segment counts are not automatically independent shots. Each successful batch writes a new timestamped `dataset_report_*.json` snapshot for the input files discovered in that invocation.
- The encoder is loaded only when a new recording needs processing. Weights are pinned to `KINETICS400_V1`.
- `PrototypeClassifier` exists independently of the batch. It validates inputs, replaces old prototypes on successful refit, rejects invalid/zero vectors, and ranks by cosine similarity. Current choice: mean raw support embeddings, then cosine comparison; scores are not probabilities. Alternative normalization can be compared later on validation.

Validation actually performed:

- Python 3.12 `.venv`, `python -B -m unittest discover -s tests -v`: five tests passed, covering synthetic MP4/HDF5 batch processing with a fake encoder, safe reuse, incompatible configurations, corrupt embeddings, metadata/report counts, partial outputs, duplicate IDs, invalid annotations, overwrite protection and classifier behavior.
- Real first recording: labels recomputed in memory still match saved labels exactly (IDLE 28, INSERT 24, PICK 7, unlabeled 8).
- The production batch with pretrained encoder has not been run for this milestone. Model inference and coverage of newly added recordings remain unverified. Three `.h5` paths were visible during inspection; this is not a completed-data validation.

Run from the repository root:

```sh
.venv/bin/python main.py
.venv/bin/python main.py --output-dir outputs/visual_baseline_run_002
.venv/bin/python -B -m unittest discover -s tests -v
```

The second command is an alternative fresh run directory, not a required second execution. New HDF5 files added after file discovery are picked up on the next invocation. A failed batch preserves existing files and may leave an incomplete recording folder; it does not emit a final dataset report.

## Notebook inspection update — 2026-11-15

- `dataset_exploration.ipynb` and `video_embeddings.ipynb` now read completed outputs under `outputs/visual_baseline/`, with a selectable recording ID. Neither notebook extracts video, rewrites labels or runs an encoder/detector. No references to legacy JSON, legacy embeddings or `data/videos/` remain in these two notebooks.
- `src/inspection.py` provides shared metadata/embedding loading and optional detection flattening. Embedding paths are resolved relative to each recording directory. Dataset exploration shows window/segment coverage, validates saved labels against original annotations in memory, and previews a sampled frame with any matching stored boxes. Embedding inspection validates vectors across recordings and shows exploratory neighbors, not evaluation metrics.
- Existing `detections` schema is retained: per-frame relative video `timestamp`, then `objects` with `label`, `confidence`, pixel `bbox`. Empty or missing lists are supported. Annotation `object` is kept separate from detected labels. The notebooks display the manifest's YOLO flag, so disabled detection is not mistaken for evidence of object absence.
- All code cells in both updated notebooks executed successfully against the current outputs from repository-root and notebooks working directories (plots checked with a noninteractive backend). Generated output sizes and modification times stayed unchanged. Notebook schemas validated. Six unit tests passed, including optional empty/populated detections and shared loading helpers.
- The installed pandas cannot import with the current NumPy 1.26.4 (it requests NumPy >=2.0.2). These two notebooks use escaped HTML tables instead, without changing dependencies or the baseline environment.

## Next milestone: visual few-shot evaluation

1. Run the safe batch on completed new recordings and inspect class/segment coverage, including disassembly. Initial target classes: PICK, INSERT, REMOVE, PLACE; exclude IDLE and unlabeled windows from the first experiment and document this limitation.
2. Inspect temporal alignment and sample labeled clips in notebooks across recordings.
3. Use the implemented persistent recording splits and segment-based support selection described below; validate coverage before preparing a 5- or 10-shot experiment. Official splits can be supplied manually.
4. Run the implemented experiment commands with recorded support seeds, choose settings on validation, then explicitly evaluate held-out test recordings.
5. Inspect saved Accuracy, Macro-F1, Top-3 Accuracy, confusion matrix and class counts. The split/evaluation pipeline is implemented and tested synthetically; real held-out evaluation remains to be run. Keep KnowRob and LLM integration deferred.

## Open issues

- Validate alignment across additional videos; matching frame count alone does not prove alignment. Original time boundaries are now stored, but temporal correctness still requires inspection.
- Fixed 3 s windows may span action boundaries; strict labeling excludes these and may bias evaluation. A separate continuous-video evaluation can address transitions/IDLE later.
- The pretrained video encoder was evaluated at 16 frames at 15 fps; our 16 frames over 3 s sample motion more sparsely. Compare temporal sampling on validation later.
- KnowRob was previously explored in Docker/ROS/Prolog; actual ontology mappings, retrieval rules and KG-only scoring are not yet implemented/verified.


## Few-shot experiment implementation — 2026-11-15

- Added `src/splitting.py`, `src/experiment.py`, `src/evaluation.py` and `tests/test_few_shot.py`. No new HDF5 recordings were processed for this milestone; encoder, YOLO, KnowRob and LLM are not used by the experiment runner.
- `main.py prepare-experiment` freezes support/validation/test recording IDs and selected support clips in a new experiment directory. Default classes: PICK, INSERT, REMOVE, PLACE; IDLE, unlabeled windows and unrequested classes are excluded. Failed attempts remain in their activity class.
- Automatic splitting uses a seeded class-coverage search, not prediction scores or an official REASSEMBLE split. Small search spaces are exhaustive; larger searches are limited to 5000 assignments. Default fractions are 20% validation and 20% test. A manual or official assignment can be passed via `--split-file`: a JSON object containing support/validation/test lists of recording IDs. Every input recording must be assigned exactly once; multiple camera outputs for one recording are rejected.
- Every class must occur in each partition. Support must provide K distinct `(recording_id, segment_id)` pairs per class. Each sampled segment contributes its central eligible window. Multiple segments from a support recording are allowed; these are not guaranteed statistically independent examples.
- `plan.json` records class order, shots, split/support seeds, exact support clip IDs, configuration and SHA256 fingerprints of manifests, clip metadata and eligible embeddings. Mixed extraction configurations are rejected. Newly added recordings do not change an existing plan. Modified prepared inputs are rejected at evaluation. Plans store an absolute input root; prepare a new plan after relocating the dataset.
- `main.py evaluate-experiment` defaults to validation and connects the existing raw-mean/cosine Prototype Classifier to saved embeddings. Explicit `--partition test` is required for test evaluation. Select settings on validation and keep recording splits fixed across comparisons; no automatic tuning is implemented.
- Each partition saves `seed_<seed>.json` with prototypes, predictions, requested `top_k`, full `candidates`, original clip metadata and metrics, plus `summary.json` with mean/population standard deviation across seeds. These are not confidence intervals. Accuracy, fixed-class Macro-F1, Top-3 Accuracy, confusion matrix (rows=true, columns=predicted), class counts and per-class F1 are computed without new dependencies. Top-3 uses full rankings even if displayed top-k is smaller. With fewer than three classes Top-3 is trivial.
- Evaluation uses all eligible held-out windows; windows may overlap. Metrics describe strictly labeled action windows, not independent trials or continuous-video performance. Segment-level evaluation and unknown-action rejection remain future work. Optional detections are preserved as metadata but do not influence classification.
- Existing outputs are not overwritten. Interrupted experiment/result directories are not resumed automatically; preserve them and use a new experiment directory. `video_embeddings.ipynb` includes a read-only viewer for saved top-k results.
- Full usage and output descriptions are in `docs/FEW_SHOT_BASELINE.md`.

Commands after enough recordings have been processed:

```sh
.venv/bin/python main.py prepare-experiment --experiment-dir outputs/experiments/prototype_5shot --shots 5 --seeds 0 1 2
.venv/bin/python main.py evaluate-experiment --experiment-dir outputs/experiments/prototype_5shot
# Only after validation choices are fixed:
.venv/bin/python main.py evaluate-experiment --experiment-dir outputs/experiments/prototype_5shot --partition test
```

Validation: all 12 unit tests passed in Python 3.12, including the synthetic end-to-end few-shot run, manual/automatic splits, leakage and shot checks, reproducibility, changed-input rejection, safe outputs and known metric values. Both CLI help commands were checked. The new notebook viewer was validated with empty and synthetic populated results. No real held-out recognition score is claimed here. The three previously completed recordings alone lack sufficient four-class recording coverage for this protocol.


## Source timestamp portability fix — 2026-11-15

A moved recording retained identical source name, relative path, size and pipeline configuration,
but its modification time differed by 42 ns. Source reuse now compares `mtime_ns` at microsecond
precision, ignoring only digits below one microsecond. Raw source timestamps remain unchanged in
manifests. File size/path/name and full configuration checks remain strict; this stat-based identity
is still not a content checksum. A new regression test covers accepted submicrosecond rounding,
rejected microsecond changes, size/path changes and unchanged manifest metadata. No dataset output
or existing manifest is rewritten by this fix.

## Official REASSEMBLE selection — 2026-11-20

- `prepare-reassemble` creates a dataset plan from the official training and
  test lists. It checks annotation structure and camera timestamps. The explicit
  overlap exclusion option records each excluded ID, its official partition,
  and the reason. The batch reads selected HDF5 files directly from the original
  dataset directory through `--dataset-plan`.
- The local plan at `outputs/reassemble_137_plan.json` selects 101 train and
  36 test recordings. It records 11 official recordings excluded for overlaps
  (10 train and 1 test). The results from this selection describe a subset of
  the official split.
- Experiment preparation accepts the same plan and derives support and
  validation from official train. The default seed and validation fraction give
  81 support, 20 validation and 36 test recordings. A metadata check on the
  137 real recordings confirmed coverage of all four classes and at least five
  distinct support segments per class. Experiment preparation repeats this
  check on the saved labeled windows.
- All 16 unit tests passed in the Windows Python 3.12 environment using a
  test-runner workaround for sandbox permissions on temporary directories.
  A separate temporary batch opened two real HDF5 files from the external drive
  through a dataset plan and produced 73 valid pretrained R(2+1)D-18 embeddings.

## Full visual extraction for the selected REASSEMBLE recordings — 2026-11-20

- The completed batch in `outputs/visual_reassemble_137/` contains 137
  recording manifests and 28,622 clip embeddings. The final report is
  `dataset_report_20261120T135503639048Z.json`. All selected recording IDs
  have complete manifests, and every clip references an existing embedding.
- Saved metadata contains 19,907 windows in the four target classes, 163 IDLE
  windows and 8,552 unlabeled windows. The default recording split satisfies
  5-shot coverage on the saved metadata, with 2,895 validation and 4,483
  test windows in the target classes.

## First real visual 5-shot evaluation — 2026-11-20

- The current local run uses `outputs/reassemble_plan.json` and
  `outputs/visual_reassemble/`. The frozen experiment and both result
  partitions are in `outputs/experiments/reassemble_5shot/`. The experiment
  used 81 support, 20 validation and 36 test recordings, with five distinct
  support segments per class and support seeds 0, 1 and 2.
- Validation (2,895 windows) gave 34.29% Accuracy, 30.47% Macro-F1 and
  81.77% Top-3 Accuracy. Test (4,483 windows) gave 32.69% Accuracy,
  30.07% Macro-F1 and 82.76% Top-3 Accuracy. These are window-level means
  across support seeds on the selected subset of the official split.
- A constant ranking by class frequency over labeled windows in the support
  recordings gave 49.15% Accuracy, 16.48% Macro-F1 and 92.37% Top-3 Accuracy
  on validation. This is a class-imbalance diagnostic using labels from the
  full support pool. Validation F1 was lowest for PLACE (15.99%).

## Shot count and support normalization comparisons — 2026-11-20

- `prepare-experiment --normalize-support` freezes the choice to L2-normalize
  each support embedding before computing the class mean. Raw means remain the
  default. Both policies read the saved vectors and rank queries by cosine
  similarity. At equal shot count and seed they use the same support clips.
- New evaluation summaries include per-class F1 means and population standard
  deviations across seeds. Compare raw 5-shot, raw 10-shot, and normalized
  5-shot on the same validation recordings.
- All 17 unit tests passed in the Windows Python 3.12 environment using the
  temporary-directory workaround. A temporary real 10-shot normalized run
  used the saved split and 2,895 validation windows, and reported PLACE F1.

## Validation comparison across ten support seeds — 2026-11-20

All three runs used the same 2,895 validation windows, recording split, and
embedding fingerprints. The two 5-shot runs used identical support clips
per seed. Each configuration was evaluated on validation only.

| Configuration | Accuracy | Macro-F1 | PLACE F1 | Top-3 Accuracy |
| --- | ---: | ---: | ---: | ---: |
| 5-shot, raw support | 32.86% | 29.12% | 14.87% | 80.13% |
| 10-shot, raw support | 33.91% | 29.95% | 16.34% | 80.42% |
| 5-shot, normalized support | 32.97% | 29.20% | 14.72% | 80.34% |

Raw 10-shot improved Macro-F1 by 0.83 percentage points and PLACE F1 by
1.46 points over raw 5-shot. Both metrics improved in eight of ten seed
comparisons. The support draws for different shot counts were sampled
separately. Normalizing 5-shot support changed Macro-F1 by +0.08 points and
PLACE F1 by -0.15 points. Results are under `outputs/experiments/` in
`reassemble_5shot_raw_10seeds`, `reassemble_10shot_raw_10seeds`, and
`reassemble_5shot_norm_10seeds`.

See `docs/FEW_SHOT_BASELINE.md` for the commands.

## First KnowRob integration — 2026-11-20

- The application ontology contains the four REASSEMBLE actions and two
  preferred task transitions. The KnowRob 2 exporter queries those relations
  through its Python binding and records the positive answers.
- `evaluate-knowrob` reranks the four saved visual candidates on validation
  with a soft bonus. The previous visual action comes from the closest
  non-overlapping window in the same recording. The history includes all
  windows, and query labels are used only for evaluation. Each result records
  the evidence, visual and reranked scores, corrections and regressions.
- All 19 unit tests passed. A run with synthetic evidence over the real
  10-shot outputs reproduced the original visual metrics on 2,895 windows
  for ten seeds. A live runtime was unavailable during that verification.

See [the historical transition experiment](KNOWROB_BASELINE.md) for the
method, reports and revision containing the original commands.

## Live KnowRob export and validation — 2026-11-21

- On Ubuntu 24.04 in WSL2, KnowRob commit
  `d03b865927d8634cef30e2e4ef9b60e948777b35` was built against SWI-Prolog 9.0.4.
  The Python exporter now imports the binding with global symbol visibility
  so SWI-Prolog can load its native RDF and socket modules. The exporter exited
  successfully and saved the two preferred transitions. SWI-Prolog still
  logs the upstream `plunit` diagnostic for `output(always)` at startup.
- All 19 unit tests passed, including verification that the exporter restores
  the interpreter's original loader flags after the import.
- The live evidence, retained in `outputs/knowrob_transition_evidence_guided.json`, was used
  with the default 0.02 bonus on the 2,895 validation windows and ten seeds.
  The visual and KnowRob runs gave 33.91% vs 34.07% Accuracy, 29.95% vs
  25.16% Macro-F1, and 80.42% vs 81.56% Top-3 Accuracy. PLACE F1 remained
  near 16.33%. There were 3,130 corrections and 3,084 regressions across
  the seeds. See `outputs/experiments/reassemble_10shot_knowrob_validation/summary.json`.

## Supervised RGB fine-tuning — 2026-11-21

- `train-visual` reuses the recording split from an existing experiment plan
  and takes one central eligible window per sampled segment. It reads the
  original sampled RGB frames from the saved videos. The layers before
  `layer4` of the Kinetics-400 R(2+1)D backbone stay frozen. Training updates `layer4` and a
  new classification head, and saves the checkpoint with the best validation
  Macro-F1. Test recordings remain held out.
- The previous pilot used 32 training and 16 validation segments per class,
  for 128 training and 64 validation clips. It used seed 0, batch size 4 and
  three epochs on an NVIDIA GeForce GTX 1660 SUPER. About 65 seconds elapsed
  between saving the configuration and the final artifacts, after initial
  setup. Epoch 2 gave 59.38% accuracy and 57.54% Macro-F1. The frozen
  Prototype Classifier on the same clips gave 40.63% and 36.48%, respectively.
  The pilot used one seed and a small balanced validation sample. Its outputs
  are in `outputs/experiments/reassemble_rgb_finetune_pilot/`.
- The restored trainer passed all 20 unit tests and a one-epoch CUDA run on
  eight real training clips and eight real validation clips. The temporary
  run verified checkpoint and prediction output.
- `--train-shots all --validation-shots all` selects every eligible labeled window.
  A check against the saved REASSEMBLE plan verified 12,529 training windows
  across 81 recordings and 2,895 validation windows across 20 recordings.
  The 36 retained official test recordings are held out. All 20 unit tests
  passed after adding the full-window selection.

See `docs/FEW_SHOT_BASELINE.md` for the PowerShell command and output files.

## Training progress reporting — 2026-11-23

- `train-visual` reports input preparation, device selection, training and
  validation batch progress, and checkpoint saving. Batch progress shows
  elapsed and estimated remaining time for the current phase.
- All 20 unit tests passed. A temporary CLI smoke test used real saved
  clips and a small stand-in model on CPU to verify the progress messages
  and output files.

## Full-window RGB fine-tuning results — 2026-11-25

- Verified the completed CUDA run in
  `outputs/experiments/reassemble_rgb_finetune_full/` with 12,529 training
  and 2,895 validation windows. The run used seed 0, batch size 4 and three
  epochs. AdamW used learning rates of 0.0001 for `layer4` and 0.001 for
  the new classification head.
- Epoch 1 had the best validation Macro-F1 (68.86%), with 70.67% accuracy
  and 96.27% top-3 accuracy. The frozen Prototype Classifier evaluated on
  the same train and validation windows gave 39.47%, 45.04%, and 86.42%,
  respectively. Metrics were recomputed from the saved fine-tuned predictions.
- INSERT and REMOVE accounted for 541 of the 849 top-1 errors in epoch 1.
  The results use one seed and window-level validation. This run did not
  evaluate the held-out test recordings.
- The `reassemble_rgb_finetune_full_v2` comparison used the identical data,
  seed and training settings with both learning rates halved. Its best
  checkpoint (epoch 3) gave 69.65% Macro-F1, 54.10% REMOVE F1 and 70.33%
  accuracy. The original checkpoint gave 68.86%, 59.12% and 70.67%,
  respectively. The validation predictions reproduce both reports.
- Use epoch 1 of `reassemble_rgb_finetune_full` as the visual baseline for
  the next KnowRob experiment. The lower learning rates did not improve
  Macro-F1 and REMOVE F1 together. The official test remains held out.

## Fine-tuned predictions and KnowRob trace

- `trace-knowrob` connects selected saved predictions from the fine-tuned
  model to the existing KnowRob evidence JSON. It checks the source plan
  and recording metadata before selecting the closest non-overlapping
  predecessor. It uses the saved visual prediction of that predecessor.
- Verified the command on three real validation windows using the existing
  live KnowRob export. Both positive transitions applied once with the
  demonstration bonus of 0.02. One window had no matching transition.
  All three top-1 predictions stayed the same. All 20 unit tests passed.

## Visual predictions for missing validation context

- The 2,895 validation windows have 1,814 predecessors with saved predictions,
  1,079 distinct predecessors without predictions, and two windows with no
  predecessor. Predecessors are selected within each recording by frame
  bounds, so they do not overlap the evaluated window.
- `predict-context` generated all 1,079 missing predictions on CUDA using the
  epoch 1 checkpoint. It preserves the original clip metadata and records
  fingerprints of the checkpoint, source plan and baseline predictions.
  The output is `outputs/experiments/reassemble_rgb_finetune_full/context_predictions.json`.
  The output IDs, metadata, four-way score rankings and coverage were verified
  against the full validation timelines. All 20 unit tests passed.

## KnowRob rankings for full fine-tuned validation

- `trace-knowrob --context-file` joins the saved visual predictions with the
  additional predecessor predictions and applies the exported transitions.
  Input fingerprints tie the context predictions to the original run.
- Verified 2,895 before-and-after rankings in
  `outputs/experiments/reassemble_rgb_finetune_full/knowrob_rankings.json`.
  The 0.02 bonus applied to 431 windows for PICK to INSERT and 978 windows
  for REMOVE to PLACE. Two windows had no predecessor. All 20 unit tests passed.

## Static KnowRob transitions on full fine-tuned validation

- `compare-knowrob` compares both rankings on the same windows. The output
  is `outputs/experiments/reassemble_rgb_finetune_full/knowrob_metrics.json`.
  The visual metrics match the epoch 1 training summary.
- With a 0.02 score bonus, visual vs. KnowRob results were 70.67% vs. 70.64%
  accuracy, 68.86% vs. 68.83% Macro-F1, 76.58% vs. 76.56% INSERT F1 and
  59.12% vs. 59.03% REMOVE F1. There were zero corrections and one regression
  in 2,895 windows. The PICK to INSERT transition changed a correct REMOVE
  to INSERT in clip `2025-01-09-14-40-21_hama1_clip_0095`.
- Keep epoch 1 visual-only as the reference. This comparison covers the two
  exported static transitions, a single checkpoint and the validation split.
  All 20 unit tests and a check of the change categories passed.

## Qualitative inspection of INSERT and REMOVE — 2026-11-26

- Reviewed ten selected validation clips with INSERT and REMOVE as the top
  two visual candidates, including the KnowRob regression and controls with
  correct visual predictions. Images in `outputs/inspection_insert_remove/`
  show the saved 16 samples, additional frames around the window, and
  selected 112-by-112 views reconstructed from encoder preprocessing.
  `selection.json` preserves the clip IDs, timestamps and predictions.
- In clips 0095, 0140 and 0036, the selected three-second window shows
  approach or contact. A visible lift or extraction appears after the
  window, in the frames shown at about 5.8, 6.4 and 3.6 seconds from its
  start, respectively. The annotation continues past the window in each case.
- In clip 0123 the Ethernet interaction is near the edge of the encoder
  crop. In clip 0056 the D-SUB insertion attempt is annotated as failed.
  The inspected frames show contact with little visible state change.
  The selected sample illustrates timing and visibility issues and does
  not estimate their prevalence in validation.

## Workspace cleanup

- Kept the active 10-shot experiment plan and validation inputs, the full
  fine-tuning checkpoint and reports, the visual extraction, and the
  canonical KnowRob export. Removed duplicate exports and traces, local
  cache files, and the two standalone download and detection notebooks.
- Removed the pilot and v2 weight files and the per-seed details of the
  historical 5-shot and 10-shot KnowRob experiments. Retained their
  configurations and metric summaries, including the first 5-shot test
  summary.

## Wrist-camera RGB preparation and supervised training

- `prepare-rgb --camera hand` extracts the wrist camera and its timestamps
  from the original HDF5 files using the split and sampling settings of
  the saved REASSEMBLE experiment. It writes the MP4 files, per-recording
  metadata and a training plan with labeled window counts. Label alignment
  uses the timestamps of the selected camera.
- `train-visual --skip-prototype` consumes the RGB plan and trains from the
  saved frame indices and labels. The optional frozen prototype comparison
  remains available for plans with embeddings.
- All 21 unit tests passed. A temporary smoke test used four real REASSEMBLE
  recordings and one CUDA epoch on four training and four validation windows.
  It produced the checkpoint and validation predictions without embeddings.

See `docs/FEW_SHOT_BASELINE.md` for both PowerShell commands.

## Full wrist-camera training results — 2026-11-26

- The completed `reassemble_hand_finetune` run used 11,310 training and 2,589
  validation windows. The `hand` and `hama1` runs used identical recording
  assignments, seed, optimizer, and nominal clip sampling settings. The
  median observed clip durations were 3.24 s for `hand` and 3.00 s for `hama1`.
- The selected `hand` checkpoint is epoch 3. On each camera's full validation
  set, `hand` vs. `hama1` gave 96.16% vs. 68.86% Macro-F1, 95.87% vs. 70.67%
  accuracy, 96.70% vs. 76.58% INSERT F1, and 92.12% vs. 59.12% REMOVE F1.
- In 1,304 one-to-one window pairs from the same recording and annotated
  segment with at most 0.5 s difference at each endpoint, Macro-F1 was
  96.16% for `hand` and 72.33% for `hama1`. INSERT/REMOVE confusions totaled
  50 vs. 232. These are validation results for the two trained models.

## Static KnowRob transitions on wrist-camera validation

- Ran `predict-context`, `trace-knowrob` and `compare-knowrob` on the epoch 3
  wrist-camera checkpoint and the same static evidence export used for
  the `hama1` comparison. Inferred 1,039 missing predecessor predictions.
- The 0.02 bonus applied to 1,025 of the 2,589 validation windows: 534 for
  PICK to INSERT and 491 for REMOVE to PLACE. The full candidate order
  changed in 651 windows. The top-1 prediction stayed the same in every
  window, with zero corrections and zero regressions.
- Both rankings gave 95.87% accuracy, 96.16% Macro-F1, 96.70% INSERT F1,
  and 92.12% REMOVE F1. The paired report is
  `outputs/experiments/reassemble_hand_finetune/knowrob_metrics.json`.

- A score-gap audit of the 107 validation errors found that the two rules
  support the true label in only four cases: one INSERT predicted as PICK
  and three PLACE predicted as INSERT. The current rules cannot correct any
  of the 77 INSERT/REMOVE confusions. The full error list is in
  `outputs/experiments/reassemble_hand_finetune/hand_validation_errors.csv`.
- An exploratory replay on the same validation scores gave one correction
  and zero regressions at a bonus of 0.45 (96.20% Macro-F1). At 0.50,
  it gave one correction and one regression (96.05% Macro-F1). This is
  a sensitivity check on saved validation scores, with no bonus selected
  from the sweep for held-out testing.

## Historical wrist-camera state experiments

- The BNC review found cases where clear release or separation appeared
  after the evaluated window. In clip 0058 a visible gap appeared about
  0.7 s after its end. The generic piece–site rules were verified in KnowRob
  on synthetic inputs, with the same REMOVE evidence for BNC and a round peg.
- In the 14-clip landmark audit, the piece and target were visible at 36 of
  42 anchors. The relation was clear at 12 anchors. KnowRob supported PLACE
  in one clip and abstained in 13. This targeted sample measured evidence
  availability within the saved model samples.
- The experimental relative-motion grip cue covered 3 of 20 manually held
  endpoints on 14 selected validation clips. The separate RGB opening
  estimator gave 16 of 16 agreements on eight selected BNC clips, with only
  one open endpoint. In the full validation coverage check it assigned
  opening at 3,745 of 5,178 endpoints (72.33%).
- These exploratory scripts, notebooks, object ontologies and fixtures
  were removed from the active workspace. The saved experiment outputs
  preserve the reports and the visual baseline. After cleanup, the live
  KnowRob export still returned both original transitions with the
  historical ontology fingerprint. The visual and static validation
  metrics reproduced exactly and all 21 retained regression tests passed.

## Low-level phase experiment ready for Windows training — 2026-11-29

- `prepare-phases` extracted the nine phase labels from the original
  HDF5 files for 81 support and 20 validation recordings. The original
  `hand` timestamps matched the RGB extraction. The target file preserves
  recording, segment and phase IDs, original event timestamps and outcome.
  Two invalid annotation intervals were excluded. It covers 16,310
  support and 3,828 validation windows with at least one trainable cell.
  No test recordings entered target preparation or the diagnostic.
- `knowledge/reassemble_phases.ttl` models nine phases, eight
  single-phase action associations and four ordered phase patterns.
  A live KnowRob run returned all 12 associations. Evidence is positive
  and optional. Local observations support candidates and earlier phases
  can strengthen the evidence within the 6 s lookback. Evidence comes from
  the same recording and becomes available by the current prediction
  deadline. Each action receives at most its strongest matching bonus.
- `replay-phases` compared the same 2,589 saved wrist validation
  predictions using annotations aligned to the RGB samples. With base
  bonus 0.20, video-only accuracy was 95.87%. Single phases gave 96.18%
  (8 corrections, 0 regressions). Ordered phases gave 96.29% and 96.49%
  Macro-F1 (11 corrections, 0 regressions). All 11 corrections were
  INSERT/REMOVE confusions. A diagnostic at base bonus 0.40 reached
  96.52% accuracy (17 corrections, 0 regressions). These scores measure
  potential with annotated phases. Select settings for predicted phases
  on validation after training.
- `train-phases --dry-run` verified the existing plan, RGB videos and
  action checkpoint directly on the SSD. With the default sampling it
  selected 2,218 support and 991 validation windows. A frozen forward
  pass on two real windows yielded features `(2, 512, 2)` and phase
  logits `(2, 2, 9)`. All 23 unit tests passed. The macroaction checkpoint
  stays frozen, and the final output remains the four macroactions.
- The portable bundle `outputs/phase_pilot_20261129.zip` contains the
  verified targets, KnowRob rules and diagnostic report. The workflow,
  PowerShell commands and context for a new Codex session are in
  [PHASES_WINDOWS.md](PHASES_WINDOWS.md).

## First wrist RGB phase training on Windows

- Ran the default `train-phases` pilot with Python 3.12 and CUDA on a GTX
  1660 SUPER, reading the wrist videos and frozen action checkpoint from
  the SSD. The sample contained 2,218 training windows from 80 recordings
  and 991 validation windows from 20 disjoint recordings. The 36 test
  recordings stayed held out.
- The best phase checkpoint was epoch 11 of 12. On 1,977 annotated cells
  in the validation sample, phase Macro-F1 went from 41.96% in epoch 1 to
  65.10% in epoch 11. Phase F1 ranged from 32.21% for Nudge to 80.54% for
  Grasp. These metrics evaluate the nine binary phase outputs at a threshold
  of 0.50. The checkpoint and per-phase metrics are in
  `outputs/phase_pilot_20261129/phase_model_win/`.
- `evaluate-phases` compared the same 2,589 labeled wrist validation
  windows as the original epoch 3 action run. The plan and checkpoint
  fingerprints matched across runs. All RGB top-1 predictions matched the
  original saved predictions. The evaluation used confidence 0.65, a
  base bonus of 0.20 and six seconds of history.

| Wrist macroaction validation variant | Accuracy | Macro-F1 | Corrections | Regressions |
|---|---:|---:|---:|---:|
| RGB only | 95.87% | 96.16% | 0 | 0 |
| RGB with historical static transitions, bonus 0.02 | 95.87% | 96.16% | 0 | 0 |
| RGB with predicted single phases | 95.94% | 96.23% | 2 | 0 |
| RGB with predicted single and ordered phases | 95.98% | 96.26% | 3 | 0 |
| RGB with annotated single and ordered phases | 96.29% | 96.49% | 11 | 0 |

- With predicted phases, the ordered variant reduced `REMOVE` classified
  as `INSERT` from 51 to 48 and raised REMOVE F1 from 92.12% to 92.38%.
  The strongest evidence was `Grasp` followed by `Pull` in two corrections
  and `Grasp` alone in one. Rule coverage was 1,838 windows. Evidence
  favored the true label over the visual top-1 in four of the 107 baseline
  errors, compared with 49 errors in the annotated diagnostic.
- Replaying ordered evidence weights at the same confidence on the saved
  validation scores yielded three corrections and one regression at bonus
  0.30 and three corrections and two regressions at 0.40. These are
  validation-only observations from one training run. All 23 unit tests
  passed on Windows. The paired evaluation is in
  `outputs/phase_pilot_20261129/rgb_validation_win.json`.

## Wrist camera 10-shot prototypes with KnowRob phase rules

- Extracted 512-dimensional embeddings from the saved `hand` RGB videos
  on the SSD with the Kinetics-400 R(2+1)D-18 encoder frozen. The Prototype
  Classifier uses raw support means and cosine similarity. It follows the
  historical `hama1` 10-shot protocol with the same recording assignments,
  four classes and seeds 0 through 9. Each seed draws ten distinct segments
  per class from the eligible wrist windows. The union covers 373 support
  clips. Evaluation used the same 2,589 labeled wrist windows per seed.
- The phase branch uses the existing trained wrist head and its paired
  supervised encoder. It supplies evidence from `hand` RGB independently
  of the prototype scores. Recomputed rule bonuses matched the previous
  wrist evaluation on every labeled clip. The annotation diagnostic uses
  the same rule matcher and prototype scores, with the HDF5 intervals
  sampled at the wrist frame times and confidence set to one.

| Variant | Base bonus | Mean accuracy | Mean Macro-F1 | Corrections | Regressions |
|---|---:|---:|---:|---:|---:|
| Wrist RGB prototypes | 0 | 55.05% | 50.52% | 0 | 0 |
| Predicted single phases | 0.02 | 60.56% | 55.87% | 1,469 | 44 |
| Predicted single and ordered phases | 0.02 | 63.35% | 58.72% | 2,245 | 96 |
| Annotated single and ordered phases | 0.02 | 66.14% | 60.26% | 2,879 | 9 |
| Predicted single and ordered phases | 0.20 | 74.73% | 69.07% | 5,591 | 497 |
| Annotated single and ordered phases | 0.20 | 73.94% | 67.45% | 4,909 | 18 |

- Counts aggregate repeated predictions across the ten seeds. The ordered
  predicted rules at both reference bonuses improved Macro-F1 in every
  seed. The median seed-level median top-two cosine gap was 0.01065.
  The validation-only bonus sweep is sensitive to the score scale. The
  annotation diagnostic changes the evidence and its weights, so its
  reranked scores are not an upper bound on this comparison. The test
  recordings stayed held out.
- Outputs and the per-clip rule audit are in
  `outputs/phase_pilot_20261129/hand_prototype_10shot/`. In seed 0, clip
  `2025-01-09-14-40-21_hand_clip_0025` kept INSERT first with single-phase
  evidence. Enabling `Grasp` followed by `Pull` raised REMOVE from 0.904476
  to 0.917939, ahead of INSERT at 0.914564. Both phase-pipeline unit tests
  passed.

## Wrist macroaction and phase prototypes with a single frozen encoder

- `evaluate-phase-prototypes` uses only the Kinetics-400 R(2+1)D-18
  checkpoint. It retains two temporal vectors per clip and averages them
  for macroaction recognition. Each phase uses raw positive and negative
  means built from ten cells per sign in distinct support segments. A
  positive cell has at least four frames annotated for that phase. A
  negative cell has at least four annotated frames and no sample with
  that phase. The score is the cosine distance to the absent prototype
  divided by the sum of distances to both prototypes.
- The CUDA run used 1,718 unique support clips and 3,874 validation
  timeline clips, with 2,589 macroaction queries per seed. The macroaction
  support IDs and per-seed RGB metrics matched the previous prototype run.
  The rules use RGB estimates. Validation annotations are used for
  metrics. Test recordings stayed held out.

| Wrist validation variant | Phase threshold | Base bonus | Mean accuracy | Mean Macro-F1 | Corrections | Regressions |
|---|---:|---:|---:|---:|---:|---:|
| RGB prototypes | | 0 | 55.05% | 50.52% | 0 | 0 |
| Prototype single phases | 0.50 | 0.05 | 56.61% | 51.48% | 683 | 279 |
| Prototype single and ordered phases | 0.50 | 0.05 | 62.21% | 53.72% | 2,700 | 846 |
| Prototype single and ordered phases | 0.50 | 0.20 | 62.27% | 48.78% | 4,046 | 2,177 |

- The ordered variant at threshold 0.50 and bonus 0.05 had the highest
  Macro-F1 in the validation sweep and improved it in all ten seeds.
  At that threshold the phase prototypes averaged 32.70% phase Macro-F1
  on 7,623 annotated cells. Corrections and regressions in the table sum
  repeated predictions across the ten seeds.
- In seed 0, clip `2025-01-09-14-40-21_hand_clip_0025` stayed INSERT with
  single-phase rules. `Grasp` from clip 0024 followed by `Pull` in clip
  0025 raised REMOVE to 0.932573, ahead of INSERT at 0.929157. The report
  and temporal embeddings are in
  `outputs/phase_pilot_20261129/hand_phase_prototype_10shot/`.
  All 25 unit tests passed. The original PowerShell command is in the
  runbook at Git revision `9b353f7`.

## Selected wrist pipeline — variant 4

- The main command is `evaluate-hybrid-phases`. It uses frozen Kinetics
  macroaction prototypes and the trained wrist phase head, then applies
  the single-phase and ordered-phase rules to RGB predictions. The
  selected result is `ordered_phases`. The RGB and single-phase scores
  are paired controls. The static `preferredSuccessor` relations belong
  to the historical transition experiment.
- The command reproduced all ten seeds of the earlier hybrid validation
  on 2,589 labeled windows per seed, with phase confidence 0.65, six
  seconds of history and base bonus 0.20. Mean accuracy and Macro-F1
  were 55.05% and 50.52% for RGB, 68.92% and 63.89% for single phases,
  and 74.73% and 69.07% for single and ordered phases. The ordered result
  corrected 5,591 predictions and regressed 497 across seeds. The test
  recordings stayed held out.
- Verified the rule traces, availability timestamps and exact bonus
  formula on all seed 0 predictions. Each of the 12 associations appears
  as the strongest evidence for at least one candidate. A separate CUDA
  check on 44 clips reproduced the cached rankings using fresh Kinetics
  extraction. All 26 unit tests passed.
- Removed the experimental gripper opening command, estimator and unused
  manipulation-state ontology. Historical results and research controls
  remain available. The new report is
  `outputs/phase_pilot_20261129/hybrid_ordered_validation_win.json`.
  See the [Windows runbook](PHASES_WINDOWS.md#valutazione-principale-della-variante-4)
  for the command and its inputs.

## Held-out wrist test for variant 4

- Ran `evaluate-hybrid-phases --partition test` against 36 disjoint
  `hand` recordings with 4,022 labeled windows per seed and 6,274
  timeline windows. The run used ten shots per class and seeds 0 through
  9. Support clip IDs, plan, both checkpoints and graph export matched
  validation. The phase confidence was 0.65, the base bonus 0.20 and the
  context 6 s. The test used RGB phase predictions with fresh embeddings.

| Test variant | Mean Accuracy | Mean Macro-F1 | Corrections | Regressions |
|---|---:|---:|---:|---:|
| RGB prototypes | 52.74% | 50.02% | 0 | 0 |
| Predicted single phases | 67.34% | 63.59% | 6,215 | 344 |
| Predicted single and ordered phases | 74.38% | 68.82% | 9,543 | 838 |

- Ordered evidence improved Macro-F1 over RGB by 18.81 percentage points
  and over single-phase evidence by 5.23 points, with gains in every seed
  for both comparisons. Ordered evidence raised REMOVE F1 from 45.83%
  to 78.83% over RGB. PLACE F1 was 36.53% with RGB, 55.31% with single
  phases and 45.30% with ordered evidence. Correction and regression
  counts sum predictions across the ten seeds.
- Recomputed the aggregate metrics and audited the 4,022 seed-0 prediction
  traces. All 12 phase associations appeared in the traces. Verified
  same-recording evidence, prediction deadlines and bonus values. The
  report is `outputs/phase_pilot_20261129/hybrid_ordered_test_win.json`.

## Ordered evidence audit and first LLM replay

- On the held-out wrist test, the mean number of true PLACE windows
  predicted as INSERT increased from 77.7 with single-phase rules to
  116.2 with ordered evidence, out of 328 PLACE windows per seed. In
  seed 0, clip `2025-01-09-15-08-11_hand_clip_0016` was correctly ranked
  as PLACE with single evidence. An earlier predicted Align followed by
  Release gained an INSERT bonus of about 0.1395. This exceeded the
  single-rule ceiling of 0.10 and put INSERT above PLACE. The static
  successor bonus is outside this evaluation.
- Added `evaluate-llm` for offline replay of the detailed seed from a
  variant 4 report. It reviews a fixed sample of visually disputed or
  close-ranked windows. It sends only candidate scores and saved phase
  evidence from the report. An override must cite a supplied evidence
  ID supporting the new class. The replay retains the baseline decision
  when the model is uncertain or the response is invalid. The report
  includes paired metrics, decisions and latency.
- Validation dry run prepared 120 inputs from 1,472 eligible seed-0
  windows. They came from all 20 validation recordings. All 29 unit tests
  passed. A simulated HTTP replay processed those 120 real inputs and
  reproduced the baseline metrics when all decisions were kept. The
  local Ollama endpoint was unavailable, so real model metrics remain
  pending. The pilot uses saved candidate evidence. Full timeline
  context and LLM-generated wording remain later steps.
- Removed the unused root copy of `reassemble_plan.json`. Its SHA-256
  matched the historical copy under `outputs/`, which remains available.
  The [Windows runbook](PHASES_WINDOWS.md#pilota-llm-in-replay) shows the
  replay command.

## First local Qwen validation pilot

- Ollama loaded Qwen3-4B-Instruct-2507 Q4_K_M on the GTX 1660 SUPER.
  The first cold request exceeded the 60 s timeout. A fresh five-window
  run with a 120 s timeout returned five valid keep decisions.
- Replayed 120 selected seed-0 windows from all 20 validation recordings.
  Qwen kept 94 decisions, proposed eight accepted changes, returned
  two uncertain decisions and returned 16 invalid decisions. The warm
  run had no backend errors and median latency was 1.59 s. Uncertain
  and invalid decisions retained the baseline.
- Within the reviewed sample, correct predictions fell from 80 to 72.
  All eight accepted changes incorrectly replaced REMOVE with PICK.
  Over all 2,589 seed-0 validation windows, Macro-F1 fell from 70.37%
  to 70.03%, with zero corrections and eight regressions. This pilot
  supports retaining variant 4 as the recognition baseline. The LLM was
  not evaluated on the held-out test.
- Report `outputs/phase_pilot_20261129/llm_validation_pilot.json`.

## Revised Qwen prompt and shared-phase guard

- Reused the same 120 seed-0 validation inputs, model digest, generation
  settings and output schema. The revised prompt asks for evidence that
  distinguishes the alternative from the original prediction and treats
  earlier phases as potentially belonging to a different movement.
- The optional Python guard uses the KnowRob rule export verified against
  the hybrid report. It blocks an override when the baseline has a
  matched ordered pattern specific to the baseline versus the proposed
  action, and every cited supporting item is a single phase shared by
  both actions. It scores the same LLM replies without extra inference.
- The original prompt scored 70.03% Macro-F1 over the 2,589 seed-0
  validation windows, with zero corrections and eight regressions. The
  revised prompt returned 120 valid keep decisions and recovered the
  70.37% variant-4 baseline. The guard blocked none of the revised
  replies. Replaying the guard on the original replies blocked all
  eight incorrect REMOVE-to-PICK overrides based on Grasp alone.
- All 31 unit tests passed. The paired comparison is
  `outputs/phase_pilot_20261129/llm_validation_revised_prompt.json`.
  This comparison used the same validation sample as the original pilot.

## Guard-only test preflight

- The guard-only replay scores the revised prompt with the shared-phase
  guard against the saved variant-4 baseline. It skips inference if
  every possible override would fail the evidence checks. Such windows
  retain the baseline and still contribute to the metrics.
- The seed-0 test preflight covers all 4,022 labeled windows. Of 2,418
  eligible windows, 1,710 have a fixed outcome under the guard, leaving
  708 Qwen requests. All 32 unit tests passed. The two full-prompt test
  passes were stopped before writing reports. The guard-only run is
  prepared for manual execution in the
  [Windows runbook](PHASES_WINDOWS.md#test-finale-con-prompt-rivisto-e-filtro-python).

## Guard-only Qwen test results

- Verified the saved test report for seed 0 against the baseline and
  rule export fingerprints. Qwen returned 700 keep and eight invalid
  responses across 708 requests. Both took the original decision, with
  no overrides proposed for the guard to block. Over all 4,022 windows,
  accuracy was 75.96% and Macro-F1 was 68.58%, identical to variant 4
  for seed 0. Median latency was 1.63 s per request.
- The baseline had 967 errors. The review reached 362 of them, with 215
  outside the review criterion and 390 fixed by the evidence checks.
  Using labels only for this retrospective audit, a replacement with
  the true class was admissible in 346 reviewed errors. For 320 of those,
  its only saved evidence also supported the baseline action. The other
  26 had class-distinguishing evidence in the saved payload.
- Qwen kept PICK in clip `2025-01-09-18-21-40_hand_clip_0167`, although
  the true REMOVE alternative had a matched Grasp followed by Pull in
  the current clip, and PICK had Grasp alone. The result motivates
  testing candidate comparison without the baseline rank in the prompt
  and testing richer evidence on validation. The test was used for
  diagnosis after the results were recorded.
- Report `outputs/phase_pilot_20261129/llm_test_guarded_20261203_175316/risultati.json`.

## Separate single and ordered evidence for Qwen

- The reasoner now uses the revised prompt only. The original prompt and
  its outcomes remain recorded in the historical validation report.
  New hybrid reports retain the best single and best ordered match per
  candidate. For older reports, `--phase-cache` reconstructs them from
  matching RGB phase probabilities and verifies the saved KnowRob
  scores and observation times. `shared_with` identifies other actions
  supported by the same pattern in the verified rule export.
- Replayed the same 120 seed-0 validation windows with the same model,
  prompt, output schema and scores. The extended input added one
  single-phase item to 36 windows. All 36 items supported the current
  KG choice, with 24 also supporting another action. No additional item
  supported the true class as an alternative to an incorrect KG choice.
- Qwen returned 120 keep decisions. The accuracy of 77.64% and Macro-F1
  of 70.37% over 2,589 seed-0 validation windows matched the previous
  revised-prompt run. The guard blocked no change and all 33 unit tests
  passed. The richer payload was tested on validation. Report
  `outputs/phase_pilot_20261129/llm_validation_richer_evidence.json`.

## Held-out test with separate single and ordered evidence

- Reconstructed the missing single-phase matches in a copy of the
  seed-0 hybrid test report. Re-encoding 1,319 current windows recovered
  1,323 additional matches and preserved the original rankings and
  KnowRob scores. On validation, the reconstruction matched the full
  phase-evidence calculation for all 2,589 labeled windows.
- Scored all 4,022 test windows from 36 recordings and repeated the same
  708 Qwen requests with the same model digest, prompt, schema, generation
  settings and guard. Of these requests, 28 gained 32 phase matches in
  total, and all 708 gained rule-sharing metadata. Four extra matches
  supported the true class on reviewed windows the baseline got wrong.
- Qwen returned 698 keep and ten invalid responses, with no proposed
  changes for the guard to block. The final predictions matched variant
  4 and the previous Qwen run on every window. Accuracy was 75.96% and
  Macro-F1 was 68.58%, with zero corrections and zero regressions. Saved
  citations differed on 184 windows that received keep in both runs.
  Qwen cited an additional match on 17 windows.
- Reports `outputs/phase_pilot_20261129/hybrid_ordered_test_richer_evidence.json`
  and `outputs/phase_pilot_20261129/llm_test_richer_evidence_guarded.json`.

## Thesis pipeline cleanup and verification — 2026-12-04

- Removed the historical preferred-successor evaluation and its
  predecessor inference, phase-prototype classification, and the standalone
  supervised and annotated-phase evaluation commands. The old code is
  available at Git revision `9b353f7` and the saved reports were preserved.
  The visual preparation and training tools, the paired variant-4 controls,
  the phase-rule exporter and the optional LLM replay remain available.
- All 30 retained tests passed. A fresh CUDA validation run on 2,589
  labeled windows for each of ten support seeds matched every previously
  saved metric and the detailed seed-0 rankings. The best single and
  ordered evidence also matched the reconstruction from the saved phase
  cache on all 2,589 detailed windows. The training dry run verified the
  frozen encoder and the two-cell, nine-label output. The guard-only test
  dry run produced exactly the same 708 Qwen inputs as the completed
  enriched test replay.
- The new verification files are
  `outputs/phase_pilot_20261129/hybrid_cleanup_validation_20261204_155628.json`
  and `outputs/phase_pilot_20261129/llm_cleanup_test_preflight_20261204_155628.json`.
  The [thesis summary](PIPELINE_TESI.md) documents the selected pipeline,
  the experimental findings and their artifacts.

## Preparation for evaluation on another dataset — 2026-12-05

- The existing hybrid command now calls a shared comparison function in
  `src/phase_evaluation.py`. It receives a prepared clip timeline, RGB
  rankings by support seed, predicted phase scores, a class list and
  exported rules. The same function scores RGB alone, single-phase rules
  and ordered-phase rules. It checks that all seeds evaluate the same
  distinct clips with the same recording IDs, segment IDs and labels.
- Reproduced all ten REASSEMBLE validation-seed metrics from the saved
  embeddings and phase scores. All 2,589 detailed rankings and their rule
  evidence matched the saved report. All 31 unit tests passed, including
  a synthetic check with a different vocabulary.
- A second dataset run needs the actual RGB files and annotation sample
  before a dataset reader and mapping can be defined. The official Leeds
  Robotic Commands documentation lists scene-level text descriptions.
  ATLAS Dione lists timestamped actions and distributes files by request.
  No external dataset score has been measured.

## Baxter archive audit — 2026-12-05

- Read all 204 scene archives in `E:/Baxter` in place. The archive is
  Leeds Robotic Commands. Each of the four RGB views and the robot-state
  stream has the same 17,373 indexed samples. Individual scenes have
  22–362 samples. A smoke run passed 16 external-camera JPEGs through the
  existing frozen R(2+1)D-18 encoder and produced a finite 512-value vector.
- The only annotation file in each scene is
  `annotation/natural_language_commands.txt`. The local copy contains
  1,010 nonempty descriptions and scene 165's file is empty. The text
  describes the scene without action or phase boundaries and can mix
  descriptions of different parts of a single demonstration. For example,
  the scene-204 command describes placing, while the inspected frames
  also show the initial pickup.
- Robot-state files contain timestamps, end-effector pose and gripper
  values. Timestamps never decreased, but 760 adjacent pairs shared the
  same timestamp across 85 scenes. RGB/state filename indices match.
  Camera exposure times were not independently verified. In scenes 1,
  101 and 204, gripper changes and vertical motion were visible in the
  telemetry and can guide frame-level annotation.
- The proposed closest replication is a small set of manually verified
  macroaction and phase intervals by frame index. Use the Kinect RGB view
  as the initial candidate based on the spot check, split by scene, and
  compare the RGB prototype baseline with the same RGB rankings plus
  KnowRob. Use telemetry to guide annotation and RGB to predict phases
  during evaluation. No Baxter training, ranking evaluation or cross-dataset
  accuracy was run.

## Baxter-UR5 exploratory-behavior dataset audit — 2026-12-06

- The new SSD file `E:/Baxter Dataset.zip` contains the Baxter recordings
  for the Baxter–UR5 95-Objects study (Tatiya, Francis and Sinapov, arXiv
  2209.06890). The 67.45 GB ZIP holds a directly readable example,
  `baxter_blue-buttons-50g`, and the two consecutive pieces `.aa` and
  `.ab` of the main tar.gz. Read the example and streamed the first six
  complete object groups in the tar, without unpacking the full archive.
  The example object also occurs inside the tar.
- Labels are encoded in paths grouped by object, trial and behavior.
  The six sampled object groups had five recordings for each of the
  eight behaviors. In these groups, each seven-behavior trial folder
  contained `look`, `grasp`, `pick`, `hold`, `shake`, `lower` and
  `drop`, and `push-fast` was recorded in its own five trial folders.
  Head RGB for `look` consisted of five JPEGs. The other seven behaviors
  included head and left-wrist RGB MP4/JPEG, depth, point clouds, audio
  and robot-state JSON. JPEG filenames encode timestamps. The observed
  head/wrist start-time offsets differed across sessions, so alignment
  needs separate verification before fusing views.
- Verified eight existing-encoder forwards using 16 real frames each
  from both cameras and four behaviors. All produced finite
  512-dimensional embeddings. The head view showed the gripper and the
  object's vertical movement clearly in the inspected clips.
- The folder names provide isolated-behavior labels and recorded clip
  boundaries. No finer intervals within those clips or independent
  macroaction labels were found in the inspected data. A direct RGB
  prototype experiment can classify the seven motion behaviors with
  held-out objects and whole trials kept intact. A variant-4 comparison
  could use protocol-derived macroactions such as grasp-plus-lift and
  lower-plus-drop. At evaluation, evidence must come from RGB
  predictions independently of folder names, true order and script position.
  No training or recognition metric was run.

## Baxter-UR5 RGB prototype pilot — 2026-12-06

- Streamed the first 12 complete object groups in archive order. They are
  all blue container variants and contributed 420 clips, five per object
  and motion class. Used the head RGB view and one 512-dimensional
  embedding per presegmented clip from 16 sampled frames with frozen
  Kinetics R(2+1)D-18. Classes were `grasp`, `pick`, `hold`, `shake`,
  `lower`, `drop` and `push-fast`.
- Fixed a disjoint object split of 7 support, 2 validation and 3 test
  objects using split seed 42. Each of the 10 support seeds used 10 clips
  per class to build raw-mean cosine prototypes. The 70 validation clips
  gave mean Accuracy 98.57%, Macro-F1 98.57% and Top-3 Accuracy 99.00%.
  The 105 test clips gave 97.81%, 97.77% and 99.52%, respectively. All test
  errors came from the true class `lower` (91.67% mean F1), most often
  predicted as `pick` or `drop`. These scores describe classification
  of presegmented behavior clips on this pilot subset.
- A post-hoc duration-only control, fitted on the same support selections
  using the nearest class median clip duration, averaged 49.14% test
  accuracy. It was diagnostic and did not change the RGB run.
- Independently verified disjoint object IDs, saved embeddings and
  provenance, prototypes, every ranking, and per-seed confusion counts
  and metrics. The experiment is in
  `outputs/baxter_rgb_pilot_20261206_141314/`, with `result.json`,
  `embeddings.npz`, `clips.json`, `avanzamento.log` and `run.py`.

## Baxter object, sequence and telemetry audit — 2026-12-06

- Streamed both nested archive parts and indexed the entire Baxter
  release. All 95 object variants have exactly five clips for each of the
  eight behaviors, totaling 3,800 clips in 950 trial folders. Using
  head-camera timestamps, 474 of the 475 multi-clip trials follow the
  expected sequence ending in `shake → lower → drop`. One trial has
  overlapping lower and drop clips. Push occurs in 475 independent trials.
- Among the 474 observed `shake → lower` transitions, 332 have a positive
  gap of at most 6 s. The median is 5.67 s. The other proposed macroaction
  pairs `grasp → pick` and `lower → drop` always fit within 6 s when
  observed in that order. The sample telemetry verifies gripper opening
  in 30/30 drop clips and downward displacement above 2 cm in 29/30
  lower clips. One held-out lower clip hardly moves and was repeatedly
  misclassified by the RGB pilot.
- A protocol-only replay learned successor associations on support
  trials and used the previous RGB prediction on test, with current RGB
  as fallback. Across the ten existing seeds, mean accuracy was 98.67%
  versus 97.81% RGB, with 2.3 corrections and 1.4 regressions per seed.
  This is a protocol diagnostic on existing presegmented clips. The
  proposed phase-based KG adaptation has not been evaluated.
- The [Baxter analysis](BAXTER_KG_ANALYSIS.md) records the data findings
  and how to adapt the REASSEMBLE comparison. Audit outputs are under
  `outputs/baxter_relations_20261206_153538/`.

## Baxter behavior ontology and acoustic drop pilot — 2026-12-06

- Added a Baxter-specific ontology with 10 single-observation and 9
  ordered associations for the eight exploratory behaviors. The local
  KnowRob 2 installation under WSL confirmed all 19 associations.
  The new evaluation uses the acoustic association only. The visual
  observations and their ordered associations need a source of
  predicted phases to be evaluated on Baxter.
- Streamed 420 WAVs from the SSD archive. The clip-level acoustic
  detector was fitted on 245 support clips and calibrated on 70
  validation clips. The 105 test clips use separate object IDs and
  correspond to the existing seven-class RGB pilot.
- On validation the detector found 8/10 drops with no false positives.
  On test it found 11/15 drops with no false positives across 90 other
  clips (84.62% binary F1). The transients have timestamps relative to
  their WAV files. There is no annotated impact timestamp.
- The validation scores were identical for all tested audio bonuses,
  so the smaller-bonus tie rule selected zero. Test accuracy of RGB
  and RGB with the acoustic rule was 97.81%. Test Macro-F1 was 97.77%
  for both. The visual pilot already identifies all test drops.
- Reproduced the comparison with the live KnowRob export and direct
  ontology reading. Metrics and predictions matched. Artifacts are in
  `outputs/baxter_audio_kg_20261206_183913/` with `phase_rules.json`,
  `audio_features.json` and `result.json`. See
  [Baxter and KnowRob](BAXTER_KG_ANALYSIS.md) for all rules and the
  `evaluate-baxter-audio` command.

## Dataset modules and Baxter multimodal comparison — 2026-12-07

- Dataset code and ontologies live in `src/datasets/reassemble/` and
  `src/datasets/baxter/`. The shared encoder, classifiers, training loop,
  metric calculation, rule matching, artifact helpers and optional YOLO
  adapter live in `src/common/`. `main.py reassemble` and `main.py baxter`
  dispatch through the dataset command registry. Existing flat CLI
  commands and the KnowRob export entry point still work.
- Baxter now has commands to recreate the RGB pilot directly from the
  original archive, cache the exact selected frames and original robot
  state, extract YOLO observations, compare encoder initializations and
  evaluate the progressive ablation. Artifact IDs and object splits
  remain paired across components.
- The Baxter test covers seven behaviors and 105 clips from three held-out
  object variants. With ten 10-shot support selections, RGB accuracy and
  Macro-F1 were 97.81% and 97.77%. Single KnowRob associations derived
  from robot telemetry raised both to 99.05%, with 13 corrections across
  1,050 seed-clip decisions and no regressions. Lower F1 rose from
  91.67% to 96.55%. These rules use only local clip telemetry, while the
  REASSEMBLE phase head uses RGB.
- Validation selected no incremental bonus from ordered rules, YOLO or
  audio after the single rules reached 100% validation Macro-F1. The
  positive-bonus sensitivity controls also left the test rankings'
  top decisions unchanged. YOLO11n COCO processed 3,360 frames, with
  three vessel detections in one test clip. Audio detected 11/15 drops
  with no false positives among 90 other test clips.
- Frozen Kinetics and REASSEMBLE-hand prototype Macro-F1 were 97.77% and
  91.96% on Baxter test. With the same layer4 and new-head fine-tuning
  protocol over three seeds, their test Macro-F1 was 99.68% and 99.36%.
  The fine-tuning comparison used RGB only. Checkpoints were selected
  on validation, where REASSEMBLE's adapted encoder averaged 99.05%
  versus 98.57% for Kinetics.
- Reports and model artifacts are under `outputs/baxter_comparison_20261207/`.
  The [Baxter comparison](BAXTER_COMPARISON.md) contains the tables,
  limitations and reproducible commands.
- All 36 software tests passed. The modular REASSEMBLE hybrid command
  reproduced the complete ten-seed validation report bit for bit in
  parsed JSON. The Qwen test dry run reproduced the 708-request count.
  The modular Baxter pilot reproduced its clip manifest, support IDs and
  RGB rankings from the SSD. A second KnowRob export matched all 19
  associations and the new ablation and seed-0 training matched the
  saved results.

## Baxter RGB temporal input diagnostic — 2026-12-07

- Re-encoded the 420 pilot clips with frozen Kinetics weights. With the
  same ten labeled support selections, chronological 16-frame inputs
  reproduced 97.81% test accuracy. Repeating only the central frame in
  both support and queries gave 94.67%. Reversing queries against
  chronological support gave 96.57%. Reversing both support and queries
  gave 97.90%.
- SHA-256 checks of the 6,720 sampled JPEGs found no byte-identical
  image across splits. The single-frame result shows that visual cues
  available in one frame already separate many of the scripted,
  presegmented behaviors in this blue-container subset.
  Report `outputs/baxter_comparison_20261207/rgb_motion_diagnostic_20261207.json`.

## Historical REASSEMBLE telemetry bonuses — 2026-12-08

- Added a separate REASSEMBLE ontology that KnowRob verified and exported.
  `ObjectHeld → HeldObjectRising` supports PICK and
  `HeldObjectDescending → GripperOpening` supports PLACE. The extractor
  estimates a held state from a stable intermediate aperture following
  a closing transition, and uses the end-effector Z coordinate for motion.
  These are sensor-derived observations. The held state is a proxy for
  object retention.
- Read the original HDF5 files and verified the saved wrist sample
  timestamps. The evaluator uses only observations available by the last
  sampled frame, matches events in order within two seconds, and avoids
  a redundant PICK bonus when an existing RGB rule already uses Lift.
- Replayed the saved ordered-KG seed-0 rankings. The 2,589 validation
  windows selected bonus 0 for PICK and +0.08 for PLACE. On all 4,022
  test windows from 36 recordings, accuracy rose from 75.96% to 76.38%
  and Macro-F1 from 68.58% to 69.71%. There were 18 correct PLACE
  changes and one INSERT regression. PLACE F1 rose from 40.30% to 44.38%.
  Giving both rules +0.08 in a fixed control produced 20 corrections
  and 48 regressions.
- The main RGB-only comparison remains available. This is a separate
  sensor-assisted evaluation on one support seed. All 38 software tests
  passed. The verified export, per-window ranking trace and progress log
  are in `outputs/reassemble_telemetry_20261208/`.

## Historical REASSEMBLE force-based REMOVE bonus — 2026-12-08

- Added one optional KnowRob rule, `PullAgainstResistance →
  ContinuedPullAfterForceDrop`, supporting REMOVE. It uses compensated
  force projected along the wrist displacement and a stable grip proxy.
  In a trailing 0.60 s interval, the force opposing that movement
  must reach 1.2 N, then fall by at least 0.8 N and 35%. The wrist
  must advance at least 5 mm beyond the peak. The two observations
  are paired to the same event, available only once both are measured.
- Reproduced the previous seed-0 rankings with PICK bonus zero and
  PLACE bonus +0.08 held fixed. Only the REMOVE bonus was tuned on the
  2,589 validation windows, which selected zero. The test consists
  of 4,022 windows from 36 recordings. The selected configuration
  kept 76.38% accuracy, 69.71% Macro-F1 and 79.03% REMOVE F1.
- The fixed +0.08 REMOVE control corrected 17 windows and regressed
  37, all previously correct INSERT. It gave 75.88% accuracy, 69.56%
  Macro-F1 and 78.38% REMOVE F1. The rule matched 75 true REMOVE
  windows and 98 true INSERT windows. It reached only 4 of the 249
  true REMOVE windows previously predicted as PICK.
- KnowRob verified and exported all three telemetry associations.
  All 39 software tests passed. The export, paired results and
  progress log are in `outputs/reassemble_telemetry_remove_20261208/`.

## Baxter whole-clip and sliding RGB comparison — 2026-12-08

- Reused the original head-camera object split, frozen Kinetics encoder
  and cosine prototypes. The new `baxter compare-windows` command
  sampled 16 RGB frames per 3 s window at 1.5 s stride inside each
  isolated clip, using native JPEG timestamps. The paired experiment
  kept ten support segments per class and matched their IDs in both
  branches, replacing one to five ineligible short segments per seed.
- The 102 eligible test clips contributed 409 windows. Two hold
  clips and one lower clip were too short. Paired whole clips gave
  98.73% accuracy and 98.67% Macro-F1. First windows gave 85.10%
  and 82.75%. Central windows and mean window score aggregation
  both gave 99.12% and 99.05%. Across individual windows the scores
  were 94.43% and 92.62%. Shake contributed 195 of the 409 windows.
- Independently verified timestamp bounds, sample counts, distinct
  object splits, paired support IDs and saved seed-0 metrics. All 41
  software tests passed. Outputs are under
  `outputs/baxter_windows_20261208/`. This is a fixed-window evaluation
  within annotated clips. For the reverse comparison, 1,075 out of
  1,077 REASSEMBLE test action segments contain at least 16 original
  wrist frames. Whole-segment performance on REASSEMBLE was not measured.

## REASSEMBLE offline whole-clip experiment — 2026-12-08

- Added `reassemble evaluate-whole-clips` for one decision per annotated
  segment. Sampled 16 wrist RGB frames across each whole segment for
  frozen Kinetics prototypes, reusing the historical support segment
  IDs for all ten seeds. Reused the fitted RGB phase head on its 3 s
  windows within each segment, with the whole clip as a fallback for
  segments without an eligible window. Rule matches only use phases
  predicted within the current segment. Inference uses only video RGB.
- Validation contains 608 eligible segments. The chosen rule bonus
  was 0.30 for both the single and ordered options. Test covers 1,075
  eligible segments from 36 recordings. One PICK and one INSERT
  segment were excluded for fewer than 16 frames. Whole-clip phase
  input was used as the fallback for 100 test segments.
- Test Accuracy and Macro-F1 were 49.93% and 49.49% with RGB,
  67.26% and 67.56% with single phases, and 83.67% and 82.85% with
  single and ordered phases. Independently verified disjoint
  recordings, historical support IDs, strictly contained samples
  and evidence, and recalculated the detailed seed-0 metrics.
- All 43 software tests passed. Summary and paired reports are in
  `outputs/reassemble_whole_clip_20261208/`. The
  [thesis summary](PIPELINE_TESI.md) includes the offline table with
  Baxter. The Baxter KG pilot uses telemetry at inference.

## Baxter reasoner and local video app — 2026-12-08

- Added the Baxter `evaluate-baxter-llm` replay and shared Ollama
  transport. Qwen reviews the matched evidence and candidate rankings.
  The request contains neither ground-truth labels nor dataset clip
  names. The verified replay kept the one eligible validation choice
  and both eligible test choices. Held-out accuracy and Macro-F1
  remained 99.05% for the seed-0 RGB plus telemetry comparison.
- Streamlit uses a shared frozen Kinetics encoder and independently
  loaded dataset profiles. REASSEMBLE uses its exported seed-0
  whole-clip prototypes, RGB phase head and phase rules. Baxter
  uses its seed-0 RGB prototypes and the embedded audio track when
  present. Its acoustic rule is available as evidence with the
  validation-selected zero score adjustment. No telemetry is read
  when the input is an uploaded video.
- Verified a real uploaded REASSEMBLE PICK clip and a real Baxter
  drop clip with embedded audio in Streamlit through the chat input.
  The local Qwen returned both actions and their approximate video
  intervals. The multi-action mode groups sliding-window predictions
  and remains experimental.
- All 44 repository tests passed. App instructions and experiment
  scope are in [VIDEO_DEMO.md](VIDEO_DEMO.md). Prototype and smoke
  outputs are under `outputs/video_demo/`.

## Baxter visual cues supervised by telemetry — 2026-12-08

- Re-extracted the seven sensor cues for all 420 cached clips and
  reproduced the previous verified KnowRob benchmark. The camera and
  sensor time bases have clip-dependent offsets. The pilot uses paired
  clip-level labels and limits visual matching to the six singleton
  rules supported by those labels.
- Trained one multilabel linear head on frozen Kinetics RGB embeddings
  from 245 support clips. Chose the cue threshold and KG bonuses on
  70 validation clips. Objects remain disjoint. On 105 test clips and
  ten prototype support selections, RGB accuracy and Macro-F1 were
  97.81% and 97.77%. With visual KG evidence they reached 98.10% and
  98.07%, with three corrected decisions across two clips and no
  regressions. KG with measured cues had 99.05% for both metrics.
- Visual cue Macro-F1 was 97.04%. A motion probe of 29 measured held
  rises or descents recognized 28 directions in chronological order.
  Reversal retained 18 original directions and caused 11 abstentions.
  The repeated central frame produced 29 abstentions. Temporal sign
  recognition needs further validation before using ordered RGB cues.
- Streamlit's single-clip Baxter modes use RGB cues, paired original
  robot JSON streams or the RGB baseline. Verified all three modes on
  a held-out `lower` clip. The video and sensor KG modes returned
  `lower` and the RGB baseline returned `hold`. All 46 software tests
  passed. See [Baxter comparison](BAXTER_COMPARISON.md) for reproduction
  and `outputs/baxter_visual_cues_20261208/` for the reports and model.

## Baxter local vertical cues — 2026-12-08

- Estimated a camera-to-sensor offset for each clip from the endings of
  other clips within its trial. Filtered inconsistent clip boundaries
  and required target invariance to a ±0.15 s shift. This is approximate
  alignment for supervision, not ground-truth event timing.
- Trained a three-cue head for held, rising-held and descending-held on
  868 paired 3 s windows. The test cue Macro-F1 was 90.52% on 334 labeled
  windows. Action evaluation used the same 105 clips and ten prototype
  selections with RGB only. Local singles obtained 98.00% accuracy and
  97.97% Macro-F1, versus 98.10% and 98.07% for whole-clip cues.
- Validation selected no ordered bonus. The held-to-rise pattern
  matched 15 pick and nine shake test clips. The fixed positive ordered
  bonus yielded 18 shake-to-pick regressions. The held-to-descent
  pattern had no test matches. Streamlit retains the whole-clip head.
- All 48 software tests passed. The runnable command and tables are in
  [Baxter comparison](BAXTER_COMPARISON.md). Results and alignment are in
  `outputs/baxter_temporal_cues_verified_20261208/`.

## REASSEMBLE telemetry experiment archived

- Removed the REASSEMBLE sensor experiment command, its KnowRob export
  options, the sensor extraction and replay modules, the two extension
  ontologies and their dedicated tests. REASSEMBLE uses RGB predictions
  and `reassemble_phases.ttl` for knowledge-based ranking.
- The saved telemetry comparisons remain available under
  `outputs/reassemble_telemetry_20261208/` and
  `outputs/reassemble_telemetry_remove_20261208/`. Baxter retains its own
  sensor pipeline and KnowRob rules.

## Streamlit timestamp diagnostic

- Ran the automatic segmentation with Qwen disabled on one held-out
  REASSEMBLE wrist recording and a Baxter demo made by joining `pick`
  and `drop` clips. Matched predictions to references by action label
  and temporal overlap. REASSEMBLE annotation times were mapped to MP4
  time through the original camera timestamps and decoded frame indices.
- Across the three REASSEMBLE matches, the mean absolute errors were
  9.99 s at onset and 4.30 s at end. Across the two Baxter matches,
  they were 2.17 s and 2.80 s. None of the five matches reached temporal
  IoU 0.50. This was a two-video diagnostic. The timelines, reference
  intervals and scoring method are in `outputs/video_demo/timestamp_pilot.json`.

## Repository cleanup before adding a dataset

- Archived the Baxter YOLO and window experiments. Removed the object
  detector, the experimental training of temporal cues, the comparison
  of sliding windows on isolated Baxter clips and their dedicated tests.
  The original implementations are in Git revision `b27c4ae` and their
  saved results are referenced in the [Baxter comparison](BAXTER_COMPARISON.md).
- The `baxter evaluate-sensors` command generates the sensor comparison
  consumed by visual cue training and Qwen replay. It uses the RGB pilot,
  robot state cache and KnowRob rules. Existing reports from the earlier
  multimodal comparison still supply the same inputs to those consumers.
- Removed the historical preferred-successor edges from the active
  REASSEMBLE ontology of action classes. The phase ontology remains the
  source of ranking rules.
- All 40 remaining tests passed. The new sensor report reproduced the
  historical Baxter rankings and 99.05% test accuracy. Retraining the
  visual head reproduced 98.10% test accuracy and the Qwen dry run
  selected the same two clips. The Streamlit upload flow recognized
  `PICK` on the REASSEMBLE sample and `drop` on the Baxter sample.

## Local output cleanup

- Removed 165 reviewed files from local `outputs/`, including the 137
  wrist MP4 copies verified by SHA-256 against the SSD. The local wrist
  plan, manifests and timestamp arrays remain available. The wrist MP4s
  are in `E:/outputs/visual_reassemble_hand`.
- Ran a single REASSEMBLE training epoch with `train-visual --rgb-dir`
  against the SSD videos and the original local plan. All 40 software
  tests passed. Streamlit recognized `PICK` and `drop` on the sample
  uploads after removing the local copies.

## ATLAS Dione SSD audit

- The SSD release under `E:/atlas_dione_studyfull_videos` contains 86
  H.264 MKV recordings (480 × 320, about 30 fps, audio present) and 86
  matching XLSX annotation sheets for ten pseudonymous surgeons. The
  sheets contain 911 interval rows versus approximately 910 in the
  release description. There are 12 action labels after normalizing
  spelling, punctuation and case, plus three `attempt` flags and one
  `partial` flag. No interval exceeded the container duration. There
  were 253 overlapping pairs in 55 recordings, including 172 pairs
  with different labels. Action duration was 10.57 s at the median.
- The two archives under `E:/atlas_dione_objectdetection` contain 99
  action MKVs, their encoding tables, and 22,467 matched JPEG/XML
  pairs with VOC tool boxes. The boxes describe a generic `tool` and
  `Left` or `Right`. In the checked images the actual width and height
  are 854 × 480, swapped in the XML. Several clip codes require
  explicit corrections, and one clip has no full recording. The
  supplied VOC partitions share subjects and are not the planned
  split for action recognition.
- The shared video reader, 16-frame interval sampler and frozen
  R(2+1)D encoder produced valid 512-dimensional embeddings for three
  real annotated segments. A 6/2/2 subject split with all labels in
  validation and test and at least five support clips per class is
  feasible. Baseline metrics have not been measured. The next dataset
  module can start from whole annotated RGB segments, with tool cues
  as a subsequent graph ablation. The four inspected archives expose
  no robot telemetry comparable to Baxter.

## ATLAS Dione RGB prototype protocol

- `atlas_dione evaluate-rgb` reads both SSD archives. It preserves
  source segment IDs and decimal annotation times, normalizes label
  spelling, and reserves the four marked attempts or partial executions
  from scoring. The primary metric keeps overlapping annotations as
  separate clips. A secondary score removes evaluation clips sharing
  more than one second with a different label.
- The split is selected by class coverage before visual evaluation.
  The six support, two validation and two test subjects contribute
  485, 214 and 208 unmarked segments, respectively. Frozen R(2+1)D-18
  features use 16 frames per full interval. Support has ten examples
  per class and is sampled ten times using fixed seeds.
- In all seven ball-placement clips of each arm-count variant in the
  VOC subset, both tools are annotated in every frame. Tool visibility
  alone is insufficient to identify one-arm versus two-arm activity.
  Tool motion and interactions with the ball, ring, needle or thread
  are candidates for a future graph evaluation.
- The run finished with 907 valid 512-dimensional embeddings. Mean
  accuracy and Macro-F1 were 46.96% and 43.55% on validation, and
  48.41% and 45.78% on test. On the 190 test clips with at most one
  second of overlap with other actions, they were 48.05% and 45.91%.
  The most frequent test error was `UVA Pick Up` predicted as
  `UVA Pull Through`. Several classes have only two test clips.
- All 42 tests passed. Verified artifact checksums, clip IDs, exact
  frame counts and frame times, ten support examples per class and
  subject separation. Artifacts are in `outputs/atlas_dione_rgb_baseline/`.

## ATLAS Dione objects and RGB error audit

- Grouped the 12 action labels into ball placement, ring placement,
  pull-off/through, suture and UVA. Across 2,080 test predictions from ten
  support selections, 1,073 were incorrect and 11 crossed groups.
  All 11 were `Pull Through` predicted as `Placing Rings`, on two
  source clips. Both clips show metal rings and a thread passing through
  them. No errors crossed between ball/ring placement and the `Suture`
  or `UVA` groups. The baseline's dominant errors were within a group.
- An idealized filter using the annotated group as reference would move
  top-1 test accuracy from 48.41% to 48.89%. This is a diagnostic on
  the saved RGB rankings. The object cue of interest is the interaction
  between instruments, thread and ring, alongside evidence about
  instrument use and motion within each group. The VOC archive labels
  instrument boxes only. Frame examples are in
  `outputs/atlas_dione_rgb_baseline/object_context_examples.jpg`.

## ATLAS Dione left/right tool detector

- `atlas_dione train-tools` converts VOC boxes for the visible instrument
  tips into two detection labels, `LeftTool` and `RightTool`, using the
  decoded JPEG dimensions. The training reuses the RGB subject split
  and samples 20 frames per VOC clip. The one clip without a full-study
  subject was excluded. There are 600 training images from 30 clips,
  260 validation images from 13 clips, and 1,100 test images from 55 clips.
  The VOC subset covers five training, two validation and two test
  subjects. RGB support subject `1004` has no VOC clip.
- A YOLO11n detector initialized from local COCO weights was fine-tuned
  for six epochs at 416 pixels with flips disabled to preserve instrument
  side. The validation-selected checkpoint reached 93.72% mAP@50 and
  57.56% mAP@50–95 on the two held-out subjects. AP@50 was 91.91% for
  `LeftTool` and 95.54% for `RightTool`.
- `outputs/atlas_dione_tool_pilot_verified/` contains the data manifest,
  training metrics, checkpoint and test report. The `full_video_demo/`
  subdirectory has frame-level predictions and a montage from the
  480 × 320 original recording `1000_Task25_X29`. At confidence 0.25,
  both tools were detected in 16 of 16 sampled `UVA Pick Up` frames
  and 10 of 16 sampled `UVA Pull Through` frames. The original video
  demo has action annotations and no reference boxes for those frames.
- A downstream experiment should compare global RGB against RGB plus
  tracked instrument crops and motion on the same action clips. Start
  with the recurrent `UVA Pick Up` and `UVA Pull Through` confusion.
  Keep detection gaps explicit and estimate tool motion relative to the
  scene to reduce camera effects. If stronger supervision is needed,
  annotate jaw tips, needle or thread and their interaction on a small
  subset. Closure around the material followed by joint motion is a
  grasp cue. Sustained displacement of material held in the jaws is a
  pulling cue. The pilot measures instrument detection only.

## ATLAS Dione action transitions

- An exploratory audit used consecutive annotations ordered by start time
  within a recording. It skipped pairs containing a marked attempt or
  partial action. Rules were identified on the six support operators and
  checked on the two validation operators. The temporal gap is the
  current start minus the previous end. The primary audit admits gaps
  from −1 s to under 30 s, with up to 1 s of overlap for offline analysis.
- After `UVA Pick Up`, gaps below 2 s led to `UVA Pull Through` in 45/56
  support and 31/37 validation transitions. Gaps of 2–30 s led to another
  `UVA Pick Up` in 23/28 and 18/20. After `UVA Pull Through`, the next
  action was `UVA Pick Up` in 42/43 and 31/32. The two suture transitions,
  `Pick Up → Pull Through` and `Pull Through → Tie`, occurred in 32/37
  and 29/29 support transitions and in 12/12 each on validation.
- An offline replay used these five rules on the saved RGB rankings for
  214 validation clips and ten prototype seeds. It used the preceding
  clip's raw RGB top-1 and required that the preceding clip end before
  the current clip ends. A rule could add 0.02 to the current runner-up
  cosine score if both current candidates belonged to the same family
  and the rule supported the runner-up. Accuracy and Macro-F1 rose
  from 46.96% and 43.55% to 54.95% and 47.34%. Across all seeds, 227
  predictions were corrected and 56 previously correct predictions
  became errors. Requiring no overlap gave 53.08% and 46.15%.
- The replay uses annotated clip bounds and model-predicted previous
  actions. The evaluation is confined to validation and the rules have
  yet to be integrated into the knowledge graph.

## ATLAS Dione prototype and transition comparison

- `atlas_dione compare-prototypes` reuses the saved RGB embeddings,
  prototype seeds and subject split. It compares ten training clips per
  class, all training clips for the two specialist pairs, and all 485
  training clips across the 12 classes. The specialists only reorder a
  `Pick Up` and `Pull Through` pair from the same family when they are
  the two leading RGB candidates. All variants predict the same 12 labels.
- Each visual variant runs with and without the five previously defined
  temporal rules at a fixed cosine-score bonus of 0.02. The transition
  starts from the previous clip's raw RGB prediction. The frozen split
  has 214 validation clips and 208 test clips, with separate operators.
- Test accuracy and Macro-F1 were 48.41% and 45.78% for ten clips per
  class, 49.57% and 46.70% with specialists, and 55.29% and 52.60% with all
  training clips. The temporal rules raised these results to 59.23% and
  49.90%, 59.76% and 50.18%, and 66.35% and 55.49%, respectively.
- With full support, the temporal rules corrected 38 test clips and
  regressed 15. `UVA Pick Up` confused with `UVA Pull Through` fell
  from 39 to 18 clips. The reverse confusion rose from 11 to 17.
  Findings apply to annotated intervals. Rules are replayed in Python.
  Results and intervention details are in
  `outputs/atlas_dione_prototype_comparison/result.json`.
- With full support and transition bonuses restricted to non-overlapping
  neighbours, validation accuracy and Macro-F1 were 62.15% and 53.88%.
  Test accuracy and Macro-F1 were 65.87% and 54.69%. The same 214
  validation and 208 test clips are scored in every configuration. The
  restriction applies only to the pairs eligible for a bonus. On test,
  this variant corrected 30 clips and regressed 8 against full-support
  RGB. The report is `outputs/atlas_dione_prototype_no_overlap/result.json`.

## ATLAS Dione tool visibility and movement probe

- In the manually boxed VOC subset, both tools are visible in every
  frame of all seven one-arm and seven two-arm ball-placement clips.
  Using box centres ten frames apart, the median fraction with visible
  displacement in both tools was 17.3% for one-arm and 39.5% for
  two-arm placement. This descriptive comparison uses image-space
  displacement and includes camera motion.
- The frozen left/right detector ran on the original 86 videos and
  the 16 archived RGB frame times for all 907 clips. It processed
  14,492 unique frames. For paired movement features, estimated
  background motion was subtracted from box-centre displacement.
  Pairs without a usable detection for both tools or a background
  estimate were skipped. The support split fitted binary cue models
  for ball placement, ring placement, UVA and suture. Validation set
  the maximum bonus for each pair, and inference applied it only
  when the pair was already the two leading candidates.
- On the 208 test segments, full-support RGB with temporal rules
  obtained 66.35% accuracy and 55.49% Macro-F1. Adding visibility
  gave 67.31% and 53.91%. Adding movement gave 67.79% and 61.86%.
  Movement corrected seven decisions and regressed four. The
  `2 arms placing` class improved from two to six correct clips out
  of six. Neither UVA class gained F1 from the movement bonus.
  Validation accuracy and Macro-F1 with movement were 70.56% and
  67.24%. The small held-out placement classes limit conclusions.
- A separate nearest-example diagnostic selected one training clip
  per class on validation from a grid of 1, 3, 5 and 10 neighbours.
  With the same temporal rules it reached 73.08% test accuracy and
  56.90% Macro-F1. Validation Macro-F1 fell to 48.73% from 55.34%,
  so the operator splits do not consistently favour that approach.
  The measurements, scoring scripts and reports are in
  `outputs/atlas_dione_tool_motion_probe/`. These are offline
  comparisons using annotated clip bounds.

## ATLAS Dione graph export and UVA head pilot

- The previous RGB, temporal and learned movement comparison made
  67 test errors. It confused `UVA Pick Up` with `UVA Pull Through`
  19 times and the reverse 17 times. The next common confusions were
  `UVA Pick Up → UVA Tie` (5), `UVA Tie → UVA Pull Through` (4) and
  `Suture Pull Through → Suture Tie` (4).
- The Atlas Dione RDF/XML ontology defines the five temporal rules and
  a movement cue supporting `2 arms placing` over `1 arm placing`.
  The cue requires both tracks to move faster than 25 px/s after
  camera compensation in at least 35% of at least four paired steps.
  KnowRob 2 in WSL confirmed all 13 object-property facts. Python reads
  the numerical conditions from the ontology and applies the bonuses.
  The replay records the rule identifiers and accepts the verified
  export through `--kg-rules`. Its five temporal rules exactly reproduce
  the earlier rankings. The optional movement rule adds 0.02 and
  reaches 66.82% accuracy and 60.12% Macro-F1 on validation, and 67.31%
  and 58.27% on test. This movement rule is more specific than the
  prior learned movement comparison across four pairs.
- A class-balanced linear UVA head was fitted on 160 training embeddings
  with the encoder frozen. Validation chose the regularization and
  bounded bonus. It reorders only the two leading UVA candidates after
  the graph. Overall test accuracy and Macro-F1 moved from 67.31% and
  58.27% to 66.83% and 57.99%. The head remains experimental.
  Exports, results and the head pilot are in `outputs/atlas_dione_kg/`.

## ATLAS Dione local instrument crop heads

- `atlas_dione train-tip-head` uses aligned YOLO boxes and the original
  16 frame times to crop around the jaws and the surrounding material.
  The frozen R(2+1)D encoder embeds each side and temporal half
  separately. A half requires four of eight detections. The class-balanced
  head receives those four local embeddings. The previous global UVA head
  is absent from both the baseline and the new experiment.
- Both trials reused the verified KnowRob rules. Validation chose the
  regularization and maximum bonus. The three-class crop head improved
  test accuracy from 67.31% to 71.15%, while Macro-F1 fell from 58.27% to
  57.98% and `UVA Tie` F1 dropped from 38.10% to 20.00%. This comparison
  is in `outputs/atlas_dione_tip_head_verified/`.
- The focused `--pick-pull-only` trial used 91 `UVA Pick Up` and 50
  `UVA Pull Through` training clips from the original support operators.
  It changes the ranking only when those two actions lead after KG.
  Validation selected a maximum bonus of 0.01. Accuracy and Macro-F1
  were 68.69% and 60.85% on validation, and 69.71% and 58.91% on test.
  It corrected seven test decisions and regressed two. On test,
  `Pick Up → Pull Through` dropped from 18 to 14 and the reverse
  dropped from 17 to 16. The `UVA Tie` decisions were preserved.
  The report, crop feature cache and head are in
  `outputs/atlas_dione_tip_head_pick_pull/`. The crops use tool boxes
  as approximate local regions. There are no annotated jaw landmarks.

## ATLAS Dione recording-level rule audit

- The release README describes five task families and provides motion
  cues only through video and tool boxes. The chronology was audited
  using the interval sheets and the release's label encodings.
- In the standalone `Pull Through` / `Pull Off` exercise, ten support,
  four validation and two test recordings had five passes followed
  by one `Pull Off`. Two other support recordings stopped after the
  five passes. The offline rule requires six unmarked intervals,
  at least five raw RGB predictions in the pull family, and that
  the two pull labels lead on the current clip. It favours
  `Pull Through` on positions 1–5 and `Pull Off` on position 6.
- The bonus of 0.02 selected in validation corrected six decisions
  there and one on test. On test, accuracy and Macro-F1 changed
  from 69.71% and 58.91% to 70.19% and 62.08% when the pull rule
  was applied alone. There were two `Pull Off` test examples.
  The rule requires a complete recording with trustworthy segment
  counts and should not be carried over to arbitrary video excerpts.
- A repeated-Tie bonus selected on validation corrected one test
  clip and regressed two. In four of the five changed test decisions
  the previous RGB prediction that triggered the rule was wrong.
  A rule to disfavour Tie as the first clip corrected one validation
  decision and did not intervene on test. These are exploratory
  replays over annotated clip bounds. The ontology is unchanged.
  Results are in `outputs/atlas_dione_other_rules_probe/result.json`.

## ATLAS Dione additional rule ablation

- `atlas_dione compare-sequence-rules` replays the saved full-support
  RGB, verified graph and two-class crop-head baseline. It tests the
  pull protocol, Suture and UVA Tie repetition separately, and a ring
  movement proxy. The ring proxy looks for close box centres and a
  switch in the predominant moving tool. It had no eligible test
  cases at the gate and did not improve either partition.
- At +0.02 in isolation, the pull protocol corrected six validation
  and one test clip with zero regressions. Suture Tie repetition
  corrected one test clip and regressed one. UVA Tie repetition
  regressed one test clip with zero corrections. With the three
  nonzero weights selected on validation, the combined test result
  was 70.19% accuracy and 62.10% Macro-F1. The pull protocol alone
  obtained 70.19% and 62.08% compared with 69.71% and 58.91% for
  the replayed baseline.
- In a separate leave-one-operator-out check of the pull protocol,
  the full-support RGB prototypes were refitted excluding each
  operator in turn. Correct `Pull Off` predictions rose from 9/16
  to 15/16 and correct `Pull Through` predictions from 74/90 to 86/90.
  This confirmation uses the existing cohort and annotated segments.
  The new rules remain in the experimental replay. Results are in
  `outputs/atlas_dione_sequence_ablation/result.json`.

## ATLAS Dione bonus sensitivity

- One-factor sweeps kept the two-class crop head fixed. Validation
  selected +0.02 for the pull protocol, the five existing temporal
  rules and the two-arm motion rule. The grid extended to +0.12.
- On the 208 test clips, raising the pull protocol or motion bonus
  to +0.04 or +0.08 left accuracy and Macro-F1 at 70.19% and 62.08%.
  Raising the existing temporal bonus to either value reduced them
  to 69.71% and 61.90%. Doubling the additional Tie repetition
  bonuses also lowered accuracy and Macro-F1 relative to their
  original values. No experiment weights were changed.
  The report is `outputs/atlas_dione_bonus_sensitivity/result.json`.

## ATLAS Dione supervised 12-action visual head

- `atlas_dione train-action-head` fits linear and one-hidden-layer
  cosine heads to the 485 support embeddings from frozen R(2+1)D.
  It selects training settings on validation RGB Macro-F1. The
  chosen head has 128 hidden units, square-root inverse class
  weighting and 20 epochs. On test it obtained 69.23% accuracy
  and 60.28% Macro-F1.
- A second validation grid selects the mix of normalized head
  scores and prototype scores and the graph weights. The chosen
  mix is 25% head and 75% prototype with bonuses of +0.08 on this
  score scale. With fusion, test accuracy and Macro-F1 were
  74.04% and 72.76% for visual scores, 81.25% and 73.51% with
  verified KG rules, and 81.73% and 76.69% with the additional
  offline pull protocol. The latter scored 74.77% and 67.98% on
  validation. The same 208 test clips and subject split are used.
- The original ten-shot RGB baseline scored 48.41% accuracy and
  45.78% Macro-F1. The improvement to the final score combines
  supervised visual training, fusion and rules. The isolated
  graph and protocol contribution with the same visual scores
  is +7.69 accuracy points and +3.93 Macro-F1 points on test.
  These are offline results over annotated segments from the same
  cohort. Checkpoint, calibration and confusion matrices are in
  `outputs/atlas_dione_supervised_fusion/`.

## ATLAS Dione overlap-free supervised replay

- `atlas_dione replay-without-overlap` reloads the saved head and
  calibration. Test filtering removes both entire clips whenever
  their annotated intervals overlap by more than zero seconds,
  including same-label overlaps. Removed intervals also block
  temporal and protocol evidence. The full replay matches the
  saved confusion matrices before filtering.
- The strict subset contains 109 of 208 test clips, with 11
  represented classes. Both `Pull Off` examples were excluded.
  Accuracy and Macro-F1 over represented classes were 72.48% and
  68.49% for the head, 76.15% and 79.52% for RGB fusion, and
  84.40% and 81.67% for fusion with KnowRob. The best replay
  scores 74.87% Macro-F1 over the fixed 12 classes.
  Results are in `outputs/atlas_dione_fusion_no_overlap/result.json`.

## ATLAS Dione light overlap and Streamlit replay

- The saved fusion model was replayed without retraining. Keeping
  overlaps up to one second retained 187/208 test clips and all 12
  classes. Filtered clips were unavailable to the rules. RGB fusion
  scored 72.73% accuracy and 72.15% Macro-F1. KnowRob reached 81.28%
  and 75.18%, and the Python pull protocol reached 81.82% and 78.36%.
  The full test replay reproduced 74.04% and 72.76% for RGB fusion,
  81.25% and 73.51% for KnowRob, and 81.73% and 76.69% for the protocol.
- Rule scoring and the pull protocol now live in `rule_replay.py`.
  The supervised evaluation no longer imports the experimental
  sequence comparison. Both old and new replays use the same
  protocol ranking code.
- The replay exports predicted actions, scores, timestamps and
  matched-rule evidence without reference labels. The Atlas Dione
  Streamlit page uses these records for questions through the
  shared Ollama interface. The report and timeline are in
  `outputs/atlas_dione_streamlit_replay/`. Live inference on
  uploaded Atlas Dione videos is pending. The Qwen smoke test
  explained the `Pull Off` prediction at 36.97–46.57 s using
  its sixth position in the exercise.

## ATLAS Dione experimental Qwen revision

- `atlas_dione evaluate-llm` compares the original fusion and KG
  decision with Qwen on disagreements. The separately trained
  binary crop head can support an alternative UVA action at a
  local margin of at least 0.25. Existing graph evidence and the
  pull protocol remain available as context. The pull protocol
  blocks revisions of its own decisions. The shared validator
  requires a valid alternative-specific citation.
- Validation contained 214 clips and 32 disagreements. Eight had
  eligible alternative evidence and were reviewed. Qwen accepted
  the local alternative in all eight, matching the deterministic
  local-head comparison. Three changes were corrections and four
  were regressions. Accuracy fell from 74.77% to 74.30% and
  Macro-F1 from 67.98% to 67.68%. Revision remains an ablation and
  was not run on the test split.
- Streamlit displays the experimental validation alongside the
  saved test replay. The verified Ollama report and the timeline
  retaining original and revised choices are in
  `outputs/atlas_dione_reasoner_validation_verified/`.

## ATLAS Dione Qwen test replay

- The validation policy was replayed on the 187 test clips with
  overlaps up to one second. There were 35 disagreements, and Qwen
  changed all 12 with eligible alternative evidence. Six changes
  corrected an error and six introduced one. Accuracy stayed at
  81.82% and Macro-F1 changed from 78.36% to 78.19%.
- The 208-clip replay had 38 disagreements and the same 12 eligible
  requests with identical payloads. It reused their verified Qwen
  responses and recomputed metrics on all clips. Accuracy stayed at
  81.73% and Macro-F1 changed from 76.69% to 76.55%.
- In both replays, the predictions after Qwen matched the diagnostic
  that follows the local head on eligible clips. Results are in
  `outputs/atlas_dione_reasoner_test_light/` and
  `outputs/atlas_dione_reasoner_test_full/`.

## ATLAS Dione rule timing audit

- Ground-truth interval pairs were counted independently of inference.
  For `UVA Pick Up → UVA Pull Through`, the target followed 45/56
  support, 31/37 validation and 36/51 test pairs in the allowed
  interval from −1 s to under 2 s. On test, it followed 19/22
  overlapping pairs, 16/23 with a gap under 1 s, and 1/6 with
  a gap from 1 to under 2 s. The exact threshold is empirical.
- On the 187-clip supervised fusion replay, the five temporal rules
  corrected and regressed respectively 18/5, 2/1, 2/1, 2/0 and
  0/0 decisions in ontology order. The motion rule regressed one
  decision. The pull protocol corrected one. The final confusion
  matrix matches the stored reference.
- A UVA threshold of 0.5 s won the validation sensitivity sweep
  but lowered test accuracy and Macro-F1 to 79.68% and 77.13%.
  The existing 2 s threshold scored 81.82% and 78.36%. Limiting
  the longer rules to 15 s increased validation Macro-F1 and left
  test accuracy and Macro-F1 unchanged. A minimum margin on the previous RGB
  prediction did not improve validation. The audit used no Qwen.
  Results are in `outputs/atlas_dione_rule_timing_audit/result.json`.

## Streamlit automatic video analysis for three datasets

- The upload page selects REASSEMBLE, Baxter or Atlas Dione. It
  detects action intervals automatically from overlapping 3 s
  windows and classifies a short clip as a whole when the windows
  support just one label. Baxter uses its learned visual cues on
  each classified interval.
- Atlas Dione loads the verified fused classifier and applies
  the temporal and movement rules directly to uploaded videos.
  The pull protocol is available in the separate annotated replay.
  Atlas predictions feed the Qwen summary with the selected
  no-revision evaluation policy.
- All three profiles use the local Qwen summary. The prompt receives
  action descriptions and human-readable observations. Times are
  supplied on request. The app hides the score and rule diagnostics
  and retains a downloadable timeline with action names and times.
  Checks on the provided uploads recovered REASSEMBLE `PICK`,
  Baxter `drop`, multiple actions on the Baxter timeline sample,
  and a live Atlas Dione timeline.
- Atlas Dione is selectable in the upload page. The earlier Streamlit
  replay page was removed from navigation. The annotated replay
  remains available through its CLI and saved results.
- The upload chat pairs each action description with its exact label.
  The label is also available in the fallback and downloadable timeline.
  The Baxter timeline sample returned `pick` and `drop` in order with
  the live Qwen model.
