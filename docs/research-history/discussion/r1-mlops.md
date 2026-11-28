# r1 - MLOps / ML platform: integrating few-shot + continual learning into ActiveLabel

Scope: issue #729. Read-only reading of `src/activelabel` at commit 10a35dff. Convention: **[Fato-repo]** = read in the code (path:line); **[Estimativa]** = my estimate, not measured; **[Verificar]** = depends on an upstream release or licence text I did not read here. Nothing was installed, downloaded or run.

## 0. Findings about the repo that shape the design

1. **Two environments.** The app is light (NumPy, scikit-learn, Pillow, OpenCV; `pyproject.toml` dependencies). PyTorch, timm, transformers live in a separate on-demand "training environment" (`training/environment.py`, `TrainingEnvironment.ensure` ~l.592, `PINNED_VERSIONS` l.~41: torch 2.14.1, torchvision 0.29.1, timm 1.0.31, transformers 5.23.0, ultralytics 8.4.218). Heavy models run as **worker scripts** (`training/workers/*.py`) started by `TrainingRunner.run_worker` (`training/runner.py` ~l.1100); events are JSON lines on stdout. Workers are omitted from coverage (`pyproject.toml` `[tool.coverage.run] omit`) and tested only in the CI job "training workers (torch CPU)" (`.github/workflows/ci.yml` l.134). Consequence: "install extras" for this feature are **package sets of the training environment** (like `_TIMM = ("torch","torchvision","timm")`, `catalog.py` l.418), not new `pip install activelabel[...]` extras. The only real extra today is `fiftyone`.
2. **Embeddings exist but are weak and single-slot.** `training/workers/embed.py` (190 lines) embeds with `mobilenet_v3_small` or `resnet18` (`BACKBONES`, `DEFAULT_BACKBONE`), 224x224 stretched, L2-normalised, writes `vectors.npy` + `ids.json`. `curation/similarity_job.py` hard-codes `BACKBONE = "mobilenet_v3_small"` (l.~34) and saves one file `<project>/similarity.npz` via `SimilarityStore.save_vectors/load_vectors` (`curation/similarity.py` ~l.230-255): ids, float32 vectors, backbone name. `curation/uniqueness.py` `scores()` reads them (cosine, 3-NN weighted). Image id = content hash (`docs/DESIGN.md` data-on-disk), so a cache keyed by id never goes stale on pixels.
3. **No similarity search / k-NN / classifier on embeddings exists** (only `uniqueness.scores`, `similarity.cluster/find_groups/typical_images`, and a FiftyOne brain visualization `similarity_fiftyone.py` l.48 `fob.compute_visualization`). Not found: prototype memory, logistic head, label propagation.
4. **No active-learning loop exists in `src`.** `grep` finds only ingredients: uniqueness (`curation/uniqueness*.py`), mistakenness + hardness from a saved model's logits (`curation/mistakenness_job.py`; `predict.py` `spec["logits"]` l.553), clustering (`curation/clustering_job.py`), the pre-annotate -> review -> accept loop (`preannotate.py`, `docs/PREANNOTATE.md`), tasks (`tasks_store.TaskStore.create/append`). No acquisition function, no "round" concept, no ranking endpoint. Issue #631 only evaluates FiftyOne community plugins (priority 3, needs TI approval).
5. **Pre-annotation is model-card driven.** `ModelStore` (`training/models.py`) holds `models/m<N>/model.json`; `save_run` (l.114) and `add_public` (l.230, `source: "public"`) create cards; `TrainingRunner.predictor` (`runner.py` ~l.1526) resolves card -> trained model or public model and raises for unknown kinds; `_preannotate` (l.1429) runs `predict.py` in the training env and calls `preannotate.apply_predictions` (`preannotate.py` l.329), which **never overwrites human labels** and requires `Label.score` (predictions with a score never enter a dataset version). Supported kinds: `preannotate.KINDS` = classification, detection, keypoints, instance, semantic; YOLO refused (l.~1545). Options schema is data (`preannotate_options.py`).
6. **Queue.** `scheduler.py`: lanes `light`, `cpu`, `cuda:N`/`mps`; `Limits` 1/1/1 (`ACTIVELABEL_QUEUE_CPU/GPU`); FIFO strict; state in `queue.json`. Tools plug in through `TrainingRunner.enqueue_tool(project_id, kind, function, params, device, on_cancel)` (`runner.py` l.1035), `tool_job`, `cancel_tool`, `run_worker`. Pattern to copy: `curation/similarity_job.py` (device lane + worker) and `curation/uniqueness_job.py` (`device=CPU`, in-app NumPy). Restart policy: these tool jobs are **not re-queued**; a left-over becomes `interrupted` (`state()` functions). `RUNNER_KINDS = ("training","preannotate","export")` (`runner.py` l.92); `web/features_api.py` `ENVIRONMENT_KINDS` adds `similarity`.
7. **Downloads are temporary by policy (#643).** `runner.download_env` (l.211) points `TORCH_HOME`, `HF_HOME`, `XDG_CACHE_HOME` into the job tmp folder, removed at the end (`training/downloads.py`, `docs/TRAINING.md` l.26-36: "every run ... downloads its pretrained weights again"). Fine for 20-350 MB; **not workable for SAM 3 (~GB) and wasteful for frequent incremental embedding**. This is a policy decision to take (section 5).
8. **Licence gate exists.** `training/licences.py`: `LICENCES` (only `ultralytics`/AGPL), `LicenceStore.require/accept`, `licence_of_model`, `ensure()` calls `LicenceStore.require(licences_of_packages(...))` (`environment.py` l.609); API `GET /training/licences`, `POST /training/licences/{id}/accept` (`web/training_api.py` l.361/374). Reusable for DINOv3 / SAM licences if generalised from "package" to "weights".
9. **Secrets.** Credentials of annotation tools use the OS keyring (`annotate/credentials.py`, `pyproject.toml` `keyring`). No Hugging Face token handling exists (`grep HF_TOKEN` finds only `HF_HUB_DISABLE_TELEMETRY` in `workers/hf_models.py` l.33). SAM 3 / DINOv3 are gated on the Hub -> a token is needed and must follow the same keyring rule (never in files/logs; pass to the worker process env only).
10. **Fixed validation set exists.** Frozen dataset versions `datasets/v<N>.json` (train/val/test, `datasets.py` `plan_split`, `fingerprint` l.687, `DatasetStore`); runs and model cards record `dataset` and `dataset_fingerprint` (`models.py` save_run card). Classification worker already computes accuracy, macro-F1, confusion matrix (`workers/classification.py` `macro_f1` l.208, `evaluate` l.231); `METRICS` per kind in `catalog.py` l.22 (macro_f1, map50_95, miou). Model comparison UI: `cv/compare.js`, `cv/models.js`. **Gap:** no automatic "promote only if not worse" gate; `set_current` is manual (`models.py` l.387).
11. Conventions confirmed by `tests/rules/`: `test_layout.py` (every `src` module has `tests/activelabel/<same path>/test_<name>.py`, BASELINE empty), `test_no_nested.py`, `test_imports.py` (PLC0415 imports at top), `test_js_modules.py`; ruff D/ANN/DOC (Google Args/Returns); i18n `i18n/en.json` + `pt.json` with `tests/activelabel/i18n/test_keys_used.py`, `test_error_texts.py`; `web/errors.py` code->text mapping; FastAPI routers registered in `web/app.py` l.126-143.

## 1. What to reuse and what is missing

| Need | Reuse | Missing |
| --- | --- | --- |
| Embedding extraction | `workers/embed.py` skeleton (spec in, `vectors.npy`/`ids.json` + JSON events), `similarity_job` job pattern (`enqueue_tool`, `run_worker`, `_Events`) | Foundation backbones (DINOv2/SigLIP), keyed cache per backbone, **incremental** embedding (only new ids), crops/regions and patch tokens modes, preprocessing policy (aspect ratio, 224 vs 448) |
| Storage of vectors | `SimilarityStore` format (ids + float32 + backbone) | per-backbone files `embeddings/<backbone>.npz`; append; migration so similarity/uniqueness read from the new store |
| k-NN / prototypes / logreg | scikit-learn + NumPy already in the app; `uniqueness.scores` cosine block pattern (chunks, `check` callback for cancel) | everything (support set, fit, predict with calibrated score, open-set "unknown" threshold) |
| Model registry / versions | `ModelStore` cards, `current.json`, counter, `add_public` as the template for a card without training | `source: "memory"` card + `add_memory`; `predictor()` branch; kind "classification" first |
| Pre-annotation write path | `preannotate.apply_predictions`, `PreannotationStore`, review/accept flow, `Label.score` rule | A prediction path that does not start `predict.py` (in-app) and one for exemplar prompts (new worker) |
| Active learning | uniqueness, hardness (logits), clustering, tasks (`TaskStore.create`) | acquisition functions + batch selection + "round" record + endpoint + UI |
| Regression gate | frozen splits + fingerprint, worker metrics, compare UI | candidate-vs-current evaluation on fixed val, thresholds, auto-promote policy, metrics for AUROC/PRO |
| Licence / token | `LicenceStore`, keyring | weights licences (DINOv3, SAM), HF token via keyring, persistent weights cache |

## 2. Proposed modules and files (exact paths)

New package `src/activelabel/fewshot/` (tests mirror in `tests/activelabel/fewshot/`). All functions top-level, no nested `def`, imports at top, Google docstrings with Args/Returns/Raises, user-visible strings only through i18n codes.

| Path | Role | Runs in |
| --- | --- | --- |
| `fewshot/__init__.py` | docstring only | - |
| `fewshot/backbones.py` | data catalogue like `public_models.py`: `Backbone(id, label, source, dims, size_mb, licence, needs_token, input)`; entries `dinov2_vits14`, `dinov2_vitb14`, `dinov2_vitl14`, later `dinov3_*`, `siglip2_*` | app |
| `fewshot/embeddings.py` | `EmbeddingStore(project_dir, backbone)`: `load()`, `missing(active_ids)`, `append(ids, vectors)`, `matrix(ids)`, `clear()`; file `<project>/embeddings/<backbone>.npz` (+ `.json` with backbone version, size, preprocessing hash); `RLock` like `similarity._lock` | app |
| `fewshot/embedding_job.py` | `start/state/cancel/run`, kind `embedding`, copy of `similarity_job` flow but only for `missing` ids; lane = chosen device | worker via `run_worker`, device lane |
| `fewshot/memory.py` | `SupportSet` (image id -> class from **human** labels only: `preannotate.annotated_ids`, `image_state == "human"`), heads `prototype`, `knn`, `logreg` (sklearn, `class_weight="balanced"`), `predict(vectors) -> (label, score, margin)`, open-set threshold, `to_files/from_files` (NumPy arrays, no pickle) | app, NumPy/sklearn only |
| `fewshot/memory_job.py` | kind `memory`: fit + (optional) predict + evaluate; device `light` or `cpu` (see 3) | app |
| `fewshot/memory_models.py` | `ModelStore.add_memory` helper or functions that write the card/`memory.npz`; keeps `training/models.py` untouched except one branch | app |
| `fewshot/sampling.py` | `margin`, `entropy`, `least_confidence`, `kcenter_greedy` (diversity), `rank(project, strategy, n, exclude)`; combine with `uniqueness` scores and `mistakenness` hardness already on disk | app |
| `fewshot/gate.py` | `evaluate(candidate, current, dataset_version) -> Verdict`; thresholds; writes `gate` into the card | app |
| `fewshot/exemplars.py` | build the spec from human boxes/masks (crop list, class -> exemplar boxes), apply results via `apply_predictions` | app |
| `fewshot/anomaly.py` | PatchCore-like memory bank on DINOv2 patch tokens (own code, see 6) - app part: store, thresholds, metrics (AUROC, PRO) | app |
| `training/workers/exemplars.py` | SAM 3 (transformers) / OWLv2 image-guided inference, JSON events like `predict.py` | worker, GPU |
| `training/workers/anomaly.py` | build bank + score images with patch tokens | worker, CPU/GPU |
| `training/workers/embed.py` (edit) | add `BACKBONES` entries via timm (`vit_small_patch14_dinov2.lvd142m`, `vit_base_patch14_dinov2.lvd142m`), `mode: global|patches|crops`, resize policy param; keep mobilenet default for the map | worker |
| `web/fewshot_api.py` | router, registered in `web/app.py` next to `similarity_api` (~l.137) | app |
| `web/static/js/cv/memory.js`, `cv/active.js` | panels (see 4); tests `tests/js/cv/memory.test.mjs` | browser |
| `i18n/en.json`, `i18n/pt.json` | keys `fewshot.*`, `error.*` for new codes | - |
| `docs/FEWSHOT.md` (+ edits in `DESIGN.md` data-on-disk/API/queue, `TRAINING.md` downloads, `PREANNOTATE.md`, `CHANGELOG.md`) | user and design docs | - |

Edits to existing code (small): `similarity_job.py` (backbone parameter, read/write through `EmbeddingStore`), `training/runner.py` (`RUNNER_KINDS` or tool-kind list), `web/features_api.py` `ENVIRONMENT_KINDS`, `training/models.py` (`source: "memory"` handling in `list/get`), `runner.predictor` (memory branch -> not via `predict.py`), `training/licences.py` (weights licences), `training/environment.py` `PINNED_VERSIONS` only if a new package is added.

## 3. Job types and lanes

| Job `kind` | Work | Lane | Weight | Notes |
| --- | --- | --- | --- | --- |
| `embedding` | embed new/changed images with a foundation backbone | chosen device (`auto` -> GPU else `cpu`), via `enqueue_tool(device=...)` | heavy | same two-device lanes as `similarity`; one at a time per device |
| `memory` | fit head, predict on unlabeled, evaluate on val | `light` (NumPy, seconds) | light | Risk: `light` lane is shared with import/sync (limit 1); acceptable because < 10 s. Alternative: `cpu` lane, but then it waits behind a CPU training run of hours |
| `exemplars` (SAM 3 / OWLv2) | pre-annotate with visual prompts | GPU lane (`cuda:N`); CPU allowed only for OWLv2 with a warning | heavy | goes through `_preannotate`-like flow; writes with `apply_predictions` |
| `anomaly` | build bank from "normal" images; score | device lane | heavy | CPU OK up to few hundred images |
| `active_round` | rank candidates, create a task | `light` | light | |
| `gate` | evaluate candidate vs current | `light` (memory) or device lane (fine-tuned model, reuses `predict.py` batch) | light/heavy | |
| fine-tune with replay | existing `training` kind | device lane | heavy | unchanged |

All new tool jobs follow the existing restart rule (not re-queued; shown `interrupted`).

## 4. Data stored where (all under `<workspace>/projects/<id>/`, all with `format_version` via `storage.write_json`)

```
embeddings/<backbone>.npz     ids (content hash), vectors float32 L2-normalised  (cache, rebuildable)
embeddings/<backbone>.json    {backbone, weights_revision, preprocessing, dims, count, created}
embeddings/<backbone>-patches/<id>.npy   optional, only for anomaly (float16) - cache, size warning
memory/state.json             {backbone, head, support: {id: class}, classes, thresholds, last_fit, dataset}
memory/support.npz            optional frozen copy of ids/classes used in the last fit
active.json                   rounds: [{n, strategy, ids, task_id, created, labelled_after}]
models/m<N>/model.json        card, source "memory": {backbone, head, support_count, dataset, dataset_fingerprint, metric, value, gate:{...}}
models/m<N>/memory.npz        prototypes / W,b / support ids+vectors needed to predict (a snapshot; kB-MB)
anomaly/<name>/bank.npz       memory bank (patch vectors, coreset), thresholds, normal image ids
preannotations.json           (existing) runs; model = m<N> works unchanged
```
Rules: embeddings are a **cache** (deletable, rebuilt); the support set is **derived** from `annotations.json` (human labels only), so there is no second source of truth; model snapshots are immutable and versioned by the existing counter. Metadata about image ids/class names is project data; there is no personal-data field here, but images may contain people: the usual project rules apply (no new data leaves the machine; SAM/DINOv3 downloads are weights only).

## 5. Weights, disk, downloads, extras (sizes are estimates unless marked)

| Component | Training-env packages | Weights (download) | Licence | Notes |
| --- | --- | --- | --- | --- |
| DINOv2 ViT-S/14 | torch, torchvision, timm, pillow, numpy (already pinned) | ~90 MB [Estimativa from 22 M params fp32] | Apache-2.0 (per research report) | phase 1 default |
| DINOv2 ViT-B/14 | same | ~350 MB | Apache-2.0 | quality/speed trade-off |
| DINOv2 ViT-L/14 | same | ~1.2 GB | Apache-2.0 | GPU recommended |
| SigLIP2 (HF) | + transformers (pinned) | ~0.4-1.5 GB (checkpoint includes text tower) [Estimativa] | check card [Verificar] | later; image-only use |
| DINOv3 | + transformers or timm [Verificar] | ~90 MB-1.2 GB | Meta DINOv3 licence, gated | needs licence acceptance + HF token; not phase 1 |
| SAM 3 | + transformers (`Sam3*` support in pinned 5.23.0 [Verificar]) | ~3-3.5 GB fp32, ~1.8 GB fp16 [Estimativa from ~0.9 B params] | SAM License, gated | persistent cache + token + licence gate required |
| OWLv2 base | + transformers | ~0.6 GB [Estimativa] | Apache-2.0 | fallback, CPU possible but slow |
| Anomaly (own PatchCore/AnomalyDINO) | torch only | reuses DINOv2 | - | no new package |
| Anomalib (if chosen instead) | + anomalib, lightning, torchmetrics, kornia, open-clip... | extra ~0.5-1 GB env [Estimativa] | Apache-2.0 | not recommended (section 6) |

Environment disk: the existing env is already several GB with torch; transformers adds ~0.1-0.2 GB; nothing else for phase 1-2.

Decision needed (policy #643): add `<workspace>/training/cache/models/` as an **opt-in persistent cache** for foundation weights (explicit consent in UI, size shown, one-click delete, listed in `/features` next to the training env size, `features_api.folder_size`). Without it: phase 1 can live with a re-download per `embedding` job (ViT-S 90 MB), but SAM 3 cannot.

HF token: store in keyring under a new service name (same module as `annotate/credentials.py` conventions); pass as `HF_TOKEN` to the worker process only; never in `spec.json`, logs, `run.json`; mask in errors. Licence acceptance for gated weights through `LicenceStore` (extend `Licence` with `weights` id).

## 6. Component notes

(a) **Embeddings + memory (CPU after extraction).** Prototype (class mean, cosine) = zero training, works from 1 example/class; k-NN (k=5, distance-weighted) good with more diverse data; logistic regression (L2, balanced) best with >= ~10-20/class [Estimativa]. Score = softmax/probability; "unknown" when top score < threshold or margin < m (reuse `preannotate_options` ideas `confidence`, `margin`; predict.py already has `margin` semantics l.~85). Calibrate threshold on the fixed val split. Region-level (detection/segmentation) memory = embeddings of crops from human boxes/masks: **phase 3**, needs the `crops` mode of the worker.
(b) **SAM 3 exemplars.** New worker `training/workers/exemplars.py`; spec: images, per-class exemplar boxes (from human labels, positive and optional negative), score threshold, `mask` yes/no; output events identical to `predict.py` `prediction` (labels with polygons/bbox + score), so `_PredictionEvents` / `mask_labels` / `apply_predictions` are reused. OWLv2 `image_guided_detection` as fallback (boxes only). Kinds: detection, instance. Semantic: not in phase 2.
(c) **Anomaly.** Recommend **own ~150-line AnomalyDINO/PatchCore** on DINOv2 patch tokens (bank of normal patches, optional random/greedy coreset above ~100k patches, cosine kNN with `torch.cdist`, image score = max or top-1% of patch scores, patch heat map -> polygon via existing `preannotate.mask_polygons`) instead of Anomalib: avoids pulling lightning/torchmetrics/kornia into a pinned env and keeps CI small. Metrics AUROC (image) and PRO (pixel) need masks on val: implement in `fewshot/anomaly.py` (NumPy). Output is "anomalous region", a class label is a separate step (prototype on the region crop).
(d) **Fine-tuning with replay.** Existing: training runs consume frozen dataset versions that already include all human labels (replay "for free"); the missing pieces are a trigger ("N new reviewed labels since last model", shown as a suggestion, not automatic) and the gate. Keep manual start in phase 1-3; an "auto-suggest" banner only.

## 7. API (all under `/api`, router `web/fewshot_api.py`; errors with codes registered in `web/errors.py` + both i18n files)

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/fewshot/backbones` | catalogue (id, size_mb, licence, needs_token, installed/cached) |
| GET | `/projects/{id}/fewshot/requirements` | like `similarity_requirements` (packages missing, devices, images) |
| POST/GET/cancel | `/projects/{id}/fewshot/embeddings` | start (device, backbone), state (done/total, `missing` count), cancel |
| GET | `/projects/{id}/fewshot/memory` | support counts per class, head, last fit, metrics |
| POST | `/projects/{id}/fewshot/memory/fit` | fit head (+ evaluate on val of a dataset version) |
| POST | `/projects/{id}/fewshot/memory/snapshot` | freeze as `m<N>` (source `memory`); gate verdict in the response |
| POST | `/projects/{id}/fewshot/active/rank` | `{strategy, n, task?}` -> ranked ids; optional create a task via `TaskStore.create` |
| GET | `/projects/{id}/fewshot/active` | rounds history and metric after each round |
| POST | `/projects/{id}/fewshot/exemplars/preannotate` | start SAM 3/OWLv2 run (reuses `PreannotationStore` run record, `kind: exemplars`) |
| POST | `/projects/{id}/fewshot/anomaly` (+ GET, cancel) | build bank / score |
| POST | `/projects/{id}/models/{n}/gate` | run the regression gate for any model vs `current` |
| GET/PUT/DELETE | `/fewshot/token`, `/fewshot/cache` | HF token status (never the value), persistent weights cache size/delete |

Memory-model pre-annotation reuses `POST /projects/{id}/preannotations` (`web/preannotate_api.py` l.104) once `info["supported"]` is true for `source: "memory"` cards.

UI (ES modules, layout wide as per product preference): `cv/memory.js` panel in **Models** (support counts per class, "Update memory", snapshot + gate result), a "Few-shot" model option in **Pre-annotate** (existing model picker `cv/model_picker.js`), "Suggest next images" in **Curation** (reuses grid, `cv/grid.js`), progress in the queue (`cv/queue.js` already lists any `kind`).

## 8. Time estimates (all [Estimativa], untested here; depend on CPU/GPU, image size, disk)

Model start-up (import torch, load weights) adds ~10-30 s per job on any device because every job is a new process; a first run adds the download.

| Step | 50 images | 500 images | 5000 images |
| --- | --- | --- | --- |
| Embed, DINOv2-S/14, CPU (8 cores) | ~5-10 s | ~0.5-1 min | ~5-10 min |
| Embed, DINOv2-B/14, CPU | ~10-25 s | ~1.5-4 min | ~15-40 min |
| Embed, DINOv2-B/14, GPU (mid-range) | ~2-5 s (+start-up) | ~10-30 s | ~1.5-4 min (JPEG decode in the single-process loop is the limit: embed.py reads images serially) |
| Fit prototype/k-NN/logreg + predict (NumPy, CPU) | < 1 s | < 3 s | ~5-30 s |
| Active-learning ranking (margin/entropy) | < 1 s | < 1 s | ~1-5 s; k-center greedy on 5000 x 384 ~ 5-20 s |
| SAM 3 exemplars, GPU 16 GB class | ~0.5-1.5 min | ~5-15 min | ~1-2.5 h |
| SAM 3 on CPU | not usable (hours for 500) | - | - |
| OWLv2 image-guided, GPU / CPU | ~0.5 min / ~5-10 min | ~3 min / ~1-1.5 h | ~25 min / ~10 h |
| Anomaly bank + scoring (448 px, ViT-S, CPU) | ~1-2 min | ~10-25 min | ~1.5-4 h (GPU: ~5-15 min) |
| Fine-tune with replay (timm, existing) | per existing training docs | | |

Re-embedding is incremental: only `missing` ids are computed, so adding 20 images to a 5000-image project costs one job start-up + seconds.

## 9. Versioning and regression gate

- **Frozen reference:** a dataset version `v<N>` (the existing frozen split with a `fingerprint`) is marked "reference" in `memory/state.json`/`models` card (`gate.reference`). Val (and test) images never enter the support set of the evaluated snapshot: `SupportSet` for evaluation = **train split ∩ human labels** of that version; for production use, the "Update memory" support set may include val images only after a *new* version is frozen (so the reference never silently changes; a new reference resets baselines and the UI shows "not comparable").
- **Metrics by kind** (existing `METRICS`, `catalog.py` l.22): classification macro-F1 (+ per-class recall to catch a vanished class); detection mAP@[.5:.95] and mAP50; instance mask mAP; semantic mIoU; anomaly image AUROC + PRO (+ pixel AUROC). Compute in-app for memory heads (sklearn `f1_score(average="macro")`; unit test asserts equality with `workers/classification.py:macro_f1` on a fixture); for trained models reuse worker evaluation (`predict.py` on val) or the run's `results.json`.
- **Gate rule (proposal):** candidate may become `current` only if (primary metric >= current - tolerance, default 0.01 absolute) **and** no class loses more than 0.05 recall/F1 **and** (for memory heads) coverage (share not "unknown") does not drop > 0.10. Result stored in `model.json` (`gate: {reference, metric, current, candidate, passed, per_class_delta, created}`). The user can override with an explicit confirmation (recorded). No automatic promotion in phase 1; promotion stays `ModelStore.set_current` behind a confirmation.
- **Small-sample honesty:** with a few dozen val images the metric has wide uncertainty; show n and a bootstrap interval (NumPy, 1000 resamples) next to every number and mark gate verdicts "inconclusive" when the interval overlaps the tolerance. Outputs are suggestions that a person reviews (no automatic labels are ever treated as ground truth: existing `score` rule).
- Snapshots are immutable (`m<N>`, counter never reused); the working memory is mutable but every prediction run records the snapshot it used (`PreannotationStore.create(model=...)`), so results are reproducible.

## 10. Tests strategy (no downloads in CI, coverage > 80%)

- Pure-app modules (`fewshot/embeddings, memory, sampling, gate, exemplars, anomaly` store/metrics) are NumPy/sklearn: tested with synthetic Gaussian-cluster vectors, fully in the main CI job (counts toward the 80% gate in `[tool.coverage.report] fail_under = 80`).
- Jobs: use `tests/helpers/training_fakes.py` (`FakeEnvironment.ensure/python/installed`) and a fake worker script like the existing similarity-job tests (`tests/activelabel/curation/test_similarity_job.py`) that writes `vectors.npy`/`ids.json` and emits events; assert queue lane/kind, cancel, interrupted-on-restart, incremental `missing` behaviour.
- Workers (`embed.py` edits, `exemplars.py`, `anomaly.py`): excluded from coverage (existing omit) but tested in the "training workers (torch CPU)" CI job with **tiny randomly-initialised fake backbones** (monkeypatch `build_backbone`, as `test_embed.py` does with `LazyLinear`); SAM 3/OWLv2: fake processor/model classes that return canned boxes/masks; a test that no network call is attempted (set `HF_HUB_OFFLINE=1` and fail on `urllib` usage); keep pure functions (crop building, NMS, mask->label, score aggregation, coreset) separate so most logic is covered by CPU-only tests.
- Real-model smoke tests: marked `@pytest.mark.integration` or a new marker `models_live` (like `cvat_live`) in a manual/nightly workflow only.
- API: `tests/activelabel/web/test_fewshot_api.py` with `AppState` + fake runner (pattern of `test_similarity_api.py`, `test_preannotate_api.py`); error codes added to `test_error_codes.py`/`test_error_texts.py`; JS tests in `tests/js/cv/`; i18n key parity tests unchanged.
- Rules tests keep passing: mirror files (`tests/rules/test_layout.py`), no nested defs, imports at top, docstrings with Args/Returns, pt/en pure (language-switch test), contrast/visual tests for new panels.
- Data-safety tests: memory/active/exemplar jobs never overwrite human labels (`apply_predictions` invariants), cancelling leaves previous memory intact, damaged `memory/state.json` handled via `DamagedFile` (`storage.py`).
- Migrations: new files are additive (format_version); no `migrations.py` step needed; add a `tests/rules/test_legacy_workspace.py` case that an old workspace without `embeddings/` works.

## 11. Phased plan

| Phase | Scope | Effort | Delivers | Main risks |
| --- | --- | --- | --- | --- |
| **1 (smallest useful slice)** | DINOv2-S/B backbone in `embed.py` (+ `backbones.py`, `embeddings.py`, `embedding_job.py`), per-backbone cache; `memory.py` (prototype + k-NN + logreg) for **image classification only**; `memory_job.py`; "Few-shot (memory)" card source and pre-annotation through the existing Pre-annotate screen; API + minimal UI; docs; tests. **No** SAM, no anomaly, no auto-promotion, per-job temporary download kept. | **M** (about 2-3 weeks one dev) | Label a few dozen images, get pre-annotations on the rest in seconds, memory grows each review; embeddings reusable by similarity/uniqueness | embedding quality on the user's domain unknown (validate before promising); `light` lane contention; first-job download time; id/cache invalidation when images change (content hash makes it safe) |
| 2 | Gate (`gate.py`) + reference dataset version + bootstrap intervals; compare UI; active-learning ranking (`sampling.py`) + task creation + rounds log; similarity map/uniqueness switched to the foundation embeddings (optional) | **M** | Safe iteration loop; measured improvement per round | Few val samples -> noisy decisions; AL strategy choice (provide 2-3 strategies, default margin + diversity) |
| 3 | SAM 3 / OWLv2 exemplars worker for detection/instance; persistent weights cache; HF token via keyring; licence gate; region memory (crops) | **L** | Detection + segmentation pre-annotation from a few examples | Gated weights/licence acceptance, ~GB downloads, GPU requirement, `transformers` support of SAM 3 in the pinned version [Verificar], exemplar-crop sensitivity, mask->polygon quality |
| 4 | Anomaly (own PatchCore/AnomalyDINO), AUROC/PRO metrics, class-of-defect via region prototypes | **M-L** | Defects from "normal" images only | Needs well-curated normal set; thresholds per domain; patch cache disk size; PRO needs pixel masks |
| 5 | "Retrain suggestion" (N new reviewed labels), fine-tune with replay recipe presets, gate applied to trained models, optional DINOv3/SigLIP2 | **S-M** | Closes the continual loop | licences (DINOv3), more metrics plumbing |

## 12. Decisions needed from the product owner / TI / AI committee

1. Persistent weights cache (changes #643 "downloads are temporary").
2. HF token storage and use of gated weights (SAM 3, DINOv3): needs TI/Comitê de IA approval per the org rules; licence texts (Meta SAM License, DINOv3) to be read by a human; research use is non-commercial here but the licence terms still apply.
3. Default backbone (recommend DINOv2 ViT-S/14 for speed, B/14 as the quality option) and whether similarity/uniqueness move to it.
4. Whether the gate may auto-promote (recommend never in phases 1-3).
5. Package choice: own anomaly code vs Anomalib (recommend own).

## 13. Honest limits

- Numbers in section 8 are order-of-magnitude estimates; first real measurement should be a phase-1 benchmark on 3 project sizes before any promise in the UI (the UI should show measured progress/ETA from the queue: `scheduler.remaining_seconds`, not hard-coded times).
- Few-shot quality on "abstract" or out-of-domain concepts is unproven per the research report (CD-FSOD numbers); the product must show the validation metric with its uncertainty and never present pre-annotations as ground truth.
- Anything marked [Verificar] (SAM 3 support in the pinned `transformers`, licence texts, checkpoint sizes) needs checking against the upstream sources before implementation.
- Content generated with AI support; review by a qualified person is required before using it in an official document or decision.
