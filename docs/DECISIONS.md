# Decision log

Owner decisions and the architecture decisions D1 to D12, with a short rationale. Details live in
[ARCHITECTURE.md](ARCHITECTURE.md), [UX.md](UX.md) and [ROADMAP.md](ROADMAP.md).

## Owner decisions (2026-11-28)

| Topic | Decision | Rationale |
|---|---|---|
| Name | **Continuous Learning**; repository `karemdm/continuous-learning` (public, checked on 2026-11-28; the owner may change the visibility); package `continuous_learning`; CLI `continuous-learning` (alias `cl`); env `CONTINUOUS_LEARNING_*`; port 8095; workspace `~/.continuous-learning` | Descriptive, one name everywhere |
| Hardware | Must run on any machine: **GPU first** (CUDA; MPS where available), **CPU also supported**. Device `auto` = cuda > mps > cpu, chosen per job and recorded in the job and model card, never in the project config | Best speed where a GPU exists, no hard requirement; the reference development laptop is CPU-only (12 threads, 16 GB) so CPU must be usable |
| Device-aware defaults | Backbone ViT-B/14 on GPU, ViT-S/14 on CPU; SAM 2.1 small on GPU, tiny on CPU; fine-tuning offered on GPU, on CPU only with a warning | Defaults scale with the hardware |
| CI | CPU-only with fake backbones; real-model tests marked and opt-in | Fast, reproducible, no downloads |
| Independence | The project stands alone: no bridge or interop goal with any other application. Standard import/export formats (folders, CSV, COCO, YOLO, mask PNG, ONNX) are general features | Keeps scope small |
| Documentation hygiene | No notes about how the documents were produced anywhere (README, docs, issues, PRs, commits); no tool attribution in commits or PRs | Owner rule |
| Object types | All abstract object types, comprehensively, one at a time: start with image classification and expand release by release | Complete deliveries, small risk |
| Batch accept | Suggestions accepted in batch do **not** become training examples by default (opt-in to include); suggestions accepted one by one **do** count (they were reviewed) | Avoids the model reinforcing its own guesses while rewarding real review |
| Research and licences | Research, non-commercial use; research-only licences are acceptable but each is recorded in the model card | See RESEARCH.md section 8 |
| LLM and VLM | Out for now | Weak for abstract concepts; scope |
| Versioning | Releases vary mostly in the **third number**. A minor `v0.N` is a theme; every completed user-visible operation inside it ships as its own patch release (`v0.N.0`, `v0.N.1`, ...); pure infrastructure PRs get no release and ship with the next operation; the minor bumps only when a new theme starts | Frequent, small, usable deliveries |
| Language | Docs in English plus a pt-BR user guide; UI pt/en pure, technical terms kept in English in pt | Audience |

## Architecture decisions

| ID | Decision | Rationale |
|---|---|---|
| D1 | **Ridge head is recomputed from scratch on each update** (float64, Cholesky, centred features, bias term, no `XᵀX` downdates); dual form when n < M | With small n a refit costs milliseconds; subtraction accumulates error, class weights change globally, incremental sums break. Revisit only if `bench` shows it slow |
| D2 | Random projection size **M starts at 1000**, fixed after the `bench` command measures it | The paper's 10k costs seconds per inversion and does not help with small n; Cholesky is O(M^3) |
| D3 | **Primary metric per task**: classification macro-F1; detection mAP50 (mAP50-95 informative); instance mask mAP50; semantic mIoU; anomaly image AUROC (AUPRO informative) | One metric decided before seeing data; McNemar only confirms |
| D4 | **Check set**: random, stratified by class and by group, about 20% with a per-task floor, labelled blind, never used to tune lambda, head, threshold or the "risk" slider (cross-validation on the support). Below the floor: "Not enough data". Paired bootstrap by group, exact McNemar for classification, seed from project id + version | Selection by centroids or by active learning is not an i.i.d. sample; anchoring on suggestions biases labels; bootstrap by group stops near-duplicates from narrowing intervals |
| D5 | **Provenance**: `human`, `corrected`, `confirmed` (accepted one by one), `accepted_batch`, `model` (suggestion), `rejected`. Support = human + corrected + confirmed; `accepted_batch` only on opt-in | Three earlier rules disagreed; this one is explicit and testable |
| D6 | **Uncertainty wording**: "Likely / Provável", "Uncertain / Incerta", "Don't know / Não sei", plus "Not enough data / Dados insuficientes". No percentages for tiny n; intervals always with n | "Confident" suggests a calibrated probability; k-NN and margin are not |
| D7 | **Milestones** (themes; each operation inside ships as a patch release `v0.N.x`) v0.1 Label, v0.2 Learn and suggest, v0.3 Review, v0.4 Evolve, v0.5 boxes/masks, v0.6 regions, v0.7 defects, v0.8 objects, v0.9 fine-tuning + ONNX; DINOv3 and SAM 3 later behind a gate | Each release is complete and user-visible; the labelling app validates alone in CI without torch |
| D8 | **Tiling** off until v0.6; the cache layout is keyed so tiles can be added later as `(image, tile)` rows | Five views cost 5x and turn labels into multiple-instance; keep the door open without a migration |
| D9 | **FakeBackbone lives in `tests/`**, goes through the same preprocessing, plus contract tests shared by real and fake | A fake in `src` could leak to users and produce meaningless results |
| D10 | **Near-duplicate groups**: automatic by embedding from v0.4; before that, group = import folder | Manual groups are never filled in; leakage inflates metrics |
| D11 | **Decode mode and preprocessing are part of the embedding fingerprint** | `Image.draft()`, resample, EXIF, colour profile and Pillow version change pixels |
| D12 | **New class** allowed at any time; the verdict compares only classes known to both versions and reports the new class separately | Otherwise every new class would make versions incomparable |

## Other standing decisions

| Topic | Decision | Rationale |
|---|---|---|
| Stack | FastAPI + Jinja + ES modules without a build step, JSON workspace with `format_version`, keyring, local-only guard | Small, inspectable, no build chain |
| Core install | Light: FastAPI, NumPy, Pillow and similar; **no torch, scikit-learn or opencv**. Extras `[ml]` (torch, timm), `[onnx]`, `[dev]`; `[sam]` is planned for v0.5 | Fast install and CI; scikit-learn only as a test oracle |
| Workers | Subprocesses with a JSON-lines protocol; they do not import the server package | Isolates crashes and RAM; free to pin versions |
| Labels on disk | One JSON per image with `rev`; masks as 1-bit PNG | Small atomic autosave; several tabs |
| Embeddings | fp32, L2-normalised before writing; patches fp16 opt-in; `allclose` not bit equality | Determinism of `fit`; patches dominate disk |
| Annotation tool | Own canvas tool (class, box, polygon, brush, click-to-segment) | The loop needs sub-100 ms latency |
| Queue | One heavy job per device lane; priorities interactive > normal > background; no preemption | Responsive UI, predictable resources |
| Promotion | Never automatic; `force` needs a reason, logged append-only; rollback moves a pointer | Regression control |
| Warm worker | Deferred until `bench` shows it is needed | Statefulness and RAM risk |
| ProbCover, KS drift test, scikit-learn in core | Not used | Lost to k-means with foundation features; a simple "Don't know" fraction per batch is explainable at 30 images; NumPy covers the maths |
| Check set from k-means centroids | Rejected | Centroids are the most typical images and inflate the metric |
| Port and paths | 8095 for the app, 8096 for tests, `~/.continuous-learning` | Do not collide with other local servers |
| Licence stance | Apache-2.0 and MIT components through v0.9; DINOv3 and SAM 3 gated | Keeps the default stack simple |
| Original images store | One copy per workspace in `store/<id[:2]>/`, thumbnails in `cache/thumbs/`; a project only keeps `images.json`; removing an image edits the index, `gc` frees unlisted originals later | The same bytes in two projects cost one file; thumbnails are plain cache; no reference counts to keep in sync |
