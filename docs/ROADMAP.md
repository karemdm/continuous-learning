# Roadmap

Nine milestones (v0.1 to v0.9), each a theme, plus later gated work. Every PR has **one subject**, with
tests, docs and i18n where they apply.

**Versioning.** Releases vary mostly in the **third number**. A milestone `v0.N` is a theme; inside it, every
completed user-visible operation ships as its own **patch release** (`v0.N.0`, `v0.N.1`, ...). Pure
infrastructure PRs get no release of their own: they ship with the next operation. The minor number is bumped only
when a new theme starts. A release is a tag and is not published until its acceptance criteria pass; the criteria
listed under each milestone are checked cumulatively by the last patch of that milestone, and each patch must pass
the ones that apply to what it ships. Order of object types: start with image classification and add one type per release. See
[ARCHITECTURE.md](ARCHITECTURE.md) for the design, [UX.md](UX.md) for screens and [DECISIONS.md](DECISIONS.md)
for why.

```mermaid
flowchart LR
  A["v0.1<br/>Label"] --> B["v0.2<br/>Learn, suggest"]
  B --> C["v0.3<br/>Review"]
  C --> D["v0.4<br/>Evolve"]
  D --> E["v0.5<br/>Boxes, masks"]
  E --> F["v0.6<br/>Regions"]
  F --> G["v0.7<br/>Anomaly"]
  G --> H["v0.8<br/>Objects"]
  H --> I["v0.9<br/>Fine-tune"]
```

| Release | Name | User-visible outcome | Needs ML extra | Main device |
|---|---|---|---|---|
| v0.1.x | Label | Import, create classes, label with the keyboard, export | No | any |
| v0.2.x | Learn and suggest | Label 10, the model suggests the rest and the next 20 to label | `[ml]` | GPU first, CPU ok |
| v0.3.x | Review | Accept, correct, reject suggestions; learn from corrections | `[ml]` | same |
| v0.4.x | Evolve | Check set, versions, verdict, rollback, learning curve | `[ml]` | same |
| v0.5.x | Boxes and masks | Box, polygon, brush, click-to-segment | `[ml]`, `[sam]` | GPU first |
| v0.6.x | Regions | Amorphous regions by examples (semantic segmentation) | `[ml]` | GPU first |
| v0.7.x | Defects | Anomaly from normal images, heatmap, sensitivity | `[ml]` | GPU first |
| v0.8.x | Objects | Detection and instances by example (batch) | `[ml]`, `[sam]` | best on GPU |
| v0.9.x | Fine-tune | Periodic fine-tuning and ONNX export | `[ml]`, `[onnx]` | GPU first |

PR numbers below are indicative and continue across releases; the order inside a release is the dependency order.

---

## v0.1 "Label"

**Goal**: a usable labelling app on its own, green in CI without torch.
**Outcome**: import images, create classes, label with the keyboard, undo, export class folders or CSV. Areas: Projects,
Data, Label, Settings. No LoopBar, no Learn, no global Queue (import shows inline progress).

| Release | Ships | PRs |
|---|---|---|
| **v0.1.0** | Projects page usable (create, list, rename, delete) on top of skeleton, storage, server and UI shell | 1 to 6 |
| **v0.1.1** | Image import and the Data grid (with the `light` queue they need) | 7 to 9 |
| **v0.1.2** | Class-per-image labelling with the keyboard | 10 to 11 |
| **v0.1.3** | Import and export ImageFolder and CSV | 12 |
| **v0.1.4** | QA hardening: persona scenarios, security and accessibility sweep, docs review (fixes by subject, no new feature) | n/a |

| PR | Subject |
|---|---|
| 1 | Skeleton, tooling, CI, rule tests (`layout`, `no_nested`, `imports_top`, `core_light`), contributing docs |
| 2 | `storage.py`, `errors.py`, `config.py`: atomic writes, retries, `format_version`, `DamagedFile` |
| 3 | Workspace, projects, classes (stable ids, instance lock, orphan lock, empty migration; the backup before a migration is still planned) |
| 4 | Minimal web app: `LocalOnly` guard, error contract, health, project CRUD |
| 5 | CSS tokens (`light-dark()`, `data-area`), `test_contrast`, JS shell (i18n with plurals, theme, dialogs with Close, toast, `hotkeys` by `event.code`) |
| 6 | Projects page, New project, empty state with the three onboarding cards |
| 7 | Ingest backend: hash, dedupe with aliases, EXIF, corrupt-file report, size limits, thumbnails |
| 8 | `light` queue: minimal scheduler, `Progress`, `Cancelled`, `queue.json`, API |
| 9 | Data area: import folder or files, paginated grid, state filters |
| 10 | Labels backend: `labels/<id>.json`, `rev` and 409, provenance, derived support |
| 11 | Label area: class per image, keyboard, undo, autosave, batch labelling in the grid |
| 12 | Export and import ImageFolder and CSV (preview before applying, `manifest.json`) |

**Acceptance criteria**
1. `ruff`, strict `mypy` and `pytest --cov` (at least 80%) green on Linux and Windows; CI checkout path has accents and spaces.
2. The wheel in a clean venv **without extras** runs `--version` and the server; `sys.modules` has no torch (rule test).
3. `LocalOnly`: Host, Origin, `null`, IPv6 and DNS-rebinding cases tested; the server binds `127.0.0.1` only; the folder import, export and labelled import take a path typed by the user and check only that it exists and is a folder; restricting paths to chosen roots (`..` and symlink traversal) is pending.
4. Every write is atomic; simulated corruption raises a recoverable `DamagedFile`; one JSON per image label; `rev` and 409 work.
5. Import: hash, dedupe with aliases, EXIF, corrupt files listed with a reason; wrong files (PDF, HEIC, WebP, 16-bit TIFF, CMYK, animated GIF, SVG, 0 byte, truncated JPEG, zip) never abort the job; 100 MP and decompression-bomb images handled; `A.jpg` vs `a.jpg` and NFC/NFD names do not collide.
6. Queue: one heavy job per lane; cancel; recovery after restart; double-click is idempotent.
7. UI: the full flow passes the Playwright matrix (pt/en x light/dark x 375, 768, 1280, 1920, 2560); no missing i18n key; zero horizontal scroll; axe has no serious violations; keyboard-only flow works; typing in a text field never triggers a shortcut.
8. No test uses the network or downloads a model; no secret appears in a log or card.
9. Docs (README, ARCHITECTURE, UX) reviewed; commits and PRs carry no tool attribution.

**Risks**: scope of a first release (12 PRs); OneDrive or antivirus locking `os.replace` (mitigated by retries and
a warning); security of the path-based import (mitigated by root validation and traversal tests).

---

## v0.2 "Learn and suggest"

**Goal**: the first release that claims to learn.
**Outcome**: label about 10 images, the model suggests labels for the rest as Likely, Uncertain or Don't know,
with "Looks like" neighbours, and proposes the next 20 images to label. New: Learn area, LoopBar (Data, Label, Learn),
global Queue (Alt+Q), a downloadable sample project, `bench`. A round counter replaces versions until v0.4.

| Release | Ships | PRs |
|---|---|---|
| **v0.2.0** | Device selection, `bench` command and embeddings (worker, cache, weights download) | 13 to 17 |
| **v0.2.1** | Example-based model and live suggestions with "Looks like" | 18 to 19 |
| **v0.2.2** | Learn area and LoopBar | 20 |
| **v0.2.3** | "Suggest next 20" (k-means cold start, margin + diversity) | 21 |
| **v0.2.4** | Downloadable sample project, then QA hardening | 22 |

| PR | Subject |
|---|---|
| 13 | `ml/_protocol.py`, `ml/runner.py` and the fake worker (no torch) |
| 14 | Scheduler: device lanes (cuda > mps > cpu), priority, one row per user action, Queue panel |
| 15 | `ml/backbones.py` allow-list, `probe.py`, `pins.py`, `ml-workers` CI job, **`bench` command** |
| 16 | `EmbeddingStore`: atomic segments, `missing`, fingerprint with decode mode, fp32 |
| 17 | `embed` worker (DINOv2 S/B, device-aware) + job + opt-in weights cache + first-use notice |
| 18 | `memory/`: prototype, ridge (recompute from scratch), logistic regression, k-NN, auto head, Likely/Uncertain/Don't know, leave-one-out estimate |
| 19 | Live suggestions, "Looks like", level filters in the grid |
| 20 | Learn area (summary, "Learn and suggest", phases with ETA) and LoopBar |
| 21 | `memory/sampling.py` (k-means), `rounds`, "Suggest next 20" (centroids on cold start, then margin + diversity with 20% random) |
| 22 | Download sample project (`net` job, consent, source and licence on screen) |

**Acceptance criteria**
1. Golden tests green: ridge equals the scikit-learn oracle; recompute is stable for small lambda and n < M; prototype, k-NN and the "Don't know" threshold behave on Gaussians with known answers; under 3 examples per class returns "not enough data".
2. Reproducibility: same `repro_fp` on the same machine gives identical predictions (rounded hash); embeddings compare with `allclose`.
3. **Measured by `bench` on a GPU machine and on a CPU-only reference machine**: embed images per second, fit and predict latency; "label -> visible suggestion" under 1 s after embedding; the estimates in RESEARCH.md are replaced by measurements and M is fixed from them.
4. Real-data reproduction: DTD or KolektorSDD2 at k=10, compared with a scikit-learn logistic-regression baseline on the same embedding; the difference is documented.
5. Thresholds are fixed and documented and active only from 5 examples per class; no number is shown without n.
6. The fake backbone never appears as selectable in a user build; contract tests pass for fake, tiny ViT and the real backbone.
7. Persona cases pass: cancel mid-embed, double-click "Learn", reload with a job running, workspace in a sync folder, power loss.

**Risks**: unknown device throughput (mitigated by `bench` and device-aware defaults); users expecting accuracy
claims (wording rules in UX); torch pins (single `pins.py`).

---

## v0.3 "Review"

**Goal**: close the loop: a person reviews every suggestion.
**Outcome**: accept, correct or reject suggestions; batch accept with caution; a "next uncertain" review queue; the
model learns from corrections; a suggestion run can be undone. Provenance is visible and filterable.

| Release | Ships | PRs |
|---|---|---|
| **v0.3.0** | Accept, correct, reject and the Review area | 23 to 24 |
| **v0.3.1** | Batch accept with caution and visible provenance | 25 |
| **v0.3.2** | Round KPI, blind audit and margin + diversity strategy | 26 |
| **v0.3.3** | Project home with the deterministic next step, then QA hardening | 27 |

| PR | Subject |
|---|---|
| 23 | Labels: accept, correct, reject (`from`, `rejected_suggestions`), clear a round's suggestions |
| 24 | Review area: level tabs, review mode in the tool, `A` / `E` / `X`, round progress |
| 25 | Batch accept: dialog, random sample, `accepted_batch` (not an example unless opted in), provenance filter and icon |
| 26 | Round KPI "accepted without edit", blind 5% audit, margin + diversity strategy from round 3 |
| 27 | `summary` and `next-step` endpoints and the project home with the deterministic recommendation |

**Acceptance criteria**
1. Provenance transitions tested (model -> confirmed; edit -> corrected; batch -> accepted_batch; `human` never overwritten by a model write).
2. Batch-accepted labels are excluded from the support by default; the opt-in is explicit and recorded.
3. "Undo this run" removes only unreviewed suggestions; reviewed ones stay.
4. Rejecting never creates a negative example; it only lowers ranking.
5. The KPI "accepted without edit" is shown next to the audit result.
6. Keyboard-only review of a full round works; shortcuts are silent in text fields.

**Risks**: automation bias (rubber-stamping): mitigated by the audit, the KPI and "batch does not teach"; batch
labelling noise: tagged `via: batch` and filterable.

---

## v0.4 "Evolve"

**Goal**: know whether the model got better, without it promoting itself.
**Outcome**: a random, blind, stratified check set; immutable model versions with cards and fingerprints; a verdict;
"Make current" (always manual); rollback; learning curve; automatic near-duplicate groups; a novelty alert on
imported batches. LoopBar has five steps.

| Release | Ships | PRs |
|---|---|---|
| **v0.4.0** | Check set (reserve, blind labelling) and metrics with intervals | 28 to 29 |
| **v0.4.1** | Model versions, verdict and the Evolve area with manual "Make current" and rollback | 30 to 32 |
| **v0.4.2** | Learning curve with band | 33 |
| **v0.4.3** | Automatic groups, "What the model does not know", batch alert, risk slider; then QA hardening | 34 |

| PR | Subject |
|---|---|
| 28 | Snapshots and the check set (random, stratified by class and group, blind) + "Reserve for check" with preview |
| 29 | Metrics in NumPy (macro-F1, per class, balanced accuracy, AUROC), Wilson intervals, `eval.json` |
| 30 | `registry/`: cards, fingerprints, `m<N>`, `current`, rollback, `registry.log.jsonl` |
| 31 | Verdict: paired cluster bootstrap, exact McNemar, four states plus "Not comparable", new-class protocol |
| 32 | Evolve area: timeline, verdict, "Make current", "Back to vN", regression banner |
| 33 | Learning curve with band (hand-written SVG) + table alternative + candidate counter |
| 34 | Automatic groups by embedding; "What the model does not know"; "different batch" alert; risk slider from cross-validation |

**Acceptance criteria**
1. Verdict golden table: 5 vs 6 discordant pairs, 9 vs 10 per class, changed check set, new class, interval touching zero; each gives the expected state.
2. Properties: identical models give difference exactly 0 and "No clear difference"; swapping candidate and current flips the sign; reordering images changes nothing.
3. McNemar equals `scipy.stats.binomtest`; Wilson equals the oracle; Monte Carlo coverage of the interval is between 92% and 98% for n = 20, 50, 200 (weekly `slow` run).
4. Four verdict states shown, floors documented (at least 6 discordant pairs, at least 10 per class), n and interval next to every number, one primary metric, seed derived from project id and version, bootstrap by group.
5. **No code path promotes by itself** (rule test); `force` needs a reason, logged append-only; `gc` never deletes cards, supports, evals or the registry log.
6. Check set: random stratified by group, labelled blind, candidate counter shown, no peeking via the slider (it uses support cross-validation).
7. No i18n string contains a number without n and an interval.
8. 50,000 images and 100 versions stay within the memory and listing budget.

**Risks**: tiny check sets rarely decide (correct, and the UI says so); selection bias (random, never centroids);
effect of a winning candidate chosen on the same set (counter and downgrade after 5).

---

## v0.5 "Boxes and masks"

**Goal**: richer annotation.
**Outcome**: box, polygon, brush and eraser editor; click-to-segment with SAM 2.1 tiny (CPU) or small (GPU), encoder
cached once per image; COCO, YOLO and mask-PNG import and export; minimap and snapping; phone bottom sheet.

Patch releases: v0.5.0 box tool and COCO/YOLO/mask-PNG import and export; v0.5.1 polygon and brush; v0.5.2
click-to-segment (SAM); v0.5.3 minimap, snapping, bottom sheet. Infrastructure (`[sam]`, encoder cache) ships
with v0.5.2.

PRs: `[sam]` extra and worker `serve` mode; SAM encoder cache and decoder endpoint; box tool; polygon tool; brush
and eraser; click-to-segment tool; COCO import/export; YOLO import/export; mask PNG import/export; minimap,
snapping and bottom sheet; optional warm worker if `bench` shows a need.

**Acceptance criteria**: tools work by keyboard and without dragging; round-trip import/export fixtures written from
each format's specification; the SAM encoder runs once per image and clicks answer in tens of milliseconds
(measured); masks stay 1-bit PNG; the object model needs no change (box, polygon, mask are already objects).

**Risks**: SAM weak on diffuse regions (brush and polygon are first class); encoder cost on CPU competes with
`embed` (SAM runs on demand in `background`); weight terms for MobileSAM variants [Verify].

---

## v0.6 "Regions"

**Goal**: semantic segmentation of amorphous regions by example.
**Outcome**: a dense head on DINO patches trained from masks; batch pre-masks corrected with the brush; mIoU and Dice
in the verdict; boxes derived from connected components. Tiling arrives here as an option (D8).

Patch releases: v0.6.0 dense head and pre-masks for review; v0.6.1 mIoU/Dice verdict; v0.6.2 tiling option and
boxes from components.

PRs: patch embedding worker and `patches/` cache with LRU and a ceiling; dense head (logistic regression or one-layer MLP,
k-NN of patches); `suggest_dense` job; Review for masks; mIoU and Dice metrics and verdict; tiling option
(`(image, tile)` rows) with max-pooled tile scores; boxes from connected components.

**Acceptance criteria**: reproduce a published dense-head result or compare with a scikit-learn baseline on
Kvasir-SEG or KolektorSDD2 masks; patch cache respects the disk budget; mIoU golden tests; the UI states that masks
are patch-resolution pre-annotation.

**Risks**: patch resolution and diffuse borders (modest Dice even between humans); 4 GB for 5000 patch grids
(on demand, LRU, opt-in).

---

## v0.7 "Defects"

**Goal**: find defects from normal images only.
**Outcome**: mark images "normal"; AnomalyDINO-style scoring (own implementation) with heatmap and a sensitivity
control; the bank grows with each normal image; the defect region can be classified with the prototype head
("which defect").

Patch releases: v0.7.0 normal marking, scoring and heatmap; v0.7.1 sensitivity and metrics; v0.7.2 "which
defect" by region classification.

PRs: patch bank and top-1% scoring with foreground mask; `anomaly_bank` and `anomaly_score` jobs; heatmap view and
sensitivity; image AUROC and AUPRO metrics; region crop to classifier.

**Acceptance criteria**: **reproduce AnomalyDINO 1-shot on 3 MVTec AD categories (about 96 to 97 image AUROC)**
before release; floors of at least 10 defective and 20 normal images in the check set; the UI says "abnormal" is
not "which defect".

**Risks**: harder data (MVTec AD 2-like) stays below 60% AU-PRO; ViT-S best on simple scenes, larger models on
complex ones (device-aware default).

---

## v0.8 "Objects"

**Goal**: detection and instances by example.
**Outcome**: a batch job matches references (human boxes and masks) with SAM 2.1 + DINOv2 in the No-Time-to-Train style;
suggestions go through the same Review flow. Best on GPU; on CPU it is a slow batch job and says so.

Patch releases: v0.8.0 box suggestions by example; v0.8.1 instance masks and metrics.

PRs: reference memory from human objects; matching worker; `suggest_dense` for boxes and instances; mAP50 and mask
mAP50 metrics; Review for objects.

**Acceptance criteria**: measured per-image time per device; mAP50 golden tests; the UI states that out-of-domain
few-shot detection is weak (NEU-DET at most 23.7 mAP in the literature) and presents it as a labelling accelerator.

**Risks**: weak few-shot detection out of domain; 3 to 15 s per image on CPU [Estimate].

---

## v0.9 "Fine-tune"

**Goal**: periodic fine-tuning with replay, plus deployment.
**Outcome**: a suggestion "N new labels since the last version" leads to fine-tuning (GPU first; on CPU only with a
warning); the same verdict decides. ONNX export of backbone + head; OpenVINO as an optional accelerator.

Patch releases: v0.9.0 fine-tuning with replay and the shared verdict; v0.9.1 ONNX export; v0.9.2 optional
OpenVINO and managed `ml-env`.

PRs: fine-tune worker (last blocks or LoRA, replay of the whole support, checkpoints, `interrupted` resume); `epoch`
events and Evolve integration; ONNX export (`export_onnx`); optional OpenVINO plugin EP; managed `ml-env` (optional).

**Acceptance criteria**: a fine-tuned version passes the same verdict and promotion rules; resume from a checkpoint
works; the ONNX model reproduces the PyTorch output within tolerance; RAM guard stops a run cleanly.

**Risks**: fine-tuning on CPU takes hours (warning); ViT-B fine-tuning needs 6 to 8 GB (RAM guard, refuse on
small machines); detector retraining licence (RF-DETR Nano to L only).

---

## Later (gated)

- **DINOv3** (S/S+) for dense work and **SAM 3** with exemplars: a licence gate (DINOv3 License, SAM License), a
  Hugging Face token stored in the OS keyring only, and approval by the organisation's IT before use.
- **Warm worker** for interactive latency, if `bench` shows frequent 1 to 5 image embeds.
- Spikes only after v0.4: OpenVINO and iGPU, Anomalib comparison.
- Ideas kept out of scope for now: LLM/VLM assistance, text prompts.

---

## Cross-cutting rules for every release

- Releases vary in the third number: one patch release per completed user-visible operation; infrastructure PRs ride with the next operation.
- Small single-subject PRs, tests mirror `src`, coverage above 80%, docs and diagrams reviewed with the change.
- Every UI change is clicked in the real app on desktop and phone widths, in light and dark and in both languages,
  with real screenshots in the PR.
- Real-model tests are marked and opt-in; CI is CPU-only with fake backbones.
- Heavy jobs run one at a time per device.
