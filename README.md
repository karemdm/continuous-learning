# Continuous Learning

Few-shot and continual learning for computer vision. Teach a model **abstract visual concepts** (defects,
textures, patterns, findings with no common name) from a few dozen images, let it suggest labels for the rest,
correct it, and watch it keep improving. Covers **classification, detection, segmentation and anomaly**, added one
type at a time.

**Status: v0.1.3 released** (theme Label: projects and classes, image import with masks, labelling with the
keyboard and search, labelled dataset import and export). Next: v0.1.4 (QA round), then v0.2 (learn and suggest;
no model is trained yet). The research and the design are in [docs/](docs/).

## Key ideas

- **Memory + head, not retraining.** A frozen foundation backbone (DINOv2) turns each image into an embedding
  that is computed once and cached. A light head (prototypes, ridge, k-NN) refits in milliseconds to seconds.
  Every labelled image is kept, so there is nothing to forget.
- **The loop**: Data, Label, Learn, Review, Evolve. The model suggests; a person accepts, corrects or rejects; the
  model learns again.
- **Honest uncertainty**: suggestions are Likely, Uncertain or Don't know; numbers always come with n and an
  interval; with too little data the answer is "Not enough data".
- **No self-promotion**: a model version becomes current only when the user decides, after a verdict against a
  frozen, blind check set.
- **Provenance** on every label: what a person saw is trusted, what a model guessed is not.
- **Active learning** suggests the next images to label (k-means on a cold start, then margin + diversity).
- **Own annotation tool**: class per image, boxes, polygons, brush and click-to-segment.
- **Local and private**: everything runs on your machine; the server listens on `127.0.0.1` only.

## Quick start

```
pip install .            # from a checkout; add ".[ml]" later for training and inference
continuous-learning serve --open
```

`serve` listens on `127.0.0.1` only (port 8095 by default; `--port` or `CONTINUOUS_LEARNING_PORT` changes it) and
keeps its data in `~/.continuous-learning` (or the folder in `CONTINUOUS_LEARNING_HOME`). Only one instance can
open a workspace at a time. The browser opens on **Projects**; the first steps are:

1. **Create a project** (name, description and the task; image classification is available now).
2. **Add the classes** the model should tell apart (open the project; give each one a colour).
3. **Import images** in **Data**: choose files, drop files or a whole folder anywhere on the page, or type the path of a
   folder on this computer. A progress bar (with the time left and a safe Cancel) is followed by a report with the
   images added, the duplicates and the refused files and why; the new images appear in the grid, which you can filter,
   select and open large.
   Datasets that already come with their classes (folders named after the class, or a CSV) are imported with
   **Import a labelled dataset**: pick the folder level that is the class, check the preview and map each name to a
   class. **Export** writes the project back as class folders or as a CSV with the images.
4. **Label** the images in **Label**: click a class or press its number (`1` to `9`), or just start typing to search the
   class by name (it also works with hundreds of classes); the next image opens at once, `Ctrl+Z` undoes, and
   everything is saved as you go. To label many at once, select images in **Data** and use **Label N selected**.

## Hardware

**GPU first** (CUDA; MPS where available), **CPU also supported**. The device is chosen per job (`auto` = cuda >
mps > cpu). Defaults scale with the hardware: DINOv2 ViT-B/14 and SAM 2.1 small on GPU, ViT-S/14 and SAM 2.1 tiny
on CPU; fine-tuning is offered on GPU and, on CPU, only with a warning. The core install is light (no torch);
machine learning comes with the `[ml]` extra.

## Roadmap

Releases vary mostly in the third number: each milestone is a theme, and every completed user-visible operation
ships as a patch release (`v0.1.0`, `v0.1.1`, ...). Details, PR lists and acceptance criteria are in
[docs/ROADMAP.md](docs/ROADMAP.md).

| Milestone | Theme | Outcome |
|---|---|---|
| v0.1.x | Label | Import, classes, keyboard labelling, export |
| v0.2.x | Learn and suggest | The model suggests labels and the next 20 images to label |
| v0.3.x | Review | Accept, correct, reject; learn from corrections |
| v0.4.x | Evolve | Check set, versions, verdict, rollback, learning curve |
| v0.5.x | Boxes and masks | Box, polygon, brush, click-to-segment |
| v0.6.x | Regions | Amorphous regions by examples |
| v0.7.x | Defects | Anomaly from normal images, heatmap |
| v0.8.x | Objects | Detection and instances by example |
| v0.9.x | Fine-tune | Periodic fine-tuning, ONNX export |

## Documentation

| Document | Content |
|---|---|
| [docs/RESEARCH.md](docs/RESEARCH.md) | Verified findings, evidence, evaluation protocol, datasets, model licences |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data on disk, model versions, queue, worker protocol, API, testing, CI |
| [docs/UX.md](docs/UX.md) | Core loop, screens, wording, visual system, accessibility |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Releases, PR lists, acceptance criteria, risks |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Decision log |
| [docs/GUIA.pt-BR.md](docs/GUIA.pt-BR.md) | Visão geral em português |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Workflow and code rules |

## Licence

Code under Apache-2.0. The project is meant for research, non-commercial use, and the model
weights it downloads have their own licences, listed in [docs/RESEARCH.md](docs/RESEARCH.md#8-model-and-package-licences).
