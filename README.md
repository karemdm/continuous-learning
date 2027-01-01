# Continuous Learning

Few-shot and continual learning for computer vision. Teach a model **abstract visual concepts** (defects,
textures, patterns, findings with no common name) from a few dozen images, let it suggest labels for the rest,
correct it, and watch it keep improving. Covers **classification, detection, segmentation and anomaly**.

Everything runs on your machine and the server listens on `127.0.0.1` only. The documents in [docs/](docs/) describe
the application: what it does, how it is built, the models it uses and how to work on it.

## Functionalities

| Functionality | What you can do | Status |
|---|---|---|
| Projects and classes | Create projects, add classes with a colour, rename, recolour, reorder, delete | available |
| Import images | Choose files, drop a folder, or type a folder path; duplicates and refused files in a report; masks next to the images recognised | available |
| Label | One class per image with the keyboard (`1` to `9`), by search (also with hundreds of classes) or in batch; undo; autosave | available |
| Labelled datasets | Import folders named after the class or a CSV; export class folders or a CSV with the images and masks | available |
| Boxes from other tools | Import images with their boxes from COCO, YOLO or CVAT XML (preview, map the names to classes, teach from a few and keep the rest hidden to measure, report with the refused boxes) and export them to the same three formats; importing an export gives the same boxes | available for detection |
| Learn and suggest | Learn from your examples (prototype, ridge or k-NN on DINOv2 embeddings, chosen by leave-one-out) and suggest a class for each unlabeled image (Likely, Uncertain, Don't know) with the three nearest examples; measured on the reference labels with n and an interval | available for classification |
| Classification families | By examples, without training the network: DINOv2, DINOv3, SigLIP 2, Perception Encoder, BioCLIP 2 (biological images only, experimental), TIPS (experimental) or ConvNeXt / EfficientNet embeddings with a light head (`cls-memory-dinov2`, `cls-memory-dinov3`, `cls-memory-siglip2`, `cls-memory-pe`, `cls-memory-bioclip2`, `cls-memory-tips`, `cls-memory-timm`); by fine-tuning: EfficientNet-B0 or DINOv2 ViT-S/14 (`cls-finetune-timm`) and DINOv2 ViT-B/14 with LoRA or its last blocks (`cls-finetune-dinov2`) | available for classification |
| Next images to label | Most useful first: the images least like the ones already labeled come first, one per group of near-copies, and the images kept to measure last | available |
| Review | Accept, correct or reject suggestions; for boxes: dashed boxes with the level in words, a queue, a slider from few and safe to many and risky, Likely and Uncertain toggles, accept the likely ones from a sample of 30 with a stated error bound, Undo, and rejected boxes that are not suggested again | available |
| Evaluate, Versions and Compare | Model versions, the measure on the images kept to measure with n and an interval (mAP50 for boxes), measure a version again, errors of a version over the images, compare two versions with a paired group bootstrap, learning curve | available |
| Images kept to measure | Reserve images (at import or in Data) so their labels only measure the model; a held image shows no suggestion and leaves the measure when its boxes are saved | available |
| Curation | A tab of Data that looks after the images: leaks (near-copies shared by taught and kept-to-measure images), duplicates, similar images, possible mislabels from the embeddings, unusable, odd, dark, bright or blurry images with limits you move, diverse picks of what to label next, and a similarity map (UMAP or PCA) with clusters and saved regions you can turn into tags; every action is yours: label, send to review, keep to measure, teach with, exclude (hidden from learning and measuring, recoverable) | available |
| Trash for images | Deleting images offers **Move to trash** (labels and suggestions are kept, restore from Trash in Data) or **Delete for good** | available |
| Boxes | Draw, select, move, resize and delete boxes with the mouse or with the keyboard alone; undo and redo; autosave; mark an image complete or a class "not here" so the model learns what is background | available for detection |
| Polygons and brush | Own annotation editor for segmentation: draw polygons with holes and snapping; paint and erase masks with a sized brush, fill holes or inside an outline, keyboard pen and phone ring; undo and autosave; masks saved as 1-bit PNG at the size of the image | available for segmentation |
| Polygons and masks from other tools | Export polygons and masks to COCO (polygons and run-length), YOLO-seg, CVAT XML or mask PNG from the same Export menu; importing an export gives the same pixels | available for segmentation |
| Click-to-segment | Click on an object and SAM 2.1 (`int-sam21`, MobileSAM as the fast mode, `int-mobilesam`, or SAM-HQ for fine edges, `int-samhq`) proposes its mask: positive and negative clicks or a box, three candidates to choose from, accept or discard; the image is encoded once and the next one ahead; a +/- toggle on a phone | available for segmentation |
| Boxes from regions | A project that already has a region model, or an anomaly model, gets boxes for its blobs with no new network: the connected pieces of each class map, or of the anomaly map above its threshold, become boxes (`det-derived-regions`); region threshold, minimum area and clean-up; the version records its source and is marked stale when the source changes | available for detection |
| Detection by example | Find boxes from a few drawn ones with no training: SAM 2.1 and DINOv2 (`det-matching-ntt`) or OWLv2 (`det-matching-owlv2`, experimental); thresholds and the Likely level are calibrated on the examples; learns again on its own after enough new images | available for detection |
| Regions by example | The class of each pixel from a few masks, without training the network: DINOv2 describes every patch and a small head learns the classes (`sem-memory-dense`); a threshold per class chosen on the examples; good for stains, corrosion and opacities | available for segmentation |
| Regions by neighbours | The same DINOv2 patches, each one voted by its most similar labelled patches (`sem-matching-patchknn`); nothing is trained and every new mask joins the bank; compare it with the dense head on the same images | available for segmentation |
| Regions by prototypes | The mean patch of each class on frozen DINOv3 patches, in the style of INSID3 (`sem-matching-insid3`, experimental); nothing is trained; the DINOv3 weights come under the DINOv3 License | available for segmentation |
| Regions in context | SegGPT paints the region of your examples on a new image: your images with their masks are the prompt (`sem-matching-seggpt`); nothing is trained | available for segmentation |
| Regions by density ratio | Each class against the rest by a density ratio on frozen DINOv3 patches, in the style of FROST (`sem-matching-frost`); nothing is trained; the DINOv3 weights come under the DINOv3 License | available for segmentation |
| Anomaly | Defects learned from normal images: the anomaly type, with the reserved class Normal, scores how far each image and region is from the normal ones (`ano-anomalydino`, k-NN of DINOv2 patches; `ano-patchcore`, k-NN of CNN patches with a coreset bank; `ano-efficientad`, a student network trained against a frozen teacher; `ano-winclip`, CLIP windows against sentences, also with no Normal image; `ano-musc`, each image against the others of the set with no label; `ano-embedding`, the DINOv3 class token of the whole image, for defects of position; `ano-dinomaly`, a decoder trained to rebuild DINOv2 tokens; `ano-padim`, a Gaussian per position of CNN features) | available for anomaly |
| Fine-tuning | Detection: fine-tune RF-DETR (`det-finetune-rfdetr`) D-FINE (`det-finetune-dfine`) or DEIMv2 (`det-finetune-deimv2`); regions: fine-tune a U-Net (`sem-finetune-unet`) or SegFormer (`sem-finetune-segformer`); objects: fine-tune Mask R-CNN (`ins-finetune-maskrcnn`) or the segmentation head of RF-DETR (`ins-finetune-rfdetr`); all experimental, on all your boxes or masks with full replay and a warm start from the previous version | available for detection, regions and objects |
| ONNX export | Models > Versions, "Export to ONNX" (needs the `onnx` extra): the versions of the classification families (the memory ones as backbone plus head, and the fine-tuned ones `cls-finetune-timm` and `cls-finetune-dinov2`), of the fine-tuned detectors (`det-finetune-rfdetr`, `det-finetune-dfine`), of the regions by example with the dense head (`sem-memory-dense`), of the fine-tuned regions (`sem-finetune-unet`) and of the fine-tuned objects (`ins-finetune-rfdetr`, `ins-finetune-maskrcnn`). The families that find by example and the anomaly families do not export | available for classification, detection, regions and objects |

Key ideas: a frozen foundation backbone (DINOv2) turns each image into an embedding that is computed once and
cached, and a light head refits fast enough to update on every label, so every labelled image is kept and nothing is forgotten;
suggestions are Likely, Uncertain or Don't know, and every number comes with n and an interval; a model version
becomes current only when you decide; every label records who made it (a person or a model). See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Install

Python 3.12, the version the tests run on (3.13 and newer are not supported yet), any operating system.
Install it in a virtual environment inside the checkout and activate that environment in every terminal where
you run the app:

```
python -m venv .venv
.venv\Scripts\activate          # Windows (cmd or PowerShell)
source .venv/bin/activate        # Linux and macOS
```

Then, with the environment active:

```
pip install .            # from a checkout
pip install ".[ml]"      # adds torch and timm, for the models
pip install ".[sam]"     # adds SAM 2.1, for Detection by example with SAM 2.1 + DINOv2 (needs git)
pip install ".[mobilesam]" # adds MobileSAM, for Click-to-segment in fast mode (int-mobilesam; needs git)
pip install ".[samhq]"   # adds SAM-HQ, for Click-to-segment with fine edges (int-samhq)
pip install ".[openclip]" # adds OpenCLIP, for Anomaly with WinCLIP, the BioCLIP memory family (experimental) and the image search by text
pip install ".[owl]"     # adds transformers, for Detection by example with OWLv2 (experimental)
pip install ".[seggpt]"  # adds transformers, for Regions by example in context with SegGPT
pip install ".[rfdetr]"  # adds transformers and scipy, for fine-tuning with RF-DETR (experimental)
pip install ".[maskrcnn]" # adds torchvision, for fine-tuning objects with Mask R-CNN (experimental)
pip install ".[segtrain]" # adds segmentation_models_pytorch, for fine-tuning regions with a U-Net (experimental)
pip install ".[segformer]" # adds transformers, for fine-tuning regions with SegFormer (experimental)
pip install ".[dfine]"   # adds transformers and scipy, for fine-tuning with D-FINE (experimental)
pip install ".[deimv2]"  # adds torchvision and scipy, for fine-tuning with DEIMv2 (experimental)
pip install ".[onnx]"    # adds ONNX Runtime, for exporting fine-tuned models to ONNX
pip install ".[dev]"     # tests and tools, for contributors
pip install ".[dev]" -c constraints.txt # the same, with the versions the CI tests
```

The core install is light (no torch); machine learning comes with the `ml` extra. The models run in worker
processes that use the same Python by default, so installing the extra in the same environment is enough;
`CONTINUOUS_LEARNING_ML_PYTHON` points them at another environment instead. When the Python of the server cannot
receive packages (it is not a virtual environment with pip), the app prepares an ML environment of its own inside
its home folder the first time you install a family, and uses it from then on; the torch it installs there
follows the GPU found (CUDA, also when no torch is installed yet and the NVIDIA driver lists one) or is the CPU
build. Downloads made by the libraries go to caches inside the home
folder too. App settings, in Components and caches, lists the environment of
the models and the installed components (each can be removed or the environment rebuilt) and clears each cache
(weights no version uses, install cache, model library caches, embeddings, thumbnails); only the home folder is
touched, never the pip cache of your account. The server finds the GPUs (CUDA,
Apple MPS) by asking that Python, and works on the CPU when there is none.

A model family whose packages are missing shows "Not installed" in Models and in the Train step, with an Install
button: after you agree to what is added (the packages and their licences), the app installs the extra in the
ML environment as a job and the family can be chosen when it ends, without restarting. The install works from a
source checkout too, uses a pip cache of its own and can be cancelled. It waits while another machine-learning job
runs. When the app cannot install into the ML environment (one set outside the app, or a Python that does not
answer), the card says so and points here: install the extra with the Python of that environment, for example
`python -m pip install ".[sam]"` in the folder of the application.

An installed family whose packages the app installed has Remove in its "⋯" menu. The confirmation says which
families stop working and which versions of which projects use them; when the current version of a project uses
the family, a check box confirms it. Only the packages no other installed family needs are removed; labels,
versions and images are never deleted, and the versions of that family show "Needs reinstall" until it is
installed again. The app never removes packages from an environment set with `CONTINUOUS_LEARNING_ML_PYTHON`.

## Run

With the environment active:

```
continuous-learning serve --open
```

Without activating it, call the program inside the environment: `.venv\Scripts\continuous-learning serve --open`
on Windows, `.venv/bin/continuous-learning serve --open` on Linux and macOS.

`serve` listens on `127.0.0.1` only; `--host 0.0.0.0` is refused outside the Docker image (port 8095 by default;
`--port` or `CONTINUOUS_LEARNING_PORT` changes it) and keeps its data in `~/.continuous-learning` (or the folder in
`CONTINUOUS_LEARNING_HOME`). Only one instance can open a workspace at a time. The exit code is 0 after a normal stop and 1 when the
settings are invalid, the port is taken (by another program, or by this app already running there: the message
gives its address) or the workspace is in use (nothing is created then). `continuous-learning stop --port N` asks the
app on that port to exit cleanly, as Ctrl+C in its terminal would, and waits until it is gone.
`--open` opens the browser on
**Projects**. The interface is in Portuguese or English (`CONTINUOUS_LEARNING_LANGUAGE`, or the language button in
the top bar).

### Logs and removal

The server logs to the terminal and to `logs/app.log` inside the home folder. To remove the app, stop it
(`continuous-learning stop --port N`), run `python -m pip uninstall continuous-learning` in its environment and, only
when you no longer need the projects, delete the home folder: it holds everything the app made (projects, images,
versions, weights, caches and the ML environment) and nothing outside it.

### Run with Docker

From a checkout, with Docker and Docker Compose:

```
docker compose up -d                      # starts the published image (or builds it from the checkout)
```

Then open http://127.0.0.1:8095. The data (projects, images, versions, weights and the environment of the models
the app installs) lives in the Docker volume `data`, mounted at `/data` in the container, so it survives a new
image. To update:

```
docker compose pull && docker compose up -d
```

`docker compose up -d --build` builds the image from the checkout instead. `CL_PORT=8100 docker compose up -d`
uses another port. The port is published on `127.0.0.1` of the host only: the API has no authentication, so
started by hand the image is run with `docker run -p 127.0.0.1:8095:8095 ...`, never with `-p 8095:8095`.

In the container the **Browse** window sees only `/data` and the folders mounted into it. To import from a folder
of the host, mount it under `volumes:` in `compose.yaml`, for example `- ~/Pictures:/mnt/pictures:ro`; it is then
listed among the places of the window.

### From the terminal

The same server can be driven without the browser, for runs that repeat:

```
continuous-learning projects create "Demo" --type classification
continuous-learning projects list --json
```

A repeatable experiment: import a labeled dataset, learn, export (every command takes `--project ID`, `--json`
and `--port`; `learn` and `import` follow their job and write its progress to stderr):

```
continuous-learning import labeled --project p0001 ./flowers
continuous-learning learn --project p0001 --download
continuous-learning export --project p0001 ./flowers-export
```

`import` also takes `images` (no labels), `boxes` (COCO, YOLO, CVAT XML, Pascal VOC, LabelMe) and `shapes`
(polygons and masks, with `--format`); `versions --project ID --type T` lists the versions of a type (`--current N` makes one current) and `suggest --project ID --type T` writes suggestions for the images added since; `families` lists the ids that `learn --family` takes; `notes --project ID --type T` lists the notes annotators left (open ones by default); `jobs list`, `jobs pause JOB`, `jobs cancel JOB` (stops a learning and deletes its run, as Cancel does in the app), `jobs resume JOB`, `jobs wait JOB` and `jobs clear` follow the queue (a paused job keeps what it did and `jobs resume` goes on from there); `runs --project ID` lists the learnings of a type and `--delete JOB` (or `--delete-stopped`) deletes a paused or failed one with its working files; `import csv --project ID FILE` reads the classes of a CSV, `archive export --project ID FOLDER` and `archive import FILE` move a whole project through one `.zip`; `learn --epochs N` sets the passes over the images of a training (a small project runs more, to reach the minimum of steps); `projects delete ID` moves a project to the trash; `trash list`, `trash restore ID` (the ID or the project id; `--name` restores it under another name) and `trash purge ID` (or `--all`) handle the
deleted projects; `export`
takes `--training-set` (train, val and test) or `--model N` (a version in ONNX); `measure
--project ID --model N --type detection` measures a version of boxes or shapes again. `--help` on each command
lists its options. `learn --type detection` (or `segmentation`) runs a learn round of boxes (or shapes) with the
smallest family that matches by example; `--family` and `--variant` choose another, for every type (a
fine-tuning family of classification trains).

If a server answers on the port the command talks to it; if none does, the command runs the app itself and
stops it at the end (only one instance can open a workspace). `--json` prints the answer of the API, `--port`
says where to look, and the exit code is 0 when it worked, 1 when it was refused and 2 for a wrong option. The
address of the API is in **Settings**. Only `trash purge` and `runs --delete` delete data for good (`jobs clear` only forgets the finished jobs of the list; paused and interrupted ones stay).

## Quick start

1. **Create a project** (name, description and the annotation type: image classification, detection with boxes, segmentation, or anomaly).
2. **Add the classes** the model should tell apart (open the project; give each one a colour).
3. **Import images** in **Data**: choose files, drop files or a whole folder anywhere on the page, or type the path of a
   folder. A progress bar (with the time left and a safe Cancel) is followed by a report with the
   images added, the duplicates and the refused files and why; the new images appear in the grid, which you can filter,
   select and open large.
   Datasets that already come with their classes (folders named after the class, or a CSV) are imported with
   **Import a labelled dataset**: pick the folder level that is the class, check the preview and map each name to a
   class (in an anomaly project, folders named like Free, Good, Normal or OK go to Normal and the others to a defect
   class). The import asks what the labels are for: teach from a few images of each class (10 by default) and keep the
   rest as hidden **reference labels** that only measure the model, keep all to measure, or teach from all (in an
   anomaly project only Normal images teach, so every Defect image is kept to measure). **Export**
   writes the project back as class folders or as a CSV with the images. In a detection project the same button
   imports images with their boxes from COCO, YOLO or CVAT XML (the same preview, mapping and choice of what the boxes
   are for; a box with no area or outside the image is refused and listed).
4. **Label** the images in **Label**: click a class or press its number (`1` to `9`), or just start typing to search the
   class by name; the next image opens at once, `Ctrl+Z` undoes, and everything is saved as you go. To label many at
   once, select images in **Data** and use **Label N selected**.

## Hardware

**GPU first** (CUDA; MPS where available), **CPU also supported**. The server picks the device for each job (a GPU
when one can be used, else the CPU). Defaults follow it: DINOv2 ViT-B/14 and SAM 2.1 small on GPU, ViT-S/14 and SAM 2.1
tiny on CPU; fine-tuning is offered on GPU and, on CPU, only with a warning. See [docs/models/](docs/models/README.md).

## Documentation

| Document | Content |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data on disk, model versions, queue, worker protocol, API, testing, CI, why the choices |
| [docs/models/](docs/models/README.md) | Functionalities, approaches, model families and their contract, how to add a family, evaluation |
| [docs/UX.md](docs/UX.md) | Core loop, screens, tools, wording, colour system, overlays, accessibility |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Verified findings, evidence, evaluation protocol, datasets, model licences |
| [docs/GUIA.pt-BR.md](docs/GUIA.pt-BR.md) | Visão geral em português |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Workflow and code rules |
| [RELEASING.md](RELEASING.md), [CHANGELOG.md](CHANGELOG.md) | How a release is made and what changed |

## Licence

Continuous Learning is under the Apache-2.0 licence ([LICENSE](LICENSE), [NOTICE](NOTICE)). Some optional model
families have their own licences, some of them for research and other non-commercial use only: they are listed in the
[licence table](docs/RESEARCH.md#8-model-and-package-licences), and their weights or model code are downloaded only
after you accept them. The third-party code included in the project is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
