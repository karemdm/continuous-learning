# R1: verification of #729, plus the 2025–2026 literature on few-shot and continual learning of abstract concepts

Date: 2026-11-27. Role: CV research scientist. Scope: vision only (LLM/VLM postponed). Use is research / non-commercial, but every licence is listed so a future commercial use is visible.
Labels: **[Fato]** = read in the original paper, table, repo or licence (link + table/section). **[Estimativa]** = my judgement. No model or package was installed or downloaded.
Caveats: (1) some tables were read from arXiv HTML, where columns are flattened, so column mapping is inferred where noted. (2) Licence notes are technical summaries, not legal advice.

---

## 1. Verification of the numbers in #729

| # | Claim in #729 | Verdict | Correct value / source |
|---|---|---|---|
| 1 | SAM 3 ODinW13: 61.0 AP zero-shot, 71.8 AP 10-shot | **Confirmed** | [Fato] Table 2, "Zero-shot and 10-shot transfer on in-the-wild datasets", [arXiv 2511.16719](https://arxiv.org/html/2511.16719). gDINO1.5-Pro: 58.7 / 67.9 |
| 2 | SAM 3 RF100-VL: 15.2 → 36.5 AP 10-shot; gDINO-T 33.7 | **Confirmed** | [Fato] Table 2 (same). gDINO-T 15.7 / 33.7. The RF100-VL paper lists fine-tuned GroundingDINO at **33.6** (Table 2, [2505.20612](https://arxiv.org/html/2505.20612v4)), a 0.1 gap between papers |
| 3 | SAM 3 1-exemplar beats T-Rex2 by +10 to +20 AP | **Confirmed, with precision** | [Fato] Table 3, "Prompting with 1 exemplar on COCO, LVIS and ODinW13": text says +18.3 COCO, +10.3 LVIS, +20.5 ODinW. Table (AP+, image column): 76.8 vs 58.5, 76.0 vs 65.8, 82.2 vs 61.8. Note: metric is **AP+**, an exemplar-specific metric, not standard AP |
| 4 | SAM 3 LVIS mask AP 48.5 vs 48.8 | **Clarified** | [Fato] **48.8** appears in the Introduction ("zero-shot mask AP of 48.8 on LVIS vs. current best 38.5"). **48.5** is in Table 1 (instance segmentation, SAM 3 row). Cite **48.5 (Table 1)** as the tabulated value. The 38.5 baseline is DINO-X (marked †) |
| 5 | YOLOE LVIS minival: v8-L 35.9 text / 34.2 visual; v8-S visual 26.2; prompt-free v8-S 95.8 FPS on T4 | **Confirmed, with context** | [Fato] Table 1 (Fixed AP, LVIS minival, zero-shot) and Table 3 (prompt-free), [2503.07465](https://arxiv.org/html/2503.07465). The 95.8 FPS figure is from **Table 3, PyTorch** (the Table 1 FPS uses TensorRT). Prompt-free v8-S scores only 21.0 AP |
| 6 | DE-ViT COCO 10-shot 34.0 nAP, "~15 above SOTA" | **Confirmed** | [Fato] CD-FSOD Table 2: ViT-L/14 34.0 nAP at 10-shot (also 34.0 at 30-shot). DE-ViT abstract: "+15 mAP on 10-shot" ([2309.12969](https://arxiv.org/abs/2309.12969), CoRL 2024) |
| 7 | DE-ViT on CD-FSOD: 5.9 mAP average without FT, 25.2 with FT | **Confirmed** | [Fato] Table 1, "Main Results (mAP) on CD-FSOD benchmark", [2402.03094 v4](https://arxiv.org/html/2402.03094v4) (ECCV 2024). Detic averages 2.2 |
| 8 | NEU-DET: "even the best method in the paper reaches 12.8 mAP at 10-shot" | **Corrected** | [Fato] 12.8 is **CD-ViTO** (the paper's own method). The same Table 1 lists **Distill-cdfsod (ResNet-50) at 21.1** and Detic-FT at 16.8 at 10-shot. Correct wording: "the proposed CD-ViTO reaches 12.8; the best method in the table reaches 21.1". Newer: "Mixture" reaches 23.7 and training-free FSOD-VFM 7.2 (FSOD-VFM Table 3, [2602.03137](https://arxiv.org/html/2602.03137)). The point stands: steel defects stay below 25 mAP |
| 9 | Matcher COCO-20i 52.7 mIoU 1-shot | **Confirmed** | [Fato] Table 1, [2305.13310](https://arxiv.org/html/2305.13310) (ICLR 2024); 60.7 few-shot |
| 10 | Matcher "+29.2 over PerSAM" | **Corrected (minor)** | [Fato] Table 1: PerSAM 23.0, PerSAM-F 23.5. 52.7 − 23.0 = **+29.7 over PerSAM**; the paper's "+29.2" matches **PerSAM-F**. Also: **SegGPT scores 56.1** 1-shot, higher than Matcher. #729's "SegGPT is surpassed" holds only for SAM 3-style concept prompting, not for COCO-20i |
| 11 | PatchCore 99.6 I-AUROC on MVTec AD | **Confirmed, with precision** | [Fato] Abstract: "**up to** 99.6%" ([2106.08265](https://arxiv.org/abs/2106.08265)). This is the best configuration (ensemble / best setting) with the full set of normal images. Few-shot PatchCore is much lower: **83.4 at 1-shot** (AnomalyDINO Table 2, figure from the WinCLIP paper). I could not open the PatchCore PDF (over the 10 MB fetch limit), so the single-model value (about 99.1, from memory) is **not verified** |
| 12 | AnomalyDINO 96.6 vs WinCLIP+ 93.1 at 1-shot | **Confirmed** | [Fato] Table 2 (MVTec-AD), [2405.14529](https://arxiv.org/html/2405.14529) (WACV 2025): 96.6±0.4 vs 93.1±2.0, using DINOv2 ViT-S at 672 px. **Missing from #729:** on **VisA 1-shot**, APRIL-GAN (91.2) beats AnomalyDINO (87.4) (Table 3) |
| 13 | DINO-X Pro 63.3 AP rare on LVIS-minival | **Confirmed** | [Fato] Table 1, [2411.14347](https://arxiv.org/html/2411.14347): AP 59.8 / APr 63.3 (minival); 52.4 / 56.5 (val). DINO-X Edge reaches 48.3 AP on minival (Table 7). Weights: API only; no local release found |
| 14 | SimpleCIL beats SOTA CIL without training | **Confirmed** | [Fato] Abstract of [2303.07338](https://arxiv.org/abs/2303.07338) (IJCV): "can beat state-of-the-art even without training on the downstream task" |

### Licence verification

| Item | #729 says | Verified | Source |
|---|---|---|---|
| SAM 3 | SAM License, gated, no military/ITAR use | **Confirmed.** SAM License dated 2025-11-19 covers code **and** weights ("SAM Materials"). Grant is broad (use, modify, distribute); the text does not say "commercial" either way. Bans ITAR use, military, nuclear and espionage uses, and reverse engineering. Requires shipping the licence text and acknowledging use in publications. Licence terminates if you sue Meta over IP. HF access is gated; 0.9B parameters. **New: SAM 3.1** (2026-03-27, Object Multiplex for faster multi-object video tracking; same licence, gated at `facebook/sam3.1`) | [LICENSE](https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE), [HF](https://huggingface.co/facebook/sam3), [SAM 3.1 notes](https://raw.githubusercontent.com/facebookresearch/sam3/main/RELEASE_SAM3p1.md) |
| SAM 2 / 2.1 | Apache-2.0 | **Confirmed.** Apache-2.0 for checkpoints, demo and training code. The repo also contains a BSD-3 file (cc_torch). sam2.1_hiera_tiny has 38.9M parameters | [repo](https://github.com/facebookresearch/sam2) |
| DINOv2 | Apache-2.0 | **Confirmed for code and the main weights.** **Exceptions to flag:** XRay-DINO and Cell-DINO weights are under the FAIR **Noncommercial** Research License, and Cell-DINO code is CC-BY-NC. (Historical note, from memory: the main repo was CC-BY-NC until August 2023.) | [repo README](https://github.com/facebookresearch/dinov2) |
| DINOv3 | Custom Meta licence | **Confirmed.** DINOv3 License dated 2025-08-19: royalty-free, non-transferable, covers code and weights; bans ITAR and military uses; requires shipping the licence text and acknowledging use; includes an indemnity clause. Commercial use is not explicitly addressed | [LICENSE.md](https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md) |
| YOLOE | AGPL repo vs MIT HF card (conflict) | **Corrected: the conflict is resolved.** The HF card `jameslahm/yoloe` now lists **agpl-3.0**, and the repo is AGPL-3.0 (built on Ultralytics). Treat YOLOE as AGPL | [HF](https://huggingface.co/jameslahm/yoloe), [repo](https://github.com/THU-MIG/yoloe) |
| OWLv2 | Apache-2.0 | **Confirmed.** `google/owlv2-base-patch16-ensemble` is apache-2.0, about 0.2B parameters, with image-guided detection in `transformers` | [HF](https://huggingface.co/google/owlv2-base-patch16-ensemble) |
| Anomalib | Apache-2.0 | **Confirmed.** v2.7.1 ships 34 image models, including **AnomalyDINO (since v2.3.0)**, Dinomaly, UniNet, SuperSimpleNet, WinCLIP, VLM-AD, INP-Former, FoundAD (few-shot), AnomalyVFM (zero-shot) and MH-PatchCore (streaming). MuSc is not included | [repo](https://github.com/open-edge-platform/anomalib), [model list](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/index.html) |
| AnomalyDINO (original repo) | n/a | Apache-2.0, with a CPU option (`faiss-cpu`, `--faiss_on_cpu`) | [repo](https://github.com/dammsi/AnomalyDINO) |
| Matcher | "research code" | **2-clause BSD for academic use only**; commercial use requires contacting the author | [repo](https://github.com/aim-uofa/Matcher) |
| RF-DETR (new) | n/a | Apache-2.0 for the code and the Nano–Large models; XL/2XL models are under PML 1.0 and need a Roboflow account. Uses a DINOv2 backbone | [docs](https://rfdetr.roboflow.com/latest/), [2511.09554](https://arxiv.org/abs/2511.09554) |
| No-Time-to-Train (new) | n/a | Code: Apache-2.0. Paper: CC BY-NC-SA. Uses SAM2-L and DINOv2-L by default (DINOv3 in ablations) | [repo](https://github.com/miquel-espinosa/no-time-to-train) |
| INSID3 (new) | n/a | Code: Apache-2.0. Weights come from DINOv3, so the **DINOv3 licence applies** | [repo](https://github.com/visinf/INSID3) |
| FSOD-VFM (new) | n/a | **Could not verify** the code licence. Depends on **UPN** (IDEA, from ChatRex), whose licence I also could not verify, plus SAM2 and DINOv2 | [project](https://intellindust-ai-lab.github.io/projects/FSOD-VFM) |
| MuSc (new) | n/a | **Could not verify**: only a Gitee mirror says MIT | [repo](https://github.com/xrli-U/MuSc) |

---

## 2. Newer literature (2025–2026)

### 2.1 Training-free few-shot detection and instance segmentation with SAM + DINO (the key new line)
- **No-Time-to-Train** (Espinosa et al., arXiv 2507.02798, July 2025, revised February 2026). [Fato] Frozen SAM2 + DINOv2 with a reference memory bank and matching. Reports **36.8 nAP on COCO FSOD at 30-shot** (36.6 at 10-shot, FSOD-VFM Table 2), **71.2 nAP50 on VOC**, and **22.4 average on CD-FSOD**. The reference set is a **memory that grows without training**, which fits the host app's continual loop directly. Weakness: high variance at 1–3 shots. Uses SAM2-L + DINOv2-L, which needs a GPU [Estimativa].
- **FSOD-VFM** (Intellindust / U. Macau, ICLR 2026, [2602.03137](https://arxiv.org/abs/2602.03137)). [Fato] UPN proposals + SAM2 masks + DINOv2 features, with graph diffusion to rescore boxes. CD-FSOD averages, training-free (Table 3): **25.3 / 31.3 / 31.6 nAP at 1 / 5 / 10-shot**, above fine-tuned CD-ViTO (29.6 at 10-shot), but still below the fine-tuned "Mixture" method (39.8). COCO 10-shot 44.0 nAP. About **2.4 s per image on an A40**, so not CPU-interactive. In the NTIRE 2026 report, team NTR found that FSOD-VFM **generalised better than fine-tuned GroundingDINO** on the test domains. Licence chain (UPN) unverified.
- **CD-FSOD challenges.** [Fato] NTIRE 2025 ([2504.10685](https://arxiv.org/html/2504.10685v1)): the open-source track was won by MoveFree (GroundingDINO + MoE + self-training); the closed-source track by X-Few (CD-ViTO / DINOv2 with instance feature caching), at 125.9 against a 91.0 baseline. NTIRE 2026 ([2604.11998](https://arxiv.org/html/2604.11998v1); test sets RUOD, CARPK, CarDD): the winning recipe was **fine-tuned GroundingDINO, pseudo-labels and synthetic data**. SAM 3 was used by some teams. 1-shot remained the bottleneck. Scores are weighted sums, not mAP.
- **RF100-VL** (NeurIPS 2025 D&B, [2505.20612](https://arxiv.org/html/2505.20612v4)). [Fato] Table 2, 10-shot, 100 datasets: fine-tuned GroundingDINO **33.6**, YOLOv8 20–24, MQ-GLIP image-only **6.4**, Gemini 2.5 Pro 9.8. On the CVPR 2025 FSOD challenge (RF20-VL subset), the winner reached 50.4 AP (Table 3). Message: **visual prompting without fine-tuning is weak out of domain; light fine-tuning wins**. SAM 3 (36.5) is now the best published 10-shot entry on full RF100-VL.

### 2.2 Visual in-context segmentation
- **GF-SAM** (NeurIPS 2024 spotlight): training-free DINOv2 + SAM, **58.7 mIoU on COCO-20i** 1-shot (above Matcher's 52.7 and SegGPT's 56.1), with a single round of mask generation, so faster than Matcher. [Fato, [2410.06964](https://arxiv.org/abs/2410.06964)]. Licence not checked.
- **INSID3** (CVPR 2026, [2603.28480](https://arxiv.org/abs/2603.28480)): **frozen DINOv3 only**, no SAM. Reports **+7.5 mIoU** over prior work on one-shot semantic, part and personalised segmentation, with 3× fewer parameters [Fato, abstract]. ViT-S, B and L are supported, and the README notes a faster 768 px input. Best fit for **amorphous regions** (no instance prior from SAM) [Estimativa]. Code Apache-2.0; weights under the DINOv3 licence.
- **FSSDINO** ([2602.07550](https://arxiv.org/html/2602.07550)): DINOv3 prototypes with Gram refinement, multi-class. The authors argue that **SAM 2 and SAM 3 are not drop-in solutions for class-aware few-shot segmentation** [Fato, abstract-level]. **Open-V** ([2606.09474](https://arxiv.org/html/2606.09474v1)): SAM 3 combined with CLIP centroids. I did not read the numbers of either paper.
- SegGPT and Painter: older (2023). SegGPT is still strong on COCO-20i (56.1). PerSAM successors are superseded by GF-SAM and INSID3 [Estimativa].

### 2.3 SAM 3 ecosystem
[Fato] SAM 3.1 (March 2026) speeds up video only. Fine-tuning is documented ([README_TRAIN](https://raw.githubusercontent.com/facebookresearch/sam3/main/README_TRAIN.md)) and uses 1008×1008 input. **EfficientSAM3** ([2511.15833](https://arxiv.org/abs/2511.15833)) distils the 461.8M encoder into RepViT, TinyViT and EfficientViT students; it is research-grade. A community OpenVINO export reports about **8.5 s per image on CPU** (FP32) — community figure, unverified. [Estimativa] SAM 3 is GPU-only for interactive use; CPU is acceptable only as a background batch job in the queue.

### 2.4 Test-time adaptation (TDA, DPE, BoostAdapter)
[Fato] These methods are all **CLIP-classification** cache or prototype adapters driven by text class names (TDA CVPR 2024, DPE and BoostAdapter NeurIPS 2024). The NeurIPS 2025 benchmark "Illusion of Progress" ([2506.24000](https://arxiv.org/abs/2506.24000)) finds **limited gains over early methods** and accuracy gains that **come at the cost of trustworthiness** (calibration and OOD detection).
[Estimativa] Low value for the host app: they need text class names, which "concepts without a common name" lack, and they adapt on unlabelled stream data that the user already labels. A labelled prototype memory does the same job more safely. **Skip.**

### 2.5 Continual learning with pre-trained models
[Fato] Survey: Zhou et al., IJCAI 2024 ([2401.16386](https://arxiv.org/abs/2401.16386)). The PILOT toolbox (revised 2025-03) implements SimpleCIL, RanPAC, EASE, L2P, DualPrompt and CODA-Prompt ([2309.07117](https://arxiv.org/abs/2309.07117)). The survey flags **unfair comparisons** caused by pre-training overlap with the benchmarks.
[Estimativa] For a local tool that keeps all labels, rehearsal-free CIL is unnecessary. Use SimpleCIL / RanPAC-style prototype memory (instant), plus periodic full retraining. RanPAC's random projection with a ridge-regression head is a cheap upgrade over plain prototypes: closed-form, CPU, seconds. I found no 2025 survey that changes this conclusion.

### 2.6 Few-shot and zero-shot anomaly detection
[Fato] AnomalyDINO is still the reference for 1-shot on MVTec (I found no 2025 paper clearly beating 96.6 on MVTec 1-shot). It is in Anomalib, which now also ships **FoundAD** (few-shot), **AnomalyVFM** (zero-shot) and **MH-PatchCore** (streaming memory, relevant to continual use).
**MuSc** (ICLR 2024): zero-shot, scores test images against each other; README reports 97.8 classification AUROC on MVTec. Requires a batch of unlabelled test images, and its licence is unverified.

---

## 3. Conclusions

### 3.1 What changed relative to #729
1. **New best option for detection and instance segmentation from examples: training-free SAM + DINO matching with a growing reference memory** (No-Time-to-Train, FSOD-VFM). Out of domain, these beat or match fine-tuned DE-ViT and CD-ViTO (CD-FSOD 22–32 vs 25–30) and need **no training**, so they suit "keep learning" by adding references. #729 lacked this line.
2. **Amorphous regions: DINOv3-only in-context segmentation (INSID3) and GF-SAM** surpass Matcher and SegGPT; INSID3 removes the SAM instance prior, which suits stains, textures and opacities.
3. NEU-DET wording corrected (12.8 is CD-ViTO, not the best); Matcher's +29.2 is over PerSAM-F; the YOLOE licence conflict is resolved (AGPL); SAM 3 LVIS mask AP: cite 48.5 (Table 1); PatchCore 99.6 is a full-shot "up to" figure (83.4 at 1-shot); AnomalyDINO is not best on VisA 1-shot.
4. SAM 3.1 exists (video speed, same licence). Anomalib has added several DINO and foundation-model anomaly methods.
5. TTA (TDA, DPE, BoostAdapter): not useful here. The challenge data (NTIRE 2025/26, RF100-VL) confirm that **light fine-tuning plus pseudo-labels** remains the winning recipe once there are tens of labels.

### 3.2 Ranked candidates for the host app
| Rank | Task | Candidate | Licence | Size / CPU | Why |
|---|---|---|---|---|---|
| 1 | Classification + continual memory | **DINOv2 (or DINOv3) embeddings + prototype/k-NN + RanPAC-style ridge head** | DINOv2 Apache-2.0 (avoid XRay/Cell weights, which are non-commercial); DINOv3 custom Meta licence | ViT-S/B, CPU fine | Instant, no forgetting; SimpleCIL/RanPAC evidence |
| 2 | Anomaly / defects | **Anomalib AnomalyDINO** (plus PatchCore; MH-PatchCore for streaming) | Apache-2.0 (DINOv2 weights Apache) | ViT-S 21M, CPU ok | 1-shot 96.6 MVTec; only normal images needed |
| 3 | Detection + instance seg by example | **SAM 3 / 3.1 with exemplars**, plus 10-shot fine-tune once labels exist | SAM License (research ok; commercial needs legal review) | 0.9B, GPU; CPU only as a queued batch job (~s/img) | Best published 10-shot on RF100-VL (36.5) and ODinW (71.8) |
| 3b | Same, training-free with growing references | **No-Time-to-Train** (Apache code; SAM2 Apache + DINOv2 Apache) | Apache chain, the cleanest for commercial | SAM2-L + DINOv2-L, GPU | CD-FSOD 22.4 with no training; references = memory. FSOD-VFM is stronger (31.6) but its UPN licence is unverified |
| 4 | Amorphous regions / semantic seg | **INSID3** (DINOv3 in-context) → then a **dense linear head on DINO patches / smp fine-tune** | Apache code + DINOv3 licence | ViT-S/B possible; GPU recommended [Estimativa] | +7.5 mIoU over SAM-based in-context methods; no instance prior |
| 5 | Periodic retraining (detection) | **RF-DETR Nano–L** (DINOv2 backbone) as an Apache alternative to Ultralytics YOLO | Apache-2.0 (XL/2XL PML) | Small models; GPU for training | Avoids AGPL; built to transfer to RF100-VL-type domains |
Fallback: OWLv2 image-guided (Apache-2.0, 0.2B, CPU feasible but weak: MQ-GLIP image-only scored only 6.4 on RF100-VL, which suggests image-only prompting is weak out of domain [Estimativa by analogy]).

### 3.3 Hype check
- "Visual prompt alone solves new domains": **hype**. RF100-VL MQ-GLIP image-only scores 6.4; NEU-DET stays below 24 for every method; 1-shot is the bottleneck in both NTIRE challenges.
- "TTA keeps the model improving by itself": **hype**. The NeurIPS 2025 benchmark shows limited gains and worse calibration.
- "SAM 3 understands any concept": **partly hype**. Strong with exemplars on natural images; RF100-VL 10-shot is 36.5 AP; text prompts accept only simple noun phrases; FSSDINO argues SAM 3 is not drop-in for class-aware few-shot segmentation.
- "PatchCore 99.6 with few images": **misread**. 99.6 needs the full normal set; 1-shot is about 83.
- "Training-free beats fine-tuning": **mixed**. Training-free wins at 1–5 shots and may generalise better (NTIRE 2026, team NTR); with tens of labels, fine-tuned methods ("Mixture" 39.8 on CD-FSOD, challenge winners) still lead.
- "Few-shot COCO numbers transfer": **hype**. FSOD-VFM scores 44.0 on COCO but only 7.2 on NEU-DET.
