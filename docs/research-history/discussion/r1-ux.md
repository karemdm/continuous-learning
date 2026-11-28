# r1 - Product/UX: few-shot + continual learning in ActiveLabel (issue #729)

Role: product/UX designer. Read-only. Labels: **[Fato-UI]** = read in the UI code (path); **[Proposta]** = my design; **[Decisao]** = needs the owner's call.
UI code actually read (all under `src/activelabel/web/static/js/` unless noted): `cv/project.js`, `cv/stepper.js`, `cv/annotations.js`, `cv/preannotate.js`, `cv/curation.js`, `cv/uniqueness.js`, `cv/similarity.js`, `cv/models.js`, `cv/model_picker.js`, `cv/compare.js`, `cv/queue.js`, `cv/activities.js`, `cv/grid.js`, `cv/training.js` (licence dialog only), `shell/widgets.js`; i18n `src/activelabel/i18n/pt.json` (keys `step.*`, `pre.*`, `md.*`, `queue.*`, `tasks.*`, `tr.*`, `cur.*`, `uniq.*`, `sim.*`); `web/static/app.css` (grep only). Research and MLOps reports read in full.

## 0. What the current UI looks like (facts that constrain the design)

- Six steps in two groups: Dados (Imagens, Anotacoes, Curadoria) and Modelo (Divisao dos dados, Treinamento, Modelos) [Fato-UI: `cv/project.js` STEPS, `cv/stepper.js` STEP_GROUPS]. There is **no** top-level "Pre-anotar": it is a tab of Anotacoes (tabs: Resumo, Pre-anotar, CVAT, FiftyOne, Arquivos) [Fato-UI: `cv/annotations.js` l.~315 `tabsView`]. Tabs are remembered per project in localStorage.
- Pre-annotate tab = one form (Modelo, Task, Imagens [Sem anotacao | Nao revisadas], Dispositivo, collapsed "Ajustes da pre-anotacao" with classes + options), then "Para revisar" (per task: Revisar no CVAT / Revisar no FiftyOne / Aceitar como estao), then history table with "Repetir" [Fato-UI: `cv/preannotate.js`]. Model select shows `m<N> . label . metric value . Atual`; public models are in the list too.
- **"Nao sei" already exists as a concept**: `Confianca minima` ("Abaixo dela a imagem fica sem rotulo") and `Vantagem minima sobre a segunda classe` (`margin`) [Fato-UI: `pre.threshold_cls`, `pre.opt.margin`, `pre.opt_hint.margin` in pt.json]. The empty result message already tells people that models trained on few images give low scores (`pre.result_none_long`).
- Models step: cards `m<N>` with metric, test value, note, "Tornar atual", "Pre-anotar com este", downloads (.pt/.onnx), delete; public models have a "Publico" badge and no metrics; compare table across cards (`cv/models.js`, `cv/compare.js`). `md.intro` already says "O modelo atual e o usado a seguir".
- Curadoria: blocks in a vertical stack: analysis notice, actions bar, histograms, **Unicidade block** (button, status, then sort/filter controls that act on the shared image grid), **Mapa de semelhanca** block, then the grid with chips and a selection toolbar (`cv/curation.js`, `cv/uniqueness.js`). This is the exact pattern an "active learning" block should copy.
- Grid thumbnails already carry tags (`.thumb-tags`, `.tag`) and a score badge (`.thumb-uniq`), and the lightbox has a side panel with issues and uniqueness (`cv/grid.js` l.69-73, l.190-198).
- Queue: top-bar button + Alt+Q panel; rows show kind, project link to the step, "Rodando | Na fila . Nº", `done/total` progress, Cancel. **No ETA.** Only `HEAVY_KINDS = training, preannotate, analyze, export` are listed; other kinds do not appear [Fato-UI: `cv/queue.js` l.14, l.20 `STEP_OF`]. Per-project activity strip in `cv/activities.js` (`jobStep()` maps kind to step).
- Licence UX precedent: Ultralytics AGPL dialog with plain-language paragraphs, link to the text and a confirm checkbox; the family stays visible but disabled "with the reason" until accepted [Fato-UI: `cv/training.js` l.413-505, keys `tr.licence_*`, `tr.family_licence`]. Public models show a one-line licence hint inside the add dialog (`md.public_license`). Downloads are said to be temporary per run (`md.public_license`: "baixados na pasta temporaria ... apagados no fim").
- Layout: the page uses `--page-max`; panels use cards; paragraphs are capped at 72ch but forms are full width (`app.css` l.125, l.193). New blocks must use the existing grid/`.pre-section`/`.callout`/`.tr-badge`/`.ds-empty`/`.progress` classes, no new top-level layout.
- Language rule: in pt, terms such as embedding, GPU, task, job, batch, dataset stay in English.

## 1. Where it appears (reuse, no new top-level screen)

Decision: **no new step and no new tab.** The feature is "a new kind of model", so it lives where models are made, used and judged:

| Moment | Existing screen | What is added |
| --- | --- | --- |
| Start | Anotacoes > Resumo | A one-line smart banner when the project has enough human labels and no usable model (see 1.2). It only opens the Pre-anotar tab pre-filled. |
| Make + use | Anotacoes > Pre-anotar | New model group "Por exemplos" at the top of the model select; the same form, one more summary line ("Exemplos"), the same review block. |
| Judge | Modelos (cards) + Divisao dos dados (reference) | Card badge "Por exemplos", metric with interval and n, verdict line; "Tornar atual" shows the verdict. |
| Choose what to label next | Curadoria | New block "Proximas imagens a rotular" beside Unicidade; it sorts the existing grid and creates a task from the selection. |
| Watch | Fila (Alt+Q) + activity strip | One pipeline row per run, with phases. |
| Label / review | Anotacoes > CVAT / FiftyOne (existing) | Unchanged in phase 1; see gap G1 (labelling and reviewing 30-500 whole-image classes in CVAT is slow). |

Why not a new screen: users already know "Pre-anotar -> revisar -> aceitar"; a separate "Few-shot" screen would duplicate model choice, device, queue and review, and force people to learn that "few-shot models" and "models" are different things (they are not: it produces an `m<N>` card).

### 1.1 Journey: "I labelled 30 images of a new concept" to "it keeps improving"
Assumptions: whole-image classification (phase 1), 3 classes (mancha A, mancha B, normal), 30 images labelled and pulled back from CVAT or imported, 470 unlabelled, DINOv2 small cached after the first use. Clicks counted from the project page, labelling/review work inside CVAT not counted.

| # | User does | Screen | Clicks | System shows |
| --- | --- | --- | --- | --- |
| 0 | (existing) labels 30 images, brings them back | CVAT/FiftyOne tab or Arquivos | existing flow | Step bar: Anotacoes "30 imagens anotadas . 3 classes" |
| 1 | Opens the banner "Voce tem 30 exemplos em 3 classes. Pre-anotar o resto por exemplos" | Anotacoes > Resumo | 1 | Pre-annotate tab opens with model "Por exemplos", last task, scope Sem anotacao already chosen |
| 2 | First time only: leaves "Guardar o modelo de imagens neste computador (~90 MB)" ticked | same form (inline note, no modal) | 0-1 | Licence line "DINOv2, Apache-2.0" |
| 3 | Clicks **Pre-anotar 470 imagens** | same form | 1 | Pipeline row in the queue: Lendo imagens -> Aprendendo dos exemplos -> Sugerindo -> Conferindo |
| 4 | Waits (can leave the page) | Fila / activity strip | 0 | "Lendo imagens 120 de 470 . cerca de 1 min" |
| 5 | Reads the result: "Confiantes 301 . Incertas 79 . Nao sei 90" and per-class counts | Pre-anotar | 0 | The step bar marks Anotacoes "pede atencao" (existing behaviour for pre-annotated) |
| 6 | Reviews: **Revisar no CVAT** (existing) or **Aceitar como estao** + confirm | Para revisar | 1 (+1) | Reviewed labels join the examples on the next update (rule in 4.3) |
| 7 | Opens Curadoria, block "Proximas imagens a rotular": **Sugerir 20** then **Criar task** | Curadoria | 3 (tab, suggest, create) | Grid sorted by "modelo mais incerto"; new task appears in Imagens and CVAT tab |
| 8 | Labels the 20 in CVAT, pulls back (existing) | CVAT tab | existing | banner on Pre-anotar: "20 rotulos novos desde m3" |
| 9 | **Atualizar e pre-anotar** | Pre-anotar | 2 (tab + button) | m4 created, conference result shown with verdict vs m3 |
| 10 | Models: reads verdict, **Tornar atual** (or not) | Modelos | 2-3 | Confirmation only if the verdict is not "Melhor" |

Totals: first pre-annotation **2-3 clicks**; each later round **about 7 clicks** plus labelling. Acceptable; the cost is in labelling/reviewing, see G1.

### 1.2 Smart banner rule (Anotacoes > Resumo and Pre-anotar empty state)
Show only when: at least 2 classes with at least 3 human-labelled images each, no pre-annotation run in the last session, and no model of the project supports the project task. Dismiss per project (localStorage, like the existing tab memory). Never auto-start.

## 2. Components per phase (aligned to MLOps P1-P5)

Naming used in the UI (pt / en) is in section 5. Every number shown is measured by the server (counts, queue progress), never hard-coded.

### P1 - embeddings + examples model for whole-image classification
1. **Model select group.** In `cv/preannotate.js` `modelSel`: an `optgroup` "Por exemplos" / "From examples" above trained ones. The entry for a not-yet-created model reads "Novo: aprender dos meus exemplos" and becomes `m<N> . Por exemplos . 38 exemplos` after the first run. Trained and public models stay as they are.
2. **"Exemplos" summary line** under the select (new, `.pre-section`, read-only): chips per class with counts: `mancha A 12 . mancha B 8 . normal 10`; a class under 5 gets the `.tr-badge` "poucos" with a tooltip "Com poucos exemplos as sugestoes tendem a errar mais nesta classe." No target number is promised.
3. **Button label carries the consequence**: "Pre-anotar 470 imagens (cria m1 com 30 exemplos)". Reuse `pre.start_one/other`. A second checkbox appears only when it matters: "Incluir os 5 rotulos novos (cria m5)" ticked by default, never silent.
4. **Pipeline progress** (replaces the single `.pre-live` line for this model kind): a 4-item list, current one bold: `Lendo imagens 120 de 470 . ~1 min` -> `Aprendendo dos exemplos` -> `Sugerindo` -> `Conferindo`. The queue panel shows **one** row "Pre-anotacao por exemplos" with `done/total` of the current phase and the same ETA text; the internal jobs `embedding`/`memory`/`gate` are not separate rows. ETA rule: show "cerca de N min" only after 5 s and 5% of the work, round to the minute, and write "calculando" before that; if the estimate is unreliable (rate varies more than 2x) show nothing instead of a wrong number. Needs queue API to return `eta_seconds` (MLOps already has `scheduler.remaining_seconds`); `cv/queue.js` HEAVY_KINDS/STEP_OF/`job.kind.*` must include the new kinds.
5. **Result block** (extends `lastOutcome()`): three counts with icon + text (not colour only): `Confiantes 301`, `Incertas 79`, `Nao sei 90 (ficaram sem rotulo)`; per class counts; link "Ver as incertas" opens the grid lightbox sorted by margin. Raw probabilities are never shown as percentages (see 3).
6. **Models card** (`cv/models.js card()`): badge "Por exemplos" (same style as "Publico"), facts line `38 exemplos . 3 classes . DINOv2 pequeno`, metric with interval (P2), note field as today. Hide the `.pt`/`.onnx` buttons and the "Tamanho" fact; replace with the muted line "Sem arquivo de pesos: usa o modelo de imagens e os seus exemplos" (same pattern as `md.public_weights`).
7. **Empty states** (all use `emptyState()` from `shell/widgets.js`):
   - no labels: "Para pre-anotar por exemplos, rotule algumas imagens de cada classe. Va para CVAT ou FiftyOne." [Ir para Anotacoes]
   - one class only: "So ha exemplos de 'mancha A'. Rotule tambem imagens que NAO sao 'mancha A' (por exemplo, uma classe 'normal')."
   - a class with 0-1 example: "Faltam exemplos de 'mancha B' (1 de no minimo 2)." Start disabled with `aria-describedby`, same as `pre-start-hint`.
   - nothing unlabelled: existing `pre.start_none`.
8. **Weights download notice** (no modal): see 3.4.
9. Device select stays (`Dispositivo`), default "auto"; the hint adds "A leitura das imagens e o passo mais lento; o resto leva segundos."

### P2 - fixed validation, verdict, active-learning suggestions
1. **Reference set ("Conjunto de conferencia")**. Shown in the result block and the Models card, not in a new place. If none exists: callout in Pre-anotar "Ainda nao da para medir. [Reservar 20% dos exemplos para conferencia]" with a preview dialog: `6 imagens: 2 mancha A, 2 mancha B, 2 normal. Elas nao ensinam o modelo; so medem.` One confirm. The same flag is a badge on the matching Divisao dos dados version ("Conferencia fixa"). With fewer than 30 labelled images offer **"Validacao cruzada (usa todos os exemplos)"** as the explained alternative, and say in the verdict that it is less comparable between versions.
2. **Metric with interval** on the card and in the verdict: `F1 macro 0,78 (intervalo 0,61 a 0,90) . 24 imagens`. Drawn as a short horizontal range bar (inline SVG like `histogram()` in `cv/curation.js`) plus the text; the compare table (`cv/compare.js`) gets the interval and `n` in the cell tooltip and a per-class row with n; a class with fewer than 5 conference images prints "poucas imagens para medir" instead of a value.
3. **Verdict** (a `.pre-note` with icon + words; the three states below are the only ones):
   - "Melhor que m3": interval of the difference is above zero.
   - "Sem diferenca clara em relacao a m3": "Com 24 imagens a diferenca e menor que a incerteza. Mais exemplos ajudam a decidir." (wording replaces "inconclusivo", which is jargon).
   - "Pior em 'mancha B' (-0,08)": names the class.
   The verdict shows next to **Tornar atual**; if not "Melhor", the existing `confirmDialog` opens with the verdict text and a "Tornar atual mesmo assim" button; the choice is recorded. No automatic promotion, ever.
4. **Curadoria block "Proximas imagens a rotular"** (copy `uniquenessBlock` structure: title, intro, action, status, controls). One strategy by default ("Equilibrada: incertas e variadas"), N = 20 (editable), a `Mais opcoes` details with "So as mais incertas" and "So as mais diferentes". Actions: `Sugerir 20` (light job, seconds, needs the examples model's embeddings) -> grid shows the 20 selected with the order badge `#1..#20` (reuse `.thumb-uniq` slot) and the sort option `Mais incerta primeiro` is added to the existing sort select; then `Criar task com estas 20` (reuses the task creation and CVAT send flow) or `Selecionar` (existing toolbar). If no examples model exists: `.hint` "Precisa de um modelo por exemplos. Pre-anote primeiro." linking to the tab (same pattern as `uniq.needs_map`).
5. **Rounds history**: small line under the block, one row per round: `Rodada 1 . m1 . 30 exemplos . F1 0,62 (0,41 a 0,80)` ... with a mini range chart. No trend arrow and no "melhorou" unless the intervals separate; otherwise "dentro da incerteza".
6. **Banner "Rotulos novos"** on Pre-anotar and Modelos: "20 rotulos novos desde m3. [Atualizar e pre-anotar]". It is a suggestion; it dismisses itself when m4 exists.

### P3 - exemplars for detection/instance (SAM 3, OWLv2) [see critique: do after anomaly]
1. Model group "Por exemplos (objetos)" visible only for detection/instance/semantic projects; on GPU-less machines the entry is disabled with the reason "Precisa de GPU" (same disabled-with-reason pattern as `tr.family_licence`).
2. Pre-annotate settings reuse the existing `Ajustes` details (classes, confidence); add one sentence in the intro: "Usa as caixas ou mascaras que voce desenhou como exemplos."
3. Result shows the same Confiantes/Incertas/Nao sei at object level; review stays in CVAT/FiftyOne.
4. **Licence/access dialog** (3.4) opens only when the person picks a gated model.

### P4 - anomaly (defects from normal images)
1. Model group "Defeitos (a partir de imagens normais)". Needs a class the person marks as normal: field `Qual classe e o "normal"?` (select) and the count of normal images.
2. Output: heat map overlay in the lightbox (new layer, toggle "Mapa de calor") and an image-level badge `Anomalia 0,91`. One control: a **sensibilidade** slider with live preview text "com este valor: 12% das imagens marcadas, 94% das normais ficam de fora" computed on the conference set; default chosen by the server, no raw threshold shown.
3. Verdict uses AUROC with interval; label it "capacidade de separar normal de defeito" in the tooltip, not the acronym alone.
4. Region output becomes a polygon pre-annotation of a class "defeito" (existing review flow).

### P5 - retrain suggestion
Banner (never automatic): "Ha 120 rotulos revisados desde o ultimo treino. Treinar com todos? [Abrir Treinamento]" linking to the Training step with the recipe prefilled; result is a normal run and goes through the same verdict as a card.

## 3. Cross-cutting UX rules

### 3.1 Uncertainty
- Three levels, always icon + word + position, never colour alone: **Confiante / Incerta / Nao sei** (thresholds decided on the conference set; margin-based, matching `pre.opt.margin`). Raw probabilities stay out of the UI: on a few dozen examples they are not calibrated, and a "93%" invites over-trust.
- Thumbnail tag in the grid (`.thumb-tags`): the class name; incertas get the tag "Incerta"; Nao sei images carry no label (state unchanged: "Sem anotacao").
- Lightbox side panel: "Por que esta classe?" shows the **3 nearest labelled examples as thumbnails** with their classes ("parece com estes"). This is the cheapest and most convincing explanation for a prototype/k-NN model and costs one extra query. Also "Segunda opcao: mancha A".
- Review order in the results list: incertas first (the reviewer's time goes where it matters).

### 3.2 The "Nao sei" threshold (one knob)
- Reuse `Confianca minima` + `Vantagem minima` already in Ajustes; do not add a third control.
- Replace the raw number as the main control by a **single slider "Quantas imagens o modelo deve arriscar?"** from "Poucas e certas" to "Muitas e arriscadas", with live preview computed on the conference set: `Arrisca 78% das imagens . acerta 94% (88% a 98%) das que arrisca`. The raw values stay in the Ajustes details for people who want them (and in the run history `runSettings()`).
- Default set by the server from the conference set (e.g. precision target), not a constant. When there is no conference set: default is conservative and the preview says "nao medido".

### 3.3 Evaluation results
- Fixed set named in the UI as "Conferencia" (kept apart from the existing "Validacao" and "Teste" of Divisao dos dados; see the naming table). Always show `n` images and per-class `n`.
- Verdict wording as in P2.3; always "contra o modelo atual (m3)" and "contra o conjunto de conferencia v2". If the conference set changed: "Nao comparavel com m3: o conjunto de conferencia mudou." (greys the verdict).
- Copy rule: say "medido em 24 imagens", never "o modelo acerta 78%".

### 3.4 Licence and gated weights, minimum friction
- **Apache weights (DINOv2, OWLv2):** no dialog. One inline line in the form on first use: "Modelo de imagens DINOv2 pequeno (~90 MB, licenca Apache-2.0). [x] Guardar neste computador para os proximos usos." Default ticked; a "Onde ficam / apagar" link goes to the same place as the training-environment size (`shell/features.js`). Because every iteration of this feature needs the backbone, **a temporary per-run download (current policy #643) would make each "Atualizar" re-download ~90 MB: the persistent cache must be a phase-1 decision, not phase 3.**
- **Gated weights (SAM 3, DINOv3):** never default. The entry appears in the select under "Avancados", disabled with the reason "Pede licenca da Meta e conta no Hugging Face" (the `tr.family_licence` pattern). Clicking "Configurar acesso" opens **one** dialog with three numbered steps on the same screen, not a wizard: (1) "Pedir acesso no Hugging Face" [link]; (2) "Colar o token de leitura" (password field, stored in the OS keyring like the annotation tool credentials, never shown again, one "Remover" button); (3) the plain-language licence summary + link + the same confirm checkbox as the AGPL dialog ("Li a licenca SAM e a aceito para este workspace"). One button "Aceitar e baixar (~3 GB)". If the workspace is organisational, add a single muted line: "Pode ser preciso aprovacao da TI." Research-use note: "Uso de pesquisa. Para outros usos, consulte a sua organizacao." Do not repeat these notices after acceptance except in the model card footer ("Licenca: Meta SAM").
- Free fallback always offered next to it: "Alternativa sem cadastro: OWLv2 (mais fraco)". Do not promise parity.

## 4. Anti-patterns to avoid

1. **Promising accuracy**: no "90% de acerto", no green big number, no "pronto para producao". Always interval + n + "no conjunto de conferencia".
2. **Hidden auto-promotion** and silent re-fits: every new `m<N>` is created by a click whose button text says so; `Tornar atual` is always manual; no background "learning" after reviews.
3. **Too many knobs**: do not expose head type (prototype / k-NN / logreg), backbone size, k, shrinkage, coreset size, strategies list, projection dimension. The server picks (prototype below ~10/class, ridge/logreg above) and records the choice on the card. Exposed: model, task, scope, device (existing) + the single "arriscar" slider.
4. **Bulk-accept contaminating the examples** (see G4): "Aceitar como estao" must not silently turn model guesses into ground truth.
5. **Two nouns for one thing**: "memoria", "snapshot", "versao", "support set", "gate", "round" in the UI (section 5).
6. Showing raw probabilities as percentages; colour-only status; a progress bar with a made-up ETA.
7. A new top-level screen, a new step in the stepper, or a new job panel; a modal per notice (licence only when the person chose a gated model).
8. Treating "Nao sei" as a class that can be trained or exported; it is the absence of a label.
9. Pretending region/defect tasks are solved by whole-image classification: label the P1 feature "classifica a imagem inteira" in the hint.
10. Letting the model-card clutter grow without bound: older "Por exemplos" cards beyond the latest 3 fold under "Mostrar N versoes anteriores" (same `details` pattern).

## 5. Naming (pt / en) and conflicts

| Concept | Avoid | Use pt | Use en | Note |
| --- | --- | --- | --- | --- |
| The artefact the user sees | "memoria", "few-shot model" | **Modelo por exemplos** (badge "Por exemplos") | **Example-based model** (badge "From examples") | It IS a model: card `m<N>`, appears in the Pre-annotate select and Models. "Memoria" would suggest a second kind of object and clashes with "modelo atual". |
| The labelled images feeding it | "support set" | **Exemplos** | **Examples** | "30 exemplos" |
| Updating | "continual learning", "fit", "snapshot" | **Atualizar** ("Atualizar e pre-anotar") | **Update** | The new card is `m<N+1>`. Never "versao": that word is already the noun of Divisao dos dados (`status.versions`). |
| Fixed validation | "reference", "gate" | **Conjunto de conferencia**, "Conferencia" | **Check set** | Distinct from Validacao/Teste of the splits; may reuse the frozen split version underneath. |
| Verdict | "gate passed" | **Melhor / Sem diferenca clara / Pior** | **Better / No clear difference / Worse** | |
| Abstain | "unknown" | **Nao sei** (result count), image stays "Sem anotacao" | **Not sure** | Not a new image state, to avoid a clash with "Sem anotacao" (`pre.scope_unlabeled`). |
| Active learning | "active learning round" | **Proximas imagens a rotular**; "Rodada" only in history | **Next images to label** | The word "task" stays the CVAT task. |
| Concept | "conceito" | **classe** | **class** | Keeps the project's `classes` vocabulary. |
| Technical terms | | embedding, GPU, task, job | | stay English in pt per the rule. |

i18n keys to add (all with pt and en, tests `test_keys_used`/`test_error_texts` apply): `pre.group_examples`, `pre.examples_line`, `pre.examples_few`, `pre.start_examples`, `pre.phase.embedding/learn/suggest/check`, `pre.eta`, `pre.result_conf/uncertain/unsure`, `pre.banner_examples`, `md.badge_examples`, `md.examples_facts`, `md.no_weights_examples`, `md.verdict.better/same/worse/not_comparable`, `md.metric_ci`, `cur.next_title/intro/suggest/create_task/needs_model`, `tr.licence_sam_*`, `job.kind.embedding`, `job.kind.examples`, `queue.eta`.

## 6. CRITIQUE of the MLOps and research proposals (product view)

### 6.1 Too complex for phase 1 (cut or hide)
- Three heads (`prototype`, `knn`, `logreg`) in `memory.py`, thresholds, `class_weight`, bootstrap: keep one internal head chosen by data size; it is not a user choice. Ship **prototype + ridge/logreg only**, no k-NN toggle.
- API surface of 13 routes and **four user-visible verbs** (embed, fit, snapshot, gate). The user needs one verb ("Pre-anotar") plus "Atualizar" and "Sugerir". Collapse embedding -> fit -> predict -> evaluate into **one pipeline job** with phases; keep the internal jobs, hide them from the queue.
- `cv/memory.js` as a new panel in Models: unnecessary; extend `cv/preannotate.js` and the Models card. (`preannotate.js` is already 419 lines: put the new blocks in a new module, e.g. `cv/examples.js`, imported by it, rather than a new tab.)
- Backbone catalogue exposed (`dinov2_vits14/b/l`, later SigLIP2/DINOv3) with a picker: default small, one "Qualidade maior" option under Ajustes at most.
- `anomaly` and `exemplars` as separate API families with their own thresholds in P3/P4: the UI must present them as just more model kinds in the same select.
- HF token endpoints (`/fewshot/token`) and a cache management API in P1: needed only when a gated model is chosen; cache consent is needed in P1 though (see 3.4).

### 6.2 What is missing for the user
- **G1: labelling/reviewing is the bottleneck, and it lives in CVAT.** For whole-image classes, 30-500 images through CVAT is many round trips. Without an in-app "assign class to selected images" action (the Curadoria grid already has selection) and a native review grid for classification (group by predicted class, sorted incerta first, bulk "confirmar/mudar classe"), the loop in 1.1 steps 6-8 is the weak link. **[Decisao]** Recommend a small "Rotular aqui" (classification only) as part of P1/P2, with provenance = human.
- **G2: "abstract objects" are often regions.** P1 is whole-image classification; a user with a stain on part of a surface will not get a localisation and may not understand why. Say so in the form hint, and plan the **semantic path (dense head on DINO patches, INSID3-like)** as the abstract-region feature, ahead of SAM 3.
- **G3: where does the "normal" class come from?** Anomaly and abstention both need negatives; the UI should prompt for a "normal/outro" class early (empty-state wording above).
- **G4: feedback loop.** `Aceitar como estao` marks model guesses as reviewed (`pre.accept_text`: "passam a contar como revisados (podem entrar em um treino)"). MLOps says the support set is human labels only, but does not say whether accepted guesses count. If they do, one bulk click lets the model teach itself its own mistakes. Proposal: examples = labels a person created or edited; bulk-accepted ones are excluded by default and shown as "9 aceitos em massa (nao usados como exemplos) [Usar tambem]".
- **G5: no explanation of a prediction** (nearest examples, second choice). Cheap and high value (3.1).
- **G6: no stop/undo**: cancel exists in the queue; add "Desfazer esta pre-anotacao" (remove the run's unreviewed labels) since a bad run of 470 images is a real cost.
- **G7: small-n honesty in the UI.** MLOps has the bootstrap but no wording and no per-class n; section 3.3 supplies it.
- **G8: first-run time and size.** First run downloads weights and imports torch (10-30 s start-up per job per MLOps); the UI must say it as phases, not freeze.
- **G9: the persistent weights cache is treated as an optional P3 decision**, but it determines whether the iterative loop is tolerable (3.4).
- **G10: no wording for CPU-only users** (the owner's machine may have no GPU). Disabled-with-reason entries and the "mais lento" hint must exist from P1.

### 6.3 Phase order
- Keep P1. Make P2 (conference set + verdict + suggestions) the real second deliverable: without it the product cannot say whether an update helped, which is the point of "continual".
- **Swap P3 and P4**: anomaly (AnomalyDINO-like, CPU, Apache, no gated licence) before SAM 3. For "defects and amorphous regions" the research shows SAM 3/box detectors stay weak (CD-FSOD NEU-DET 12.8 to 23.7 mAP; 1-shot is the bottleneck) while anomaly from normal images is the best-evidenced route; SAM 3 adds GBs, GPU, gated weights, a token and a licence dialog for the weakest fit to "abstract". Put SAM 3 last, optional.
- P5 (retrain suggestion) can stay a banner; do not build presets in this cycle.

### 6.4 Research candidates: cut for the product
Cut: TTA (TDA/DPE/BoostAdapter: need text names, no gain), YOLOE (AGPL, plus the app already has an AGPL licence dialog), DINO-X / T-Rex2 (cloud API, data leaves the machine), Matcher (academic-only licence), FSOD-VFM (licence chain unverified), GF-SAM (licence unchecked), No-Time-to-Train and INSID3 for the first release (two large backbones / DINOv3 gating). Keep as the shortlist: DINOv2 prototype + RanPAC-style ridge (P1/P2), own AnomalyDINO (P3), dense DINO patch head (later, abstract regions), OWLv2 fallback and SAM 3 (last, optional).
Research also confirms the message the UI must carry: visual prompts alone are weak out of domain; **light fine-tuning with tens of labels wins**. So the UI should present the examples model as a **starting point that accelerates labelling**, and the P5 "treinar com todos" banner is part of the story, not an afterthought.

### 6.5 Naming conflicts found
- "memoria" vs "modelo" (section 5): MLOps' `memory`, `memory_models`, `source: "memory"`, `memory/state.json` are internal names; the UI must not leak them. Rename the internal `source` to `examples` to keep code, API and UI aligned.
- "versao": Divisao dos dados uses it (`status.versions`); MLOps uses "dataset version", "snapshot", "model version". In the UI: datasets have versions, models have `m<N>`, nothing else.
- "reference" (frozen dataset version) vs the existing Validacao/Teste vocabulary: one name, "Conferencia".
- "gate", "reference", "round", "support", "coverage" are engineering words; map as in section 5. "Cobertura" in particular becomes "quantas imagens o modelo arrisca".
- The existing "Atual" model means "the one used next" (`md.intro`); do not overload it with "aprovado". The verdict is information, not state.
- The queue shows kinds by `job.kind.*`; adding `embedding`/`memory`/`gate` would show three rows for one action and use jargon in the Fila: one row, "Pre-anotacao por exemplos".

### 6.6 Smaller UI/consistency notes for implementers
- `cv/queue.js` `HEAVY_KINDS` and `STEP_OF`, `cv/activities.js` `jobStep()` and `RUN_KINDS`, and `cancelPath()` need the new kinds or the jobs are invisible/uncancellable; the queue currently has no ETA field.
- New buttons/controls: 44 px touch targets, `aria-describedby` for disabled reasons, `aria-live` region for phase changes (the `live` p in `preannotate.js` is the model).
- Keep wide layout: the "Exemplos" chips, result counts and rounds history go in a two-column grid on wide screens (form left, result/verdict right), one column under 760 px, like `.sim-body`.
- Tests that apply to every new string: pt/en parity, `test_keys_used`, pt purity (technical terms in English by the rule above).
- Content generated with AI support; the wording and clicks counts are proposals for review by the product owner.
