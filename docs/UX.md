# UX and visual design

How Continuous Learning looks and behaves. Behaviour is bound by [ARCHITECTURE.md](ARCHITECTURE.md); models and
their evaluation are in [models/](models/README.md). Screen text is shown in English; the pt-BR UI uses the same
structure and keeps technical terms in English (dataset, embedding, batch, epoch, frame, grid, checkpoint, few-shot,
fine-tuning).

This document describes the application as it is.

---

## 1. Principles

**Words.** One word per thing, on every screen, in pt and en. *Images kept to measure* ("reservadas para medir"): the
labeled images the model never learns from, used only to measure it; their hidden labels are *reference labels*
("rótulos de referência"), and "reference" is used for nothing else. *Current* ("atual") is the version that suggests, on every
screen: the one a person pinned with Make current, else the version the learning wrote last, the *latest* ("mais
recente"); a version is *pinned* ("fixada") only by Make current. A *score* ("pontuação") is a number a model gives or a measure reaches; a *note* ("nota") is
only a comment a person writes. A *run* ("execução") is one learning, from start to end, paused, cancelled and failed
ones included; a *version* ("versão", m10) is the model a finished run made (the next number, not the run's), the one that suggests
and is measured. Runs and Versions each say so in one line. The *validation examples* ("exemplos de validação") are the part of the examples a fine-tuning sets aside while it trains, to pick its best epoch; they are never called "check" (that word is only for Check labels) and are not the images kept to measure, and the run card says so. Jargon (macro-F1,
accuracy, recall, n, embeddings, head, LoRA, ONNX) gets a one-line gloss where it first appears. The
leave-one-out figure of a version that learns from examples is called "on its own examples" and is never shown as
the measure. In Runs, a line says that n falls when images leave the measure, and Compare says that only the images
both versions answered count. The counts of the Label segments never change when "Include images kept to measure"
is ticked. Learn again on its own starts as soon as the new examples reach its number, also when the person turns
it on with the number already reached.

Word choices, one per concept (pt / en), kept by the texts and listed here so the next text uses the same one:
taking something away follows one rule: **Delete / Apagar** destroys data (a box, a shape, all boxes of an image, a version, unused weights; never "excluir"), **Remove / Remover** takes an item off a list, a group or an image and keeps the data elsewhere (a class from a filter, a version from the queue, a tag or a mark from images, the label of an image, which Undo brings back; never "Tirar"), **Move to trash / Mover para a lixeira** sends images or projects to the trash, where they can be restored, and **Clear / Limpar** empties caches and work files the app rebuilds; training is "treinamento" (the action is "Treinar"), never "treino"; a result the app saves is a *version* ("versão") named m1, m2 (the article is feminine in pt, "a m2"), and *model* ("modelo") is only the learner in general, so no text says "modelo m2" or "v2"; the model's answers are *suggestions* ("sugestões", Activity phase "Sugerindo para as imagens"), not predictions; images that left the measure "left the measure" (never "the evaluation"); the Export dialogs say "Os originais no app não mudam" / "The originals in the app are not changed"; learning from examples is "aprende pelos exemplos"; boxes are "caixas" (not "bounding boxes"); the folder where the app keeps its data is "pasta de dados" in pt (the English UI says workspace); the link to the Learn button is named like the button, "Aprender e sugerir" / "Learn and suggest"; a training run is "execução" in pt (the Runs tab is "Execuções"), never "run"; and pt never translates the terms kept in English (no "lote", "grade", "agrupamento", "quadro", "época", "etiqueta"). In Curation: the full-screen view of a cluster, a region or the selection is the *gallery* ("galeria"); the filters of the Data list kept under a name are *saved filters* ("filtros salvos", never "views" in pt); the switch of the map is *Show clusters* ("Mostrar clusters", cluster stays in English); the first tool is *Select* ("Selecionar", never "Clicar"); and leaving images out of teaching and measuring is *Exclude* ("Ignorar", never "excluir"). Keep the terms other texts already set: *validation examples* ("exemplos de validação"), "One folder per class" and "Keep mask images with their photos".

1. **A button says what happens**: verb + object + consequence ("Fix uncertain suggestions (12)", not "Annotate").
   No one-word label when the action has an object.
2. **Every result says where to look**: each count is a link that opens the grid already filtered
   ("79 uncertain -> Show uncertain").
3. **The model never promotes itself.** A new version is born from a click whose button says what it creates;
   "Make current" is always manual.
4. **Uncertainty = icon + word + position**, never colour alone, and no raw percentage for tiny n.
5. **Colour is calm**: neutral greys, one blue for every primary action, fixed semantic colours (ok, warning, error,
   info). The area colour is only a small accent on the navigation ("I am somewhere else").
6. **Full width**: panels (list | tool | context); no narrow centred column. Prose is capped at 72ch; grids and
   forms use the whole screen.
7. **Every dialog has a visible way out**: the X, plus a "Close" text button beside its actions when it has some (a dialog with no action shows the X alone and no footer); Esc closes, focus returns to the trigger.
   Browser Back or Forward closes the open dialog, so it never stays over another page.
8. **Few clicks**: the main path of each screen is one large primary button, always in the same corner (bottom right
   of the action panel; a fixed bar on mobile).
9. **Small-n honesty**: always "measured on 24 images", with an interval and n per class.
10. **One heavy process at a time per device**, with honest ETA.

---

## 2. Core loop

```
 Data --> Label --> Learn --> Review suggestions --> Evolve
   ^                                   |                |
   +---------- (new images) <----------+----------------+
              the model grows with every turn
```

**LoopBar**: a strip pinned under the project bar with the five steps and a live number each:

`1 Data 412 images` > `2 Label 43 examples` > `3 Learn round 3` > `4 Review 12 to fix` > `5 Evolve v3 better than v2`

- The recommended next step has a ring and the tag "Next". It is a suggestion; any step can be opened.
- Under it, one state sentence (`aria-live`): "The model (v3) learned from **43 examples**. **12 new** since this
  version. [Learn from the 12 new]".
- The LoopBar shows only the steps that exist (data, not disabled ghosts). Until Evolve exists the counter
  is **Round N**; versions `v<N>` and "Make current" belong to the Evolve area.
- The "next step" card follows a deterministic rule, never automatic: not enough examples -> Label; examples but no
  model -> Learn; pending uncertain suggestions -> Review; at least N new examples since the current version ->
  Learn (update); a new version with no verdict applied -> Evolve.

---

## 3. Navigation and shell

The application has two levels. **Application pages** are not about one project: **Projects** (`#/projects`, the
home) and **App settings** (`#/settings`). Everything else belongs to a project and lives under
`#/p/<id>/<section>`:

| Section | Address | Accent | Question it answers | State |
|---|---|---|---|---|
| **Overview** | `#/p/<id>/overview` | blue | "Where is this project and what is the next step?" | built: the next step, the counts and the tasks |
| **Data** | `#/p/<id>/data` | teal | "Which images do I have?" | built |
| **Label** | `#/p/<id>/label[/<task>[/<job>]]` | violet | "How do I teach the model?" | built; opens on a task or a job |
| **Models** | `#/p/<id>/models/<tab>` | amber | "Does the model know enough?" | built: Train, Runs and Versions (4.2) |
| **Evaluate** | `#/p/<id>/evaluate` | magenta | "Is the model good enough?" | built: the images kept to measure, the measure of a version and the learning curve (4.2) |
| **Settings** | `#/p/<id>/settings` | neutral | "How is this project set up?" | built: annotation types, classes, rename and delete |

Learn, Review and Evolve are not areas: learning belongs to Models, reviewing suggestions to Label, and the history and
measurement of the model to Models and Evaluate (see 4.2, 4.3 and 4.5).

**Addresses.** An address names one page, so reloading it, bookmarking it and sending it all work: opening
`#/p/p0001/label/2/3` lands on job 3 of task 2 of that project. A project that does not exist shows "Project not
found" with a link to Projects (the page is still the shell). The first addresses of the application (`#/data`,
`#/label`, `#/label/<task>/<job>`, `#/overview`, `#/models`, `#/evaluate` and `#/projects/<id>`) are rewritten to the
new ones with the project opened last, without adding a step to the history; with no project opened they lead to
Projects. An incomplete address (`#/p/<id>`) opens Overview.

**Sidebar** (232 px, 56 px collapsed): the application on top (**Projects**), then the **Project** block with the project
switcher and the six sections, and **App settings** and the collapse button at the bottom. An item is 32 px, 13 px
text; the active one has a grey fill, a 2 px marker and its icon tinted in the colour of its section (the colour is
nothing else: the top bar is neutral and the page title and primary buttons are the same everywhere).

- The **project switcher** shows the name of the open project; it opens a menu with a search box and the projects,
  newest first, and **All projects** at the bottom. Choosing a project keeps the section.
- **Collapsing**: the button keeps the choice in the browser. The sidebar collapses by itself only below 1280 px,
  and the same on every section (Label gets its width from the right panel, 280 px or a share of a wider window up to 360 px, and a narrow gutter, not from the navigation); there the button opens it over the page for a moment (Esc, a click outside or a choice closes it).
  Collapsed items keep their names as tooltips and in the accessible name.
- Below 768 px the sidebar is a **drawer** opened by the menu button of the top bar, with a scrim; Esc closes it.

**Top bar** (48 px, neutral, one line): the **breadcrumb** (Projects / the project / the section; every crumb but the last is
a link; on a phone only the project name), the **annotation type switcher** (only when the project has two or more
types; it replaces the old switchers of the pages), the **activity** button, the **language** toggle (EN | PT, two
segments, the one in use marked), the **theme** button (one button that cycles System, Light and Dark; its icon shows
the theme in use and its tooltip names it and the next one), the **help** button ("?", also on phones) and
the **menu** (App settings, with a gear, where the project's Settings have the sliders; shortcuts). Under 768 px the
language toggle and the theme button leave the bar and the menu offers theme (System, Light, Dark) and language
(Português, English) as choices again. The activity button (a pulse line, never a turning arrow, which reads as reload)
beats and shows a count while the queue has running or waiting work and lists them: one row per job with what it does and, when the job names it, the step it is in
("Learning · Predicting the images"), the project in its own column and a badge with the state and the
percentage of that step ("Running · 16%"; no percentage while the step has no size, as when the server measures or
writes a version). The label may wrap; a job that
names no step, or one the app has no word for, shows only what it does. It reads the queue every few seconds while the
page is visible. A job that runs or waits has its progress bar, the time left and **Pause** on the Activity page too (a running
job that cannot go on from where it stops asks first, saying it would start again from the beginning), and
the chip that lists them is named "Running and waiting" like the panel. Under them the panel lists the last 3 jobs that
ended, paused ones included: a paused one says what it kept (a training, the epochs it finished out of all of them) and has **Resume**. The panel and the Activity page list the running and waiting jobs first, then the
ended ones by the time they ended, newest first, one row per action: the embedding a learning or a suggestion reads
first is in the row of that action, and every ended row (done, cancelled or failed) says how long it ran, its
earlier attempts and steps included. The jobs the app starts by itself for a page a person opened (the check of the images, the preparation of click segmentation that downloads nothing, a comparison) are left out of the panel, the Activity page and their counts, unless they fail: an error stays listed. A row opens where its job shows (a learning its run; the embedding of the images and the
map the Map tab of Data, a check its Curation tab). A learning, by examples or by training, has one name in every row, "Learning"
("Aprendizado", also while it runs), and the badge says whether it is done, cancelled or failed; a
measure is "Version measure" ("Medida da versão"). A running learning has that one name on every screen, with the step it
reports and the count and time left of that step: the learn panel of Data and Label ("Learning · Reading
the training examples", "9 of 31 · up to about 19 min left"; one line on Label), the next step of Overview and the
steps of Models, which stay on reading while a learning by examples reads its examples. A cancelled or interrupted job that kept what it had done shows **Resume**, which puts it
back in the queue to go on from what it kept (a training, from its last complete epoch: the epoch under way when it
paused starts again, and its Pause button says so). A job that went on after a restart or a resume says so while it waits
or runs ("This process stopped before the end and started again", or "Resumed where it stopped: 24 of 72
were already done" when it kept the images it had done); once it ended, its row says how it ended.

**Phones** (under 768 px): a **bottom bar** with Overview, Data, Label, Models and **More** (Evaluate, Settings, Projects
and App settings); outside a project it shows Projects and App settings. Targets are 44 px and the page has no
horizontal scroll at 375 px.

**Help** (the "?" button): a dialog written for a person who opens the app for the first time. It names the screen on
display, says in one sentence what it is for and in one what to do there; on a project page other than Overview it
adds that the next step of the project is always at the top of Overview, with a link to it. Then the loop in five
numbered lines, each with the area where it is done (Data, Label, Models, Label, Evaluate), and a line that the
model gets better with every turn. **Keyboard shortcuts** at the foot opens the list of shortcuts once the help has
closed. The texts are `ui.help.*`; the help names screens and buttons, never internals.

**Shortcuts**: `g` then `o`, `d`, `l`, `m`, `e` or `s` go to Overview, Data, Label, Models, Evaluate or Settings of the open
project; `?` lists the shortcuts. They never fire in a text field or dialog, are matched by the physical key and are switched off in
App settings. On Label the letters search the classes, so the sequences do not work there: use the sidebar.

**Command palette**: `Ctrl + K` (`Command + K` on a Mac), or the search button of the top bar (the way in on a phone and
when the one-key shortcuts are off), opens a dialog with one search box over the **commands** of the screen on display
and the **projects**. A command is a shortcut or a keyless action of the registry (`shell/hotkeys.js`, one list for the
`?` dialog, the palette and the handlers): Go to Overview, Data, Label, Models, Evaluate, Projects, Settings, App
settings, Help, Keyboard shortcuts, and on Label **Copy previous** (`Shift + D`) and **Choose what to copy** (`Shift + S`). The
actions of the page are commands too: **Learn and suggest** (Data, Label, Models; the main learn button has this name in every type, and the notices that point to it use it too), and on Data the items of **Import**
and **Export** (an import waits while another runs; a command that the page cannot do now says why, as its button
does). Inside a project the palette also lists its **classes** (a class opens Data with that class) and, from two
characters, **images by file name** (up to 8, read from the server after a short pause; one opens Data on that
image). Each result sits under its kind (Commands, Projects, Classes, Images) and shows its keys (not on a phone); a project names its annotation types and marks the open one with "Current". Typing filters by name (case and accents
ignored, best matches first, at most 40 shown), the arrows move, Enter or a click runs the result, and a line says how
many results there are (always visible under the list). It is a light panel without a title or X: Esc, a click on the backdrop and Back close it,
the focus returns to where it was, and it leaves the page when it closes. It never opens from a text field or over
another dialog. The texts are `ui.palette.*`.

**Change keys** (App settings > Shortcuts, `shell/keymap-settings.js`): one row per shortcut with one key (the `g`
sequences change their second key; Ctrl + K, `?`, Copy previous and Choose what to copy too), showing its keys, **Change** and
**Reset**, and **Reset all keys** under the list. **Change** waits for the next key (Esc or Tab cancels; Enter, Space
and Esc cannot be given), matches the **physical key** (`event.code`, so it works on ABNT2 and other layouts), works at
once in the `?` dialog, the palette and the handlers, and is kept in this browser (`cl.keymap`). A key another command
already has (same key, Shift, Ctrl and first key) is refused with a line that names that command; nothing changes
until a free key is pressed. A line under the list (`role="status"`) says what happened, the buttons are 44 px on
touch and the focus returns to the row's Change button. The remapped keys never fire in a text field. The keys of the
Curation map (V, B, L, H, 0, C), the errors of a version in Evaluate (J, K, 1 to 5, H), Compare (X) and the sample of
**Accept the Likely** (1, 2) are listed too, named with their place ("Similarity map: Lasso"); they work only there, so
they clash only with a key of the same place or of the whole app, and the key lists and hints of those places show the
new key (`WIDGET_KEYS` of `shell/key-catalog.js`, matched by `isHotkey`). The texts are `ui.keymap.*`.

**Current project**: the project of the address is the current one, and the last one opened is remembered in the browser
(only its id; the name is read again from the API, so a rename is never stale). The old addresses use it.

---

### 3.1 First run and empty states

First open (no projects): three cards side by side (stacked on phones): "1 Pick what to find", "2 Label about 30
images", "3 Let the model suggest". Buttons **Create my first project** and **Example project** (a
downloadable public dataset with source and licence shown, cancel keeps nothing; not inside the wheel; see below). The example is a small sample with no near-copies of each other: a few images teach, a few are kept to measure and most come with no label, so Label, Learn, Review and Evaluate can be tried in minutes.

New-project dialog (one screen, three fields): Name; "What do you want to do?" with three large cards (image
classes first; the other annotation types are shown disabled until they exist); Image folder (optional).

**Templates.** A template keeps the annotation types, the classes (name, colour, description, order), the labeling instructions and the settings of each type of a project, and never images, labels or versions; it is one plain file in the home folder (`templates/<id>.json`) that reuses the keys of `project.json` where they overlap. **Save as template** is in the actions menu of a project (Projects): a dialog with a preview of what is kept, a name (the project's by default; unique ignoring case) and an optional description. In the New project dialog, **Start from** (shown only when there is a template or another project) offers **An empty project** (the default), the saved templates and **Another project's classes**; choosing one shows its classes before anything is created, puts the cards of the annotation types away (the types come from the source) and keeps the name and description fields. **App settings** lists the templates (name, annotation types, number of classes, a **Delete** with a confirmation that says projects already made from it stay as they are). A template also brings the type settings; another project's classes bring the types, the classes and the instructions only.

First use of a backbone: an inline note (no modal) in Learn: "The first time, this downloads the image model
(about 90 MB, Apache-2.0) and keeps it in the workspace. [Where it is / delete]". One dismissible contextual tip
per area, remembered per project; never a blocking tour.

Empty state pattern: icon + one sentence + one primary button + one link.

| Where | Text | Button |
|---|---|---|
| Data, no images | "This project has no images yet. Drop a folder here or choose files." | **Choose files to copy in** and **Import a folder** |
| Label, no classes | "Create the classes the model should recognise. Include a 'normal' or 'other' class." | **Create class** |
| Label, one class | "Only 'stain A' has examples. Also label images that are NOT 'stain A'." | **Go to unlabelled images** |
| Learn, too few | "'Stain B' needs more examples (1 of at least 2)." Disabled button with `aria-describedby` | **Label more** |
| Review, no suggestions | "The model has not suggested anything yet. Learn from your examples first." | **Go to Learn** |
| Review, all done | "All reviewed. The 12 corrected labels can now teach the model." | **Learn from them** |
| Evolve, one version | "Only v1 exists. Comparison starts at v2." | **Label more examples** |
| Queue empty | "Nothing running." | n/a |

### 3.2 Projects and the project page

**Projects** (`#/projects`): a table by default with the columns name (a link, with the description under it),
type, classes (a row of small swatches, the names in their titles and in the text read by screen readers, and the
number), images, labeled (count and percentage of the type worked on), updated and an actions menu (open, rename,
edit description, change type, **Export project**, **Delete project**). Above it, a search (name and description, all words),
a sort (updated, name, images; kept for the tab, a new visit starts with the newest first) and a **List | Tiles**
switch (remembered in the browser). A tile is
280 px wide: name, two lines of description, type badge, swatches, counts and the update date; the whole tile
opens the project. 40 projects fit in two screens at 1440 x 900. On phones a row becomes three lines (name; type and
classes; counts and date). A project that was just created opens on its Overview, whose next step says what to do first
(the toast only confirms); one that was just renamed or described is highlighted, scrolled into view and focused, so
the result shows where the person looks. Folders of the workspace that are
not readable projects are listed apart, in a small warning with the translated reason; they never break the list.

**Export project** and **Import a project** move a whole project as one `.zip` (a backup, a colleague, a move to
another machine). **Export project** (row menu) is one dialog: a sentence of what goes in (classes, labels, images kept to
measure, tags, versions and runs; no local path, no user name), the **Folder** (typed or chosen with **Browse**, as
in the imports; it must exist and be outside the workspace, the warning about a system folder is the same) and two
check boxes, both off: **Include the images** (without them the file is small and the imported project says its
images are missing) and **Include the weights of the versions**; once ticked, the licences of the weights are listed
under it, one line per version (`m2 · family: licence`, with **for research only** when it applies). A project
without weights keeps that box off and says so. The file is named after the project and never replaces a file.
**Import a project** (header, an icon under 480 px so the three buttons keep one row) asks for the `.zip` (typed or
**Browse**, which lists `.zip` files) and always makes a new project (`Name (2)` when the name is taken).
Both run as jobs: the card under the header shows the phase ("Checking the file…", "Restoring the project…",
"Restoring the images…"), the files done and **Cancel export** / **Cancel import** with its consequence (nothing is
left). When it ends the card becomes a one-line strip: "Project exported to Flowers.zip" with the folder, or
"Project imported as Flowers (2)" with **Open project**; **Details** opens what was written or restored and what was
left out, by reason, and an import from a file without images says how many images the new project misses (or that
the app already had them). Importing the same image files into that project later puts them back: they are counted
as **restored**, not as duplicates. Until then Label and the Data viewer say that the image's file is not in the app
and how to bring it back. A refused file (not an archive, a newer format, a damaged file) says why in the
dialog or in the card, and that nothing was imported. The list is read again and the new project is highlighted.
**Hide** removes the strip until the next archive.

**First run**: with no projects the page shows the three steps of the loop as cards side by side (stacked on
phones): 1 **Create a project** (marked "Next step", with the large button
**Create my first project**, and beside it **Example project**), 2 **Import images** and 3 **Label a few**
(dashed, "Coming up").

**Example project** (also a button in the header of the list): a dialog with one card per example: its name,
what it is, how many images and which classes, its author, a link to the **Source** and a link to the
**Licence**. **Download and create project** asks first, in the same dialog the model weights use (what it is, the
licence, the source, the size of the download in MB or GB, where it is kept, that nothing of the person's is uploaded).
After the consent a dialog shows
the percentage of the download with **Cancel download** (closing the dialog cancels too, and nothing is kept).
The file is checked against the pinned checksum before it is used; a file that is not the expected one is deleted.
Then the app makes a classification project whose classes are the folders of the dataset, imports the images
with their classes like any import with classes and opens its Data page. An example that is already downloaded
shows **Create project** and needs no new download; a name that is already taken gets a number. The size is shown only in the consent dialog, not on the card.
The catalogue is `ml/examples/<id>.json` (address, `sha256`, `bytes`, `licence`, `source`, folder of the classes, and the images it keeps: `labeled` with their class, of which `teach` per class teach and the rest is kept to measure, and `unlabeled` with no label).

**New project** is one dialog: Name, Description (optional) and the annotation types (*Type*) as a compact list with a checkbox on each line. Classification, detection, segmentation and anomaly can be chosen. Segmentation is one
type, "Outline objects and regions": the person draws each object, and whether a model gives separate objects or the
class of each pixel is chosen when training or exporting. Errors come from the API codes (`name_empty`, `name_taken`, `name_too_long`) and are written next to the
field that caused them; Enter in the name field sends once a type is ticked (no type is ticked when the dialog opens:
while none is, Enter says so and moves the focus to the types); the focus starts in the name field. There is no image
folder field: images are imported in Data.

**Overview** (`#/p/<id>/overview`): the name as the title with one context line (description and annotation types),
then, from top to bottom, the **next step** (one flat band with a title, one sentence and the buttons **Open Data** and
**Open Label**; the primary one follows the rule), three **numbers** (images, labeled as `36 / 60` with a thin bar,
classes; tiles are units, so they have a frame), and two columns: the **tasks** as a small table (name, images,
jobs, progress bar and percentage, **Show images**, **Label**) and the **classes** with their images and a link to
manage them. For a 4-class project the page fits one 1440 x 900 screen; on phones the columns stack and the tables
scroll sideways. Images that keep a hidden reference label (a labeled dataset imported with "Teach with some and keep
the rest to measure") are not work to be done: the "to go" count leaves them out, and when every one of those is labeled the step is **Ready to learn** with **Open Models** as the primary
button (**Every image is kept to measure** when all of them are references). Once the type has learned versions and nothing is left to label, the step is **Make the first version current** while its only version is not current (there is nothing to choose among; the sentence names it, and says that until a version is current each new learning replaces the suggestions), **Choose a current version** while several exist and none is current (**Open Models** opens Models > Versions, to compare them and make one current, in both) and **Up to date** once one is (with **Open Data** as the primary button, to add images); **Open Models** uses the cube of the sidebar and the bottom bar, and a button that starts a learning (**Ready to learn**, the goal reached) uses the sparkle of the Learn button of Data and Label. While the last learning of the type can go on (it was paused, or interrupted when the app closed), the step is **Learning not finished** with **Resume learning** as the primary button (it goes on from where it stopped, never a second learning beside it); in Label, Data and Models > Train the Learn button becomes **Resume learning** with **Start over** beside it, and the "Learn first" hint asks to resume it. Every screen counts the progress the same
way, labeled images out of the images a person can label, that is all the images less the ones kept to measure ("59 of 128 labeled (46%)": Overview, Label, Data, the task tables and the Projects list). The sentence of the next step speaks of a class, of boxes or of regions, by annotation type. In Settings, the classes of a segmentation project are introduced without a "normal" class (the rest of the image is background), and when some images are kept to measure the table says that its Images column leaves them out.

**Settings** (`#/p/<id>/settings`): the title "Settings" with the project name below it, then **General** (name,
description, dates, and **Edit name and description**), **Annotation types** (two parts: **In this project**, a table with
classes, labeled and a bar, and apart, under **Types you can add**, a quiet list of dashed rows with a short hint and
**Add this type**, so an addable type never reads as a second type of the project; only types that exist can be
added, the ones that arrive later are not listed; **Add this type** acts at once, with no confirmation, because an empty type is as easy to remove as it was to add, and a type with labels asks before it goes), **Classes**, **Geometry issues** (only when the project has a boxes or masks type: the thresholds of
the checks of 4.1 that its types read, each with its default written under it, "Very small object, under this % of
the image" 0.05 %, then for boxes "Boxes of one class that overlap more than" 0.9, and for masks "Tiny piece of a mask, under this many pixels" 16 and "Mask in tiny pieces, from this
many pieces" 5; **Save** and **Back to the defaults**;
the Label strip, the Data chip and the import reports read them) and, last, the
**Danger zone** with **Delete project...** (the same confirmation as the Projects row menu, see **Deleting**
below). Nothing on these pages is a card inside a card. Annotation types, Classes and the danger zone appear together, once the page has read what the types need, so nothing moves under the pointer after it is shown.

**Deleting** a project, a task or a job always opens a confirmation that first reads what goes and writes it as a
short list: the images (with their files, thumbnails and embeddings), the labels, the reference labels kept to
measure the model and the suggestions of a model (lines with nothing are left out, except the images). A task or a
job moves its images to the project trash like the selection bar does (they can be restored there with their labels
and suggestions; the dialog and its button say how many go to the trash). A
**job** delete adds that the later jobs move up by one number. A **project** delete (Projects row menu and Settings
danger zone) keeps its button off until the person types the name of the project, and says the project goes to the trash
of App settings (the `trash` folder of the workspace), where it can be restored (its files stay in the store; when another project has its name by then, Restore asks for a new name, proposing "Name (2)", and restores it under that one). An option, off by default, deletes the trash copy
instead, together with the project's embeddings and thumbnails and the downloaded weights that no remaining version uses; it is refused while a job of the queue runs. While a job of the
queue (an import, learning, a training, a prediction) uses the project, the dialog opens with the reason
in words ("a training is running", never a job id) and the button off, before anything is asked or sent, and nothing
is deleted; the same holds for a task or a job. The button of a delete is disabled while it runs, so a double
click sends once; **Close**, the X, Esc and a click outside leave everything as it was.

**Deleting images has two choices.** Deleting the selected images (one or many) opens a dialog with **Move to trash** (the default: the images leave the project but keep their labels and suggestions, and can be restored) and **Delete for good** (the labels go and, when no other project lists the images, the files, thumbnails and embeddings; it cannot be undone); the main button names the choice; the toast of a move to the trash offers **Undo** for eight seconds. **Trash**, at the start of the header buttons of Data (it shows only while the trash holds images, so its coming does not move the others), (and, when every image is in the trash, **Open the trash (N images)** on the empty page) opens the images moved to the trash with a thumbnail each: tick some and **Restore selected** (each comes back in the job and task it was in, with its labels; a task the trash emptied comes back with its name and jobs) or **Delete selected for good**, or **Empty trash**. Every one of these is refused, with the reason in words, while a job uses the project. A project with images in its trash that is deleted for good loses them too. The images API gives each image an `image_state` (`active`, `trashed` in the Trash list; `excluded` is reserved for the curation exclusions, which share this field).

**Curation** and **Map** are the third and fourth tabs of Data (**Tasks | Images | Curation | Map**, in pt **Curadoria** and **Mapa**; the open tab is remembered per project and named in the address, `?tab=curation` and `?tab=map`) and look after the images the project has. They share one selection: what is picked on the map is the selection of Curation too, and the other way round. Curation holds the scope, the check chips and the panel of the active check, with the selection line, the action bar and the grid of the selected images under that panel; Map holds the scope, the search by text (backbone and box), the map with its side column (the cluster buttons, the Regions panel and the selection line) and, right under the map on the full width, the action bar and the grid of the selection. Opening an image in Label and coming back (Back of the browser) returns to the same tab, check, scope, selection and image. Curation opens with a **Scope** select (all tasks, or one task: the tiles, the lists, the picks and the selection follow it; when the scope changes, the images of other tasks leave the selection and the selection line says how many) and one **tile** per check, each a toggle with an icon, a count, a short label and a thin bar of its share of the images: **Leaks** (a group of near-copies that holds an image taught and an image kept to measure), **Duplicates**, **Similar** (for review only, never a leak), **Possible mislabels** (labeled images whose class clearly disagrees with the nearest labeled images and a head; each row says why, with the probabilities of both classes and how many of the most similar images have the suggested one; classification and anomaly; its list loads more rows as it scrolls; while a large project is checked again it says so and keeps the last check, marked as from before the latest labels, until the new one is ready), **Unusable** (unreadable, missing or changed files), **Odd shape**, **Dark or bright**, **Blurry** (each with sliders for its limits; under each slider a line gives the limit and the count at its value, "Sharpness below 25: 6 images", updated after a short pause), **Diverse picks** (how many to pick, then images far from what is taught and from each other; it works before any model exists) and **Excluded**. A check that has not run says **Not run** (Leaks, Duplicates and Similar until the embed job has made their groups), and the health checks start with **Check the images**. Before the images are embedded, the panels of the checks that need embeddings and the map say so and offer **Embed the images**, the embed job of the project (it asks first when the weights are not downloaded yet, naming the licence and the size). Below the tiles the panel of the active check lists group cards (up to six thumbnails with the role of each: Taught, Kept to measure, Unlabeled; the image kept comes first and is a taught image when the group has one, else one kept to measure, else an unlabeled one; **Select group** and **Exclude all but one**) or rows (thumbnail, what the check says, **Select**); the Excluded check lists the excluded images of the scope 50 at a time with Previous and Next and "1–50 of 700", each row with a tick, **Select all** for the page, then **Select all N excluded images** for every page, and **Restore N** for the ticked ones (the whole list of the scope when every one is ticked). Selecting images shows a line ("11 selected: 4 taught, 1 kept to measure, 6 unlabeled; 2 classes among the taught ones", without the parts that are zero), the **action bar**, sticky at the bottom: the **×** that clears the selection, **Label N** (the primary action), **View images** (the gallery, below), **Role ▾** (**Use as examples** and **Keep to measure**, which ask first and say how many images change and that the measure of the versions made before stops being comparable), **More ▾** (**Send to review** for the images that wait for an answer to a suggestion, **Open in Images**, **Save as region** and **Create tag**) and **Exclude N ▾** with its reasons, in red (**Restore N** in the Excluded check). Every button has a one-line help in its tooltip and every menu item under its name; an item that would change nothing stays visible but disabled with its reason ("None has a suggestion.", "All are already kept to measure."), and one that changes only some of the images says how many ("3 of 10 change"); the actions act on the images ticked in the grid, else on the whole selection and the grid of the selected images (the first 500; a click on an image opens the lightbox, with the arrows and **Open in Label**; Ctrl, Shift, its check box and Space tick it), with a line above it that names the scope and where the selection came from ("Scope: Task 2. Selection: Cluster 3 (41 images)") and, on each thumbnail, the boxes and shapes as in Images (following its **Show labels** switch) and a chip of its finding (Leak, Duplicate, Possible mislabel: Y, Blurry...; "+n" when it has more). With nothing selected, the line in Curation says to select a group or an image in the check above (the chips already lead to every check), and the line of Map says to pick a cluster or draw on the map (with the clusters hidden, to pick a point or draw a region, never naming a cluster). A class of an image kept to measure is never shown. Nothing is applied by a check on its own. The **gallery** shows the images of a cluster, a region or the selection full screen, over the map: it opens with **View images**, a double click on a cluster (Select tool), Enter on a cluster button or on the check box of a region, and **Show images** in the menu of a region (each selects that group first). Its head says "Cluster 1 · 10 images", has the role split as filter chips (**Taught**, **Kept to measure**, **Unlabeled**, each with its count; pressed again it shows them all), the **Show labels** switch of the grid of Images (a type of boxes or shapes; the same switch, kept per project), the sizes **S M L** (L by default), the previous and next group and **Back**; its body is the image grid with large thumbnails (two columns on a phone) that draw the boxes and shapes as in Images, a suggestion dashed and its bottom is the same action bar as the map. A click or Enter opens the lightbox; the arrows, Home, End, PgUp and PgDn move; every image of the group starts ticked and Space takes one out or puts it back (the bar acts on the ticked images); **[** and **]** go to the previous and next group (cluster or region); Esc closes it and gives the focus back to the cluster button or the region of the group shown (in Curation, where the map is hidden, to what opened it). The arrow keys, Home and End move between the four tabs of Data. The Map tab shows the **similarity map** with a side column beside it (below it under 1100 px): the cluster buttons, then the **Regions** panel. **Widths**: at 1440 px and more the tiles of Curation become one compact row of chips (two rows when the names do not fit); on Map the map fills the width and the height of the window (the room the window has left under its head and toolbar, at least 480 px), and a 22 rem side column holds the cluster buttons, the regions and the selection line, the bar and the grid following on the full width; from 1100 to 1439 px the map and the side column share the row 3 to 2, the map filling the height; under 1100 px they stack and the map is a square of at most 640 px. On a phone (375 px) the tiles wrap as chips, so the page never scrolls sideways, the cards take the full width, the gallery shows two columns, every tap target is at least 44 px, and the action bar stays sticky above the bottom bar as `[×] Label N · View · ⋯`: the ⋯ menu, **More actions**, holds Role, More, Restore and Exclude. The map is a canvas of dots (a taught image has the color of its class, an image kept to measure is a ring and never shows its class, an unlabeled one is grey; **Colour by** class, task, role or copies) with the clusters outlined and numbered; it opens fitted to its points (as large as the canvas allows, with a small margin), and a cluster number that would cover another moves down a line. Its toolbar is one row of three groups: the tools (a segmented control, icon and name, each with a one-line tooltip), the view (**Colour by** and the **Show clusters** switch) and the map (**Fit to view** and **Map options**, a menu with the layout line, "Layout: PCA" with "Approximate layout; UMAP groups better.", **Recompute map**, disabled with "The map is up to date." when it is, and **Install UMAP layout…** while UMAP is not installed); as the map narrows the row keeps to one line, first with the short forms of the phone (the select of Colour by alone, the switch reading "Clusters"), then with the tools as icons whose names stay in the tooltips. **Show clusters** is on by default and remembered per project (**C** toggles it on the focused map); off, the map has no hulls, no cluster numbers and no cluster list, the dots keep their Colour by colours, the saved regions keep their check boxes, **Select** picks dots only and never a cluster, and a line under the map says "Clusters hidden: draw a region on the clean map." **Select** picks a dot or a cluster (Shift adds), **Box** and **Lasso** draw a dashed *draft* (desktop and tablet), **Pan** moves the map, the wheel zooms and a double click comes back. Floating buttons at the bottom end of the canvas zoom in, zoom out and fit the map to the view, and **?** (**Map shortcuts**) lists the keys. The keys work only while the map has the focus: **V**, **B**, **L** and **H** pick Select, Box, Lasso and Pan, holding **Space** pans, **0** fits, **+** and **−** zoom, **C** shows or hides the clusters, **?** lists the keys and **Esc** closes that list, then throws a draft away, else clears the selection. The **×** at the start of the action bar clears the selection too. On a phone the toolbar is one row, **Colour by**, the switch ("Clusters") and **Map options**, and Select is the only tool. The cursor is a crosshair on the whole map frame for every tool, Pan included and while dragging; the hover tip (thumbnail and name of the dot) sits 16 px from the pointer, on the side away from the nearest edge, so it never covers the crosshair; every pick or draft fills the selection line, the action bar and the grid. The cluster list (in the side column; hidden with the clusters) selects a cluster with the keyboard (Tab reaches it, the arrow keys, Home and End move between clusters, Enter selects). Esc on the map or in the cluster list throws a draft away, else clears the selection. **Install UMAP layout…** asks first (it names the licence and the purpose, never a size) and installs; **Recompute map** makes the stored layout (UMAP when installed, else PCA). A **region** is a saved selection: **Save as region** (the name field starts with "Region N" in the language of the screen; an empty field takes that name) keeps the images the draft held, its outline and the layout it was drawn on; **Save as region** in the **More** menu of the action bar does the same without drawing (also the way from a cluster or a finding). A new region takes the next class colour in turn, and its name is drawn on the map on a plate, moved down when it would cover the name of another region. Cancel of **Edit shape** puts the saved outline back. An excluded image stays in its region: the row counts it apart ("5 images, 1 excluded") and, while the region is ticked, the panel shows it with the Excluded state; a deleted image drops out. With no region the panel says so in one line and nothing else. Its help adds "A region is an area of the map; turn it into a tag to use it in filters." Each row of the panel has a checkbox (the grid shows the union of the ticked regions), a colour, its name and count of images and a menu: **Show images**, **Rename**, **Edit shape** (handles; the handle under the pointer grows and gets a ring, the cursor stays a crosshair; **Apply** says how many images the region has now and after, and asks), **Redraw on the new layout** (when the layout changed the region keeps its images and says "Drawn on an older layout"), **Make a tag** (puts a tag with the region's name on its images; a name that exists is refused; the row then says "Tag: name") and **Delete** (only the region; an Undo toast for eight seconds). Phones show the map with Select only and list and open regions; they do not draw, and the Regions panel says so instead of asking to draw. On a phone every tap target of the tab (and the Data tabs) is at least 44 px.

**Map shortcuts** (the **?** button on the map lists the same keys; they work only while the map has the focus, and
Settings > Shortcuts can change the letters and 0):

| Key | Action |
|---|---|
| `V` | Select |
| `B` | Box |
| `L` | Lasso |
| `H` | Pan |
| `Space (hold)` | Pan |
| `0` | Fit to view |
| `+` | Zoom in |
| `−` | Zoom out |
| `C` | Show clusters |
| `?` | Map shortcuts |
| `Esc` | Discard the shape or clear the selection |

In the gallery: the arrows, `Home`, `End`, `PgUp` and `PgDn` move, `Space` ticks an image, `Enter` opens it, `[` and
`]` go to the previous and next group and `Esc` goes back to the map.


**Classes panel**: a form on one line (name, colour, **Add class**), then a dense table with one 36 px row per class
and no tinted rows: a grip, the colour swatch (click it to change the colour in a dialog with the 24 palette colours,
radio buttons, arrow keys; **More colours** opens a continuous picker, see below, or type any `#rrggbb`; "automatic" takes the next palette colour), the name (click it to rename
in place: Enter saves, Esc cancels), the number of images that have the class, and the buttons **move up**, **move
down** and **delete**. Reordering works by dragging the grip **and** with the up and down buttons (the keyboard and
touch way), and each move is announced in an `aria-live` line. Deleting a class first reads how many images have it. A
class nobody uses gets the confirmation; a class in use gets a dialog that says "N images have the class X. Move them
to another class first" with **Label N images as...** (pick the class; the ids are read from the list by class in
pages and sent to `/labels/bulk`, so nothing is loaded into the grid, and the confirmation to delete opens when it is
done) and **Show these images** (opens Data filtered by that class). In detection and segmentation the dialog counts
boxes or shapes instead ("5 boxes have the class dog") and **Move 5 boxes to...** gives them the class picked
(`/labels/move`); the list of classes then shows the boxes or shapes of each. `class_in_use` (a race) and `project_busy` are
still shown with their translated text where the person was working.

**Colour picker** (the same dialog in the new-class form and in Settings > classes): the 24 palette swatches stay the
quick choice; **More colours** (a button with `aria-expanded`) opens a saturation and brightness area, a hue slider
and keeps the hex field, all three in step. Each handle is a labelled `role="slider"` with a spoken value (for
example "Saturation 40%, brightness 80%", "210 degrees"); drag with the mouse or a finger (the pointer is captured,
so it keeps following outside the area), or use the arrow keys (1 step, Shift 10), Page Up and Page Down (10), Home
and End. The handle is a 20 px disc (28 px on touch and phones; the hue strip is 44 px high there) in the chosen
colour with the usual ring: a halo in the surface colour and a ring in the text colour (`--text` on `--surface`,
at least 3:1 in light and dark, checked in `tests/rules/test_contrast.py`), so it shows on any colour. Any
`#rrggbb` is valid; the server accepts exactly that and nothing else.

The Overview card **Progress** (title above the card, like **Labels** and **Classes**) shows a labeling goal: one
number for every class of the annotation type worked on, 10 until the person changes it with the field **Goal per
class** and **Save goal** (1 to 10000, kept per project and type in `goal.json`, so a template or an export never
carries it). It counts images that teach a class, never objects: an image counts once for each class it has, however
many boxes or shapes of it (Models > Train counts the objects, in its own words). The first row, **All classes, up to
the goal each**, adds what the classes reach (each class counts only up to the goal); each class has "12 of 10
images", a thin bar with `role="progressbar"` and its words as value text, and either
"Goal reached" or "6 missing" with the link **Label this class**. A goal is a plan: nothing waits for it and no
label changes. With at least 20 labels the card adds two quiet lines: "About 2.5 images a day over the last 7 days (an
estimate)" and "About 3 days left at that pace to reach the goal (an estimate)". The pace is the labels a person made
in the last 7 days (an import is left out) divided by 7, worked out from the time every label already stores
(`updated.at`) when the page asks for it (`GET .../pace`); nothing about the person is recorded and nothing leaves the
computer. Below 20 labels no number is shown. The card is hidden while the type has no class. Under 640 px each class takes two lines, the field
and the buttons are 44 px high, and nothing scrolls sideways at 375 px.

### 3.3 Data

**Data** (`#/p/<id>/data`) works on the project of the address; a project deleted elsewhere shows "Project not found".
The page header has the title with one context line ("61 images · 3 tasks · 36 labeled (59%)"; while an import runs it says the numbers are counted when it ends, and the tab counters are empty) and, on the right,
the **Import** menu (primary: *Choose files to copy in*, *Import a folder*, *Import a labeled dataset*), the **Export**
menu and **Learn and suggest**; the three menus are drawn again when the language changes. Under the header come the
inline banners (progress of an import, learn card, import report, export card) and two underline tabs, **Tasks** and
**Images** (each with its count; the choice is remembered in the browser, and "Show images" of a task or a job, or a
task chosen in Overview, opens Images). At 1440 x 900 the first row of images is visible without scrolling.

**Adding images** has three ways, all ending in the same progress and report: **Choose files to copy in** (the system
file chooser, many files), **drag and drop** anywhere on the page (a veil says "Drop images or a folder to copy
them in" and names the project; the images inside a dropped folder are found, the other files in it are only counted
in the report), and **Import a folder**, a dialog with one path field. The dialog says the folder is read from the
computer where the app runs and nothing is uploaded; one line under the field says to type or paste the full path or
pick it with **Browse** (described below) and which image files are read. A path the server refuses is written under
the field and the dialog stays open. When the folder in the field has two or more subfolders, a hint under it says that, if each subfolder is a class, **Import a labelled dataset** reads the class of each image from its folder name (this import brings the images without labels) and offers a button that opens that dialog; the hint is shown after the path is typed or picked and never blocks the import. Under the field a checkbox, **Keep mask images with their photos** (on by default, remembered), keeps a PNG,
TIFF or BMP that is the mask of a photo next to it (same name, `_mask`, `_gt`, `_label` or `_segmentation` ending, `masks` and `images`
folders, or a `ground_truth` tree that repeats the folders of the images as in MVTec AD; same size and only a few pixel values) with the photo instead of importing it as an image; its help text says it in one plain
sentence (when in doubt the file is imported as an image). The checkbox (here, in the labeled import and in the class folders export) shows only when the project has a Segmentation or Anomaly type; a project of classes or boxes alone is not asked about masks. For files chosen or dropped, the dialog before the upload asks it only when one of the files may be a mask (a PNG, TIFF or BMP that shares its name, or its name without a `_mask`-like ending, with another file); photos alone get only the task fields. With no images the page is one large dashed drop zone with the three buttons (one **Add images** menu on phones); once there are images
the **Import** menu sits at the top right (full width on phones).

**Browse button.** Every path field (Import a folder, Import labelled dataset, the import of boxes, polygons and masks with their folder of the images, the export folders, the project archive) has a Browse button beside it, and typing or pasting a path in the field still works. A web page cannot read a real path, so the button opens one in-app window like the Open dialog of the system, the same everywhere, served by the backend (`GET /api/browse` lists one folder, `GET /api/browse/places` gives the quick places); the server only lists and never opens a window of the system. On the left are the quick places (Home, Desktop, Documents, Downloads and Pictures where the system really keeps them, translated names included, and `/data` when it exists), the drives (Windows) and mounted volumes (Linux, macOS), and the folders chosen last for that kind of field (kept in the browser). On top: Up, the path as one button per folder, which turns into a text field (edit button, Ctrl+L or a click on the bar) where a pasted path opens at once, and a filter by name. The list shows name, time changed and type, folders first, sorted by any column (a second click reverses). Keys: arrows, Home, End, Page Up and Page Down move, Enter opens a folder or chooses a file, Backspace goes up, typing the start of a name jumps to it, Esc closes. A click selects, a double click (or a tap) opens. The picker starts at the folder typed in the field, else the last folder chosen for that kind of field, else home. Hidden folders and the folders of the operating system are not listed, and the server reads only the folder the person opened. A folder field chooses the folder shown with **Use this folder**; the image folder fields show the photos dimmed and the type choice can show all files. A file field (CSV, COCO JSON, CVAT XML, the `.zip` of an archive) offers its type or all files, and **Open** chooses the file selected. A folder that does not exist or cannot be read is explained in words, and the folder shown stays (home when the picker opens). The export folder fields add **New folder** (`POST /api/browse/folder` makes it in the folder shown, which then opens) and say when the folder shown already has something in it.

**Browser uploads** are sent in batches of at most 200 files or 64 MB, one after the other (a project accepts one
import at a time), and the progress and the report cover the whole selection ("Batch 2 of 3" is shown when there is
more than one). Sending shows the bytes sent; importing shows "done of total images". A photo and its mask are
never split between two batches (the files are grouped by the same naming rules first; a group bigger than the
limits goes alone), and the relative path of each file in a chosen or dropped folder is sent along, so `masks/a.png`
pairs with `images/a.jpg`. The dialog that asks the task name and the images per job has the same **Detect segmentation
masks** checkbox (on by default, remembered, shared with the folder dialog) for chosen and dropped files and folders.

**Progress card**: title (sending, waiting, looking for images in the folder, importing, cancelling), the source, a bar
(indeterminate while the total is not known), "done of total", the time left **only when the API gives one**, and
**Cancel import** with the note "Cancelling is safe: the images already imported are kept". The card polls
`/api/jobs/{id}` every 500 ms, stops when the person leaves the page and is drawn again (with the same job) after a
reload. While it runs, the import entries are disabled and a visible sentence says why.

**Report** (a compact strip under the header with **Show the new images**, **Details** and **Hide report**): the numbers **added**, **duplicates**
(same content as an image already there), **restored** (an image the project listed without its file, from an
archive made without the images, whose file is back), **refused** and **ignored** (other file types, only counted), each with a tooltip that
explains it. "Show the new images" loads the grid down to the first new image, scrolls to it and marks the new
images with an outline and the word "New" (not marked when the project was empty). When masks were found the card
adds **masks found** (kept with their images, not shown in the grid; they label no image) and, only when
some file looked like a mask but did not fit its image, **files that may be masks** (imported as images). **Refused files and reasons** opens the list
of every refused file with its translated reason (`error.<code>`, the same texts as the API). A cancelled import says
"cancelled after N images", an `interrupted` one (the app restarted) says so and that nothing ran again, and both say
the images done before were kept.

**Import a labelled dataset** (button next to the two imports, also in the empty state): images that come with their
classes. A first dialog asks for the kind (folders named after the class, or a CSV) and the path;
**See the preview** reads it without copying anything. The second dialog (wide, with a sticky footer) shows what was found
("1,344 images and 1,344 masks in 6 folder names..."), then the settings: for folders, **Which folder is the class?**
(a select that says, for every level the folder has, what it means and an example: "the folder right under the chosen
folder", "its parent", "the grandparent (for example MT_Crack)", with the number of names; the suggested one is marked)
and the masks checkbox; for a CSV, the file column, the class column and the delimiter (when no column has a usual name, a note says that the first two were taken and asks to check them). Changing a setting reads the
preview again and keeps the choices made by hand. When every name shares a prefix (`MT_`) a note offers **Suggest names
without "MT_"**; nothing changes until it is pressed. The table has one row per name (name and an example file,
images, masks) and a button that says in words what happens: **Existing class: Crack**, **New class: Crack**, **Ignore
(do not import)** or **Import without a label**. Pressing it opens an editor under the row with the four choices; "Existing
class" shows the same picker (search, compact list above 30 classes) as the Label screen, "New class" a text box.
Names that match a class (ignoring case and accents) start mapped to it, the others start as a new class. With more
than 20 names a filter box finds a name; on phones the rows are cards. Under the table a live sentence says how many
images get a class, how many go in without a label, how many are ignored and which classes will be created; then the
choice for an image that already has another class (**keep** is the default) and, when some files have no class, a
checkbox to import them without a label. **Import with these classes** runs the usual progress card; the report adds
the labelled images, the ones that kept another class (each conflict is listed with the class it had and the one
the file came with), the classes created and, for a CSV, the files not found.

**Import images with boxes** (in a project of the detection type the same button, also in the empty state, is called
*Import images with boxes*): images that come with their bounding boxes, from **COCO** (a JSON), **YOLO** (a folder),
**CVAT XML** (for images), **Pascal VOC** (a folder with one XML per image) or **LabelMe** (a folder with one JSON per
image). A first dialog asks for the format (radio buttons), the path and, for every format but YOLO, the folder of the
images when they are not next to the file; each format has a short hint under the path that says the layout it expects.
A single `.json` file is read as COCO unless **LabelMe** is chosen, so the dialog never guesses it; a folder of only `.json` files is
read as LabelMe when no format is asked for through the API. A box the file marks `difficult`, `truncated` or `occluded` (VOC
`<difficult>`, `<truncated>`, `<occluded>`; COCO `iscrowd`, `attributes` or the same keys; CVAT `occluded` and attributes; LabelMe `flags`)
is imported with those flags as properties of the box, and the preview and the report say how many ("Boxes with marks in
the files: 2 difficult, 1 truncated. Each box keeps its marks as properties."). A VOC or LabelMe file that cannot be read (not XML or JSON, or not an annotation, or too large) is
listed under "Files that cannot be read" with a note that its image is left out. A LabelMe shape that is not a rectangle
(circle, line, point, polygon) is refused and counted with its reason. **See the preview** reads it without copying anything.
The second dialog (wide, sticky footer) says what was found ("13 images found (11 with boxes, 2 without) and 13 boxes of
3 class names"), then the notes that apply: the boxes that cannot be used with their reasons (polygon, not
four numbers, entirely outside the image: they are not counted in the names), the images that would be marked complete (or, when the option "These files list every object in each image" under the
table is unchecked, the note that none is: the images with boxes stay In progress and the ones without boxes stay
unlabeled), the images of a YOLO folder with no label file, and, for a YOLO folder of polygons (YOLO-seg), the checkbox **Turn the polygons into their boxes** (the smallest box that holds each polygon; it goes back to off when the format changes) and, when the files hold only polygons and the option is off, a primary button that stays off,
the boxes that start or end outside the image ("Boxes outside the image are clipped (1)": they are cut to it when the
import runs), the images the file lists that were not found (a closed list) and, apart, the names that match more than one
file ("found in more than one folder": a closed list and the hint to type the folder of the images). When no image is found at
all the dialog says why and what was looked for (for YOLO: `images/` and `labels/` side by side, or both in the same folder;
label files with no image are counted), hides the mapping and disables the import button. The table is the one of the import with classes: one
row per class name (name and an example file, images, boxes) with a button that says in words what happens (**Existing
class**, **New class** or **Ignore**; there is no "without a label" for a box). Then the same question, **What are these
labels for?** (teach from a few images per class and keep the rest as hidden reference, keep all to measure, teach from
all; the number of examples per class and the table that splits them appear only under the first card, and the count
says its unit: "9 images teach, 0 are kept to measure"). The choice for an image that already has boxes (**keep** is
the default), the task name and the images per job are under **Advanced**, closed, whose line shows the values ("Advanced:
Task 2, one job, keep existing boxes"); a wrong field opens it. The footer has **Back** on the left and the import on the
right; there is no Close button (the X and Esc close). Number columns are right aligned, 72 px wide, in tabular figures. The report adds the images
and boxes that teach, the ones kept to measure, the images marked complete, the refused boxes (each listed with its image
and why: no area, outside the image, polygon...), the ones that kept their boxes and the images not found. Nothing is
checked in the dialog beyond what the preview shows; a box with no area or outside the image is clamped or refused when
the import runs and is listed in the report. The report of a boxes or masks import (COCO, YOLO, CVAT, Pascal VOC, LabelMe) also counts the
**Geometry issues** of the imported objects (the checks of 4.1, with the thresholds of Settings), by kind, with **Show
the n images** (Data with the Geometry issues chip on); the objects are imported as they are.

**Import images with polygons or masks** (the same button in a segmentation project): the same two dialogs, with a fourth
format, **LabelMe** (a folder with one JSON per image, or one file: the polygons are the regions; rectangles, circles, lines
and points are refused and listed, and the files that cannot be read are listed as in the preview of boxes), and a fifth, **Mask PNG files** (a folder: each image with its mask of the same name, a `_mask` or `_gt` ending, or `images/` and
`masks/` side by side; each pixel value other than 0 is a class, named by `classes.txt` or `data.yaml`, value 0 first).
YOLO is **YOLO-seg** (a polygon per line). The preview counts "8 images found (8 with regions, 0 without): 0 masks and 30
polygons of 12 class names" and says in words how they will be stored ("Polygons are kept as polygons and masks as
masks"; in a mask file each connected part of a value is one object). A value the names file does not have is named by
its number, marked *not in the names file* in the table and listed in a note. Overlapping objects are kept as they are.
The table counts **Regions**; the refused ones say why (a box or point, a crowd region, no area, not readable). The
report counts the objects imported and kept to measure.

**Export** (a menu next to the imports: *One folder per class (ImageFolder)* or *CSV with the images*; and **Export N selected**
in the selection bar). One dialog: the destination folder (new or empty; a refusal is written under the field), what to
export (all, only the labelled, the current selection, each with its count), the layout, the masks checkbox (only when the project has a Segmentation or Anomaly type), **Also export the images kept to measure** (in class folders under `reference/<class>`; without it, Only the labeled images leaves them out and the card counts them) and a note
that lists the columns of `labels.csv` (with `reference_class_id`, `reference_class_name`, `tags` and the `images/_unlabeled` folder for the images kept to measure) and says nothing is ever overwritten. A card shows the progress with a Cancel that says nothing is left in the folder, and
when it ends the folder (with **Copy path**) and the counts (images, with and without a class, masks, the labeled images kept to measure left out); a cancelled or
failed export says nothing was left in the folder.

**Export of boxes** (in a project of the detection type the **Export** menu lists *COCO (JSON)*, *YOLO (one file per
image)*, *CVAT XML (for images)*, *Pascal VOC (XML per image)* and *LabelMe (JSON per image)*, all with the same download glyph): the format is chosen once, in the menu. The dialog
is titled by it ("Export as COCO", "Export for CVAT (XML)", "Export as YOLO", "Export as Pascal VOC", "Export as LabelMe") and has no format radios; the link **Choose
another format** shows a segmented control COCO | YOLO | CVAT XML | Pascal VOC | LabelMe that changes the title. Pascal VOC and LabelMe write
`images/` and `annotations/` with one `.xml` or `.json` per labelled image (VOC writes `truncated`, `difficult` and, when on, `occluded`; LabelMe writes the flags of each shape and no `imageData`; COCO writes `attributes` and keeps `iscrowd` 0; CVAT writes `occluded` and an attribute for `truncated` and `difficult`). One quiet line says which files
are written and **What is written** (closed) holds the rest (an empty YOLO `.txt` is a No object image on import, `manifest.json` is
always written, nothing is overwritten). A checkbox, **Also export the boxes kept to measure**, adds the reference boxes of the images kept to measure (an image whose label has boxes keeps its own); without it they are not exported. The primary button is always enabled; an
empty folder is answered under the field ("Choose a folder for the export."), and the refusal of a folder that does not
exist names the two folders by their last part (the whole path is the tooltip). The result is the strip described under
the import report. Importing the folder again gives the same boxes.

**Export of polygons and masks** (a segmentation project) works the same way, with one more choice in the dialog: the
**output**, two radios with a line each, *Separate objects* (COCO, YOLO-seg, CVAT XML, LabelMe or a mask PNG of object ids) and
*Class of each pixel* (a mask PNG of classes or one binary mask per class). The format control shows only the formats
of the chosen output; changing the output moves to its first format when the current one does not write it. The
choice is remembered for the next export.

**Training set** (the last item of the **Export** menu, for every type: *Training set (in three parts)*) opens
**Export a training set**, for people who train elsewhere. Top to bottom: **Split**, three fields of whole percents
(*Train*, *Validation*, *Test*, 70, 15 and 15 by default; a total other than 100, or no share for Train, is said under
the fields and the preview waits), the checkbox **Include the images kept to measure** (off; they go to Test only), and
folded under *How the images are split* the **Seed** (filled with the seed of the project by the first preview), **Spread
each class over the parts** and **Keep near-copies and import batches together** (both on). **Preview** is read again
from the server a moment after each change (`POST .../export/split-preview`): a line with the images in the set and a
table, one row per class (and *No object* when some image has none), one column per part with its share, and the
images of each part at the bottom; a cell with fewer than 3 images in a part that has a share shows the warning icon,
and a warning box under the table lists those classes, one line per class with its parts (past 4 classes the rest is
folded). Then **Format**: COCO or YOLO for boxes (a segmented control), the output of the mask PNG for polygons and
masks (*Class of each pixel* or *Separate objects*), one line for classes and anomaly (class folders, MVTec AD for
anomaly); the choice is remembered. Then the destination folder, the same field and refusals as the other exports, and
*What is written* (the parts, `manifest.json` and that nothing is overwritten). **Start exporting** queues the job
and closes the dialog; the export card of Data follows it and ends with "Training set (YOLO) exported: 20 images."
and, under Details, the images and those of Train, Validation and Test.

**Grid**: boxes of a fixed square shape (`aspect-ratio`), `object-fit: contain`, `alt` = file name, the name appears on
hover and focus, the thumbnail size is a small segmented control **S | M | L** (kept in the browser; 2 to 3 per row on phones, about 8 on a
1440 px screen at M, more on wider ones). Pages of 120 images load as the end comes near (`IntersectionObserver`) with a
visible "Load more images" button as the fallback; "Showing 120 of 5,000 images" says how many are loaded. One toolbar holds the Task and Job selects, a **search box** for the file name, the filters as a segmented control (**All | Unlabeled | Labeled | Reference**),
the **class filter** (see below), a second segmented
control for the suggestion levels once a model has learned, **Select all shown (N)** and the count; on phones the controls
sit behind one **Filters** button (up to 1099 px wide, with the number of filters in use: "Filters (1)"); above that the filters, **Select all shown** and the count are one row.
The header of Data is short, so the images start high: the counts share the line of the title, the reason a disabled Learn button gives is one line beside it (whole in its tooltip), the box of the version (its model line and the automatic learning) starts closed as one summary line that opens on a click, the "Learn first" hint sits beside the segments from 1280 px (while a learning waits or runs it says the suggestions come when it ends, with no link), and the line above the grid is one line whose sentence ends in an ellipsis (whole in its tooltip); when nothing is kept to measure that line can be closed with its x, remembered per project and type in the browser, and comes back once some images are kept to measure.
In a type of boxes **Labeled** opens a second row of states (see **States of an image of boxes**). A thumbnail at M and L carries the
mark of its state of the Label queue at its bottom left (20 px high, 12 px mono): the icon of the state (a check for Complete, a
half circle for In progress, an empty circle for No object) and the box count. Its tooltip and its text for screen readers say the
state, what it means and the count ("“No object”: Complete, with no object. No boxes."; "“Complete”: Every object is drawn. 2 boxes."),
so an empty circle with 0 reads as an image marked complete with nothing to draw; S shows none.
A labelled image shows a chip with the class swatch and name. A grid is a multi-select `listbox`:
- **Click** selects only that image (a second click on the only selected image clears it); the **check circle** in the
  corner, **Ctrl or Command-click** add or remove one; **Shift-click** selects a range from the last click (with Ctrl
  it adds the range); **Select all shown (N)** selects everything loaded and, once all of it is selected, the same
  button reads **Clear selection (N)** and clears it; the checks are always visible on touch screens.
- **Keyboard**: arrows move (up and down by one row), Home and End, Space toggles, Shift with an arrow or Space
  selects a range, Ctrl+A selects all loaded, Esc clears, Enter or double click opens the image. The selection bar
  also has **Open in Label** (when one is selected: that image on the Label screen, in its task, to review its
  annotation; coming back to Data, by Back or the sidebar, shows the same filters, task and job with that image in
  view, focused and selected), **Label N selected** (opens the class picker, search included, and
  labels the selection as a person with `via: batch`; images that fail are listed with their reason; with the
  Unlabeled filter on, the labelled images leave the grid), **Clear selection** and **Remove N images from project**.
  In a segmentation project the marks of a thumbnail count shapes ("“Complete”: Every object is drawn. 2 shapes.") with the polygon icon, there is
  no **Label N selected** (a class for a whole image does not apply to regions; they are drawn in Label).
  The selection bar is one 36 px strip that appears only while something is selected; the mouse instructions are the
  tooltip of **Select all shown**.
  In a boxes project, *Suggestions to review* adds **Answer suggestions...**: one question, then **Accept all** or
  **Reject all** answers every suggested box of the selected images, Likely or Uncertain (one write per image, accepted
  boxes reviewed but not examples), with Undo in the toast; an image that changed meanwhile keeps its suggestions.
- **Remove from project** asks first: the images leave the project, the files stay in the workspace store (nothing is
  deleted from disk, other projects keep them); a project busy with an import says so in the dialog.
- **Lightbox** (a modal dialog named by the file name, described by the line under it): the original (the thumbnail shows first), name, "7 of 150", dimensions, what the image is (its class, Kept to measure, the suggestion, or the state of its boxes) and size, previous and next
  (buttons and arrow keys, loading the next page when needed), the X and a text **Close** button, Esc; the focus
  returns to that image in the grid. The label of the image is drawn over the picture, read-only, in the class
  colours: the class of a classification or anomaly image as a chip in the top left corner of the picture (Normal
  included), the boxes of a type of boxes as outlines with the class name on a dark plate at their top left corner,
  the polygons and masks of a segmentation image filled. The suggestions nobody answered yet are drawn as on the
  thumbnails: a dashed outline in the class colour, never filled (a suggested box keeps its plate, with a dashed
  border; a suggested mask shows the box around it), and an image kept to measure shows nothing of its label. A **Show labels** check in the head (next to the X) hides and shows the drawing; it is
  on at first and the browser remembers it. Nothing is edited in the viewer: **Open in Label** (the primary button of
  the footer, after **Close**) closes it and opens the Label screen on the task of the image with every image listed
  and that image selected, so editing stays in one place.
- **Tags** (pt *tags*, feminine: *a tag*): free words a person puts on images to find them again ("bad lighting", "supplier B"),
  per project, up to 40 characters, case-insensitive, never coloured. They only help to find images: the model, its
  measures and the counts never read them. A tile with tags shows one compact neutral chip in its top
  right corner (a tag icon, the first tag and "+2" for the others; S keeps the icon and the count; the full list is
  the tooltip); the "New" mark of a fresh import takes that corner while it lasts. **Tags** in the selection bar (next
  to the other actions, icon only on phones) opens a dialog with the tags of the selected images ("3 of 5" when only
  some have one), a box to add one (the tags of the project are offered as you type), x on a chip to remove it from
  the selection and a click on its name to rename it in the whole project (renaming onto another tag joins them). The
  lightbox has the same editor under the picture, for the image shown; the arrow keys keep their meaning in its text
  boxes. A change shows on every tile already loaded at once. **Export**: the CSV export (`labels.csv`) gets one `tags`
  column when some exported image has a tag: the tags of an image, as written, sorted without regard to case and
  joined by `;` (empty for an image without one, which is why a tag name cannot contain `;`: the editor shows "A tag cannot contain the character ;" like the other name errors); COCO, YOLO and CVAT exports ignore tags.
- **Tag filter**: a **Tags** chip in the row of the class filter (its tooltip: "Mark images with your own words (e.g.
  night, batch 3) to find them later. Does not change the model.", as on the Tags button of the selection) opens a
  panel that starts with what a tag is, then the tags of the project (each with its number of images; with none yet
  "No tags in this project yet. Select images to tag them."), **Any of them** or **All of them**, and **Clear**; with tags chosen it reads "Tags (2)", counts
  as a filter in "Filters (n)" and composes (AND) with the state, the class, the task, the search and the ids. An
  empty result says no image here has those tags and offers **Clear the tag filter**. Renaming a chosen tag (here
  or in Label) keeps it chosen under its new name, so the list shows the same images.
- **Saved filters** (pt **Filtros salvos**; "view" reads as a screen in pt): a **Saved filters** chip after the tag
  filter keeps the filters of the list under a name ("Night, to review"). Its tooltip says "Save the current filters
  under a name and return to them in one click." Its panel starts with what a saved filter keeps, then lists the
  saved filters of the project, each with **Rename** and **Delete** (an Undo toast for eight seconds), and **Save
  these filters** (a name of up to 60 characters, unique in any case; disabled while the list shows every image).
  With none yet the panel says "No saved filters yet. Pick a state, class, tags, search or flag, then Save these filters."
  A saved filter keeps the segment, the level, the held-back toggle, the classes, the tags (and Any or All), the
  file name search and the marks (Flagged, Open notes, Checked or Not checked, geometry issues); the task, the ids of a link and the reference toggle stay as they are. Choosing one applies it
  at once; the chip then reads "Saved filter: Night" and the address carries `?view=v001`, so a reload or a link
  opens it again. Any change of filter leaves it (the chip reads **Saved filters** again). A saved filter never
  changes what the model learns or measures. On a phone the Tags and Saved filters panels open under the filter
  row, as wide as it.
- **Tags in Label**: the same **Tags** chip after the filters of the queue narrows the queue to the images with
  those tags (with the state, the class and the task), from its first image. The Info tab shows the tags of the image
  on screen with the same editor (add, remove, rename). A change is written into the images of the queue already
  read; an image that no longer matches stays in place, as after a label, so the strip never jumps. A chosen tag
  that is renamed stays chosen under its new name, and the queue stays where it is. On a phone the Tags panel
  of the queue opens upward, above the bottom bar.

**Search by text** finds images from a few words ("a red flower", "night photo") in Data, as a box in the Images toolbar (beside the file name search; behind **Filters** on a phone) and in the head of the Map tab of Data (beside **Scope**). No language model is involved: the backbone (**SigLIP 2**, **Perception Encoder Core** or **TIPS**) reads the words and the images, and the images are ranked by how close they are, best first (the first 100). A select before the box picks the backbone when there is more than one (it starts on the one that has embedded the most images, and the choice is kept per project); choosing one that has not read the images yet says what its first search does ("The first search with TIPS computes the embeddings of 20 images, in the queue."). **Enter** (or **Search**) searches and **Esc** clears; Enter on an empty box asks for a few words. One line under the box says where the search stands: **Searching…**, then, when images lack an embedding or the words were never read, the queued job (**Waiting in the queue: another job runs first.**, then its step: downloading the weights, "Computing the embeddings of the images with SigLIP 2: 40 of 200" with a bar, reading the words); a search that is already running is followed, not started twice. When weights must be downloaded it asks first (the same dialog as Learn, with **Download and search**); refusing says nothing was downloaded. With results the line is the honest note "It finds what SigLIP 2 knows and works best on natural photos."; a project with no images says so. The results are never a screen of their own: in Images they are the ids filter, in rank order, with its chip ("Search “red flower”: 100 images, best first", cleared by its button, by Esc or by **All images**), composing with the other filters and kept in the address (`?ids=…&text=…`), so the grid, the selection bar (**Label N selected**, tags, **Open in Label**) and "Filters (n)" work on them; on Map they are the selection ("Selection: Search “red flower”, best first (100 images)"), with the action bar (**Label N**, **View images**, **Create tag**…) and the grid, and the scope removes the images of other tasks (with none left the line says so). Picking a cluster, a region or a check replaces the selection and empties the box. On a phone the backbone takes its own row above the box and **Search**, each 44 px tall.

**Overview points to Curation.** When the embeddings show groups of near-copies that hold images taught and images kept to measure (a leak the measure should not have), the Overview shows one line under the next step: "3 groups of near-copies hold images taught and kept to measure: Open Curation". The link opens Data on its Curation tab. The line is hidden while there is no leak or the images are not embedded yet, and it never changes an image.

**Label this class** (Overview > Progress) opens Label with `?class=<id>`, the same class view Data keeps in its address
(see "Address" in Label); it changes no filter in Data and nothing is stored.
The header of Label has one quiet line after the progress: "2 classes have fewer than 10 images to learn from" (or that every class
reached it) and, with at least 20 labels, the pace (an estimate); it is read again when the counts change. The note
in Models > Train, in the column of the run, says the same sentence of the classes under the goal; it is only a
note: it never disables or delays **Start**, and it never reads the pace.

### 3.3.1 Tasks and jobs in Data

A project holds **tasks** and each task is read in **jobs** (the words are *Task* and *Job* in every language, as
in CVAT; the annotation type is *Type*, *Tipo*). Every way of adding images makes a new task, so the dialogs of the
folder, the files (also when dropped) and the labeled dataset all ask the **task name** (a suggestion, `Task <n>`,
is filled in) and the **images per job** (empty is one job with every image; remembered per project, with a line
that says how many jobs the files make). One muted line above those fields, and under the Tasks heading of Overview,
says what the words mean: "A task is a batch of images added together. It can be split into jobs: smaller parts to
label one after another." A name already in use or a size that is not a whole number from 1 to
100000 is written under its field.

- **Tasks tab**: one table with a row per task (name, images, jobs, a bar with the percentage of the type worked on,
  creation date, **Show images** and a menu) and a badge with an icon and words for a task whose upload was cut off or
  is still receiving. Opening a row (a few open by themselves when they are new) adds one row per job under it:
  **Job k** and the images it covers, the images, a bar with "N of M labeled" or a check with **Done**, **Show images**
  and **Label this job**. 40 jobs are one scrollable table with a sticky header; after 30 jobs of a task a button shows
  more. A menu has **Rename task**, **Export this task** and **Delete task**, and each job row has a menu with
  **Delete job**; the delete dialogs say what goes (see **Deleting** under Settings), that the images go to the trash, and
  their button carries the number of images.
- **Task and Job selects** above the grid show the images of the project, of one task or of one job; **Show images**
  in the panel sets them, and the selected box is outlined.
- **Search by file name** next to the selects: the grid shows the images whose file name contains the text, ignoring case,
  a moment after the typing stops (Enter applies it at once, Esc clears it). It composes with the task, job, segment and class
  filters and counts as one filter in "Filters (n)". When nothing matches, the empty state names the text and offers **Clear the search**.
- **Import**: one menu in the header; the empty state has the three buttons from 900 px up and one **Add images** menu below that. The empty state also says, in one line, that images already sorted into one folder per class belong in **Import a labelled dataset**, which reads each class from the folder name.
- A big upload is sent in batches into one task (first batch opens it, the others add to it, the last closes it); a
  cancelled or failed upload closes the task it opened, with the images that arrived.

**Label scope** (`#/p/<id>/label` for the whole project, `#/p/<id>/label/<task>` for a task and
`#/p/<id>/label/<task>/<job>` for a job): the header has the **Task** and **Job** selects (the same ones as the Data
grid: "All tasks", then the tasks; "All jobs", then the jobs). The queue, the filters (All, Unlabeled, Labeled, the class filter)
and the progress cover only the scope, and reference labels stay hidden in every scope. The choice is kept per project:
opening Label from the menu goes back to the task or job the person left, unless "All tasks" was the last choice or the
task or job no longer exists. On a job the header also says **Task X - Job k (n of m)** with buttons for the previous and
the next job; when the job is fully labeled the screen says so and offers the next job. On phones the two selects share
one line.

**Import report**: a strip of one line (40 px) with the counts inline ("Import finished: 0 added, 10 duplicates, 5 kept
their boxes."), then **Show the new images**, **Details** and **Hide report**. The report stays while the person is on the page (a reload keeps it) and is not there again at the next visit, and an import that ended more than an hour before is not reported when the page opens (Activity lists it). From 768 px a clean report (green or blue) leaves the page after ten seconds for a toast at the bottom corner, so the images start higher; it waits while the pointer or the focus is on it or its details are open, and **Details** brings it back into the page, open. A report that needs a look (amber or red) and a phone keep the strip. The figures (tiles of a 12 px label and
a 20 px number, two to four columns, zeros left out unless the zero is the reason, "0 added"), where the images came
from, the task and the refused files open under **Details**; only a failed import starts open. Colour carries
meaning: green for a clean finish, blue for information (duplicates, nothing new, boxes or classes kept), amber when
a file was refused, a name was not found or the import was cancelled, red for a failed one. The export result is the
same strip ("COCO exported: 10 images, 52 boxes. Folder ... [Copy path] [Details] [Hide]"); when an export result and
an import report are both on screen, only the newest has its details open.

### 3.4 Annotation types in a project

The interface calls an annotation type **Type** (*Tipo*); the words *Task* and *Job* are kept for the packages of
images and their chunks (as in CVAT: each import is a task, split into jobs of N images) and must not be
used for types. A project owns its images once. Each **annotation type** (classification, boxes, masks, anomaly)
has its own classes (anomaly
has none: it has "Normal images" and optional defect types for display), its own labels and its own model line
(families, versions, verdicts). Images are shared; labels are per type. The project already stores a list of types
(and the API is per type, `/api/projects/{id}/types/{type}/...`);
the interface offers one at a time today.

- **Type switcher** in the top bar, visible on every page of the project:
  tabs `Classify | Boxes | Masks | Anomaly | + Add type`. The active type puts a small icon on every count and chip
  ("Boxes: 120 on 31 images"). Switching keeps the section. It is in the top bar, not in the sidebar.
- **Project page**: a **Types** section above Classes with one card per type (icon, name, "43 examples", current
  model family and version, **Open in Label**, **Learn**) and an **Add a type** card. The Classes panel belongs to a
  type. The page also shows one **next step** (add classes, import images, label a few, review the suggestions
  when they are all that is left, keep labeling, every image labeled) with **Open Data** and **Open Label**, the counts (images, tasks, labeled), the types with their labeled
  counts (types that do not exist yet are listed as arriving later), and the tasks with a bar, **Show images** and
  **Label**; Delete is the only item of a quiet "More actions" menu.
- **New project**: type checkboxes (none ticked: the type is always chosen) instead of one radio; types can be added
  later (removing one with labels asks for a confirmation with their number). Types that do not exist yet are shown disabled with a muted chip.
- **Change type**: in the menu of a project in the list and on each row of **In this project** in Settings. Another
  type takes the place of one chosen by mistake, while that type has no label, reference, suggestion or model
  version; images and tasks stay. The classes stay with their names and colors; Anomaly adds its Normal class, and
  Normal stays behind when Anomaly changes to another type. A type with work says why it cannot change and points
  to a new project with the same images (the import from a folder reads them again).

```
 Project bar (all areas)
 +--------------------------------------------------------------------------------------------+
 | Magnetic tile   [Classify 43] [Boxes 31] [Masks 12] [Anomaly 200 normal]  [+ Add type]      |
 +--------------------------------------------------------------------------------------------+
```

---

## 4. Screens and tools

### 4.1 Label

**Workspace layout** (built): Label is a
viewport-fit workspace (`100dvh` minus the header, from 768 px up). Panels scroll inside themselves and the canvas
takes all the remaining space, so the image is as large as the screen allows: at least 60% of the window width at
1280 px (queue collapsed). The picture keeps a floor of height of 60% of the window (52% for polygons and masks, whose tools take a row over it, so the image bar fits 1440 x 900), never under 320 px, at every width
from 768 px: on a short window or a zoomed page (125 to 175%), when the rows around it do not fit, the page scrolls
instead of squeezing it, the side panels keep the height of the stage (their lists scroll inside them) and the tool rail
stays a full column, never a scrolling strip. While the workspace shows, the sidebar keeps only its icons.
The rows around the picture are compact, so a segmentation image with suggestions to review fits a 1440 x 900 window
with no page scroll: the header is one row (the shortcuts open from Help or the `?` key), the review filter is one row,
the rows of the stage are 6 px apart from 1100 px, the image name line and the state strip ("No label yet", the
answers) share one row on a stage of 1000 px and more, and the bar under the image keeps one row on a narrow stage
(the first and last image buttons give way there; Home, End and the number box still reach them). The bar of the
suggestions (the slider, the count and *Accept all Likely (whole task)...*, which names the job, task or project of
the scope bar, sits at the end of this bar and never in the strip of the selected box, and gives way to one line with
the reason while the scope has no Likely suggestion) also keeps one row on a narrow stage: the words at the
ends of the slider give way, and stay in its name and tooltip. The bar has no level toggles (the level chips over the
list pick the images, the slider how many suggestions of the image are shown) and no per-image accept button (*Mark
complete* accepts the Likely rest after asking, and `Shift + A` accepts the suggestions the slider shows, Likely or
Uncertain, without marking the image). For boxes, masks and regions with scores, a small field after the slider
writes the score of the model of its step as a decimal of the language ("0,25" in pt, "0.25" in en, never a
percentage) and takes a typed score, between two steps too (`[` and `]` move by steps again); a thin green tick on
the slider marks where Likely starts, and its tooltip says from which score. After *Accept all Likely*, which stays
the main action, the link *Accept all above 0,25...* opens the same dialog for every suggestion of the scope with
that score or more: it says how many there are and that Uncertain ones are accepted too, with no sample, and they stay
as reviewed and are never used as examples. Images kept to measure are never counted nor accepted.

- **Header strip** (built, 40 px): the same 20/28 title as every screen (the breadcrumb names the project, so there is
  no subtitle), the task select and the progress in **one line** ("22 of 1,009 labeled (2%)" with the
  segmented bar, filled to the labeled share and split by class inside it, with a plain segment for labeled images
  no class covers, such as No object; the counts per class are in the class list) and the keyboard help. The
  progress sentence stays on one line (the bar goes under it when space is short); when the strip does not fit, it
  wraps to a second row at any width instead of letting its parts overlap or run past the edge.
- **Learn and suggest** (built, classification): the button sits in the header strip (and in Data). It is disabled
  with the reason beside it until two classes have two examples; the state is read when the page opens, so the button
  is right at once. A click asks, the first time, whether the weights
  may be downloaded (size, licence, where they are kept), then a card follows the steps (Reading the images, Learning
  from your examples, Suggesting) with Cancel, and ends with one line, about the current version (the newest while none was chosen), that always shows n: "Model m3: learned from
  60 examples (k-NN: the most similar examples); measured on 1,284 images kept to measure: accuracy 0.93 (0.92-0.95), macro-F1 ...". Once a model
  exists the button reads **Learn again (m2)** and a line under it says how many examples are new since the newest
  version ("35 new examples since m1"), that the button creates the next version, that the suggestions of the
  images nobody labeled are replaced (or, when another version is current, that they stay from it until the new one
  is made current) and that labels are never changed. When the learning ends a toast links to the new version in
  Models > Versions. A failure is a red notice with one sentence, **Try again**, **See details** (the code) and a
  Close button, never the text of the error; it also goes when the next learning starts. On a type of boxes, polygons
  or masks the button reads **Learn from the boxes** (**Learn from the shapes**) and opens Models > Train, where those
  types learn. Models > Train shows the same button and toast, as the primary button of its card, with one
  summary above it ("m2 learned from 8 examples (k-NN: the most similar examples). No new examples since m2. Learning again creates m3 and replaces
  the suggestions of the images nobody labeled. Your labels are never changed.") and, when no family can be used, the
  button is disabled with that reason beside it (tooltip and description) instead of starting a job that fails; a fine-tuning family shows the new-example
  count above its own button.
- **Person versus suggestion** (built, one visual language for every place and annotation type): **solid with a
  person glyph = a person decided; outlined with a level icon and word = the model guessed and nobody has decided
  yet**. The chip of a person's label is filled with the class colour, the person glyph and the name in the black
  or white that reads on it (4.5:1), with a small mark for how it came from a suggestion (check: accepted,
  pencil: corrected; a batch-accepted label has a muted glyph and the tag "Batch", it does not teach); the tooltip
  says "Labeled by a person: Crack" and the mark. The chip of a suggestion is neutral (never the class colour),
  1.5 px dashed in `--suggest-line` (dotted for Don't know), with the class swatch and name and the level as an
  icon and a word (Likely check, Uncertain triangle, Don't know question mark; never a percentage), then the model
  score as a decimal with the mark of the language ("Likely · 0.82", "Provável · 0,82"; the score of the first class,
  of the box or of the mask; "—" for a suggestion without one, as the hard masks of some versions); the score keeps
  two decimals cut, never rounded up, so a score below 1 never reads 1.00 (0.998 reads 0.99); the word and the
  score stay on screen at every width (the class name gives way first, with an ellipsis); its tooltip says
  "Suggestion: Crack, Likely. Not a label yet", that the number is a score of the model, not a probability, and that
  the level comes from how often the model was right on the labeled images, so a high score can still be Uncertain.
  A narrow strip drops the icon of the level (its word stays). An image kept to measure never shows a score (the
  API leaves it out too, even when the person asked to see its suggestion). In Data the score is in the tooltips:
  of the suggestion chip of a tile (read the first time the pointer rests on it) and of the marks chip of a tile of
  objects (the scores of its suggestions); there is no filter by score. Thumbnails of the Label queue and the
  Data grid have a solid frame for a person's label, a dashed one for a suggestion and none for nothing yet; the
  selection ring always wins. The legend line (a sample of each chip and its meaning) sits under the queue.
  In the anomaly type the chip says the side first: "Abnormal · Crack · Likely" for a defect class, "Normal · Uncertain"
  for the reserved class (the answer bar and the Info tab), then the anomaly score and the threshold of the version
  on the same scale, the score named ("score 0.73 · threshold 0.50", "score 0,73 · limiar 0,50"; the threshold
  gives way on a narrow strip; "—" while the version has no threshold). The Info tab adds "Looks like"
  with one sentence of why, by side and level (for example "Different from the Normal images by more than the
  threshold of this version"). The Learn button counts what it learns from: "Learn from 320 Normal images".
- **Suggestions to review** (built, Label): above the work area the review filter splits the images in scope
  into three exclusive segments that add up to them, `[ To label 41 | Suggestions to review 134 | Labeled 83 ]`
  (a radiogroup, arrow keys, Home and End; Shift+R opens the review), with "All images" as a fourth segment of
  the same group and "By class" in the queue. "All images" is selected while it is on (no segment is selected then, and the Order menu
  and the level chips are left out); pressing the segment on screen again also shows everything. On Data it clears
  every filter too (the classes, the tags, the image ids of a link and the file name search; the task or job chosen
  stays), and the segment lives in the address (`?segment=review`), so Back goes to the segment before. The
  segment you were on is remembered per project and type: coming back to Label (after Models, say) opens it again,
  unless it has no images left. While the first list is being read the image area is a quiet placeholder and the
  position says "Loading…", never "No image in this list". "Suggestions to review" (disabled with "Learn first" until a model has learned) adds the
  level chips `Likely 70 | Uncertain 52 | Don't know 12` (none pressed is every level; the pressed chip pressed
  again shows them all, so no "All" chip reads like the segment All images; the state chips of Labeled work the same; icon, word and count; for a type of boxes also
  the chip **No object?** with its count: the images marked as having no object where a version found a box; opened in
  Label, each such box says "Marked as having no object, but the model found this. Accept takes the mark off; Reject
  keeps it."), the toggle "Include
  images kept to measure (12)" with "The numbers above do not change. Reviewing them takes them out of the measure." when some are held back,
  and the line "Suggestions from model m3", which is the tooltip of the segment (it is drawn as a line only when a newer
  version offers other suggestions: "Updated by m4. Show the new suggestions"). From 1280 px the toolbar is
  ONE row where it fits (the segments, the Order menu with its **?** button, and the level chips; the toggle of the images kept to measure wraps to a second row only when there is no room). When
the row is under 1300 px (the sidebar open) All images is left out, as on a phone, and the line of a newer
version shares the row and ends in an ellipsis, its words in the tooltip; on
  narrower screens it is two rows at most: the segments, and, only in Suggestions to review, the
  level chips with the toggle of the images kept to measure; under 768 px the second row is the Order menu beside
  the chips, which scroll inside their own row, and All images is left out. The queue is
  ordered Uncertain, Don't know, Likely. The strip offers
  **Accept** (Enter, A), **Pick another class** (a digit or the picker) and **Reject** (X); Don't know offers
  only **Pick a class**: it names no class, so there is nothing to accept or to reject (X does nothing there, and
  the server refuses a reject of it with `no_suggestion`). An answer takes the image out of the list at once, opens the next one and moves
  the counts; the toast says "Accepted: Crack.", "Corrected to Snow." or "Rejected the suggestion." with Undo
  (6 s, U or Ctrl+Z), which puts the image back at its place; a failed write puts it back with "Not saved. Try
  again". An image kept to measure shows the band "This image is kept to measure. Accepting or correcting takes
  it out of the measure." and its suggestion only after **Show suggestion** (its thumbnail shows the level, never
  the class); its toast adds "It left the measure. Undo gives the label back, not the measure." Empty states:
  no model, all reviewed ("... Images left to label: 41." Show To label), a level with none (Show all levels),
  only held back images left (Include images kept to measure). On a phone (under 768 px) the three segments
  share the width (48 px high), a level chip shows its icon and count (the word is in its name and on the chosen
  chip), and the answers are a bar **in the flow under the image**, never over the photo: one row of 44 px buttons,
  Accept 40 % of the width (primary) and the others 30 % each, with the short labels "Accept", "Other class" ("Pick
  class" on Don't know) and "Reject" under 480 px, `nowrap`, and the "You rejected Frost before." line (12/16, muted)
  under the bar; the corner chip is then the
  only chip of the suggestion; with a touch screen the segments, chips and tabs have a 44 px hit area, the whole
  "go to the next image" row is one 44 px label and a class row is 44 px. The class list reserves a 24 px slot for the
  key badge on every row (empty from the tenth class) and does not draw the badges on a touch screen. The answers are
  the normal 32 px buttons (`btn-lg` is for the one main action of a screen). A change of the
  number to review is announced politely ("Suggestions to review: 133").
- **Most useful first** (built, Label): "To label" and "Suggestions to review" have the menu **Order** at the
  right of the segments (a native select, 32 px, 44 px on touch; under 768 px it takes the whole width under the
  segments): Import order or Uncertain first (the default of each) and **Most useful first**, remembered per
  project and type. Choosing it reloads the list in the order the version whose suggestions are shown kept
  (`sort=useful`, see [ARCHITECTURE.md](ARCHITECTURE.md#36-most-useful-order-active-learning)) and announces
  "Order changed: most useful first."; the counts and the filter stay the same. The explanation is closed until asked for: the **?** button next to the menu
  (and the tooltip of each option) opens one sentence per option, in words. **Uncertain first**: the images where the
  model hesitates most come first (quick to answer, but near-copies can come in a row). **Most useful first**: the
  model's doubt mixed with images unlike the ones you labeled, one image per group of near-copies, so each label
  teaches more (for boxes: the images least like the ones you drew, one per group of near-copies). The explanation
floats under the **?** (Esc, a click outside or leaving it closes it), so it never pushes the image down. While the
version shown kept no such order, the **?** is outlined and the popover says so. Each thumbnail the order ranked carries its reason as an icon in a corner (Unsure: triangle in
  `--warn`; Looks new: question mark in `--muted`; Adds variety: layers in `--text-2`), the word in its title and
  its accessible name, never a number. Images kept to measure come last in import order without a reason. When the
  version shown kept no order (no version yet, a fine-tuned one, or one made before orders were kept) the popover says
  "The order is ready after the next learning. Until then the list keeps its usual order."
- **Most different first** (built, Label, anomaly): in "Suggestions to review" of an anomaly type the Order menu
  adds **Most different first** (`sort=different`): the suggestions by how far the image is from Normal on the
  score of the version shown (the score of the defect side, or one minus the score of the Normal side), so the
  clearest defects come first and the doubtful ones last. The chip of each suggestion shows that score beside its
  level.
- **Reject in an anomaly type with two classes** (built, Label): with Normal and one defect class, **X** answers
  "It is <the other class>" at once (the button reads "It is Normal" on a Defect suggestion), the toast says
  "Corrected to Normal." with Undo; a second, quiet button **Send back to label** keeps the plain reject (the image
  goes back to To label with no class) and **Pick another class** is not offered. With more defect classes the
  strip stays as above.
- **Suggestions of a deleted version** (built, Label): deleting a version removes the suggestions it left on the
  images. Suggestions still waiting on the images whose version no longer exists (`suggestions.orphaned`) make the
  line of the model, in "Suggestions to review", say "(!) These suggestions come from a version that no longer
  exists." with **Clear suggestions**: it asks first ("The pending suggestions of N images are removed. Your labels
  do not change.") and then reloads the list and the counts. It is the line that already names the version, so the
  way out stays next to what it explains, in both Label screens (classes and objects).
- **A new version while reviewing** (built, Label): a learning never swaps the list under the person's hands.
  When the summary says the suggestions now come from a newer version (checked after each write and when the
  window gets focus), the line of the model changes in place to "(i) Updated by m4. Show the new suggestions" with
  **Show** (Shift+N): the slot has a fixed height (32 px, 40 px under 1024, 44 px on touch), so nothing below it
  moves and focus stays where it was; it has no close button and a later version just updates the number. Show
  reloads the list and the counts for the same segment and level, keeps the old rows until the new ones are in,
  selects the open image again (else the next one at its old place) at the same scroll offset, redraws its
  suggestion and says "Showing suggestions from m4."; a failed load keeps everything and says "Could not load.
  Try again". The first version just fills the list. A pinned version gives no line: its suggestions stay. An
  answer to a suggestion that a newer version replaced is refused and stores nothing: the strip is redrawn with
  the new suggestion, a toast says "The suggestion changed to m4. Check it and try again." and the focus goes
  back to the button pressed.
- **Data and Overview** (built): Data shows the same review filter above the grid (segments with counts, level
  chips, the held-back toggle and the model line), then "Reference", the class filter, **Review these in Label** (opens
  Label on the same segment, level, toggle and classes, in the same task or job) and the legend behind a "?" button.
  Labelling a selection takes the images out of a segment they no longer match at once, and the counts follow.
  The Overview card **Labels** (its title sits above the card, as the one of **Classes** does) keeps the two kinds apart, never added together: "Labeled by a person" (with "of
  which accepted in batch, not used to learn" when there are), "Model suggestions" with Likely, Uncertain and
  Don't know, and "To label", each with a link to the same view ("Show labeled", "Review them", "Show to
  label"), and the line of the images kept to measure. The rows sit on a four-column grid (marker 24 px, name, count
  aligned to the right, link; "To label" leaves the marker empty; the link goes under the name at 375 px) and the
  card has no legend, because the markers of the rows are the legend.
- **Flags and checks** (built in Data, Label, Overview and Evaluate): a **flag** (pt **Marcar para revisar**,
  shown as **Marcada**; en **Flag**, **Flagged**) says "look at this image again", with an optional one-line reason
  (200 characters at most); **Checked** (pt **Conferida**) says a second look confirmed the label of the type worked
  on, and a change to that label clears it. Neither ever changes what a model learns or how it is measured. In Data a
  flagged tile shows a small warm badge with a flag and "Flagged" under the tags chip (the flag alone on S tiles;
  the reason in its tooltip, "Flagged: box cut off"). The row of the class filter ends with three chips, **Flagged
  (n)**, **Checked (n)** and **Not checked (n)** (counts of the type worked on; Checked and Not checked take each
  other's place, Flagged adds to them); they count in "Filters (n)", compose (AND) with the other filters and are
  cleared by **All images**; an empty result offers **Clear the flagged and checked filter**. On a boxes or
  masks type a fourth chip, **Geometry issues (n)** with a warning icon, keeps the images with an object that fails a
  geometry check and was not ignored (see **Geometry checks** below; `geometry_issues=true`); its empty result offers
  **Clear the Geometry issues filter**. The selection bar
  has **Flag** (icon only on phones) before Remove: a dialog with what a flag is, the reason box (filled with the
  reason the selected images share) and **Flag**, with **Unflag n** when some of them are flagged; Enter in the reason
  flags. The viewer shows, above the tags, the reason box with **Flag**, or "Flagged: reason" with **Unflag**. A
  change shows on every tile already loaded at once and the counts follow.
  On Label (classes, anomaly, boxes and masks) a flagged image shows the same warm badge, "Flagged", beside its name
  above the image (the note in its tooltip). The Info tab has a **Flag** section under the facts: the note box with
  **Flag**, or "Flagged 13 Dec 2026, 22:10: note" with **Unflag**; the facts gain a **Checked** row with its time
  when the label is checked. **Shift + M** shows the Info tab and puts the focus in the note box (Enter flags), or on
  Unflag when the image is flagged; plain M keeps its meaning (where the defect is, the polygon mode) and the letters
  still start the class search. At 375 px every control of the flag (dialog, viewer, Info tab) is 44 px tall.
  **Check labels** (pt **Conferir rótulos**; classes, anomaly, boxes and masks, one shared module) is a button at the end of
  the row of the review segments, with the count of labels not checked yet ("Check labels (80)"). Pressed, it walks
  the labeled images whose label is not checked (`state=labeled&checked=false`, the segments let go) and a bar above
  the work area shows the choice of images (**All labeled images**, **Flagged images**, or **Class: Rose**; "The
  classes of the filter" when the class filter has several), the progress of this walk ("12 of 80 checked", a thin
  bar), **Confirm** (C), **Flag** (Shift + M) and **Stop checking** (back to Labeled), with one line on the keys and
  on what checks never change. **C** (or Confirm, or the class the image already has) marks the label checked: the
  write goes first, then the image leaves the walk and the next one opens, with "Checked: Rose." and **Undo**, which
  takes the check off and puts the image back. A class (a digit, Shift + digit or the picker) changes the label and
  checks the new one. Shift + M opens the flag note in the Info tab; once flagged, the next image opens with the focus
  back on the image (the image stays not checked). The class filter of the queue narrows the walk. The end of the
  walk says "Done: 12 labels checked here." (or "No label waits for a check here.") with **Check all labels (n)**
  when labels outside the choice still wait, else **Stop checking**. The keys were chosen free: C is used by no
  Label screen nor the app (Ctrl + C stays copy), Shift + M is the Flag key, the digits stay the classes. At 375 px
  the title goes (the pressed button names the bar), the choice takes the row, Confirm, Flag and the close button
  (Stop checking, named) share one row and every control is 44 px; the keys and their line are hidden.
  On boxes and masks the same bar stands above the work area: a box or a mask that is wrong is fixed first, then
  **C** (or Confirm) checks the image once its last edit is written, so the check is never taken off by a save that
  was still waiting; the line says "Fix the boxes if they are wrong, then C confirms them" ("the shapes" on masks). An
  image counts as labeled with a box or when it is marked complete. A change to the label of a checked image (a box
  moved, added or removed, an answer to a suggestion, an undo) clears Checked in the Info tab at once. C is free on
  the box screen too (the tools keep their letters). Anomaly uses the bar of classes (the digit of Normal or Defect
  changes the label and checks it).
  Overview adds two rows to the card "Labels" while they are not zero, **Not checked yet** with "Show not checked"
  (Data: Labeled with the chip Not checked) and **Check labels** (Label opened in the check pass on every labeled
  image; at 375 px both links go under the name, 44 px each), and **Flagged** with "Show flagged" (Data: the chip Flagged). Evaluate
  says above the measure "3 images kept to measure are flagged. A flag does not change the measure." with "Show
  flagged images". On a boxes or masks type the card shows only these two rows (it has no review segments).
- **Geometry checks** (built on boxes and masks, issue #1322): six checks read the shapes and nothing else, a
  very small object, two boxes of one class almost the same, a box inside another of its class, an object cut by
  the edge of the image, an outline that crosses itself and a mask in tiny loose bits (thresholds in Settings). An
  image with an issue shows a quiet strip under the editor, one line per issue with the warning icon ("Bolt: very
  small, 0.02% of the image (limit 0.05%)."), "1 of 3" with the next arrow when there are several, **Fix** (selects
  the object with the Select tool, ready to move, resize or delete), **Ignore this** (remembered per object, with
  **Undo** in a toast) and an X that hides the strip for this image. The object is outlined on the image in the
  warning color, `--warn-on-canvas` (the other box of a pair dashed). Nothing blocks saving and no label changes by itself; a save reads
  the checks again. The row of the review segments ends with **Geometry issues (n)**, a toggle that lists only the images
  with an issue (it lets the segments go; pressed again it goes back to the list and the image it left); an empty
  list says "No geometry issue here" with **Show the labeled images**. At 375 px the strip sits under the image and its toolbar, the actions take their own row and Fix,
  Ignore this and the X are 44 px.
- **Suggestion on the image** (built): a dashed outline around the image (`--suggest-on-canvas`); the chip with
  the class and the level is shown ONCE, in the answer bar under the name, never again over the image. The screen keeps
  each suggestion it read, but never an answer without one: an image first seen in To label shows the suggestion a
  later learning (or an undo) gave it when it opens again in Suggestions to review.
  **Accept** (Enter, A) makes the label `confirmed`; **choosing another class** (a key, the picker or a click on
  the list) makes it `corrected`; **Reject** (X) labels nothing and remembers "not this class here". **Choosing
  the same class the suggestion names counts as Accept** (`confirmed`, the same in the client and in the API,
  which also turns a `corrected` write with the guessed class into `confirmed`); nothing becomes a label without an action. For Don't know the chip shows only the
  level and Enter does nothing. The Info tab lists the suggestion, the second option, the model and the strip
  **Looks like these**: the three nearest labeled examples with their class.
- **Trace of label changes** (built): every label write says how it was made (`via`: clicked, with a key, a
  suggestion accepted or corrected, in a batch, imported, undone). When this screen replaces a class a person had
  given, a toast says so with Undo ("Changed Hail to Snow. Undo", 6 s); when the screen finds that a class changed
  while it did not edit it (another tab, a batch in Data), a warning toast stays until closed: "A label changed
  that you did not edit: Hail to Snow. Undo". The Info tab lists the **History** of the label, newest first: each
  class it had, what replaced it, when and how.
- **Tool rail** left of the canvas (built; vertical, 44 px icon buttons without captions: the name is the tooltip and the
  accessible name, and the active tool has a soft fill with a 2 px bar; on phones a small strip floating over the top
  left of the image): the queue button, the tools of the active type and
  the image adjustments. Tools belong to the type and the rail shows only the ones that exist (no ghosts): none
  for classification; `Select/move (V) | Box (B) | Pan (hold Space)` for detection; `Select/move (V) | Polygon (P) |
  Brush (R) | Eraser (E) | Click-to-segment (S) | Pan (hold Space)` for segmentation (`TOOLS` in
  `label-tools.js`). Zoom is the bottom bar, the
  wheel, a pinch and `+ - 0 F`. `T` goes to the next annotation type of the project (the switcher of the top bar).
- **Canvas layers**, bottom to top (the stack is built in `label-canvas.js`; `image` and the boxes in `labels` are drawn): `image` <
  `reference` (hidden; it never reaches this screen) < `human labels` < `suggestions` (dashed) < `heatmap` < `selection and
  handles` < `HUD`. All layers share one frame, the rectangle the fitted image covers, in image
  coordinates, so zoom and pan move them together; the frame follows the free height of the panel between the strips
  above it and the bottom bar, and is placed again on the next animation frame when a strip appears or goes while an
  image opens, so the bottom rows of a short window are never under the bottom bar; `canvas.layer(name)` gives the container a tool draws into. The fill of the boxes is the `Fill` button of the bottom bar and `O`. Boxes and
  their handles are elements placed in percent of the frame (`components/boxes/box-editor.js`), masks are a second canvas; labels
  are never painted into the image canvas.
- **Right panel in contextual tabs** (built; from 1100 px up 280 px wide, or 18% of a wider window up to 360 px until it
  is resized, with a **splitter** on its left edge: drag it
  or focus it and use the arrow keys (Home and End for the narrowest and the widest, a double click for the default) to
  resize it between 240 and 520 px, the width is kept in the browser; 32 px tabs; class rows are 28 px with no tint
  (a number key, the swatch, the name, the number of images and a check; the selected row has a soft fill and a 2 px
  bar); under the image on a tablet held upright, 768 to 1099 px wide and at least
  760 px tall, so the image has the whole width; beside it, 15rem wide, when held sideways): `Classes | Info` for
  classification and `Classes | Shapes | Info` for boxes (the panel lists only the tabs that have content); `Model
  (suggestion, "Looks like", why)` joins when there is a model. Info shows file, size, position in the list, and the
  class and how it was set (classification) or the number of boxes; with boxes, **Rejected** lists the classes of the
  suggested boxes a person rejected on the image (with how many when more than one, the model and the date), each
  with Forget and an Undo toast. **Shapes** lists the boxes of the image: 28 px
  rows (36 on a touch screen, 44 px hit) laid out as eye 24 | swatch 10 | class name | source icon 14 (you,
  corrected, confirmed) | "more" 24; after the class name a muted mono "#2 · 142 × 96 px" gives the number of the box in the list and its size, so rows of one class are told apart (suggestions show the size only); the name and these details wrap onto a second line instead of being cut, and the eye and "more" buttons are named with the number ("Hide shape #2 of person"); no tint, the selected row has a soft fill and a 2 px
  bar; hovering a row highlights its box and dims the others, and the other way round; arrows, Enter and Delete work
  in the list. The eye hides a box (not drawn, not hit-tested; the row stays, muted, with the eye-off icon) and
  `Shift`+click shows only the class of the row (the other boxes dim to `--overlay-dim`; again to show all); the "more"
  menu has Duplicate and Delete box. The suggested boxes that wait for an answer follow, one row each with a dashed
  swatch and the level in words (Likely, Uncertain) in place of the source icon; a click selects the suggestion (the
  strip shows its answers), the eye hides it on the image (it still waits for an answer) and Delete or the "more" menu
  (Reject) rejects it. The title adds their count ("2 boxes on this image · 2 suggestions"). The eye and the menu show on hover, on focus and on the selected row, not as a
  column of icons (always visible on a touch screen). The tab reads "Shapes 45" (the boxes and the suggestions listed; count in mono, muted); the sentence
  "45 boxes in this image" is only the live text for screen readers. The Classes tab
  starts right under its search field; only the footer ("Go to the next image after labeling") sits at the bottom.
  At the end of the list a note under the strip says how many images are still not labeled (with a button to show them), that the job is done, or that every image is labeled; it is written again whenever the counts change while it is on screen.
- **Queue** (built; left, collapsible with the rail button and its own Close, the choice is kept in the browser; open
  the first time only from 1600 px so a narrower window keeps the room for the image): follows the active type (an image
  is "done" per type); a horizontal filmstrip under the canvas from 768 to 1099 px and under the classes on phones.
  The component takes extra query parameters of the images list (`scope`), so the screen can show only the images of
  one job.
- **Label header** (class chip, source icon person, model, confirmed or corrected, time, save state) is one reusable
  component: shapes reuse it (tooltip and list) instead of a new one.
- **Bottom bar** (40 px): the image navigation, zoom and fit as quiet icon buttons, then Undo and Remove label.
  The navigation is one compact cluster, `|< < [3 / 15] > >|`: First (`Home`), Previous (`←`), the position field,
  Next (`→`) and Last (`End`), icon buttons with a tooltip and an accessible name. Typing a number in the field and
  pressing Enter opens that image (a number past the end opens the last one; Esc puts the position back); First,
  Last and the field read the pages of the list up to that image. On a phone the cluster takes the first row of the
  bar, the view (zoom, fit, fill) the second and the actions with Complete the third.
  With boxes it is one row while it fits (the gaps shrink first; a bar too narrow wraps instead of cutting a
  button, Complete at the right end of its row; under 1000 px of bar, a narrow window or a wide side column, the
  secondary buttons show their icon only; under 760 px, 1280 px with the queue open, the zoom buttons and Full screen
  give way to their keys and Layers to its icon, so Delete and Complete stay on the row): the navigation, zoom, fit,
  the **Layers** button with the fill step beside the icon (`20%`, mono 12 px, the name and key `O` in the tooltip),
  Undo, Redo, **Delete box** (the selected box only, Delete key), a "more" menu with **Remove all boxes (N)** (danger
  item, written out, undone from a toast; off with no box, its tooltip says why) and the primary **Complete** at the right end, 32 px high (44 px on a
  phone, where Delete box leaves the bar for the Shapes row). It names the action while the image is in progress
  ("Complete", the same word at every width) and, once complete, the action that undoes it ("Reopen", secondary, at every
  width): the strip above the image alone says the state. Undo and Redo are their arrows at every width. Toasts of this screen stay
  above the bar (8 px), left aligned with it, one sentence with no "Done" prefix.
  **Copy previous** (issue #1325, boxes; key `Shift + D`, listed in `?`) sits after Redo: an image of a fixed camera has its
  objects nearly where the previous one had them, so the button places the boxes of the nearest earlier image of the
  list that has some (else of the last image the person gave boxes on this screen, since in To label and To review
  the earlier images have none) on this one, as the person's own (`source` human, never a model's), the first one selected, and
  the Info tab says `Copied: 2 boxes from img1.jpg. Not saved yet.` The copy is staged, not saved: a line under the
  image says so with **Keep copy**, and nothing is written until the person edits a box, marks the image (Complete,
  Not here) or presses Keep copy; one **Undo** (`Ctrl+Z`, also after the copy was kept) takes the whole copy back, and
  opening another image drops a copy nobody kept. The button is never offered on an image kept to measure (copying would
  take it out of the measure), is off (focusable, a click and its tooltip say why) when no earlier image of the list has
  boxes and none got boxes on this screen, or when this image already has some, and is 44 px with an icon only on a phone, in the row of Undo and Redo.
  The shortcut never fires in a text field. A segmentation type has the same button, key and rules, and says shapes
  where boxes say boxes: polygons are copied from the state of the earlier image, and each mask is read from its stored
  PNG onto the grid of this image, so its pixels are saved with the copy (an image of another size stretches it).
  **Choose what to copy** (a small down arrow joined to Copy previous, one split control, shown only while Copy
  previous works) opens a dialog for the objects of the image the copy comes from: a **Class** select (All classes, or one
  class with its count; picking one ticks that class alone) over a list with one tick box per object (`1. cat`, and
  `, polygon` or `, mask` in a segmentation type, 44 px rows on a phone, a long list scrolls inside the dialog) and
  the line `3 of 8 selected`. **Copy selected** stages only the ticked objects exactly as the full copy is (selected,
  not saved, one Undo, Keep copy); with none ticked the dialog stays open and says so. On a phone the empty menu of
  more actions gives its place to the arrow, so Complete keeps the row.
- **Canvas**: the image sits on the neutral dark `--canvas` in both themes.
- **Phones** (built for classify and review): the image takes 46% of the height (375 x 812: 373 px) with the name line
  (position and save state), the current label and the rail floating over it, the tools under it and the classes under
  those (four visible without scrolling). *Draw* mode is a full-screen canvas with a bottom tool bar and classes in a
  bottom sheet. On the segmentation types the options of the tool in use sit in a row over the bottom bar (polygon:
  New shape, Cut a hole and Snap to edges; brush and eraser: the size slider with its value, and Paint under the finger;
  click-to-segment: Points or Box, Accept and Discard), all 44 px targets; Fill holes is in the "more"
  menu. A finger paints with the ring 56 px above it (below it within 56 px of the top of the canvas); two fingers
  pinch and pan and never draw.
- **Reserved keys**: letters `V B P R S E N` for tools, digits stay for classes, `Alt+1` to `Alt+9` for tools when the
  digits are off.
- **Image tools** for low-contrast images (built): brightness (40 to 250%), contrast (40 to 400%) and gamma (0.4 to 3)
  sliders in an **Adjust the view** panel opened from the rail, with **Back to the original** and a visible Close.
  They change only how the image is drawn here (a CSS filter and an SVG gamma filter on the image layer): the file,
  the thumbnails, the labels and the exports are untouched; the values are kept per project in the browser, a dot on
  the rail button and a badge on the image ("View adjusted. Show the original") say the view is adjusted, and the
  badge goes back to the original in one click.
- **Classes in Label** (built): an unknown class is created without leaving the screen: type a name in the picker; when
  nothing matches it offers **Create the class "name"** (a click creates it; Enter only highlights it and says so until a second Enter, so a typo plus Enter never makes a
  class), the class is added to the project and
  set on the image, and the lists, the queue marks and the filters know it at once. A refusal (name too long) shows
  under the button. The picker in the Data dialogs only chooses.

**Learn again on its own** is a row at the bottom of the Learn card in Models > Train (for a type of boxes, in the side column above Start, counting new complete images: Complete or No object, at least 10 before it starts). On Label it is one 32 px line in the header, "Learn again on its own: Off · Set up" (the state in one word: Off, On, Learning, Needs you), whose button opens a popover (a bottom sheet above the bottom bar under 768 px) with the model line and the same row; it is never part of the page flow, so at 1280 x 800 the image starts at most 200 px from the top and is at least 520 px high. The row has: a switch (off by default), the number of new examples that starts a learning (5 to 1000, 20 by default) and one state line, always with an icon and words: Off, counting ("On. 12 of 20 new examples since m3."; when the number is reached but a job or the pause between learnings holds it, it says it starts as soon as that ends), below 30 examples (the least for the model to give Likely answers; the line says so), waiting for the running job, learning, and the paused states with their button (a pinned current version: Open Versions; images not embedded: Embed now; weights not downloaded: Learn again once) or the failure of the last automatic learning. It saves 400 ms after a change of the switch or a step, and when the number is left or Enter is pressed, never while typing (10 on the way to 100 does not start a learning) ("Saved"), keeps the value when the save fails ("Not saved" with Try again), accepts Up and Down by 1, PageUp and PageDown by 10, Enter to commit and Esc to restore, and announces only a change of state. No toast is shown when an automatic version ends: the screen offers it like any other. The Label of a type of boxes has the same header button and bar; its button reads "Learn from the boxes" and opens Models > Train, where that type learns.

```
 Label, 1280x800, workspace layout (the right panel shows Classes and Info)
 +--side--+---------------------------------------------------------------------------------+
 | Proj.  | Magnetic tile  [Classify][Boxes][Masks]    15/40 [=====segments=====]  [? Keys]  |
 | Data   +--+-------+---------------------------------------------------+-------------------+
 |[Label] |Q |tools  |  Blowhole_exp1_265077.jpg   Image 1 of 25         | Classes|Shapes|Model|
 | ...    |u |[V]    |  [Labelled by you, 11:03]       Saved             | [1] Blowhole   3  |
 |        |e |[B]    | +-----------------------------------------------+ | [2] Crack      3  |
 |        |u |[P]    | |                                               | | [3] Fray       3  |
 |        |e |[R]    | |              CANVAS (all free space)           | | ...               |
 |        |  |[S]    | |   layers: image/labels/suggestions/heatmap     | | Search ______     |
 |        |  |       | +-----------------------------------------------+ | Looks like [3 pics]|
 |        |  |       |  [<][>] [-] 100% [+] [fit] [Layers v] [Undo] [Del] | [Save and next]    |
 +--------+--+-------+---------------------------------------------------+-------------------+
```

Review reuses this workspace in **review mode** (suggestion layer on, the tool rail reduced to Accept, Correct and
Reject, the queue sorted by uncertainty): one editor, two modes.

```
+--side--+-----------------------------------------------------------------------------+
| Proj.  | Project "Fabric stains" - Label                  [? Keys] [Queue 0] [dark]   |
| Data   | 1 Data 412 > 2 Label 43 > 3 Learn round 3 > 4 Review 12 > 5 Evolve           |
|[Label] | "The model learned from 43 examples. 12 new since round 3."                  |
| Learn  +---------+-------------------------------------------------+-----------------+
| Review | Queue   |                                                 | Classes         |
| Evolve | [img] ok|                                                 | [1] stain A  12 |
|        | [img] ok|            [   IMAGE   ]                        | [2] stain B   8 |
|        | [img] <-|                                                 | [3] normal   10 |
|        | [img]   |                                                 | [0] Skip        |
|        | [img]   | [V move][B box][P poly][R brush] 100% [0 fit][⛶]| (few: stain B)  |
|        | 18/60   | [<-]  Z undo            [Save and next  Enter]  | Looks like:     |
+--------+---------+-------------------------------------------------+ [3 thumbs]      |
```

**Queue filters of boxes**: the 240 px queue has one row of filters, a **Show** select (All, Unlabeled, Labeled, In progress, Complete,
No object) and the class filter. An image whose boxes change in the workspace so that it no longer matches the state shown stays
where it is, faded to 45%, until the filter is touched again (nothing moves under the pointer).

**States of an image of boxes** (Data and Label): each image is in exactly one state, from the boxes, the **complete** mark and the
classes marked "not here", and the counts add up to the images in scope:
- **To label**: no box, not marked complete, nothing marked absent (and no suggestion to review, which is its own segment).
- **In progress**: boxes, or a class marked absent, but not marked complete (objects may be missing). It never counts as background:
  missing objects are unknown, never negatives.
- **Complete**: marked complete, with boxes (every object is drawn).
- **No object**: marked complete with no box (a real negative: the export writes an empty label file for it). Marking it is a
  deliberate act: it teaches the model that there is nothing in the image.

**Labeled** is In progress + Complete + No object (the images the export writes). Under it, a row of chips `All | In progress |
Complete | No object` with counts (28 px, 36 on touch; on a phone the chips wrap onto a second row, with 40 px targets, so the last one is never cut); the selected chip has the
brand fill and border, a polite live region says "Complete, 45 images." and one dismissable line says "Complete and No object teach the
model. In progress does not count as background." The thumbnail mark is a half-filled circle (In progress, warning colour), a check
(Complete, ok colour) or an empty circle (No object); the icon is never alone, the tooltip and the aria text say the state. Empty
states: "No image in progress. Images with boxes that are not marked complete appear here.", "No image marked complete yet.", "No
image marked as having no object." The export dialog says how many of the labeled images are in each state. The two counts differ on purpose and each screen says why: Label counts the labeled images (In progress included, "1 of 4 labeled"), while Models > Train counts only the Complete and No object ones, because only they teach the model; with none yet it says "No complete images yet. Boxes teach the model once their image is marked Complete in Label.", and the line about the images In progress says they stay out until they are marked Complete. In Label the Shapes footer of an image not marked complete says it does not teach the model yet, and the tooltip of **Complete** says what the mark does.

**Class filter** (Data and Label): shows one or more classes, **inside the segment that is selected** (To label, Suggestions
to review or Labeled), so the counts of the segments and of the level chips are of the classes chosen. It is a view, never a
label: it changes no count of Overview, no support and no export.
- **Parts**: `+ Class` (first, so it does not move when chips are added), one chip per class (swatch, name cut at 18
  characters with the full name in the tooltip, and an `x` with the label "Remove Hail from the filter"), `Clear` after the chips
  (not drawn with no class) and, with more than 8 chips (2 on a phone), `+N`, which opens the picker. Chips wrap; there is no
  horizontal scroll of the page. On a phone the row is one line (`+ Class`, the chips that scroll inside their own row, `+N`,
  `Clear`), with 40 px targets.
- **Picker**: "Show only these classes", a search box (focused on open), one row per class with a checkbox, swatch, name and image
  count, `Show N classes` (disabled with none) and `Cancel`. Enter in the search toggles the first match, Space toggles the
  focused row, Esc closes and the focus goes back to `+ Class`. Up to 50 classes.
- **Keyboard**: each `x` is a tab stop; Left and Right move between the chips; Delete or Backspace removes the chip and moves the
  focus to the next chip, else to `+ Class`; after `Clear` the focus goes to `+ Class`. A polite live region says "Showing Hail,
  Snow. 57 images."
- **Empty**: "No image of Hail or Snow in Suggestions to review." with **Show all classes** (clears only the classes).
- **Address**: `?class=c001,c004` (ids in the order of the classes of the project). A reload or a link opens the same view; Data
  and Label read the same key, and **Review these in Label** carries it. A class that was removed or merged is dropped silently;
  none left means no class filter. The reference does not take classes: choosing a class leaves it.

**Class per image** (available; built for 5 classes and for 500)
- **Layout**: progress on top ("43 of 120 labeled", with a tooltip that says it counts every image with a box, complete or "not here" and no suggestion left to answer, the same images as the Labeled tab: an image whose suggestions wait for an answer stays under Suggestions to review even with boxes drawn, so drawing a box there never makes it labeled; the count of a class is images, and its tooltip says so; after an edit the header, the tabs and the class counts move at once and the server confirms them a moment later; and a bar split in one coloured segment per class, with the biggest
  classes and their counts); then the queue (filter chips All / Unlabeled / Labeled and the class filter, thumbnails with the
  class colour and name of each labelled image, the current one with a heavier border and an inverted number), the
  big image (fits the panel; wheel or pinch zoom towards the pointer, drag to pan, double click toggles, swipe sideways
  on a phone for next/previous; toolbar with previous, next, zoom, fit, **Undo** and **Remove label**) and the
  classes. Above the image, the current label with its provenance ("Labeled as [Crack] set by you, 28 Nov,
  11:03"; "imported" for a label that came with an imported dataset) and the save state (Saving, Saved, or a failure with **Retry**; every action is saved at once).
- **Choosing a class** (all end in the same place; the label is drawn at once and confirmed in the background):
  click a class; press `1` to `9` (the first nine classes in project order, the number is on the chip); type a letter
  or press `/` to search; or pick a **recent** class (the last nine used, kept per project in the browser; `Shift + 1`
  to `9`). After a class is chosen the next image opens (a checkbox turns this off).
- **Search**: the box is sticky on top of the classes panel; it ignores accents and case, puts names that start with
  the text first, says how many match, moves with the arrows, applies with Enter and clears with Esc. The same picker
  opens in dialogs (Label N selected); the class filter has its own picker with checkboxes.
- **Many classes**: up to 30 the classes are wrapped chips; above 30 the panel becomes a compact list (one class per
  line, colour bar on the side, count on the right) under the search and the recent row, scrolling inside the panel;
  tested with 300 classes. On a phone the image stays on top while the classes scroll under it, and the queue that
  ends the page slides over the image, so its filter row (+ Class, Tags) is always in reach; that panel is
  compact (position and save state over the image, the "how" line hidden, the image 46% of the screen height) so four
  classes show under it, and the search box scrolls with the list.
  In a segmentation project the image, its option strip and the bar of actions are too tall to stay on top, so there
  the image scrolls away with the page and the Classes, Shapes and Info tabs are reached by scrolling down.
  Long names typed by the person (project, class) wrap anywhere instead of widening the page.
- **Keys** (listed under `?`, never fire in a text field or dialog, off with the Settings switch): `1`-`9`,
  `Shift + 1-9`, letters and `/` (search; `A` only accepts the suggestion and does nothing while it is still loading,
  so it never starts a search that the next Enter would apply), `<-` and `->` (previous and next without labelling),
  `Backspace` or `Delete`
  (remove the label), `Ctrl/Cmd + Z` (undo the last change; the image it touched opens), `+` `-` `0` (zoom, fit). On
  this screen the digits label and the letters search the classes, so the `g` sequences do not work here.
- **Concurrency**: every write sends the `rev` it saw. If another tab changed the image meanwhile, a dialog says in
  plain words what is there now ("While you were choosing Crack, another tab labeled this image as Fray") and offers
  **Keep Fray** or **Use mine: Crack**; closing keeps the current label. A failed save returns the screen to the
  previous label and offers **Retry**; when the project (or the class) is gone, retrying cannot work, so there is no
  Retry: a **Go to Projects** link clears the current project instead.
- **Grid labelling** ("Label N selected" in Data): select many images (click, Shift, drag), click the button and pick
  a class with the same picker. Recorded as `human` with `via: batch`. A quiet note: "Labeling a selection is fast;
  check that the images really are the same class." Projects of boxes and classes only; segmentation has no grid labelling.
- The `?` dialog lists only the shortcuts that work on the page on screen: on Label the letters search the classes, so
  "g d Go to Data" and the other `g` sequences are not listed there (they work on the other pages). On the Label of
  boxes and shapes the list is grouped (General, Images, Classes, Tools, Boxes or Shapes, Brush and eraser, Click to
  segment, Suggestions, View), only with the keys of the type on screen; within a group a key has one row, its
  meanings in each mode side by side. **Compare with mN** over the image is `W`, a key no other Label action uses.
  The keys line that a screen reader reads with the image follows the mode: with a suggestion selected it gives A or
  Enter accept, E correct and X reject.
- Under the file name Label shows "Image 1 of 1,346 · 1,888 × 1,272 px": position and dimensions are separated by a
  middle dot, so "1.346 1.888" is never read as one number in pt.
- After the model exists, the panel shows **"Looks like"**: the 3 nearest labelled examples.
- Never fire a shortcut while a text field has focus (typing "3" in a class name must not label the image).

**Boxes** (built for detection, `components/boxes/box-screen.js`, design of issue #202): `V` select/move, `B` box (drag, or two clicks
one per corner; the tool stays on for the next box), `Delete`; with the Box tool, as in Label Studio and Roboflow, a
click on a suggested box or a box of the person selects it (suggestions first, the smallest under the pointer, a
repeated click goes on to the next one) instead of starting a box, a drag always draws (also from inside a box, for a
part inside an object), a click on empty space places the first corner of a two-click box, and once that corner is
placed the next click closes the box wherever it lands (issue #646); a new box takes the **current class** (the
highlighted row of Classes; keys 1 to 9 or the search set it, and also change the class of the selected box; a class
typed in the search is created in place). A box is a thin class-colour outline, all of it outside the box so the edge of
the object stays visible: 1.5 px with a 0.5 px white line outside (2 px on the hovered or selected box), no fill by default, with a 20 px chip
above its top edge (shortcut digit, full name, source icon; truncated from 95 px wide, hidden under 48 x 24 px or
when it would cover another box, and shown in full on hover and selection; no first-letter badge; no minimum box
size); from 41 boxes on one image the outline takes the thin step (1 px and 0.5 px halo). The selected box has no extra
ring: a light tint of its class colour and eight 12 px handles with a 24 px hit area (44 px on
touch and phones). Dragging inside moves, a handle resizes (a corner or side dragged past the opposite one flips the box, so it follows the pointer, and it never gets under 6 px), a drag shorter than 4 px is a click, the readout shows
the size in pixels of the image while drawing or resizing. Keyboard only: Enter answers like the button on screen, as in
CVAT: with a suggested box selected (and no box of the person) it accepts it, also in its Correct state (as
`corrected`; that state says its keys in the strip: arrows move, Ctrl and arrows resize, Enter accepts, Esc
cancels); with nothing to answer, Enter with the Box tool adds a box in the middle of the view; arrows move the selected box 1 px (Shift 10), Ctrl and arrows resize it from the bottom-right
corner, Tab and Shift+Tab walk the boxes (on the image), Esc cancels a drawing, then deselects, then goes back to
Select; Ctrl+Z, Ctrl+Shift+Z (or Ctrl+Y) undo and redo per image; tap `H` to hide or show every shape (the eye in the header of the Shapes tab does the same; the state resets on the next image), hold `H` to only peek, hold `Space` to
pan. Every change is drawn at once and the whole image (boxes, `complete`, `absent`) is saved a moment later with
its `rev`; another tab that saved first opens a dialog that says what each tab changed ("removed 1 box of
car") and keeps both changes (this tab's on top), its boxes or this tab's; a tab that comes back draws what another
tab saved on the image on screen. Zoom `+/-`/wheel, `0`
fit. **Full screen** (the button after fit in the bottom bar, or `F`) is for large images: it hides the app
menu, the top bar and the rows over the image and asks the browser for real full screen, while the tools, the strip,
the side panel, the bottom bar, every shortcut and dialogs stay; the button, `F` or Esc leave (an Esc that closes a
dialog or cancels a drawing does only that). It is not offered on a phone or a touch screen, where Draw mode already
gives the whole screen. Overlapping boxes, of the person or suggested: boxes are drawn largest first (a box inside another lies on
top), a press takes the selected box when it is under the pointer (so it can be dragged from anywhere inside it) and
else the smallest box there, and a click that does not move goes on to the next box under the pointer, smallest first
and round again; the Shapes tab reaches any box too. A suggested box that was moved keeps its place, marked as
edited, while another one is selected, until it is accepted (as corrected) or rejected; Esc in its Correct state puts
it back. Delete and Delete box reject the selected suggested box when no box of the person is selected.

**Complete and "not here"** (built for boxes; family contract 2.4): without a negative signal a missing box is
unknown, never background. The image state is shown with an icon and a word in the strip over the image and in
the Shapes footer: Unknown (nothing marked), Has boxes, Complete. **Complete** (bottom bar, `Ctrl+Enter`, toggles
to the pressed "Complete") says every object of every class is drawn, so the rest of the image teaches background; with
"Go to the next image" on, the next image opens. While a suggested box of the image waits for an answer the image is
not marked: a message asks to accept (Enter or A) or reject (X) it first (or to bring it back with Show more when the
bar hides it), because a pending suggestion contradicts "nothing else here". Answering the last suggested box keeps the image open with a message to draw what is still missing and Complete; only Complete opens the next image. `N` marks the current class **not here** on the image (refused with a
message when the class has boxes there; drawing a box of an absent class removes the mark); the Shapes footer lists
those classes as chips with a remove button. The strip over the image is always 36 px high (state word, count, and
for a selected box its chip), so the image never moves when the first box is drawn or the next image has boxes. An
image with no boxes shows "Unknown" and "No boxes" on one line (never wrapped); *Complete* (`Ctrl+Enter`) in
the bottom bar marks it complete with no boxes, with a toast "Marked complete. Undo" (5 s) that undoes
it even after the next image opened; `Ctrl+Z` and the Undo button do the same while the image on screen has nothing to undo (they go back to the image that was marked and take the mark off, as in classes). "No boxes yet. Draw one (B)." is said once, in the empty Shapes tab. The how-to
line ("Draw a box (B): it gets the class ... Keys 1 to 9 change the class.") shows in the strip only until the first
box of the project is drawn and only when the canvas is at least 900 px wide. Every mark is part of the state of the
image, so undo, redo and the `rev` rules apply. One line of help shows once per project: "Images you mark complete
teach the model what is background. Unmarked images are never used as background." Queue thumbnails show a check
for complete images and the number of boxes; the filters of a type of boxes are the states In progress, Complete and No object, in Label and in Data; the project overview counts the complete images.

**Polygon** (built, `components/shapes/polygon-editor.js`): a segmentation type opens the same workspace as boxes, with
the Shapes tab and the words "shape" and "shapes" instead of "box". The polygon tool is the first tool. A click adds a
vertex; a click on the first vertex (its ring turns `--selected-on-canvas` when the pointer is close enough), `Enter`
or a double click closes; fewer than three vertices never close ("A polygon needs at least 3 points").
`Backspace` removes the last vertex and `Esc` drops the polygon being drawn. A vertex near a vertex of
another polygon snaps to it (a ring shows where); with **Snap to edges** on, it also snaps to the nearest point of an
edge; `Ctrl` held turns snapping off. A vertex within a few screen pixels of the border goes onto the border. A HUD
is the one hint of the tool (the strip above the image has no how-to sentence in a segmentation type): it
says what the keys do, counts the points and, while drawing, offers **Remove last** and **Close** (the ways without a
keyboard or a double click). From 768 px it is a band under the image with the room of three lines, so the image never
moves and the sentence is never cut by a button; on a phone it floats at the top of the image and only the counter
and the two buttons show.
The option strip under the header (two rows high from 768 px on a window at least 1000 px tall, so changing the tool
never moves or rescales the image; on a shorter window it is one row and gives that room to the picture) has **New shape | Cut a hole** (`M`) and **Snap to edges**: in Cut a hole, the next polygon drawn
inside a polygon (the selected one, or the one under its first point, which is then selected; with none there the
message comes before any point is drawn) becomes a hole of it (a hole that crosses the outline or another hole is refused with a
message), then the mode goes back to Add. With Select (`V`): a click picks the smallest shape under the pointer and
`Alt`+click the next one there; a drag moves the polygon (kept on the image); a vertex drags on its own, `Shift`+click
picks more vertices; the hollow handle on the nearest edge adds a vertex by click or drag; `,` and `.` walk the
vertices, the arrows move the picked ones, `Enter` adds a vertex after the picked one and `Delete` removes the picked
vertices (a hole under three goes; the outline keeps three) or the polygon. Undo and redo, the autosave with its
revision, the class keys, Duplicate, Hide and Delete all work as for boxes; the label is written with
`PUT .../labels/{image}/shapes`. A mask (imported) shows as its pixels in the class colour and can be selected, moved
to another class or deleted; its pixels are not edited here. Every line is the outline sandwich (white, black, class)
at a constant screen width; the selected polygon gets the `--selected-on-canvas` ring in the black and white sandwich
and its holes the two-tone hatch (`--hatch-hole`). Hover and selection raise the fill by `--mask-hover-boost` and
`--mask-select-boost`. On a phone the draw mode works the same with taps.

**Brush and eraser** (built, `shapes/mask-brush.js`, `shapes/mask-layer.js`, `shapes/mask-pixels.js`): `R` picks the brush and `E`
toggles the eraser (the left toolbar is the one place to pick them); the right mouse button erases too. The size is
in image pixels: one log slider 1–300 with its value next to it, and `[` `]` (15 %, Shift 50 %, kept between 4 and 400
screen pixels); no hardness, and
"Smooth strokes" 0–10 (default 3) steadies the line: while painting, the ring stays where the brush paints and a dashed line joins it to the pointer it trails (masks keep the edges painted). A click stamps, Shift+click
draws a straight line from the last stamp, Alt+click fills inside a closed outline (the HUD says so only with the
brush), `Shift+F` fills the holes of the mask and `O` and `H` work as for every shape. The first stroke makes a
mask, a stroke that touches the selected mask extends it, and a stroke apart from it is a new object of the same class
with its own box (a toast says so). Holding Shift while dragging adds the stroke to the selected mask anyway, for an
object seen in pieces (a Shift+click still draws the straight line); its box spans every piece and its row in the list says "2 pieces". **New object (Esc)** or `Esc` ends the object. One undo step per stroke; the save goes 800 ms after the last stroke, as a 1-bit PNG
at the size of the image. Masks are drawn on a canvas under the polygons, on a working grid of at most 4096 × 4096
pixels: a bigger image paints at reduced detail (the strip says so when the grid is under half the image) and is
saved at full size. Digits change the class between strokes, never during one; the HUD says "Brush: X" or "Selected
mask: X" (the size is only next to its slider). Without a mouse, with the canvas focused, the arrows move the ring and `Enter` lowers or lifts
the pen (the first `Esc` lifts it, the second ends the object). On a phone the ring sits 56 px above the finger
(below it near the top) with a line between them, or under the finger with "Paint under the finger"; a second finger cancels the stroke, a pen ignores the palm, and the first pick of the
brush says that painting is easier on a tablet or a computer. The mask is the truth; the polygon is one way to edit
it.
**Polygon option strip, Convert to mask and Simplify**: with a polygon selected the strip adds "Convert to mask"
(the polygon becomes a mask of the same class, pixels whose centre is inside, holes left empty; one undo step; a
confirmed suggestion becomes `corrected`), and, only for a polygon that was traced from a mask in this session, a
"Simplify" slider (0 to 20 px, step 0.5, starting at the tolerance the polygon was traced with) that redraws it from
the full outline with fewer vertices, halving the tolerance while the outline would cross itself or a hole, one
undo step per release. Moving a vertex or the polygon ends that link, so Simplify never discards an edit. Both
controls are 28 px high (36 on touch) and reachable with Tab.
**Merge** (`J`): with two or more polygons or masks of one class selected the strip adds "Merge"; they become one
mask of that class (the union of their pixels, holes included) that keeps the id, the place in the list and the track
of the first of them, so its provenance follows the rule of any edit. A mix of classes is refused. One undo step.
**Split** (`Shift+J`): with one mask in several pieces selected (pixels that touch, corners included, are one piece,
as the "N pieces" of the Shapes tab) the strip adds "Split"; each piece becomes a mask of the same class, largest first.
Every part drops the track (it is no longer one object across the frames), the largest keeps the id and a new part
made from a model's object is `corrected`, so a bulk-accepted guess never comes back as a person's. One undo step.
**Clean up**: with at least one mask on the image the strip adds "Holes and specks…" ("Buracos e pedaços…"), a dialog titled "Remove holes and specks" ("Remover buracos e pedaços") with a size in pixels of the
image (50 to start, the last one used next time) and, updated as it changes, how many holes and loose pieces under
that size the selected masks (or every mask of the image when none is selected) would lose. The largest piece of a
mask always stays. Remove is off while there is nothing to remove, and the line under the size says so ("Nothing to remove at this size. Try a larger value."); a cleaned mask drops the interpolated frames of its
track and follows the provenance rule of any edit. One undo step.
**Click-to-segment** (built) `S`: a click adds a positive point (a black `+` in a white circle), a right click or
Alt+click a negative one (a `−` in a diamond); the markers use the black and white ring, never the colours of
success or danger, and a click on a marker removes it. Dragging more than 4 px draws a box prompt (2 px
`--prompt-box` line in the same sandwich); "Points | Box" in the option strip picks what a drag means and a phone
gets a "+/-" toggle for the next tap, back to "+" after each mask. The candidates (Small, Medium, Large, each with a tooltip that says what it covers) show as 64 px
thumbnails beside the prompts (a strip at the bottom on a phone); `,` and `.` walk them and "Best guess" marks one only
when every candidate has a predicted IoU, never the number. `Enter` or Accept keeps the candidate as polygons of
the person, the same rule as an accepted suggestion: one new object per separate part (specks left out), simplified
with a tolerance by the size of each part (it never crosses itself), the first one selected, without touching the others; Simplify then starts from the
traced outline. A press on the image or a click on a candidate moves the focus to the canvas, so `Enter` accepts even right after a click on
a button. The pointer is a crosshair over the image, for points and boxes alike, and shows busy only while
the network prepares the image, computes a slow mask or traces the polygons. "Network: SAM 2.1 | MobileSAM (fast)" in the option strip (each button with the licence of its weights as
a chip; switching prepares the image again and keeps the points),
`Esc` or Discard drops the prompts, `Backspace` removes the last prompt and the tool stays for the next object. A
mask over 80% of the image shows a strip that suggests a negative click or the brush. The image is encoded once
(a job on the device lane): a pill says "Computing the image (first time, about N s)" or "a few seconds" before it
was measured, with Cancel, and the markers stay hollow until it is ready; the next image is encoded ahead, and a small tick "Next image ready" (a status text, so a screen reader says it) appears beside the image counter once it is cached; it goes when the next image changes, the encoding fails or the tool is left. When the image has a suggested region the option strip shows the link "Use the region suggestion, then fix with the brush": it accepts the region as a label (the same answer as Accept in review) and moves to the brush (R). A slow
first click says "Computing the mask…"; a failure shows a strip with Try again. Nothing is suggested on images kept
to measure, and a label of the person is never overwritten.

A tool picked on the rail with the mouse or Enter gives the focus to the image, and a mouse click on an option button of
click-to-segment lets it go, so Enter and Esc keep acting on the candidate and on the polygon being drawn. Masks (brush
and click-to-segment) are drawn with a thin outline in the class colour (about 1.5 screen px at any zoom, stronger when
hovered or selected, faint when another shape is hovered) over the fill, so they read as present as polygons do.

Keyboard alternatives for drawing: arrow keys move a vertex or box 1 px (Shift 10 px); click-click instead of
drag (WCAG 2.5.7).

**Flags: Occluded, Truncated, Difficult.** A box or a polygon can carry three flags that say something about the
object itself ("partly hidden", "cut by the border of the image", "hard to tell"). Under the rows of the Shapes tab,
a group "Properties" with three check boxes belongs to the selected box or polygon (a mask has none, so the group is
hidden); each check box has a 44 px target on a phone. `Shift + 1`, `Shift + 2` and `Shift + 3` set or clear the flag
on the selected object. A row shows the flags that are on as one-letter marks after its size (O, T, D; the words are
in the name of the row for a screen reader). A flag that is off is not stored, so labels without flags read as all
off, and a flag change keeps the provenance and the time of the object. Flags never change what a model learns:
they are not in the dataset view a family reads, and a reference box keeps its flags.

### 4.1.1 Annotation editor: own editor, standard files for exchange

The editor is built into the Label screen. It is the one component for labelling and for reviewing suggestions in
place (same canvas, suggestion layer, accept or correct per shape, provenance per shape), with its own keys, pt and
en texts, accessibility and phone mode, no dependency and no network. Box, polygon, brush and click-to-segment are
built in stages, each on the same tool contract (`activate`, pointer events, `commit`); MIT or BSD helper code is
vendored in `static/vendor/` with its licence file only where it pays back (for example polygon union and
subtraction), never copyleft code.

Exchange with other annotation tools is by files, never a dependency: export of labels to **CVAT for images (XML)**,
**COCO** and **YOLO** and import of the same back, with a class mapping dialog like the labelled import. The buttons
say exactly what happens ("Export for CVAT (XML)", "Import from CVAT"). A person who annotates elsewhere imports the
result as examples or as reference labels (see 4.5.1). The application never uploads images anywhere.

### 4.2 Learn (Models: Train and Runs)

Models (`#/p/<id>/models/<tab>`) has the tabs **Train**, **Runs** and **Versions**. The tab is in the address (`models/train`,
`models/runs`, `models/versions`): a click on a tab is a step of the history, so Back, a reload and a shared link come to the
same tab. The address without a tab opens the tab that was open last, which is remembered per project, except Versions while
the type has no version: Train opens instead.

Under the table of **Versions**, a line says how many downloaded weights files no version uses, with **Clear downloaded weights no version uses** (it asks first, shows no size, and is refused while a job runs) and the list of the weights a version uses, each marked **In use**; those stay. A version you trained keeps its own weights, so clearing does not change it. The line is hidden while nothing was downloaded.

**Train** is a picker with three steps (the same for every annotation type), all always visible, and a column "This learning" beside it (under it on a phone,
where the Start button stays above the bottom bar). The summary of the choice is on top ("Classification › DINOv2 memory › ViT-S/14") with **Reset to defaults** ("Restaurar padrões"; tooltip "Restore the default size and parameters of this family."), shown only when the size or a parameter differs from the defaults of the family: it keeps the family, brings back its default size and parameters (the fields change at once), says "Defaults restored." in a toast and a polite live region, and moves the focus to the size chosen. Choosing upstream filters
downstream and the defaults are pre-selected, so the main path is one click. The taxonomy and the families are in
[models/](models/README.md).
The footer of the "This learning" card (a 1 px rule, then the primary button at the right and the reason it is off in a 12/16
`--text-2` line under it) stays at the bottom of the window on a wide screen: the card scrolls inside it. A family card
keeps its radio enabled while there are too few examples (choosing is harmless): the requirement is said once, in the
footer, never on every card. The speed of a family is a neutral badge: green and amber are for ok and warning states,
not for a property. A family card has 12 px by 16 px of padding and 8 px between cards.

The annotation type is not a step: it is the one of the type switcher of the top bar (and of the switch at the top of the
page on a phone), so the picker and the rest of the app never disagree. A type with no family yet shows the empty state
"No models for ... yet" instead of the picker.

1. **Family**: the families of the catalogue for the type (one manifest each; in the UI the name is the family). When the type
   offers 6 or more of them (disabled ones count) and 2 or more groups hold 2 or more each, a filter row of groups
   (DINO, CLIP-like, Distilled, Efficient CNNs, Other and Domain, in that order, `group` in the manifest) sits inside this
   step; otherwise the families are one list. The recommended family is marked **Recommended**, Domain is always last and
   never preselected, and choosing a group picks its recommended family, else its first usable one. Above the families
   that have both ways of learning, a filter **All | Learns from examples | Fine-tuning** with counts.
   Each row has its name, its chips read from the manifest (its maturity, its licence: *Permissive*, *Gated*,
   *Research only*, *Licence not verified*, **Recommended**, and the neutral tag **Requires a GPU** for a family that
   runs only on a GPU, which stays choosable), one line on when to use it, **Details** for the rest, and the facts line
   ("22 to 86 M parameters · ViT-S/14, ViT-B/14 · Apache-2.0"); the maturity is said in
   words a newcomer reads without a legend (*Proven method*, *Tested*, *Experimental: results may vary*),
   the group lines say what the image models are in plain words (no "backbone" or "self-supervised"), and the way a
   version learns is its technical name with what it does ("ridge: a boundary between the classes", "prototype: the
   average of each class", "k-NN: the most similar examples"), the same in the result sentence, the version card and
   the run card. The rows go recommended, usable (learning from examples
   first), then the ones that cannot be chosen, which stay in place with the reason under them: not installed (with
   **Install**, or the command to run when the app cannot), a licence to accept, the licence not verified, or too few
   examples (boxes for a type of boxes). A research-only family stays selectable with "For research use only; the licence
   is shown before it starts." The test families are offered only when the server runs with
   `CONTINUOUS_LEARNING_TEST_FAMILIES`. Cards and rows are radio groups: the arrows move and choose, Home and End jump.
2. **Size**: the variants of the family as cards titled by what changes between them (for example the SAM 2.1 size), a
   muted line for the part that does not change and the number of parameters, and a **Recommended** chip on one of them.

The summary on top ("Classification › DINOv2 memory › ViT-S/14") has one
button per part that goes to its step. The choice stays in the address (`#/p/<id>/models/train?family=dino&
network=cls-memory-dinov2&size=vits14`) without a new history entry; a value that cannot be used is dropped and the
recommendation applies. The parameters never go in the address.
3. **Parameters**: a form drawn from the parameter schema of the family: a number field with its limits, a choice
   list or a checkbox, with the label and the help in the language of the interface. The advanced parameters are
   folded in **More options**. A field that differs from its default says what that default is ("Default: 4"), and a
   wrong value is written beside the field and nothing is sent. Only the values the person changed go in the request,
   so the others keep their defaults.

The column **This learning** shows the examples per class (swatch, name and number), what the model is measured on ("Measured on
1,224 images kept to measure", or "No images kept to measure: the model will not be measured"), the time the run may take at most, from the finished trainings of this project with the same family and size (the median seconds per image and epoch of the newest five, times the images and the epochs asked; never a fixed number), shown once such a training has finished (the server picks the device: no device field and no word about the hardware), a note that the first use downloads the weights (their licence, and that
nothing is downloaded before the person agrees) and the button. A family that learns from the examples starts the same
job as **Learn and suggest** in Label, with the size and parameters chosen here, and its progress card is under the
button. A fine-tuning family starts **Train on 120 examples**; the first time the weights are not on the computer a dialog
says their size, their licence, where they are kept (the workspace, `cache/weights`, shared by every project) and that the
images never leave the computer, and the training starts when the person agrees. Only one heavy job runs at a time:
the button is disabled while a training runs. A problem with the Python of the models is a banner above the column.

**A run** is a card: the family and size, a state badge (icon and word: Running, Done, Paused, Canceled, Failed), the time left
("up to about 3 min left", counted from the epochs already done, shown only after the first epoch and worded as at most
because the training may stop early) and **Pause**. Four numbers follow: the epoch (x of y), the loss, the best
validation macro-F1 with its epoch, and the examples with their split into training and validation. Two charts draw one
point per epoch, the loss and the validation macro-F1, as inline SVG that follows the theme. The x axis runs to the
planned number of epochs, so the lines grow from the left while the training goes on. Each chart has a text summary for
screen readers, and **View as a table** shows the same numbers. The start time, the version it made and
the parameters used (folded) close the card. A cancelled training keeps the epochs it finished and makes no version; a
finished one makes a version that writes no suggestion until a person makes it current.

**Runs** is the history of every learning of the type, newest first: a learning from examples and a training are rows
of one table, so they are compared by the same columns: **Run** (its number, which never changes, with a **Rebuilt**
chip for a version made before runs were kept), **Family and size**, **Examples** ("320 images", with boxes for a type
of boxes), **Reference measure** (value, 95% interval and n, or "Not enough data"; a muted dash with the tooltip "Not measured: no
images are kept to measure" where it is missing, and the column is left out while no run has a measure),
**State** (a badge with an icon and a word), **Version** (a link, or "m3 (deleted)"), **Started** (the date only for a
rebuilt run) and **Origin** (Manual, Rebuilt, or the name of the setting "Learn again on its own" for a run that started on its own; no chip next to the name). Clicking the name of a run selects it and brings its card into view, the focus on
its title. The card of the selected run says what it learned and measured:
the measure tile, the levels as counts ("Likely 812 · Uncertain 140 · Don't know 32"), the warnings its version kept,
one muted line each ("A batch of 4 images was too large: the training went on with 2 images per batch."), the
examples per class, the head and backbone of a learning from examples, the per-epoch chart only for a training with a
history, the split and the parameters, where a value the training changed follows the one asked ("Batch size 4 (2
used)"); a running run names its step and has **Pause**; a paused run says that its working files and the checkpoint
of its last complete epoch are kept, how many epochs are complete and that Resume starts the next one again, and has
**Resume**; a failed one says why ("Failed: ...", or "Interrupted when the app closed"). Paused,
canceled and failed runs stay in the list, each with **Delete**, and a button under the list deletes all of them.
A training or a learning that waits in the queue is on top as **Queued learning · #2 in line** (its place among the
jobs that wait for the same device) with a **Queued** badge and no number yet (it gets one when it starts); its card
has **Remove from queue**, which takes it out at once and leaves no run, and says that the labels and the suggestions
stay as they are. The waiting card of **Train** has the same button; when the training it follows is cancelled or
removed, here or in Runs, it follows the next training that waits or runs.
The table and the card sit side by side from 1440 px; under that the card is below the table, and under 1024 px the
Examples, Started and Origin columns are left to the card. On a phone each run is a card that opens in place.
Arrow Up and Down, Home and End move the selection between rows; 50 runs are read at a time with **Show 50 more**; a
polite live region says when a run changes state. `#/p/<id>/models/runs?run=<job>` opens a run, and the card and the table
of Versions link each version to its run. Past cancelled or failed learnings left no trace and are not shown. Nothing
in Runs makes a version current, sets a threshold or promotes. With no run the tab says so and offers **Go to Train**.

The anomaly type has models: it uses these same tabs. **Train** shows the Learn card of the type (a family that
builds its bank from Normal images is learned with **Learn**, never trained, so the tab never posts to the training
route), with the reason when Learn is not available, in the words of the family chosen ("Label 2 more images as
Normal to learn: this model needs at least 10."; AnomalyDINO, PaDiM and PatchCore need 1, Dinomaly and
EfficientAD need 10). In the side column the Learn button spans the column with its label centred and the reason
centred under it; the device control is as wide as its three choices. The family and the size chosen in Train are
kept in the browser for the type (anomaly and classification): the **Learn** button of Data and Label learns with
them, its tooltip names them ("Learns with Dinomaly · ViT-B/14, chosen in Models > Train."), or names the recommended
family when nothing was chosen ("Learns with AnomalyDINO · ViT-S/14, the recommended model; choose another in Models >
Train."), and Train opens on them when the address names no network. The parameters of the form apply to the Learn
button of Train only.
**Versions** lists the image AUROC with its interval and n per side (Normal and abnormal images) in the measure
column; the card of a version adds two muted lines under its measure: "Threshold set from N Normal images" (or
"Not enough Normal images to choose a threshold (5 needed)") and, when no suggestion can be Likely yet, "No Likely yet"
with about how many defect images are missing. When some Normal images score above the threshold of their own bank, the card
also has a link "Normal images above the threshold (N)" (up to 500) that opens Data with those images as the filter; Data shows them as a chip,
"N images from the version card", with a button that clears it, and the chip composes with the other filters of the page (the address
keeps it as `?ids=`). Under the image AUROC the card says the shares at the threshold as
counts ("At the threshold: defects found 9 of 10; Normal images flagged 0 of 10"). Compare shows the paired
difference of the image AUROC and its verdict; Runs show the image AUROC of each version and the steps of the run.

For an annotation type that is known but has no models yet (every type available now has families), Models and Evaluate show the standard empty state,
centred (40 px muted icon, a 16 px title, one 14 px sentence, a primary **Open Label** button and an **Open Data**
link), with no error colour: "This type has no models" on Models and "This type has nothing to evaluate" on Evaluate, and the
sentence says that this type can be labelled, imported and exported in Label and Data.
The page reads the family list first and does not call the models route of such a type.

A page never stands empty while it reads its data: its placeholder is drawn at once (the one that replaces the page before it, while the project is read, waits 150 ms so a quick answer shows no flash). While Models reads its data the placeholder has the shape of the tab that opens: table rows for Runs and Versions, the picker and the side column for Train.

**Versions** lists the versions of the type, newest first: version, family and size, examples, when it was made, the
reference macro-F1 with its interval and n (or "Not enough data (n 7)" or "No images kept to measure") and which one is
current. The table has no scroll box of its own (the page scrolls); a row is one 40 px line and a long value ends in an
ellipsis with the whole text in its tooltip. The validation metric (the macro-F1 of a fine-tuned version, the
leave-one-out accuracy "on its own examples" of one that learns from examples) is in the card of the version, not in the
table. A 12/16 muted line above the table names the current version, the one that suggests, and why: pinned, or the
newest while none is pinned, when each new learning takes its place (it is a normal state, not a notice); Make current
pins one. When another version measures clearly better on the same images kept to measure (the same metric and n, none
measured before those images changed, and its whole interval above the whole interval of the current one), the line
names it with both values and points to Compare; Data, Label (next to **Change version**) and the summary of
Evaluate say the same. Links in the
tables (run, version) are brand colour and underlined on hover and focus only.
On a phone (under 768 px) a version is a **card**, not a table row: line 1 "m7" and the family and size (it wraps) with the
44 px menu button inside the card at the right; line 2 the run and the date (12/16, muted); then the labelled values
"Examples 55" and "Measure: No images kept to measure"; the "Current" badge last. The selected card is one fill (`--brand-soft`)
with a 2 px `--brand` rule at the left, and no empty block. The class chips of a run (Runs and Train) wrap as whole
chips (gap 4 px by 8 px, `nowrap` inside a chip, a long name is cut with an ellipsis), so no Models tab scrolls the page
sideways at 375 px, even with 11 or more classes. A row opens the **card** of the version: what it
measured (macro-F1, accuracy and balanced accuracy, each with its interval and n), what it learned from (examples per
class, the split, the best epoch and the suggestions it made as Likely and Uncertain), the warnings it kept while it
learned (one muted line each, as in Runs; none for a version made before they were kept), the charts of its training and
the parameters used, with the value used next to the one asked when the training changed it. No card shows how long a learning took or how big its weights are: those depend on the computer. The actions of the card:

- **Make current** never happens by itself: a dialog says that from then on only this version writes the suggestions,
  that the answers it kept for the images nobody labeled are written as suggestions and that no label changes; the
  button of the dialog confirms. The row of the current version shows a **Current** badge, pinned or not; the other rows offer
  **Make current** in their menu, and the one primary **Make current** button is in the card of the version opened.
  While no version is pinned, the card of the current one offers **Pin as current** (secondary) instead.
- **Change version** in the model line of Data and Label (a small secondary button at the end of the line "Current
  version m3, learned from 11 examples. Details", or "trained on 11 images" for a type of objects, shown from two versions
  on; while nothing learns the folded line has no box around it, like a line of the page) opens a small picker: the versions, newest first, each with
  its family and head, its measured score (or "Not measured") and the **Current** badge on the one that writes the
  suggestions now. Choosing one runs the same **Make current** dialog and job: its kept answers become the
  suggestions, nothing learns again and no label changes. While an earlier version than the latest writes the
  suggestions, the line says so ("Earlier version: the latest is m4.").
- **Delete version** (in the "more" menu next to the title of the card, and in the menu of the row; its three dots
  are drawn large enough to be seen) opens a dialog that reads first what goes: the examples it learned
  from, the answers it kept, its weights and the space freed. It says that labels and the suggestions already on the
  images do not change and that the number is never used again. The current version and one that a job is using
  (a prediction, an export, the writing of its suggestions) are refused in words and the button stays disabled. A
  deleted version leaves Versions, Compare and the learning curve; a training log names it "(deleted)".
- **Suggest with this version** (the current version, when it answers new images: fine-tuned, of shapes, of
  examples with a head, of anomaly; no "again", since it may never have suggested) runs it on the images nobody labeled and shows "Suggesting: 400 of 1,224";
  a version of examples or of anomaly answers only the images it has not answered yet. A version that cannot says to
  learn again in Train instead.
- **Export to ONNX** (fine-tuned versions of classes, boxes and regions, memory versions with their head and
  versions of regions with a dense head; a version of the families that find by example or of separate objects has
  no Export button) asks for
  a folder, new or empty and outside the workspace. A folder the
  server refuses is written under the field. Without the `onnx` package in the ML environment the dialog stays open and
  says which package is missing and points to the install guide (README); the screen never gives a command to run.
- **Export the data of this version** (a link under the facts of a version that kept the list of the images it learned
  from; a version made before that list was kept has no link) opens **Export the data of m2**: three short lines say
  that Train gets the images it learned from, Test the images it was measured on (Validation stays empty) and that the
  images go with the labels they have now, then the format and the folder as in the training set dialog. The job runs
  in the queue; a message says when it starts and, when it is done, the folder and the images of train and test.
- **View comparison** sets the comparison below to this version and the current one (or the newest other one) and scrolls to it; it is disabled, with the reason "Compare needs two versions." as tooltip and description, while the type has fewer than two versions (numbers need not be contiguous after deletions).

**Compare** picks the version compared against (A) and the one judged (B) and shows the verdict of the paired group
bootstrap on the images kept to measure both answered: *better*, *no clear difference*, *worse* or *not enough data*, each with
its badge (icon and word), one sentence on what it means, the difference of the macro-F1 (B minus A) with its 95%
interval, the macro-F1 and accuracy of both sides, the number of images and of near-duplicate groups, and the images per
class behind it. A class below the floor is marked. The verdict never makes a version current. **Compare by group**
follows (section 4.5).

- Memory is live (instant, no click). The button **Learn and suggest** is a job that materialises suggestions
  on every image. "Suggest next 20" proposes what to label next (k-means centroids on a cold start, then margin +
  diversity with 20% random) with the reason "Looks like these".
- Progress as phases, current in bold: `Reading images 120 of 470 - about 1 min` > `Learning from examples` >
  `Suggesting` > `Checking`. ETA only after 5 s and 5% of the work, rounded to the minute; "calculating" before; no
  number if the rate varies by more than 2x. The queue shows one row per user action.

**Train for a type of boxes** uses the same picker. Each family row also carries the chips of its licence, read
from the manifest (*Permissive Apache-2.0*, *Gated* with a lock, *Research only*, *Licence not verified*). The families that can be used come first; a disabled one says why under its
name ("Needs about 30 boxes per class; you have 12.", "It cannot be chosen while its license is not verified."). When the
functionality has a single family that can be used, the step is one line ("Family: X. No other family for
Detection."). **This learning** counts **boxes per class** ("71 boxes in 30 images") and the button says **Learn from 71
boxes**. The run card has no epochs: it names its steps (Reading the images, Finding boxes, Measuring, Writing the
version) with Cancel, and once the version exists one line says what it learned and measured ("Model m1 (family):
learned from 71 boxes in 30 images. Measured on 60 images kept to measure: mAP50 0.41 (0.30 to 0.52).") or "Not measured: no
images kept to measure" with **Reserve some** (Data). In Versions the card of a detection version shows mAP50, mAP50-95,
recall and precision, each with its interval and n in images and boxes; a fine-tuned detector has an ONNX export, a version of a family that finds by example does not.

### 4.3 Review (suggestions)

```
+--side--+-----------------------------------------------------------------------------+
|        | Review - round 4   (Likely 301 | [Uncertain 79] | Don't know 90)  7 of 19 done|
|        +--------------------+------------------------------------+-------------------+
|        | Grid               |   [   IMAGE (dashed suggestion) ]  | Suggestion: ! Uncertain|
|        | [!] [!] [!] [!]    |                                    | stain A           |
|        | [!] [!] [!] [!]    |                                    | 2nd: stain B      |
|        | (uncertain first)  | [Accept A] [Correct E] [Reject X]  | Looks like: [3]   |
|        | Sort: most uncertain| [ Fix the next uncertain (12) ]   | Source: model r4  |
|        |                    |                                    | [Accept the likely...]|
+--------+--------------------+------------------------------------+-------------------+
```

Same tool in **review mode**: the suggestion shows as a dashed label with a "Suggestion" tag.

| Action | Key | Effect | Becomes an example? |
|---|---|---|---|
| **Accept** | `A` / Enter | Confirms as is and advances | Yes, as `confirmed` |
| **Correct** | `E` or class number | Changes class or edits the shape and advances | Yes, as `corrected` (the most valuable example) |
| **Reject** | `X` | Removes the suggestion; the image stays unlabelled; no negative example | No |

- **Batch accept with caution**: "Accept the likely (301)" opens a dialog (with Close): "These 301 stay as
  reviewed but **do not become examples** (the model does not learn from its own guesses). [Accept as they are]
  [Also use as examples] [Close]". Before it, a sample is offered: "Check 12 random ones [Open sample]", a
  recommendation, not an obligation; the images with a suggestion marked wrong in it are left out of the batch and
  stay to review one by one, and the line under the sample says how many. Recorded in provenance as `accepted_batch`. For boxes, while the version
  cannot call any box Likely yet, the line under the buttons says why instead of "No Likely boxes to accept": too
  few images marked complete to check its boxes, or even its best boxes are wrong too often, and, when it can be
  told, at least about how many more images marked complete it needs ("then learn again").
- **Provenance** on every label as a small icon and a filter: person, corrected, confirmed, suggestion, accepted in
  batch. Only person, corrected and one-by-one confirmed count as examples by default.
- Undo with `Z` per action; "Undo this suggestion run" removes unreviewed suggestions of the round.
- A rolling **audit** re-presents about 5% of accepted suggestions blind; the KPI "accepted without edit" is shown
  next to it so rubber-stamping is visible.

### 4.4 Uncertainty wording

Three levels plus one state, each with icon, word and position:

| Level | Icon | Word (en / pt) | Where |
|---|---|---|---|
| Likely | check in a circle | **Likely** / Provável | tab 1; discreet green tag |
| Uncertain | triangle with ! | **Uncertain** / Incerta | tab 2, **first in the queue**; amber tag |
| Don't know | question mark in a diamond | **Don't know** / Não sei | tab 3; **no label** (the image stays unlabelled); grey tag |
| Not enough data | dashed circle | **Not enough data** / Dados insuficientes | shown instead of a verdict or percentage when n is below the floor |

- Tooltip on Likely: "Close to your examples; not a probability." Once per project, plain text:
  "Warns when something differs from your examples; it can be wrong."
- No percentages for tiny n; intervals always shown with n ("0.78 (0.61 to 0.90), measured on 24 images").
  Example numbers in docs and mockups must be computable: Wilson interval of 18 of 19 correct is 74 to 99%.
- Panel "Why this class?": the 3 nearest labelled examples with their class, plus "second option". For boxes and masks,
  dashed outline means uncertain.
- "How many should the model risk?" slider ("Few and sure" <-> "Many and risky") shows a **preview from
  cross-validation on the support** (not the check set), or is marked "tuned on these images: may be optimistic".
  An accuracy claim ("risks 78%, right 94%") exists only from Evolve, where there is a check set. Raw values stay
  under "Advanced".
- Thresholds are fixed and documented and are active from 5 examples per class; below that only Likely and
  Uncertain exist.
- **Anomaly threshold, chosen by a goal** (Evaluate): the measure leads with "finds 1 of 12 defect images, flags 0
  of 20 Normal images" at the threshold in use, with intervals; the image AUROC is a detail ("how well it ranks").
  The Threshold card takes "Catch at least 90% of the defect images" or "Flag at most 10% of the Normal images",
  previews what that threshold finds and flags on the images kept to measure, and "Use this threshold" keeps the goal
  for the next version, never making a version current. A version that misses most defects says so as its next step.
- **Likely level, chosen on purpose** (classification and anomaly, in Evaluate): the level a version calibrated can be
  replaced by one a person picks on the coverage curve of the images kept to measure, saying what it costs ("139 of
  150 images (92%) answered as Likely, 98% right (96 to 100%)"). Every Likely share follows one rule on every
  screen: the share of images answered Likely is rounded as usual, the share right and the low end are rounded
  down and the high end up, so an interval never reads narrower than measured; a share always follows its
  count; a level backed by fewer than 10 answers has no percentage. The raw level never shows. The choice is kept as a
  target share right, never as a raw level, and Train and Label review show it in one line with "Change in Evaluate".
  It creates nothing by itself and never makes a version current, but the next version made for the type turns the
  target chosen last into its own level on its own images kept to measure (the lowest level whose interval surely
  reaches it) and sorts its suggestions into Likely, Uncertain and Don't know with it. When no level reaches the
  target, or the version has too few images kept to measure, it keeps its own level and says so plainly in Evaluate
  and in Label review ("m5 uses its own level: 95% right, chosen on m4, is not reachable with its images kept to
  measure."). Each version card says which level it used.

### 4.5 Evolve

```
+--side--+-----------------------------------------------------------------------------+
|        | Evolve                                                                      |
|        | ! v4 was right less often than v3 on "stain B".  [Show the 5] [Keep v3]     |
|        | v1 ------ v2 ------ v3 [Current] ------ v4 (new)                            |
|        | 30 ex.    38 ex.    43 ex.               55 ex.                             |
|        |           Better    No clear diff.       Worse on "stain B"                 |
|        +---------------------------------------------+-------------------------------+
|        | macro-F1       curve with band              | v4 - 55 examples - 24 check   |
|        | 0.9 |            ,-"""" band                | macro-F1 0.78 (0.61 to 0.90)  |
|        | 0.7 |      ,-'"                             | stain A 0.85 (n=9)            |
|        | 0.5 |  .-'                                  | stain B 0.62 (n=11)           |
|        |     +----+----+----+--> number of examples  | [Make current anyway]         |
|        | (stain A)(stain B)(normal) [View as table]  | [Back to v2]                  |
+--------+---------------------------------------------+-------------------------------+
```

- **Timeline**: one dot per version with examples, date and verdict badge; the current one is "Current", others
  "Previous". Click opens details.
- **Verdict** (always against a named version and the check set): **Better than v3**; **No clear difference from
  v3** ("With 24 images the difference is smaller than the uncertainty. More examples help decide." [Label more]);
  **Worse on 'stain B' (-0.08)** (only for classes with at least 10 check images; opens the images that got
  worse); **Not enough data** (check set too small, never approves); **Not comparable** ("the check set changed",
  grey). It shows "N discordant pairs" and the floor of 6.
- **Regression banner** (amber, pinned): "v4 was right less often than v3 on 'stain B' (5 images turned wrong, 2 turned
  right). [Show the 5] [Keep v3] [Make v4 current anyway]". "Anyway" opens a dialog that repeats the verdict and
  asks for a reason; the choice is logged. Show both the images that got worse and the ones that got better.
- **Learning curve**: x = number of examples (not time), y = primary metric with an interval band (group bootstrap),
  one point per version, current highlighted; a general line plus chips to toggle classes. Versions share the
  check set so points are correlated: overlapping bands say nothing about the difference between versions, and
  the help text says so. If the check set changed, the line is segmented with "check set changed". A trend note
  only when intervals separate, otherwise "within the uncertainty". "More examples stopped helping" is suggested only after
  at least 4 versions. Accessible alternative: a table with the same numbers and an `aria-label`.
- **"What the model does not know"** (built, Models > Versions, classification): the groups of similar "Don't know"
  images of the version that suggests (at least 5 images alike; the cosine that makes two images alike is the lower
  quartile of the nearest-neighbour cosine among the "Don't know" images, so it follows the backbone), each with a
  preview of up to 8 images, the sentence "14 images alike and unlike everything else: maybe a new class?" and three
  choices. **Create class** asks a name, makes the class and labels the group with it as the person;
  **Merge into a class** labels the group with a class chosen in the class dialog; **Ignore** leaves the group out of
  the list until "Show them again" (nothing is labelled or deleted). Images kept to measure never take part. A new
  class is allowed at any time; the verdict compares only common classes and reports the new class separately.
- **Roll back**: "Back to v2" (secondary): "v2 becomes current. v3 and v4 stay saved. Reviewed suggestions do not
  change." "Delete version" is separate, confirmed, and never deletes the current one.
- **Check set**: "Fixed check" badge on reserved images (never examples). Dialog "Reserve for check" with a
  preview ("6 images: 2 stain A, 2 stain B, 2 normal. They do not teach; they only measure."), random and blind. Under about 30 labelled
  images it offers cross-validation and explains it is less comparable between versions.
- **Different batch alert** (built, same panel): "This batch looks different" when an import batch (the folder the
  images came from, named by its folder and never by its path) has at least 10 suggested images and a share of
  "Don't know" at least 20 points above the share of all the other batches together; with one batch there is no
  baseline and no alert. The line gives the counts and the two shares, and advises looking at a few of its images
  before labelling them.

**Evaluate** (`#/p/<id>/evaluate`) has three sections, one under the other. **Kept to measure**: how many images kept to measure
the models are measured on and how many per class, with a bar for each class and a note for the classes below the floor
of 10; where the person labeled images kept to measure, how often the labels agree with the dataset's. With no reference
image it says so ("No images kept to measure yet"), explains in one more line the two ways to get them (import a labelled dataset and keep part or all of it to measure; or, when images already have labels, **Keep some to measure**) and links to Data. **Measure**: the version shown (the current one, or the newest while none is current;
a list picks any other) with macro-F1, accuracy and balanced accuracy, each with its interval and n, the share of
answers that are Likely and how many of them are right, the recall, precision and F1 of each class with their interval and n, and the
confusion matrix (the reference class in the rows, the answer in the columns; **Images** or **Share of the row**). The
matrix is a real table with a name for every cell, the right answers tinted in the brand colour and the mistakes in the
danger colour, so the numbers carry the meaning. A version measured with too few images kept to measure shows "Not enough
data" with the counts and no metric; a version made before the matrix was kept says so. **Learning curve**: the
macro-F1 of each measured version (the image AUROC for the anomaly type) with its interval against the examples per class it learned from. There is one line
per model family, named in a legend (its colour and marker come from the chart tokens, never from the class palette),
so a fine-tuned version and a memory version are never joined; versions that learned from the same number of examples
sit side by side; the drawing takes the full width of its container; a table with the same numbers has the family
column. A note says that all
versions share the images kept to measure, so overlapping bands do not tell two of them apart (Compare does). With one number of examples only (one version, or versions that learned from as many) the axis runs from 0 to twice that number, with round ticks.
**By group** (under Measure, every type): the measure of the version shown split by **Tag**, **Import batch** or,
for boxes and masks, **Object size** (a segmented selector; Import batch first). It reads what the version kept (its
answers, matches or image scores), so no model runs. The line "Measured on N images kept to measure." comes first;
by size the cut-offs are written ("Small: under 0.33% of the image area. Medium: from 0.33% to under 3%. Large: 3% or
more."). The table is styled like the table per class: group, images (by size, the objects only), the objects for
boxes and masks, the metric of the type with its interval (macro-F1, mAP50, mask mAP50 or image AUROC) and a note: a
dashed ring and "Not enough data (each class needs 10)" ("each side" for anomaly) below the floor, with no number, or
a down triangle and **Much worse** in the danger colour. On a phone the note sits under the name of the group. A
much worse group (its interval wholly below the one of the rest) gets one plain sentence ("Image AUROC on glare is
0.38 (0.14–0.66), against 1.00 (0.72–1.00) on the rest...") and **Show the errors (N images)**, which opens Data on
the images of that group kept to measure the version got wrong (`?ids=`, the first 500; the chip says "N images from
a link"): a wrong answer for classification, a missed or extra object at the saved threshold for boxes and masks, a
defect image at or under the threshold or a Normal image above it for anomaly. By tag an image with two tags counts
in both groups and the images without a tag are one more group, **No tag**. When no group is much worse it says so;
when no group reaches the floor it says so with **Reserve some**. A version of regions, or one that kept no answers,
says why it cannot be split.
**Compare by group** (in Models > Versions, under the verdict of Compare, every type but regions): the same groupings
and selector for the pair, measured on the images kept to measure that both versions answered (scored, for anomaly),
from what each kept. "Macro-F1 on N images both versions answered." comes first, then the cut-offs by size. The table
has the group, its images and objects as in Evaluate, A and B by name (m2, m3) with their intervals, and a note: a
green up triangle and **Better in m3**, a red down triangle and **Worse in m3** when the interval of the paired
difference B - A on the group lies above or below 0 (as the verdict of the pair), a dash and **No clear difference** when it
contains 0, or "Not enough data" below the floor. On a phone the note sits under
the name and each interval under its value. When no group changed clearly it says so. It is hidden while the pair
cannot be compared (the same version twice, or a version without a measure), and a pair where a version kept no
answers, or of regions, says why.

The share of Likely answers that are right is a count with its share rounded down ("58 of them (100%) are
right"), written as on the Likely level section. The page
ends with one **Next step**, by a fixed rule: a version without numbers asks for more images kept to measure (Open Data);
a version that is not the current one asks whether to make it current (Open Versions); with one measured version, label
more and learn again (Open Label); with several, compare two of them (Open Versions).

**Evaluate for a type of boxes** paints from the card of the version. **Measure**: a chip with the source and n
("Kept to measure: 1,214 images. Measured on 300, a frozen sample, with 3,880 boxes"), a chip that says how much of the
reference lists every object, a **Few boxes** chip when a class has under 30 reference boxes or the reference under
100 (its tooltip: the number tends to read a little high, trust the range), and one info strip ("A range of
variation, not a guarantee.", plus "mAP50 can read low: the reference may miss real objects." when the reference is
not complete; the details under **How this range is computed**). Then four tiles (mAP50 first, mAP50-95, Recall, in a row from 640 px and two by two under it,
Precision): the value, "0.41 (0.30 to 0.52)" in words and the interval drawn as a bar. Precision counts only the
images whose reference lists every object, and says "Not available: the reference may be incomplete." when there is
none. Under the tiles, once: "mAP50 does not depend on the score threshold. Recall and precision are at the saved
threshold." When a class has fewer than 10 reference boxes the tiles give way to one card ("Not enough data: Crack has
4 reference boxes, 10 needed." with **Reserve some**) and the table per class keeps the numbers of the classes that
have enough; the short class shows a dashed ring and "4 of 10 boxes". The table per class (images, boxes, AP50 and
recall with intervals) sits beside the **precision-recall curve** at IoU 0.5 on a wide screen, under it on a tablet,
and the curve is a closed disclosure on a phone; the saved threshold is marked on it, with the sentence "At the saved
threshold: recall 0.58, precision 0.47" and a table. When images left the reference since the measure, a strip says
"Measured on 1,214 images when this version was made; 1,198 are left." and the numbers carry **As measured**. The
learning curve shows mAP50 against boxes per class.

**Leave out difficult objects** (boxes, polygons and masks; pt "Deixar de fora objetos difíceis"): a check box under the head of the
measure, off by default and remembered per project and type (`evaluate.json` in the project folder; the choice is
saved at once, with a line of help under it). When it is on, a reference box flagged Difficult is not counted: not
as a miss when a version does not find it, and a box a version draws on it (reaching IoU 0.5 or more with it, and
no other free box) is not a wrong box either, as in the VOC evaluation. The boxes left out are never counted in the
n of the tiles or of a class. The measure says how many were left out in a chip ("3 difficult boxes left out"), and
the errors view lists neither those misses nor those boxes. A measure is made when a version is measured, so a
version measured with the other choice shows a strip ("This version was measured with the difficult boxes counted.
Measure again to leave them out.") with **Measure again**; the numbers of the card stay as measured until then.
**Compare** and **By group** use the saved choice as they are asked (a changed choice makes a new comparison) and
Compare says how many difficult boxes it left out of both versions. The check box is one line on a phone, with a
44 px target.

For polygons and masks the same check box, saved choice, chip, strip and **Measure again** apply, with "objects"
instead of "boxes" in their texts ("2 difficult objects left out"; the strip says "This version was measured with the
difficult objects counted. Measure again to leave them out."). A polygon flagged Difficult (only polygons keep the
flag) is handled like a box: a version that does not find it does not miss it, a mask that matches only it is neither
right nor wrong, and it is not counted in the n of the tiles or of a class; where a version gives regions, the pixels
under a difficult polygon are not counted. The measure of polygons and masks keeps its matches when a version is
measured, so it reads the saved choice at that moment and says which choice it was made with; **Compare** and **By
group** use what each version kept, so two versions measured with different choices are compared on the images whose
reference is the same in both, and the comparison of regions reads the saved choice as it is asked. Compare says how
many difficult objects it left out of both versions.

**Show errors** opens the errors view, read only. A sentence says that missed boxes cost the most and extra boxes cost
one key; a strip, until it is dismissed, says that looking at the reference is recorded and changes no label. The
filters are the five kinds with their counts (Extra box, Duplicate, Wrong class, Poor fit, Missed: each an icon and a
word, never a colour alone), the class, the order (most errors, most missed, most extra first) and a score slider that
starts at the saved threshold: "Looking only. The saved threshold does not change." The images with errors are a list
of thumbnails with their counts (a filmstrip under 1024 px), and the viewer shows the reference boxes (solid) and the
boxes of the model (dashed, with their level for a screen reader) side by side, one side, or overlaid; matched boxes
are muted. Each error is listed with its kind and class ("Wrong class: said Crack, reference Fray"). Keys: J and K or
the arrows, 1 to 5 for the kinds, H held to hide the boxes; Previous and Next are 44 px buttons. There is no "use this
threshold" and no "add as example": a image kept to measure becomes an example only in Data.

### 4.5.1 Reference labels and evaluation screens

The rules and the data model of evaluation are in [models/evaluation.md](models/evaluation.md). Reference labels, the
import question, their place in Data and their absence from Label are built.

**Labelled import asks what the labels are for.** The preview dialog of the labelled import has a question under the
table of names, "What are these labels for?", with three radio cards that say the consequence in plain words.

```
 What are these labels for?
 (x) Teach from a few, keep the rest to measure   "Some images of each class become your examples. The other
                                                   labels stay hidden and are used only to measure how well
                                                   the model does."
 ( ) Keep all to measure                          "You label from zero and the model is measured against
                                                   the labels of the dataset."
 ( ) Teach from all                               "Every label becomes an example of yours."
 Examples per class [ 10 v ]          (1, 3, 5, 10, 20 or 50; shown only for the first card)

 60 will teach and 1,284 will be kept to measure.
 Class      Teach   Measure
 Blowhole    10      105
 ...
```

- The default is the first card with 10 per class: the point of the product is to learn from few. The table and the
  sentence follow the mapping of the names to classes and the number per class, live; a class with fewer images than
  the number teaches with all of them. The third card says that measuring the model then needs images the person
  labels later as a check.
- In an anomaly project the model learns from Normal images only, so the number is "Normal images that teach", the
  first card says that every Defect image stays hidden and measures, and the table gives Defect no images to teach.
- In an import with boxes or with polygons and masks an image often shows several classes: it teaches for every class
  it shows, so a row of the table counts the images of its class and the rows can add up to more than the sentence.
  Each class gets its number of examples when the import has them (the rarest classes are served first, and images
  that also bring examples to classes still short come first); the sentence and the table are what the import does.
- The images that teach are drawn at random, balanced by class and spread over the import folders; the draw is
  reproducible (a seed per project) and does not depend on the order of the files, so importing the same dataset
  again keeps the choice. The report of the import says how many images teach and how many were kept to measure.
- Images that already carry the person's label stay as they are.

**How reference labels look**

| Place | Hidden (default) | With "Reveal the reference answers" |
|---|---|---|
| Data grid | **Teal "Reference" badge** (lock icon) on a **dashed teal** border, no class chip or colour; filter chips All, Unlabeled, Labeled, the class filter, **Reference** | The badge reads "Ref: Crack"; the border stays dashed (a solid border means the label teaches) |
| Data line above the grid | "1,282 images have a reference label: they are kept to measure and hidden while you label." plus, once the person labelled some, how many left the evaluation and "Your labels agree with the dataset on 50% of 2 images"; the "Reveal the reference answers" switch (off) | The same line, switch on (kept in this browser) |
| Label | Not in the canvas, the header, the class counts or the progress bar; the queue treats the image as **unlabeled** and asks the server without the answers; the Info tab says "This image has a reference label (hidden)." without the class | No switch: the person labels blind |
| Review | Not shown while judging a suggestion (blind) | No switch: the person judges blind |
| Evolve | Source of the metrics | Per-image error lists ("model said Fray, reference says Crack") |

A reference label is **promoted** to an example by one explicit action: select the images in the Data grid and press
"Use N as examples". The dialog says that they will teach and leave the evaluation, and that images without a
reference label, or that the person already labelled, are not changed. For boxes the dialog says that the
reference boxes and the "all objects are drawn" mark become the person's boxes (shown in Label, used by the dataset),
and the confirmation toast counts the images and the boxes. The other way round is also one explicit action,
for the person who labels by hand and has no dataset to import: **Keep to measure**. The line above the grid
(shown whenever the project has labelled images) offers "Keep some to measure...", a dialog with a share of the
labelled images (10 to 50%, 20% by default, or "Other..." with a typed whole number from 5 to 90%, said wrong under the field otherwise) drawn at random inside each class, so every class is measured and at
least one image of each class keeps teaching. While the share is chosen the dialog says what it would keep, from
the same draw (`GET .../labels/reserve/preview?percent=`): "This keeps 9 images to measure, per class: circle 3,
square 3, triangle 3." For a classification type, when a class would have fewer images kept to measure than its
measure needs (10), a warning names those classes and says the versions would show "Not enough data" instead of a
measure, before anything is kept; when every class reaches it, one quiet line says so. The selection bar offers "Keep
N images to measure" for the images selected. The label of each image moves into its reference label and a toast offers Undo (it uses the
promotion above). The links "Keep some" of Train, Runs, Versions, Compare and Evaluate open this dialog on the Data
page (`#/p/<id>/data?reserve=1`). Nothing else turns an example into a reference.

**Where evaluation is shown.** Learn, after a round: one line under the result ("Measured on 1,194 images kept to measure:
91% right (86 to 94%). [See details in Evaluate]"; without a reference: "Not measured: no images kept to measure. [Reserve
some]"). Review: a summary in the header. Evaluate (top to bottom):

1. Verdict bar for the current against the previous version, text first ("Better than v2", "No clear difference",
   "Worse on Crack").
2. **Metric cards** with interval and n ("0.78 (0.61 to 0.90), 24 images"); "Not enough data" below the floors (in the anomaly type, which has no classes to list, the sentence gives the Normal and abnormal counts and the floor of each side).
3. **Per-class table**: class, n, metric with interval, trend, **Show errors** (opens the grid filtered to the wrong
   images with the reference visible). Cards on phones.
   **By group** follows with the same columns per tag, import batch or object size, "Not enough data" below the
   floor, **Much worse** when the intervals do not overlap and **Show the errors** for that group (opens Data on its
   wrong images kept to measure). Compare in Models has the same groups for two versions: **Better in**, **Worse
   in** or **No clear difference** per group, on the images both answered.
   **Likely level** (classification and anomaly) follows: "Now: 123 of 150 images (82%) are answered as Likely, 100%
   right (96 to 100%)."; a target field "I want [95] % right" (50 to 99.9) answers with the level that surely reaches
   it (the low end of its interval does) or "95% right is not reachable with the images kept to measure"; **Use this
   level for the next round** (disabled while the target is not reachable) keeps its share right with the version and
   says that the next version sorts its suggestions with the level that reaches it and that no version becomes
   current; once kept, a line names it with "Go back to the version's own level". A version made after a choice has a
   line above the target field: the level it used for that target, with its count and share right, or that it used its
   own and why.
   The chart puts the share answered as Likely on x (0 to 100%) and the share right on y (from a tenth under the
   lowest interval to 100%), one line with its 95% band, a dashed line at the share wanted, a diamond "Now" and a ring
   "Target level"; each level has a tooltip with its count; "View as a table" lists every level with the level now in
   its place (the toggle, as the one of the learning curve, is 44 px tall on a phone). Below the floor (10 per class, or per side for anomaly) the card says "Not enough data" with the floor
   and a link to keep more images to measure, and draws no curve.
4. **Learning curve**: x = number of teaching examples, one point per version, one line per family told apart by
   marker shape (family colours never reuse the class palette), with a table alternative.
5. **Comparison of families** on the same teaching set and the same reference set: one row per family and size with
   metric and interval, size; "Best measured" only when the
   intervals separate, otherwise "Not distinguishable from X". **Make current** is per row and always manual.
6. Confusion matrix (classification) or error gallery (boxes, masks); a click opens the images.

Everything says what was measured on and how many, never a bare percentage. Empty states: no reference -> "Reserve
images to measure" with the two options (reserve a random 20% or import labels as reference); too small -> a "Not
enough data" ring and no number.

**App settings** uses the whole width: Appearance and Shortcuts share the first row (each card at least 24 rem wide) and Components and caches runs across the page; on a phone the cards stack in one column.

**Components and caches** (a wide card in App settings, under Appearance and Shortcuts; it shows no size, no total and
no bar and no command; each cache and the trash name their folder). It says that only what the app can install again or rebuild is removed: labels,
versions, images and datasets never are. Four parts, in this order; the Caches part starts with a checkbox, off by default, **Clear downloaded weights no version needs after each learning** (saved on change): when a learning ends and no other job runs, the app deletes the weights no version needs, and a version you fine-tuned does not count as needing its pretrained file.

- **Environment of the models**: the kind (Managed by the app, Set outside the app, or Runs with the app), the
  Python version (for developers) and, only when the app manages it, **Rebuild** and **Delete environment**. Each opens a dialog that
  says what stops working (the families that need additional components, until they are installed again; their
  versions show "Needs reinstall") and that labels, versions and images are kept. An environment set outside the app
  shows one line saying the app does not change it.
- **Installed components**: one line per component with its plain name ("Image models", "Segmentation (SAM)", "Export
  to ONNX"), "Used by:" the first three families and "and N more", **Remove** and a Details line with the technical
  name and the families by group. It reuses the confirmation of the family menu in Models (the families, the versions
  and projects that stop suggesting, the extra check box when a current version uses it). A search box appears when
  there are many families; "No component matches." when it finds none. Empty: "No additional components are
  installed." The line is read-only when the environment is not the app's.
- **Caches**, each with a block (title, one line of help, **Clear**, off when empty or while a job runs): the
  **network weights** (one line per file with In use or Unused, and "N in use, M unused"; Clear deletes the unused
  ones), the **install cache** (only the one of the app, never the one of the person's account), the **model library
  cache**, the **embeddings cache** (Clear all, and one line per project with its own Clear) and the **thumbnails**.
- Every Clear opens a dialog that says what goes (no number of bytes) and that the app makes it again when needed;
  after it, a toast says "Cleared." While a job is queued or running a note says so and every Clear is off (the server
  also refuses with 409). If a cache folder is a link the server refuses, and the dialog says so.

The words of the install and consent dialogs in Models are plain: "This family needs additional components. Install
them? Nothing else is changed." The names of the packages and of the extra stay behind a **Details** disclosure. On a
phone the lines stack and the buttons fill the width at 44 px.

---

## 5. Visual system

### 5.1 Tokens

All of them live in `web/static/css/tokens.css`; `app.css` and the other sheets use only these tokens. Colours are
written `light-dark(#light, #dark)` (or a plain `#rrggbb`), so one value holds both themes; `tests/rules/test_contrast.py`
parses the file and measures every pair that is drawn together, in both themes. `light-dark()` needs Chrome/Edge 123,
Firefox 120 or Safari 17.5 or newer; there is no fallback for older browsers.

**Colour.** Neutral greys with a slight cool cast, one brand blue, fixed semantic colours.

| Token | Light | Dark | Role |
|---|---|---|---|
| `--bg` | `#f6f7f9` | `#0e1014` | behind the panels |
| `--surface` | `#ffffff` | `#15181d` | panels, tables, cards, sidebar, top bar |
| `--surface-2` | `#f1f3f6` | `#1b1f25` | table header, toolbar band, hover, inputs (dark) |
| `--surface-3` | `#e7eaef` | `#232830` | active nav item, pressed segment, selected row, progress track |
| `--canvas` | `#1b1e23` | `#0b0c0e` | the image stage, thumbnails and the lightbox: dark in both themes |
| `--text`, `--text-2`, `--muted` | `#171a1f`, `#4a5260`, `#5d6673` | `#e7e9ed`, `#b4bac4`, `#959dab` | primary, secondary, meta and placeholders (4.5:1 on every surface) |
| `--border`, `--border-strong` | `#e1e4e9`, `#c9ced6` | `#2a2f37`, `#3a414c` | decoration only: card frames, rules, table frames |
| `--control-border` | `#7d8592` | `#6b7482` | the border that identifies a control (3:1) |
| `--brand`, `--brand-hover`, `--brand-soft`, `--on-brand` | `#2457d6`, `#1c47b5`, `#eaf0fd`, `#ffffff` | `#7aa2ff`, `#9bb9ff`, `#18223a`, `#0b0f17` | primary button, links, selection, progress; the soft fill is the selected row, the pressed chip and the info strip |
| `--ok`, `--warn`, `--danger`, `--info` (each with `-soft`) | `#1a7a3c`, `#8f5600`, `#c0322a`, `#0b62a0` | `#5fcf87`, `#eab45a`, `#ff8a80`, `#7cc0f5` | done and better, uncertain and attention, errors and delete, running and neutral notices |
| `--focus` | `#2457d6` | `#9dc0ff` | borders of the skip link; the ring itself is two-tone (5.5) |

Area accents are `--area-overview`, `--area-data`, `--area-label`, `--area-models`, `--area-evaluate` and
`--area-neutral` (the last one for Settings), each measured at 3:1 or more on every surface. `[data-area]` on `<body>`
points `--area` at the active one. An area colour is only the 2 px marker and the icon of a navigation item: never a fill,
a button, a title or a card border (a test keeps it so). The first design's names (`--area-projects`, `--area-learn`,
`--area-review`, `--area-evolve`, `--area-soft`, `--on-accent`, `--font-*`, `--touch`, `--shadow`) remain as aliases of
the tokens above.

**Type.** The system stack, base 14 px (`rem` stays 16 px, so browser zoom and 200% work). Weights 400, 500 and 600,
letter-spacing 0, `tabular-nums` for numbers.

| Token | Size / line | Use |
|---|---|---|
| `--text-xs` | 11 / 16 | keyboard badges, axis ticks |
| `--text-sm` | 12 / 16 | captions, badges, helper text, table header |
| `--text-base` | 13 / 20 | tables, dense lists, toolbars, the navigation, chips |
| `--text-md` | 14 / 20 | body, labels, buttons, inputs |
| `--text-lg` | 16 / 24 | section headings, dialog titles |
| `--text-xl` | 20 / 28 | page title |
| `--text-2xl` | 24 / 32 | a metric value |

**Space.** A 4 px scale: `--space-0_5` 2, `--space-1` 4, `--space-1_5` 6, `--space-2` 8, `--space-3` 12, `--space-4` 16,
`--space-5` 20, `--space-6` 24, `--space-8` 32, `--space-12` 48 px; the page gutter is `--gutter`, `clamp(16px, 2vw, 32px)`.
Inside a control 8 to 12 px, between related controls 8, between groups of a toolbar 16, between sections 24.

**Shape and elevation.** Radius `--radius-xs` 3 (badges, kbd), `--radius-sm` 4 (buttons, inputs, chips, thumbnails),
`--radius-md` 6 (cards, panels, menus, toasts), `--radius-lg` 8 (dialogs, drawers); the pill is only for the track of a
progress bar. Cards and panels are a 1 px border with no shadow; only what floats has one: `--elev-1` (sticky header),
`--elev-2` (menus, popovers, toasts), `--elev-3` (dialogs, drawers). In the dark theme a floating surface also moves one
step up (`--float-bg`).

**Control heights.** `--control-sm` 28, `--control-md` 32 and `--control-lg` 36 px with a mouse; 36, 40 and 44 px on a
coarse pointer or under 768 px. `--control-row` is the one height of a toolbar row of the image grid (the Data page and
the Label screen): the segments in their frame, the filter chips, the selects, the search box and the small buttons
are 32 px with a mouse and 44 px on touch or under 768 px, on one vertical centre.
There `--hit-min` is 44 px and a button or chip gets a 44 px hit area (an invisible
`::after` centred on it, whatever its drawn size: a link button, a 36 px header button) even when it is drawn at 40;
a plain link (`<a>` in a sentence, a project name in the table) gets the same with `.hit`, and links stacked in a card
keep a 44 px row each so the areas do not overlap.

**Icons.** One line set on a 24 px grid with a 2 px stroke, drawn at six sizes: `--icon-xs` 12 (in a chip, a badge
or a thumbnail tag), `--icon-sm` 14 (in a small button, inline in text), `--icon-md` 16 (buttons, menus, the
navigation), `--icon-lg` 20 (tool rails, the phone bottom bar), `--icon-xl` 24 (the status of a strip) and
`--icon-empty` 40 (empty states, with the 1.5 stroke). A dot is a circle of radius 1, and a close button is the X of
the set, never the "×" character.

### 5.2 Components

All of them are in `app.css` (the class colour, the class tag, the picker and the library pieces are in
`projects.css`, `label*.css` and `data.css`). Every one has a visible focus (5.5), and nothing relies on colour alone.

- **Button.** Primary (`.btn-primary`: the brand fill, one per region), secondary (`.btn-secondary`: surface with a 3:1
  border), ghost (`.btn-tertiary`, `.btn-ghost`: transparent, for toolbars, row actions and icon buttons; a text action in
  the page or in a dialog body is a small secondary, and one that opens another page is a link, so neither reads as a label), danger
  (`.btn-danger`, in a confirmation; elsewhere `.btn-danger-outline`) and link (`.btn-link`). Sizes: `.btn-sm` 28,
  default 32, `.btn-lg` 36 px. Weight 500, radius 4, a 16 px icon with a 6 px gap. Disabled is flat and grey and the
  reason is written beside it (`aria-describedby`).
- **Input, select, textarea** (`.input`): 32 px (40 on touch), radius 4, a 3:1 border, the surface fill (one step up
  in the dark theme), 14 px text; a select has its own chevron and an invalid field has a red border, a warning
  sign and the message under it (`.field-error`); the label is above it, 13 px and weight 500.
- **Segmented control** (`.segmented`): a few buttons in one frame separated by rules; the pressed one (`aria-pressed`)
  is grey, heavier and has a check mark. Used by the All, Unlabeled and Labeled filter of the grid and the queue. The
  To label, Review and Labeled segments of the grid and the S, M, L size mark the chosen one by colour and border only,
  at the weight of the others, so no segment changes width when the choice changes.
- **Tabs** (`.tabs`, `.tab`): underline tabs, 36 px, muted; the selected one is darker, heavier and has a 2 px blue
  underline (`aria-selected`, arrow keys, Home and End).
- **Table** (`.table` in a `.table-frame`): 13 px, a grey sticky header of 12 px text, 1 px rules between rows, no zebra,
  numbers in `tabular-nums`, hover grey and a selected row in the soft blue. The class mapping and the
  purpose tables of a labelled import use it.
- **Badge, chip and count are three things.** A badge (`.badge`, and any `span.chip`): 20 px, 12 px text, radius 3, a soft
  fill (`ok`, `warn`, `danger`, `info`, `brand` or neutral); a status always has a word. A filter chip
  (`button.chip`): 28 px, radius 4, a 3:1 border; pressed (`aria-pressed`) it is the soft blue with a check mark. A
  count (`.count`): a plain mono number in a small grey box. A class tag (`.class-chip`) is a swatch and a name with no
  fill.
- **Class swatch.** 10 px, radius 2, with a 1 px ring (`--class-ring`) next to the name. A class colour is never the
  fill or the border of a row, a chip, a picker option, a tile or a card; the only fills are the swatch, the colour
  preview of the colour dialog, the stacked class progress bar of the Label header and the overlays on the image (a
  test checks it).
- **Progress.** A 4 px grey track with a brand fill (`.import-bar`, `.mini-bar`, `.progress-bar`); green only when the
  whole thing is done; an indeterminate bar moves, and stands still with `prefers-reduced-motion`.
- **Dialog** (`.dialog`, `.dialog-sm`, `.dialog-lg`): 25, 35 (default) and 50 rem wide, a 48 px header with the title
  and the X, a 20 px body, a footer with the primary button last (Close comes before the actions; a step with Back,
  as the two import previews, puts Back at the start and leaves out Close); radius 8, `--elev-3`, a 40% (light) or 60% (dark)
  backdrop. Under 768 px it is a bottom sheet with a grab handle, at most 90% of the height. Esc closes, focus is trapped
  and returned, and there is always a visible Close.
- **Drawer** (`.drawer`, `.drawer-head`, `.drawer-body`, `.drawer-foot`): a panel on the right edge, full height, for what
  belongs beside the page: a 48 px header, a scrolling body and a sticky footer with the primary action; a full-screen
  sheet on phones.
- **Toast** (`.toast`): rare, bottom right (a workspace anchors them above its bottom bar so they never hide a control; with a side panel
  beside the image they go over the panel, as wide as it, above the controls at its bottom), 360 px, a 3 px bar in the semantic colour, "Undo" when it can be undone,
  5 s and pausing on hover or focus; a warning (the word "Warning" before the text) stays until it is closed;
  errors of a form stay next to the field.
- **Strip** (`.notice`, `.notice-inline`, `.notice-info`, the import and export cards): a soft fill, a 1 px border of
  the semantic colour at 40%, an icon or a title and one sentence.
- **Empty state** (`.empty`, the drop zone): a 40 px muted icon, a title (h2), one sentence, one primary button and one
  link, left-aligned in a full-width card on every page; only the drop zone of Data is centred, because it is the
  target of a drop.
- **Metric tile** (`.figure`): a label, a 24/32 number (weight 600, system face, tabular figures) and a hint, in a bordered tile. Mono is for ids and key badges only.
- **Keyboard badge** (`kbd`): 18 px, 11 px mono, radius 3, a 1 px border.
- **Shell.** The sidebar (232 px, 56 px collapsed), the 48 px top bar and the bottom bar of a phone are described in 3. An item is
  32 px, 13 px text, the active one on `--surface-3` with the 2 px marker and the icon in the colour of its section.
  Floating panels (the project list, the activity list, the menu, "More") are one pattern: a button with `aria-expanded`,
  a `--float-bg` panel with a border and `--elev-2`, Esc closes and gives the focus back, Up and Down move.
- **Also built:** progress with ETA; the image grid (state tag, provenance badge, selection check, size slider,
  paginated with `IntersectionObserver`); the shortcuts panel; the dismissible strips; the tool rail; the class
  picker.

### 5.3 Breakpoints

| Width | Layout |
|---|---|
| under 480 | 1 column, bottom bar, full-screen canvas, drawer for classes |
| 480 to 767 | 1 to 2 columns, sidebar as a drawer, bottom bar |
| 768 to 1279 | sidebar collapsed to icons (it opens over the page); on Label the right panel sits under the image (upright) or beside it (sideways) below 1100 |
| 1280 to 1439 | sidebar with text, 3 panels |
| 1440 to 1919 | 3 panels, more grid columns, curve and table side by side |
| 1920 and up | uses the full width: auto-fill thumbnail grid, Evolve in 3 columns; **no page `max-width`** (paragraphs only) |

The application guarantees a readable phone layout and 44 px targets.

### 5.4 Class palette

The 24 class colours are chosen for three things: contrast against industrial images (mostly mid-grey), separation
under colour-vision deficiency, and a wide spread of lightness, which is what keeps colours apart for people with
colour-vision deficiency. The first 12 came first; 13 to 24 were added so a project of many classes (a COCO import
has 80) does not give the same colour to classes that often share an image: each was picked from a grid of the sRGB
cube as the colour farthest (normal vision) from all the ones before it, with lightness L\* 30 to 88, chroma 25 to
72 and the rules below, so none is a neon or a near-black or near-white. Grey is the "no class / unknown" colour and is not in the
palette (a class colour of `#808080` vanishes on a grey image). The palette is `classes.PALETTE` and the
`--class-N` tokens (one test keeps them equal).

| # | Name | Hex | # | Name | Hex |
|---|---|---|---|---|---|
| 1 | blue | `#1f5fbf` | 7 | yellow | `#f5e663` |
| 2 | amber | `#f2a900` | 8 | indigo | `#3b1f8f` |
| 3 | green | `#00a37a` | 9 | wine | `#8c1c4f` |
| 4 | vermillion | `#d9480f` | 10 | mint | `#8fd9c8` |
| 5 | pink | `#e377c2` | 11 | olive | `#6b7a1a` |
| 6 | sky | `#6fc3ff` | 12 | violet | `#b06fe0` |
| 13 | peach | `#ffbbaa` | 19 | moss | `#446644` |
| 14 | brown | `#774422` | 20 | grey violet | `#8877aa` |
| 15 | leaf green | `#66cc55` | 21 | caramel | `#cc8844` |
| 16 | petrol blue | `#005577` | 22 | sage | `#bbcc88` |
| 17 | coral | `#ff6677` | 23 | plum | `#991188` |
| 18 | lavender | `#eeccff` | 24 | aquamarine | `#00eeaa` |

- **Measured** (CIE76 colour difference in Lab, Machado 2009 matrices at severity 1.0, in
  `tests/rules/test_contrast.py`): the closest pair is 28.6 apart for normal vision (5 pink with 12 violet), 6.1 for
  deuteranopia (13 peach with 24 aquamarine), 10.9 for tritanopia and 6.7 for protanopia (4 vermillion with 11
  olive). The test requires 25 for normal vision and 10 under
  each simulation, except that a closer pair is accepted when the two colours are 6 or more places apart in palette
  order (4 and 11 are 7 apart: classes are assigned in order, so they rarely sit side by side); no pair may be
  under 5 in any simulation. The palette is the report, not a promise that colour alone tells every pair apart.
- **No colour has 3:1 on both themes**: one value must sit between a white and a black surface, which leaves almost
  no room, and a wide lightness spread is the better trade. So on a surface a class colour is always inside a ring in
  `--class-ring` (`--text`, at least 3:1 on every surface in both themes) next to the class name; on images the
  outline has its halo (5.6). The colour is decoration; the name carries the meaning.
- **Open for the palette review**: class 1 (`#1f5fbf`) and the brand blue (`--brand` `#2457d6`) are 1.01:1 apart in the
  light theme, so a class 1 chip on the canvas, a queue badge and a primary button look alike, and the selected ring
  (`--selected-on-canvas`, 2.45:1 against a class 1 outline) is told apart from class 1 only by its black and white
  sandwich. Decide whether class 1 should leave the brand hue; nothing was changed yet.
- **Text on a class colour** is black (`--on-class-dark`) or white (`--on-class-light`), whichever has the higher
  contrast (`onColor` in `class-chip.js`, the same rule in the test): 4.75 to 16.4 over the 24 colours, at least
  4.5:1 each. Black is on 2, 3, 4, 5, 6, 7, 10, 12, 13, 15, 17, 18, 20, 21, 22 and 24; white on 1, 8, 9, 11, 14,
  16, 19 and 23.
- **The name is always next to the swatch**: classes carry no icon, shape or number (classes
  appear that nobody planned), so a swatch (`classSwatch`, `.class-swatch`) is a plain colour dot in a ring, and
  every place that shows one (project chips, class list, pickers and their recent row, the current-label chip, the
  progress legend, queue marks, Data grid chips, the class filter, the import mapping) also shows the class
  name (`aria-hidden` on the dot, the name is the accessible text). The only number is the keyboard shortcut badge
  (1 to 9) on the Label chips, which is a shortcut and not a class code.
- Classes already created keep their stored colour (no migration); only new classes take the palette, in order.
  The colour dialog lists the new palette (`paletteColors()` reads the tokens).

### 5.5 State tokens and area identity

Semantic tokens above stay. These exist in `tokens.css`:

| Token | Light | Dark | Use |
|---|---|---|---|
| `--selected` (`--selected-soft`) | `--brand` (`--brand-soft`) | same | selected image or shape; outline 3:1 plus a check icon |
| `--focus-inner` / `--focus-outer` | `#ffffff` / `#0b0f14` | same | two-tone focus ring: 2 px light inside, 2 px dark outside |
| `--suggest` (= `--area-evaluate`) | `#a1286f` | `#f592cc` | model suggestion outline and tag, always dashed |
| `--human` (= `--text`) | `#171a1f` | `#e7e9ed` | human label: solid stroke (solid versus dashed carries the meaning, not colour) |
| `--reference` | `#00695c` | `#5fd0bf` | reference badge; teal belongs to the Data family, so reference reads as "data", not "model" |

`--focus` (blue, 3:1 on every surface) stays for borders of the skip link. The focus ring is the same on every
element: `outline: 2px solid var(--focus-outer)` at 2 px offset with `box-shadow: 0 0 0 2px var(--focus-inner)`.
Whatever the background, one of the two tones has at least 3:1 (4.4 at worst, on a mid-grey); the test sweeps all
greys, the 24 class colours and the area colours. The ring replaced the single blue ring on buttons, thumbnails, the
queue, the canvas and the picker.

`--conf-low-n` is a dashed ring for "Not enough data" (a dashed ring, no colour value). Uncertainty also has a
channel on images: stroke dash density (solid = person, long dash = likely, short dash = uncertain, dotted = don't
know).

**Area accent**: the colour of an area is the 2 px marker and the icon of its navigation item and nothing else; the
top bar is neutral and the window has no coloured bar. The page title and every primary button are the same in every
area.

### 5.6 Overlays on images

Industrial images are mostly grey, low in contrast, and the defects are subtle: labels must be visible and must not
hide the defect. The tokens and the CSS (`overlays.css`) exist; the screens that draw on images use them as they
arrive.

- **Shapes** (box, polygon outline): `--overlay-outline-width` 3px in the class colour with `--halo-outer` (white,
  90%, `--overlay-halo-width` 1.5px) outside and `--halo-inner` (black, 70%, `--overlay-inner-width` 1px) inside, so
  it reads from black to white. Stroke width is constant in screen pixels. Measured over the halo's two tones, one
  has at least 3:1 on each of mid-grey `#808080` (3.83, black line), near-black `#202020` (13.4, white halo) and
  near-white `#e0e0e0` (7.5, black line); each class colour has at least 3:1 against black or white, which are the
  colours next to it. `.overlay-shape` draws it with box shadows.
- **Fill**: one rule for every kind of shape: defaults `--fill-box` 0, `--fill-polygon` 0.18, `--fill-mask` 0.35 in
  the class colour (`.overlay-polygon`, `.overlay-mask`); `O` cycles 0, 20, 35, 70, 100% starting from the value
  now (built for boxes, kept per project in the browser); a slider from 0 to 100 in steps of 5 and a "Show outline
  only" option come with the Layers popover. The outline is always on, so a mask never disappears on a grey image.
- **Lines on the image stage** use plain tokens, the same in both themes, because the stage is dark in both:
  `--selected-on-canvas` `#7aa2ff`, `--suggest-on-canvas` `#f592cc`, `--reference-on-canvas` `#5fd0bf`, `--warn-on-canvas`
  `#ffb02e` (the outline of the geometry checks; the theme tokens give 2.4 to 2.7:1 on the light value of `--canvas`); chips and rows around the image keep the theme tokens.
  Handles and chips use the black and white sandwich (`--handle-ring`, `--handle-fill`).
- **Peek**: tap `H` to hide or show every overlay, or hold it to look at the raw pixels and release to bring them back (built for boxes).
- **Label tag** (built for boxes): solid fill in the class colour, text colour by luminance (`onColor`), at least 12 px, with
  the class name; outside the box at the top left, inside when clipped.
- **Suggestions**: dashed stroke in `--suggest` (`--suggest-dash` 8 5; `.overlay-suggest`), no fill (an optional 10%
  hatch), tag "Suggestion" with the uncertainty icon and word. Accepting makes it solid with a 150 ms transition (off
  with reduced motion). Reference labels use `--reference`, a selected shape `--selected` (`.overlay-reference`,
  `.overlay-selected`).
- **Heatmaps** (attention, anomaly): one sequential colour-blind-safe ramp, seven stops `--heat-1` to `--heat-7`
  (viridis-like: `#440154`, `#443983`, `#31688e`, `#21918c`, `#35b779`, `#90d743`, `#fde725`), `--heat-opacity` 0.55
  (45% on colour images) with a slider and a legend. The test requires lightness to rise at every stop and each
  step to be at least 12 apart under normal vision and the three simulations (13.7 at worst). No red-green.
- **Differences of regions** (Measure section of Evaluate, class of each pixel): the overlay of a worst image draws where only the model has a
  region with `--hatch-extra` (the `--suggest-on-canvas` line next to its black companion), where only the reference has
  one with `--hatch-missed` (the `--reference-on-canvas` line next to its companion), a plain tint where both have a
  different class and a faint tint where they agree, so it reads on any photo. The legend uses the same tokens.
- **Score map of the anomaly type** ("Show where"): a button of the tool rail of Label (key `M`, 44 px on a phone) draws
  the map of the image in the `heatmap` layer of the canvas, one pixel per patch smoothed by the browser, with the ramp
  at 40% opacity by default so the part shows through. The values are already on the fixed scale of the version (0
  like Normal, 1 most different), so a colour means the same on every image. Its legend ("Where it differs", "like
  Normal" to "most different", in the font of the screen) sits beside the image, never over it, and below it on a
  phone; it holds the "Map opacity" slider (10% to 90%). The map is off by default; both choices are remembered per
  project; when there is no map the button stays, `aria-disabled`, never looks pressed, and says why in its name and in
  a message when it is pressed (the image is kept to measure, no version yet, the version did not score it).
- **Defect region of the anomaly type** ("Defect"): a button of the tool rail of Label (key `D`) draws the mask that came
  with the image (imported with the images) in the `labels` layer: a light tint of the defect class colour on the
  marked pixels and an outline in full colour just outside them, so a thin defect such as a crack stays visible. It
  is on by default and remembered per project; on an image that came with no mask the button stays, `aria-disabled`,
  and says so; when the mask marks nothing (a Normal image) the button is named "No defect in this mask" and says
  so when it is turned on. It is only shown: the type learns the side of a whole image, so there is nothing to
  edit, and an image kept to measure never shows its region.
- **Legend component** (`.legend`, in `overlays.css`): a titled box with `.legend-ramp` (the ramp bar),
  `.legend-scale` (low and high end labels), `.legend-note` ("score 0.0 to 1.0, not a probability"),
  `.legend-classes` (class chips with their codes) and `.legend-line` (solid for a person, `.is-suggest` dashed,
  `.is-reference`), so a later screen only fills in the text.
- **Brush cursor** (built, `.brush-ring` in `overlays.css`): the ring is the size of the brush, 1 px white, 2 px
  class colour and 1 px black, with a dot in the middle; the eraser ring is white and black with a minus sign; under
  4 screen pixels it becomes a 12 px cross. The size in image pixels is next to the size slider.

---

## 6. Accessibility and i18n checklist

**Accessibility (WCAG 2.2 AA)**
- [ ] Text contrast at least 4.5:1, components/icons/focus at least 3:1, in light and dark (every pair, including soft fills, in CI).
- [ ] Nothing depends on colour alone: uncertainty, verdict, and state carry an icon or shape plus text, and a class carries its name next to the colour.
- [ ] Fully keyboard-operable: logical focus order, visible 2 to 3 px focus ring, no traps; one-key shortcuts can be turned off or remapped (2.1.4) and are listed under `?`; one-key shortcuts and Ctrl + K can be remapped in App settings (physical key, conflicts refused, reset one or all); every command is also reachable by name in the command palette (`Ctrl + K` or the top bar button), a listbox driven from its search box.
- [ ] Drawing tools have keyboard and no-drag alternatives (2.5.7).
- [ ] Targets at least 44 px on touch (24 px AA minimum), spaced.
- [ ] Dialogs: `role=dialog`, `aria-modal`, title, **visible Close button**, Esc, focus trapped and restored.
- [ ] `aria-live=polite` for progress phases, results and toasts; do not announce ETA every second.
- [ ] Charts have a table alternative and a text description; the interval band is explained in text.
- [ ] Image grid: each thumbnail has a useful `alt` ("image 18, stain A, uncertain"); `aria-selected`; arrow navigation.
- [ ] Optional image description; brightness, contrast and zoom controls on the canvas.
- [ ] `prefers-reduced-motion` disables the area transition; `prefers-color-scheme` plus manual light/dark/auto.
- [ ] Reflow down to 320 px and zoom 200 to 400% without horizontal page scroll; adjustable text spacing.
- [ ] Errors say what happened and what to do; fields have real labels; `autocomplete` where it fits.
- [ ] No time limit for annotating; nothing flashes more than 3 times a second.

**i18n**
- [ ] pt-BR and en are pure (no mixing), except technical terms kept in English in pt: dataset, embedding, few-shot, batch, frame, grid, checkpoint, fine-tuning, epoch, GPU/CPU, job.
- [ ] All strings in `pt.json` / `en.json`; parity of keys and placeholders tested; no hard-coded text in JS.
- [ ] ICU-style plurals (`1 example / 43 examples`), never "example(s)"; agreement in sentences with numbers.
- [ ] Numbers, dates and decimals by locale (`0,78` in pt, `0.78` in en); interval "0,61 a 0,90" / "0.61 to 0.90".
- [ ] Shortcuts by physical key (`event.code`) so ABNT2 and other layouts work; none depends on en-only characters.
- [ ] Text expansion of 30 to 40% without breaking layout (buttons grow, never truncate; tooltips show full text).
- [ ] Icons carry no embedded text; CSS logical properties so RTL can be added later.
- [ ] One glossary pt/en (version, example, check set, verdict, Likely/Provável, Uncertain/Incerta, Don't know/Não sei, Not enough data/Dados insuficientes) tested by `test_glossary`.
- [ ] No text promises accuracy; a number never appears without n and an interval (a test scans the i18n files for `%` without `n=`).
