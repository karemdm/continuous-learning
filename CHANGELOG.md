# Changelog

Notable changes, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the versions follow [Semantic Versioning](https://semver.org/).

The version of the package is read from the last git tag (`vMAJOR.MINOR.PATCH`), so there is no version
number to edit in the code. How a release is made is in [RELEASING.md](RELEASING.md).

Until a release, each change is a fragment in [`changes/`](changes/README.md), one file per pull request;
`python tools/dev/changelog.py release X.Y.Z` moves them under the new version below.

## Unreleased

## 0.5.22 - 2027-01-02

- Export offers MOT and CVAT for video 1.1 for boxes when the project has videos, with a list to choose the video whose frames and tracks are written.
- The import with boxes also reads the tracks of a video (MOT or CVAT for video): a preview with the video, its tracks and the class mapping, then the boxes are set on its frames.
- Import the tracks of a video back from MOT or CVAT for video 1.1 onto the frames of the video with the same name and frame count.
- Fixed: importing a project archive whose label file or manifest is nested too deep now says the archive is damaged instead of failing with an unexpected error, and a label file with an integer no file of the app holds is refused the same way.
- The import command of the CLI now names the files it refused and why, a few per reason and how many more.
- Data > Curation names the checks that wait for the embeddings in one line with a button to the Map instead of showing a dead tile for each, and the Versions tab points to Evaluate for the better-version advice instead of repeating it.
- Curation: the line about checks that wait for embeddings reads as a sentence, the tiles fill whole rows, each check opens on one sentence with the rest behind Details, and the role of an image is plain text.
- Data: the selection bar keeps its main actions on one row, the less used ones (Export, Tags, Move to task, Flag) sit in one More menu, the two counts of the keep and example buttons say what they count, and Suggest by text names and sends only the selected images nobody labeled.
- Dialogs without an action show only the X (no duplicate Close and no empty footer); the mask clean-up reads "Remover buracos e pedaços" with a full sentence and says why nothing can be removed; following a track offers "Download and follow"; the palette shows its result count and names each project's types and the open one.
- The export of the tracks of a video (MOT, CVAT for video) says when the project has no video, when `--video` is missing and when its id is wrong, and lists the video ids with their names.
- Label: Fill between keyframes is off until the track has two keyframes, says so when nothing was filled, and a fill or follow that leaves the frame on screen as it was keeps its undo history.
- Fixed: a Follow with SAM 2.1 goes back to the queue when the app stops and can be resumed after a cancel, like the other jobs, instead of failing as interrupted.
- Fixed: the Data grid draws the new suggestions and their count on each tile right after Suggest by text or a version suggested, without reloading the page.
- The CLI and the app say "N labels on images already in the project" for a labeled import into images the project has, and the learn messages say what to do with no classes and why a kept-to-measure count is one lower.
- Export and Data: the image formats leave the boxes a track filled or followed that nobody confirmed out and count them, and Reserve to measure counts only the images the server can keep and says how many it refused.
- Following an object again, or filling a track, now takes its old held objects away also where the object is lost or its class is marked absent, and writes mask files only for frames that take them.
- Fixed: with two tabs on one image, Keep both changes keeps every object both tabs added; one whose id the other tab took gets a new id.
- Label gives the image more height in short windows: the reason no suggestion is Likely yet and what Mark complete does sit behind a "?" in the bar of the suggestions, Mark complete stays on the row of the image buttons at 1280 px, and a window under 900 px tall keeps no empty row for messages under the bar.
- The Label screen now shows a class made elsewhere (Settings, another tab) when you come back to it, and each options panel of the polygon, brush and segment tools has its own name for screen readers.
- A long file name no longer cuts the hint and the class of the next box in the Label strip.
- Label keeps more of the window for the image: in review at 1024 px the option of the images kept to measure shares the row of the segments and the suggestion bar is one row; at 1920 px Mark complete stays on the row of the image buttons; a complete image offers Reopen, and the strip above the image alone says Complete.
- Label: at 1280 px with the queue open the bar under the image keeps one row (Delete and Complete included; the zoom buttons and Full screen give way to their keys), Complete has one word at every width, and selecting a second mask no longer moves the image.
- Fixed: when a version of boxes or masks has few checked answers and even its best ones are wrong too often, the review bar says so instead of asking to mark more images complete.
- Map: a grey map and a line show while it is read, the map fits the window at 1280x800, the options button has a settings icon and no hint, and no scope is offered before the images are embedded.
- Suggest with a det-matching-ntt version reads each image once: its guided regions reuse the decoded image, the DINOv2 tokens and the SAM 2.1 embedding of its automatic regions.
- Label: the explanation of the orders opens leftward from its "?", so at 1024 px it stays inside the window.
- Fixed: Suggest by text and OWLv2 start faster: the network is no longer filled with random weights before the downloaded ones are loaded.
- Label and Data: All images is the fourth segment of the one segment group, the level and state chips have no "All" chip of their own (the pressed chip pressed again shows them all), and the selected tile of the review list keeps its class and level.
- Settings > Shortcuts shows Reset only on a key you changed, keeps the rows narrow, drops the duplicate Show shortcuts button and says which keys are fixed; Storage writes each cache folder as a line and keeps one Copy path, on the data folder.
- Polygon and mask import: choosing a format that does not fit the path now says so in plain words (a folder needs YOLO-seg, LabelMe or PNG masks; a file needs COCO, CVAT XML or LabelMe) without naming formats the dialog does not offer, and the path typed stays when another format is picked.
- Label: the chip of a suggestion keeps the word of its level beside the score at every width, names an anomaly score ("score 0.00") and its tooltip says why a high score can still be Uncertain.
- Fixed: suggestions of a video on the frames before a person's tracked object take its track, so one object keeps one track on both sides of the keyframe.
- Fixed: on the Label screen, a box found from a text can be accepted, corrected or rejected next to the suggestions of a version (each answer now carries the run of its own box).
- Fixed: boxes found from a text on the frames of a video get a track, like the boxes a version suggests.
- The consent to download the files of Suggest by text names only the files still missing, as "OWLv2 text tokenizer", instead of repeating the model name for every file.
- Fixed: Suggest by text queues a second request with other images or texts as its own job, instead of answering it with the job already waiting or running.
- Fixed: Suggest by text stopped by a restart goes on from the images it had finished instead of starting again from the first one.
- Suggest by text: a missing OWLv2 component is said at the top of the dialog, before the click, with the link to App settings > Components; classes named only by a number start with an empty text, a Clear all button empties every text, and Components now lists Suggest by text among what uses OWLv2.
- Data: the selection can ask for box suggestions from a text per class, starting from the class names and remembered per project.
- Fixed: Suggest by text adds its boxes beside the suggestions of the current version instead of replacing them, leaves an image where it finds no box as it was, and its message counts those images apart.
- Fixed: Suggest by a version keeps the pending boxes found from a text, and Undo of an accepted one gives its text back.
- Fixed: when every suggestion to review was found from a text, the review bar says they stay Uncertain instead of describing the version, and each box found from a text tells its text.
- Fixed: a track file larger than 32 MB is refused at once with a message that gives the limit, and a MOT file is read line by line, so one preview no longer takes many times the size of a large file in memory.
- Fixed: a track file (MOT or CVAT for video) with a malformed number no longer fails with an unexpected error, and a box whose track is not a whole number from 1 to 1,000,000 is refused with its own reason instead of being imported without its track.
- The import of the tracks of a video (MOT, CVAT for video) now runs as a job: it shows in Activity with its progress, can be cancelled and resumed, and `continuous-learning import tracks` imports a track file from the command line; its result gives the frames of the video as the preview does.
- Tracks get remappable keys: Shift+O starts a track, Shift+I fills it, Shift+K and Shift+L follow it back and ahead; the chip of a tracked object shows only its ID and Follow says when it reached its frame limit.
- Label: the side panel takes a share of a wide window, the details of a box row are never covered, Delete all is in words, and a line under Follow says it uses SAM 2.1; the instructions box of project Settings keeps a readable width.
- Export of a project of boxes with a video lists MOT and CVAT XML (for video) in its menu, and Browse in the import of tracks picks a CVAT XML or MOT file as well as a folder.
- The keys of the Curation map, the errors of a version, Compare and the sample of Accept the Likely work by the physical key on every keyboard layout, are listed in Settings > Shortcuts and can be changed there.
- Internal: a test that mirrors the shared class choices of the import routes.
- Internal: update three tests to the All images segment, the held image field and the track panel queue.
- Internal: register the error codes of the export of video tracks.
- Internal: one ordered read-ahead loop on threads (`in_order` in `core/threads.py`) serves the image import and the archive.
- Internal: the boxes summary test checks the wrong-too-often field.

## 0.5.21 - 2027-01-01

- Export the frames of one video with the tracks of their boxes as MOT or CVAT for video 1.1.
- Label cleans up masks: "Clean up…" removes the holes and loose pieces under a size in pixels from the selected masks, or from every mask of the image, and shows how many before it applies them; one undo step.
- Label: Merge (J) joins two or more selected polygons or masks of one class into one mask.
- Label: Split (Shift+J) cuts the selected mask into one mask per separate piece; the parts drop the track.
- Label: on a frame of a video, Follow back and Follow ahead have SAM 2.1 follow a box, polygon or mask of a track through the previous or next frames, with progress and Cancel; polygons and masks take a track too, and what a follow makes stays unconfirmed (dashed or fainter) until a person edits or confirms it.
- A new job follows the object of a track on a frame (a box, a polygon or a mask) forward or backward through the next frames of its video with the SAM 2.1 video predictor, up to the next keyframe of the track; each frame where the object is still seen gets a held object of the same class and track, with progress and cancel, and the SAM 2.1 weights download only after consent (`POST .../videos/{video}/tracks/{track}/propagate`).
- Polygons and masks on a frame of a video can carry a track, like boxes; a held polygon or mask (followed by a model, not yet edited or confirmed) is counted apart and stays out of what learning reads, and the tracks of a video of polygons and masks are summed up too.
- Learning by example on large photos reads each image at a reduced scale, so it reads an example about as fast as a small photo, and the count of the examples shows while the first one is read.
- Fine-tuning a detector on large photos reads each training image at a reduced scale before cropping and recolouring it, so it trains several times faster; the boxes stay where they were drawn.
- Label screen of boxes: on a frame of a video, the Shapes tab gives the selected box a track, and "Fill between keyframes" puts a box of that track on every frame between two frames where it was drawn with the same class; a filled box is drawn dashed and does not teach until a person moves, resizes or confirms it.
- Boxes on the frames of a video can carry a track: the identity of one object across the frames. Filling a track puts an interpolated box on each frame between two keyframes of the same class; an interpolated box is a suggestion (not an example, and its image cannot be kept to measure) until a person moves, resizes, reclassifies or confirms it. Frames kept to measure and frames where the class is marked absent are never filled, and labels without tracks are stored as before.
- Label screen of classes: give the class of a frame to a range of frames of the same video from the frame ruler; frames with a label or kept to measure keep theirs.
- Label shows a frame ruler under the image of a frame of a video: the frame, its time and place in the list, and a mark per frame of that video in the list (filled when labeled); a click opens a frame, and `,` / `.` open the previous and the next frame of the same video. On boxes and shapes, `,` / `.` still walk the candidates of click-to-segment and the points of a selected polygon first.
- Project archives export and import faster: each image is read once and stored as it is, files with nothing to clean keep their bytes, and the image store is listed once per folder.
- Data and Label open faster on large projects: the geometry checks of a label run again only after the label changes.
- Overview and Label open faster after a start on a project with a recent large import: the times of the recent labels are saved instead of read from every label file.
- "Accept all above" now says it is accepting the boxes (or masks and regions) above the score, in the dialog and in Activity, instead of "the Likely boxes".
- "Activities running now" opens the panel of running jobs from the command palette and with Alt + Q; the key is listed in the shortcuts and can be changed in Settings > Shortcuts.
- Activity names a project that went to the Trash by its name (marked as in the Trash), or by the name the job recorded, and not by its id.
- Importing an archive now refuses a JSON file above 64 MB, naming the file, instead of using gigabytes of memory.
- The command line refuses an empty project, job, type or copy id with a message naming the argument, and a redirect from the server is no longer taken as a success.
- `jobs cancel` now stops a learning and deletes its run, as Cancel does in the app; `jobs pause` keeps it for `jobs resume`. `jobs --state`, `--project` and `--kind` work without the word `list`, and `notes` takes `--project` directly.
- Import a video on the command line: --keep-similar keeps nearly equal frames, the result says how many were skipped, an end before the start is named as such, and a plan by frames no longer also states seconds.
- Data > Curation: a check that needs the embeddings says on its tile that it has not run yet and that the embeddings are made on the Map tab, and its panel has a button that opens the Map tab (it said "on the map above").
- Curation: Leaks and the label check treat the frames of a video as one group, as the measure does: a frame kept to measure while its video teaches shows as a leak, and frames of one video no longer vouch for each other's label.
- Evaluate: when every version learned from the same number of examples, the learning curve ranks the versions best first, each one named with its family, value and interval, instead of spreading them sideways on an axis twice too long.
- A near-copy of a frame of a video cut into segments (a still image, or a frame of another video) now stays with that frame, so it never teaches while the frame measures.
- Label: the score typed in the bar of boxes, masks or regions is kept per version, so a new version starts from its lowest step instead of a score that meant something only for the previous one.
- Data: while an import runs, the line under the title is the one message that says so and why the import buttons are off; the separate notice is gone, and the progress card keeps its Cancel.
- Overview keeps "Manage classes" beside its heading, and a project with no class shows only the "Add classes" next step. Models > Train of a project with no images shows the same empty state as the other tabs ("No images yet", "Go to Data") instead of a disabled button that learns from 0 boxes.
- Evaluate: the fold under the range of a measure of boxes or shapes is named "How this range is computed" (it said "More").
- Training boxes or regions splits training and validation by every class an image holds, as the export does: a class that is never the main class of an image keeps training images, and a whole video goes to the validation only while the validation still wants that many images.
- Keeping images to measure and then using them as examples again gives back the boxes, shapes or classes a person gave, with their source, how they were made and when, instead of marking them as imported.
- Label: a class marked Not here keeps its name on one line in a narrow panel; the note beside it wraps instead.
- Label: the range button "Give the class to frames" shows as soon as the last frame of a video is labeled, without stepping to another frame.
- Label: on a narrow strip above the image the how-to hint takes two smaller lines instead of being cut after a few words, and the class of the next or the selected box is always shown whole.
- A Label, Data or Models page that was already open follows a learning started from the command line or another tab, instead of offering to resume an older run.
- Models: the card of the selected version now sits beside the Versions table at wide widths and under it on narrow ones, in the same place and structure as the card of a run in Runs.
- Models: the column beside Train is "This learning" (it said "This run"), and the help of the screen says that Train is the usual name of the step that starts a learning and that Runs lists the learnings.
- Models > Versions, Models > Runs and Evaluate draw the measure of a version with one tile: name, value, 95% interval with its bar, n and, for classification, one line that says what the score is. The values of a row of tiles sit on one line.
- Overview: the tile "Complete images" of a type of boxes shows only when its number differs from the labeled images, so the same number is not shown twice under two names.
- Overview of a boxes or regions project whose classes all reached their goal names its main button "Learn from examples" instead of showing a raw key.
- The command palette (Ctrl K) groups its results under small headings (Commands, Projects, Classes, Images) the same way with or without a text typed, instead of tagging the kind on some rows only.
- The command palette (Ctrl K) closes with one Esc even after typing, instead of first emptying the search box.
- The Projects list fits at 1024 px wide again: the Type column gives up some room, so the row menu stays in view without a sideways scroll.
- Data, Models and Overview show an import or job that another tab or the command line ran, also when it started and ended between two reads of the queue.
- Keep a share to measure on the frames of a cut video keeps aside about the share asked: the gaps next to the frames kept count in it, and each class keeps one stretch of the video.
- Data: "Keep" in the dialog that keeps images to measure is off while the share would keep no image (the dialog already says why), and the link "Keep some" opens Data on the Images tab behind the dialog.
- Keeping selected images to measure now leaves each class at least one image to teach: an image that would take the last one stays an example, and the toast says how many stayed and for which classes. The dialog also says when some of the selected images are In progress.
- Label: the button "Show everything" of the review filter is now "All images", with a tooltip that says it lists the images to label, to review and labeled in one list.
- Accept all Likely: after a sample, the sentence says "1 in k" only when it matches the count the server bounds; otherwise it gives that count ("up to 9 of the 24 not checked").
- Storage names each downloaded weights file by its model name, with the id below it, as the Models page does.
- Detection: box suggestions from a text per class with OWLv2 for chosen images (API and job), held as Uncertain suggestions with their score and the text they came from.
- Models > Versions: a kind of version that never exports to ONNX (the families that find by example, separate objects) no longer shows a greyed-out "Export to ONNX" button; a version whose model files are missing keeps it disabled, with the reason written under its name.
- Video: accepting or correcting a suggested box or mask keeps its track, unless the frame already has an object of that track or the mask splits into several objects.
- Video: a version's suggested boxes and masks are linked into tracks after each write of suggestions, and the Boxes list of Label shows the track (ID) of a suggestion.
- Import a video: the start button stays off while the video component is not installed, and a press before that says why nothing started.
- Video: the suggested boxes and masks of the frames of a video are linked into tracks by greedy IoU (same class, IoU 0.3 or more), and a new track is numbered after them.
- Internal: readers and writers of MOT and CVAT for video 1.1 track files, for the export and import of the tracks of a video.
- Internal: the learning-curve rank rows give their position properties a default in the stylesheet.
- Internal: the test of a failed classification training no longer depends on which side of the split an image is on.
- Internal: the classification fine-tune uses the shared epoch rule of the other fine-tunes.
- Internal: the key remap tests pick a key the label page does not use.
- Internal: a line break or control character in a logged value is escaped, so one event is always one line of the log.
- Internal: the frames of a video come in order from one function and one sort key, and the function that reads the place of each frame has its own name.
- Internal: the OWLv2 worker scores boxes against a text per class, with the pinned tokenizer files of OWLv2.
- Internal: the Label and boxes editors share one empty-list follow-up and one Show all classes (the boxes editor now also clears the class from the address), the export split reuses the shared union-find, and the box measure reuses the shared seeded rank.
- Internal: every module path named in a docstring or comment now points at a module that exists, and a rule test keeps it so.
- Internal: the video import plan route now has a typed response model, so its shape shows in the API schema.

## 0.5.20 - 2026-12-31

- The images list takes `video`: only the frames of that video, in the order of the frames when nothing else orders the list.
- Data can keep one frame in N of the chosen frames of each video; the others are excluded and can be restored.
- Video imports skip frames nearly equal to the last frame taken (on by default) and count them in the result.
- The video import skips nearly equal frames unless the box is cleared and its report counts them; Data keeps 1 frame in N of the selected frames of each video, excluding the others with Undo.
- The CLI `versions` marks the version that writes the suggestions as the screens do, and `export --task N` exports the labels of one task without `--results`.
- Training-set export: covering every class in each part no longer drifts the split far from the shares asked for (coco128 at 70/15/15 gave 55/23/22 %), the preview headers show the real shares, and a note says when they differ.
- YOLO and YOLO-seg export keep the class numbers when the classes are named by the numbers an import gave them (a round trip no longer turns class 45 into 40), `data.yaml` and `classes.txt` fill the gaps, and the export summary says when the classes were numbered by position instead.
- A YOLO or YOLO-seg import with a names file (`data.yaml`, `classes.txt`) records the number of each class, so a YOLO export writes the same numbers and names the unused ones from that file.
- The score cutoff of the Label bar is exact: each step is rounded down so it never hides the suggestion it stands on, the number shown is the cutoff applied and sent, and a typed cutoff is kept when you come back.
- A labels-only project archive exports and imports several times faster.
- The video plan reads a video once: a change of a choice answers at once, and the import reuses that reading.
- Cancelling "Making mN current" now removes the suggestions of the other versions, so every suggestion left comes from the current one, and the job goes on after a restart or when resumed in Activity.
- "Keep to measure" now keeps only labels a person gave or reviewed: classes and boxes accepted in a batch are never drawn for the share and are refused as not reservable, so a version is never measured against its own guesses.
- A full disk while copying a video into the project now says the disk is full and leaves no partial copy.
- When the models environment does not answer, reading a video now says so instead of offering to install the video component.
- Project archives keep what was read of each imported video, so frames keep their video after an import; the original videos go in only when chosen (`--videos` in the CLI), and the left-out ones are counted as videos, no longer as unknown files.
- The Export project dialog has a box to include the original videos (off by default), which says how many videos it adds; the archive card names the videos left out.
- Data imports a video: Import, Import a video shows its length, frame rate and size, how many images it makes (1 frame per second by default), a strip of frames and the other choices, and offers to install the video component when it is missing; a frame of a video says its frame and time in its tooltip and in the viewer.
- An empty Data page offers Import a video; a video import says it is reading the frames of the video, and the plan shows fps and seconds without needless decimals.
- The plan of a video import gives thumbnails of the frames taken, and the images list says which video, frame and time a frame comes from.
- Boxes and masks: the slider writes the score of its step as a decimal of the language and takes a typed score, a mark shows where Likely starts, and Accept all above 0,25… accepts every suggestion of the scope from that score, Uncertain ones too, as reviewed and never as examples.
- The model score now shows beside the level of a suggestion, as a decimal of the language (Likely · 0.82; for anomaly the score and the threshold), with a tooltip that says it is a score of the model, not a probability; in Data it is in the tooltip of the suggestions of each image. Images kept to measure never show it, and the API leaves it out for them.
- Activity no longer lists the jobs the app starts by itself for a page you opened (the check of the images, the preparation of click segmentation, a comparison), in the page, the panel or the count, unless one fails; a learning is "Aprendizado" in Portuguese while it runs too.
- Importing an archive whose label files name a class or level the project lacks is refused, naming the file.
- Evaluate and Models: a version that measures clearly better is pointed to once, with View comparison, and on Versions the hint says what to click there.
- Label, Data, Models, Activity and Projects: a chosen segment, chip or toggle has one look (soft brand fill, brand line, a check on choices); the Train family groups are as wide as their choices and Recommended follows the name in every card.
- Curation: the group of a check spans its card with as many picture columns as fit, and the counts of the checks read as stat figures on one line across a row.
- A damaged label file is named in the answer, so one bad file can be found.
- An embedding or map job in Activity opens the Map tab of Data (`?tab=map`); the checks still open Curation.
- With nothing selected, Curation says to select a group or an image in the check above and Map says to pick a cluster or draw on the map; closing the gallery in Curation gives the focus back to what opened it.
- The folder path error no longer talks about a file or a CSV, and Data no longer shows the report of an import that ended more than an hour ago when it opens.
- Evaluate: Got it on the errors view keeps the note about the reference hidden on later visits.
- Fixed: the export split keeps every video whole again; only the app's own measure cuts a video into segments.
- The thumbnails of an image kept to measure that nobody has seen no longer draw the model's guesses (their outline, level and count), so the measure on it stays blind.
- On Data, the import report stays in its place under the header after a tab switch and becomes a toast only when the page is scrolled past it; the toast keeps its line on one line.
- Fixed: reading the server in a test under Node no longer fails when there is no page, and the tests that change an answer forget the label summary the API keeps.
- Detection Label: the "kept to measure" include count says it counts only images with a suggestion, Fill says in plain words what it does, and Mark complete is no longer a second primary button beside Accept.
- Label of boxes: No object?, Geometry issues and Compare each have their own icon instead of the triangle of Uncertain, the chosen level chip on a phone keeps even padding, and a suggestion tag wider than its room starts at the image edge instead of being cut.
- The Label filter bar has one order in every type (segments, order, images kept to measure, levels, then Show everything, Geometry issues and Check labels together at the right end), so no button wraps alone onto a row.
- The suggestion chip in the Label head keeps the model score whole at every width: the level word and its dot give way together, the anomaly threshold moves to the tooltip, and the file name shortens first.
- Fixed: on Windows, an export right after a new mask folder could leave that folder's masks out of the archive.
- Fixed: the Models page reads the label summary once per refresh again; the Train learn panel takes the count of unlabeled images from it.
- A page asked from an offset beyond any list is refused with a 422, no longer a server error.
- Evaluate says that a measure can be optimistic when the frames kept to measure come from a video cut into segments, the same video as the examples.
- A project with one video (or too few to keep each whole) now keeps frames to measure: the video is cut into segments, and the frames between a segment that measures and one that teaches are used by neither.
- Keep a share on a single video draws its segments side by side and stays near the share asked; near-copies no longer join the segments of a cut video, and a frame in a gap is left out only beside an example.
- Overview, Data and Models no longer read the project's jobs again at every Activity read while nothing in the queue changes.
- A running learning can now be canceled with Cancel, beside Pause, in Models > Runs and in the learn panel: it stops, asks first, and deletes its run; the label of a Pause under way says Pausing instead of Stopping, and the learn button says when scoring many images nobody labeled can take a while.
- Canceling a learning no longer shows a failure banner while its deleted run is read once more.
- The run detail of an anomaly learning now shows the step Scoring the images while it scores them, and the image AUROC tile says that it has no value yet and what AUROC is.
- The validation examples a fine-tune sets aside no longer share a word with Check labels: they are named validation examples in both languages (the run card, the charts, the Likely note and the share option), and the notes say the share is set under More options when you learn.
- The Runs tab no longer shows the empty state (No learning yet) over the loading skeleton: it shows only after the runs were read and there are none.
- Small design fixes: the anomaly answer that sends an image back reads as a verb, a single version no longer shows a Compare it can never use and Pin as current says what it keeps, every annotation type row has the same Change type button (off with its reason when locked), and the empty map has one frame and its own icon.
- App settings > Storage names each downloaded weights file by its model (the id stays beside it) and says learning, not training.
- Data and Label read the label summary once per refresh, and Data reads its tasks once as it opens.
- The Tasks tables of Overview and Data say the progress the same way, with the bar across its column, and Show images reads as a link.
- Fine-tuning a detection, mask or region type now breaks a tie of the validation measure by how well the boxes or masks overlap the truth (for regions, how sure the net is of the right class), so the least-trained epoch is no longer kept, and the early stop counts from the better epoch.
- Models: the Runs and Versions intros say a finished run makes the next version, without claiming it has the run's number.
- The export train/val/test split keeps every frame of a video in one part.
- The leakage rule of every measure leaves out the frames of a video that holds an example of the version.
- The frames of one video stay together when images are kept to measure and in the validation of a fine-tuning (and so the Likely calibration).
- Videos can be imported into a task: their frames become images (one per second by default, or every N frames or X seconds between a start and an end), with the new optional `video` extra.
- A video import resumed after its video was moved says which video is missing and stays resumable with the frames already read; the progress counts the frames an earlier attempt read.
- A video import says Reading the video while it reads the video, not Loading the model, and the message about the missing video component points to the Install button of Import a video.
- A video plan or import whose start is past the end of the video, or not a finite number, is refused with a clear message before a job is queued; an end past the video means its end.
- A video plan or import with a very small step answers at once, refuses a step under 0.001 s, and Cancel stops the import before the frames are read.
- Internal: tests for the failure and cancel paths of the video job worker, the download state of families without weights, and smaller API branches.
- Internal: the server sends the pattern of the frame file names to the video worker, so both use one name.
- Internal: the video, ONNX export and Curation map installs use the shared install box of the components (environment first, consent facts, progress, Cancel, failure texts).
- Internal: the test of the images list knows the video field.
- Internal: the archive label file checks live in `archive/label_files.py`, so `label_check` names only the Curation check.
- Internal: add tests for the measure reservation, the run history and the promote fallbacks that had no coverage.
- Internal: cover the YOLO names and polygon parsing, the label path check on import and the video group merge with tests.
- Internal: two tests follow the Activity row layout and the Map tab of Data.
- Internal: the damaged label test expects the named label file, and two long test lines are wrapped.
- Internal: the thumbnail marks test follows the chip's current attributes.
- Internal: the test of the run card words now expects the validation examples, as the wording changed.
- Internal: `RangedFileResponse` documents that it overrides a private Starlette method and which test guards it.
- Internal: mirror tests for the shared API schemas.
- Internal: `Strict`, `TYPE_PATH`, `IdsOut` and the job shapes move out of the routers into `web/api/schemas.py` and `job_schemas.py`, and a rule keeps routers from importing from one another.
- Internal: the video dialog leaves the step and the most images empty and fills them from the plan the server answers, so the defaults live in one place.
- CI: reformat the data menus test so lint passes.
- CI: the video frame comparison returns a plain bool for mypy.

## 0.5.19 - 2026-12-30

- Accept all Likely is bound to the version its sample was drawn from: when a newer version replaced the suggestions, the accept is refused and asks for a new sample.
- Fine-tuning breaks a tie on the validation macro-F1 by the lower validation loss, so a small validation part no longer keeps the first epoch; the early stop counts from that epoch.
- A fine-tuning paused again after it went on from its checkpoint no longer says it started again: Runs says it went on from its last complete epoch.
- Importing the image files of a project imported from an archive without images now puts them back (counted as restored, not duplicates), and Label and the Data viewer say that an image's file is missing and how to bring it back instead of calling it damaged.
- Models, Evaluate and Settings open faster: the list of the families no longer checks the downloaded weights of every variant on disk again until a download, removal or install ends or the weights folders change.
- Import images now shows how many images it has found while it lists a big folder, and Cancel stops the listing within a moment instead of after the whole folder was read.
- Evaluate measures the anomaly type at once on thousands of images: the AUROC is read from ranks and a measure already made is not resampled again.
- The CLI refuses a folder with no image the same way whatever other files it holds, and projects, trash and notes list when no action is given, as jobs does.
- The CLI imports the CSV rows with no class by default, without a label, as the app does, and --unclassified skip|import chooses for a CSV or a folder of classes; a skip says how many and how to import them.
- A folder import now leaves out the data folder of the app found inside the chosen folder (its copies and thumbnails), and the import report and the CLI say so.
- "Measure not comparable" after a role change now looks at the images kept to measure in the type of each version: a change in another type, or one that was undone, no longer flags the versions.
- Accept all Likely: the verdict of the sample now bounds only the suggestions accepted without a check, counting the size of the batch, and says so when the sample holds the whole batch.
- An import that goes on after the app was stopped without warning now counts the images it had already added as added, not as duplicates of the folder.
- The CLI training set export now takes the split of the dialog (--train, --val, --test, --seed, --no-stratify, --no-group, --measure or --reference for the images kept to measure) and says how many images kept to measure it left out.
- A folder import now reports the subfolders it could not read (no permission, or a path too long) with their count and names, in the import report of Data and in the CLI, instead of leaving their images out without a word.
- An imported archive is refused when its project file names an unknown annotation type, its tasks file cannot be read or holds an out-of-range id, or a file is nested too deep to read, instead of giving a broken project or an unknown error.
- Plainer wording for a beginner: Settings > Storage says how a paused process goes on, Curation explains similarity and embeddings and where to press Pick, New project says why Create project is off and what Start from copies, a class over its goal shows its images and the goal, and Overview leaves out the suggestion counts before the first learning.
- One word for each thing: in pt a score is "pontuação" and "nota" is only a written note; Runs and Versions each say in one line what they are (run 10 makes m10); Activity and the terminal name every learning "Learning" ("Aprendizado") and a measure "Version measure", with the state in the badge.
- Train no longer says "another class" when the project has no class yet, and the setting to learn on its own drops "again" before the first learning.
- The preview of an import with classes now says how many files cannot be read and will be refused, and never shows one of them as the example of a name; the summary also follows a change of language.
- Every page now names the same current version, the one that suggests (the pinned one, else the newest), and Versions, Data, Label and Evaluate say when another version measures clearly better on the same images kept to measure.
- New folder in the folder picker now answers at once that a network share is out of reach, its message for a refused name also covers names that are too long or kept by Windows for devices, and an export refuses such a device name (CON, NUL...) as New folder does.
- Activity rows show the project under the job's name, and Pause or Resume next to the state, both centred in the row, with the state of every row lined up at the right edge.
- App settings in the sidebar, the bottom bar and the app menu shows the usual settings gear.
- Exporting and importing a project archive read and write the per-image files with a few threads at a time, so a project of thousands of images is archived in about a third of the time.
- Fixed: Settings → Components shows one divider between the installed and available lists, and the search box keeps its gap from the text above.
- A project whose tasks.json (or another data file) is damaged now says so on Overview and Data: it names the file, says the project cannot be used until it is fixed and offers to export what can be read or move the project to the trash, instead of showing 0 images and a retry that cannot work.
- Data has a Map tab (`?tab=map`): the map, its side column and the search by text, with the action bar and the grid of the selection right under the map; Curation keeps the checks, and both tabs share one selection.
- In Evaluate of the anomaly type, the ROC curve now fills the width of its card like the other charts, with its help and table beside it on a wide screen, and the names of the marked thresholds never sit on the curve.
- The server start looks up the files its JavaScript modules import in one walk of the static folder instead of one disk check per import statement.
- Label: the Note button, the saved sign and the label state no longer overlap in the head, the whole file name and image size show while there is room (the slider of suggested boxes has a tooltip and one line says what Mark complete does), the reason beside Learn is short and whole, and the "+ Class" and Tags filters are one kind of chip, side by side.
- Fixed: two files with the same bytes in two class folders count again as a duplicate in the import report.
- Fixed: the language switch of the top bar lists Português before English like the menu and Settings.
- The learning curve of Evaluate gives each model family its own colour from a chart palette (no longer two near-identical blues or the status colours) and its own marker, and the legend lines up in readable columns.
- The notes under the measure tiles of a version card and under the classes table of project Settings keep the usual gap instead of touching them.
- Fixed: the Overview Labels card keeps each name, count and link together at the left of a wide card instead of spreading them across the page.
- Fixed: a project with several types keeps its row to about two lines in the Projects list, with the type chips two to a line.
- Fixed: a bad region name, colour or outline now names the field in the message, and a colour with a trailing line break is refused like a class colour.
- The "Compare with…" button of a version card is now "View comparison": it promised a choice but only fills and shows the comparison below.
- In Models > Versions of the anomaly type, a version without enough images to measure shows a short line with the counts and the minimum, and the measure column wraps to a second line instead of hiding the counts at narrower widths.
- Internal: tests for the cancelled predict jobs, the segmentation refusal, the export route and the auto-learn check that fails.
- Internal: the WinCLIP worker has tests that run with a stand-in for open_clip, so they run in the ml job.
- Internal: the test comparing an archive written by many threads with one thread ignores the time stamp of the manifest.
- Internal: `--help` and the commands that ask a running server no longer load the package metadata, asyncio or the ML catalogue.
- Internal: the image index, the tasks, the labels, the trash and the health measures are written compact, so a change to one image of a big project rewrites them several times faster; the small files stay readable.
- Internal: a CSS test line is split to stay within the line length.
- Internal: two tests follow the current Labels card columns and the image viewer's meta line.
- Internal: changes of earlier merged fixes that a later commit had undone are back (CLI version actions and process tree, shared region errors, catalog prefixes).

## 0.5.18 - 2026-12-30

- Accept all Likely draws its sample at random from the whole batch, so the "up to about 1 in k may still be wrong" bound (now the exact one-sided 95% bound) holds when one class dominates, and the dialog says that the items marked right in the sample teach the next model.
- Overview, Learn and Label offer Resume for a learning interrupted when the app closed, as Activity and Runs do, and show it as paused.
- CLI: without a running app, `jobs wait` on a job that waits in the queue says the job waits for the app and exits with 1 instead of waiting forever.
- The command palette no longer lists “Learn” twice: the command that only opened Models is gone, since “Go to Models” already exists.
- Import a folder: the message about a path that does not exist goes away on the first edit of the field, and the field selects its text when focused.
- The preview of a labeled import now says how many images each short class keeps to measure and how many more to import, instead of mixing 13, 10 and 4.
- Command line: `--help`, `--version` and the commands that ask a running app start faster, as the web server is read only by `serve`.
- Data, Label: the count of images with a geometry issue answers faster on a project with many labelled images.
- Curation, group cards: an unlabeled image the model has a suggestion for shows the same suggestion chip as Data (class and level) instead of "Unlabeled".
- Evaluate, detection: the four metric cards read the same images-and-boxes line; the note about complete references stays in the card chips.
- Overview, Labels card: no row has an icon any more, so every name starts at the same place.
- App settings, Storage: every cache says its state the same way ("12 files", "420 vectors" or "Empty") and every clear button reads "Clear".
- Project settings, Annotation types: the Classification row explains why its choice is fixed once, under the check box; the action column says only "Fixed".
- Accept all Likely saves the sample images you mark Right as checked labels that teach the next model; the rest of the batch stays batch-accepted.
- The Activity page reads the jobs five times slower while none of its jobs runs or waits, and every few seconds again as soon as one does.
- Activity: in the header popover each job and its project line now read as one block, separated from the next job by a hairline.
- Activity: the status of a finished process ends at the right edge of its row instead of leaving the right part empty.
- Label, anomaly review: the short name of “Send to To label” names the list instead of reading Reject, and the button has the same weight as the other answers.
- Fixed: listing the jobs of a project no longer fails when a job's result is not a mapping.
- Models: a family that draws masks from detection boxes now says that a new detection version must be made current by hand before it can run.
- The folder picker says a network location does not answer in seconds, as imports do, instead of waiting and saying the folder does not exist.
- `runs --help` and `--type` help say what really happens; `export` takes the same type rule as the other commands; `jobs clear --project` clears the jobs `jobs list --project` shows; a file a CSV lists twice with two classes is a conflict, not a duplicate; Settings links `openapi.json`.
- Fixed: `continuous-learning --help` and `stop` answer again without loading numpy.
- A command of the CLI run without a server no longer starts the jobs already in the queue.
- CLI: families lists the variants and whether they can run; jobs --project includes the import that made the project; archive export prints the full path; the help of --epochs and runs says what really happens.
- Curation no longer calls batch-accepted images Taught: near-copy groups do not prefer them, Leaks leaves them out and the map shows their class only when they teach.
- Data: the header names both parts of the images, “20 labeled of 92 images to teach (22%) · 40 kept to measure”, instead of “of the other 92”.
- Evaluate explains Macro-F1, accuracy and balanced accuracy in one line each and words the Likely level and its counts for a newcomer.
- Evaluate: the Likely target box starts from the target in force, a kept choice repeats the counts apart the preview showed, the "Now" and target level names no longer overlap, the anomaly learning curve counts the Normal images learned as a whole number, and the coverage curve waits like Measure when a class of the model has no images kept to measure.
- An export of boxes or shapes leaves the images kept to measure out unless asked for (they no longer go out as images with no object) and says how many; an export of the results counts every image kept to measure.
- `families` marks as (default) the variant of the recommended device, the one `learn` takes, not the first device listed.
- The goal on Overview counts images per class, once per image however many boxes or shapes it has, and says so.
- Jobs: a GPU out-of-memory failure now has its own message, which names the GPU and another process that may be holding its memory.
- Models > Train hides the link to every run while there is no run, and Settings > Trash draws no Empty the trash button while it is empty.
- CLI: `jobs list` names a job the app stopped that Resume can go on with `interrupted` (also a `--state` word); `jobs clear` help, API and docs say paused and interrupted jobs stay; the interrupted error text points to Resume.
- Jobs: a job that failed or was cancelled is named with a noun ("Model training") in Activity, so it no longer reads as running.
- A paused training still says what its progress counts (epochs, bytes, labels) after the app restarts.
- Label no longer shows "Learn from examples" for a moment on a project of boxes with versions, and the "Learn again on its own" line keeps its room while it is read, so the header does not jump.
- Label: the image file name is shown whole when there is room and keeps at least 16 characters; the position and size beside it give way first.
- Label: a failed save shows its whole reason and its button on a line of its own at every width, the selection hint gives way, and the image is outlined as not saved.
- Label: Show everything stays on screen with the sidebar open at 1280–1440 px, and it is lit while every image is shown.
- Label: beside a narrow side panel, the toast of an answer sits in a free row under the bar of the suggestions, so the slider, the count and the line that says to Mark complete stay in view.
- The reason Learn is off now names the classes that still need examples and states the real minimum, in the Learn card and in Models > Train.
- Evaluate writes every Likely share with one rounding rule: the share of images answered Likely rounded as usual, the share right and the low end rounded down, the high end rounded up.
- Fixed: Evaluate's Likely target preview counts the answers apart, like a version does, and says when the target is out of reach apart.
- Fixed: a Likely target reached only on the images that chose the level is no longer used; the version keeps its own level and Evaluate gives the count of Likely answers counted apart.
- The Versions table shares the Runs header for the measure, lets the family wrap instead of cutting it, and the metric cards say "36 images" instead of "n 36".
- `--no-wait` with no server only queues the job (it runs when `serve` starts) instead of starting it inside the command and counting it as interrupted.
- Security: the check that keeps exports, imports, New folder and archives out of the data folder of the app
  now sees through `\\?\`, `\\.\` and `\\localhost\C$` spellings, junctions and links; the rows of a labelled
  CSV are no longer read inside the data folder of the app or on a network share other than the CSV's (they
  are reported as not found), and a CSV inside the data folder is refused.
- Pause and the paused state of a training now say honestly that Resume goes on from the last complete epoch, how many epochs were kept and that the epoch under way starts again (Runs, Activity, CLI).
- A paused learning shows on Overview, Label, Data and Models > Train: the Learn button becomes Resume learning (with Start over beside it), and Overview offers Resume instead of starting a second learning.
- A type with no version at all now says so when you ask for suggestions, and the message while none is current names the newest version; the version check behind predicting is one shared helper.
- A project or template id is always above the folders and files that exist, so a lost `workspace.json` no longer makes a new project overwrite an old one.
- Project pages read the job lists of the project once as they open and share the answer among their parts, instead of two or three times.
- Label: on a narrow thumbnail of the queue the suggested class name is shown whole; the colour swatch gives way and the level icon stays.
- Data: the switch that shows the answers of the images kept to measure is named Reveal the reference answers, so it no longer looks like Show labels.
- Evaluate and Versions name the real cause when images changed role or were excluded since a version was measured, ask classification and anomaly to learn again instead of measuring again, and no longer call the only version measured on the images of now "measured on other images".
- Export and import keep which images teach and which are kept to measure for boxes, polygons and masks in every format (the manifest lists them), and the import report counts every box or shape with how many teach and how many are kept to measure.
- serve says in one line that a command of the app holds the data folder, instead of printing a traceback.
- Suggest on the new images works while no version is current: the newest version, which writes the suggestions, answers the images added after it (without becoming current), and Overview, Label, Train and the "Nothing new to learn" dialog offer it.
- Models > Train redraws its whole card (classes, measure and goal notes, empty state) when an import ends in another tab or the terminal, not only the headline.
- Models > Train offers Resume learning and Start over for a paused or interrupted training, as Overview and Label do.
- The split of a version names its unit ("58 images teach the model, 14 are checking examples"), so it no longer reads as boxes after the box count; the Likely level is explained without defining Likely with itself.
- A version imported without the files of its model says so (Versions card, the versions command and the API), is refused up front for suggest, measure and ONNX export, and the archive command lists what an import or export left out.
- Anomaly: `ano-winclip` scores an image from the whole image (and its closest Normal patches with shots), as in the paper, instead of its largest window, which ranked the images close to chance.
- Internal: the tests of the API client now state when a write mark is null, when a write counts as since a mark, and that an ended job counts as a write.
- Internal: the architecture guide names only modules that exist, lists --home among the options of every command, and describes the path check inside the data folder.
- Internal: one blank line between top-level statements in the component catalog.
- Internal: direct tests for the exclusive submit of the scheduler, the set and object support of the labels, the serve error branch and the identity match of the data folder.
- Internal: scheduler tests wait for the reported progress and phase before asserting on them.
- Internal: the curation health scan measures several images at once with a small pool of threads when no training, fit or prediction runs, and one at a time while one does; progress, saves and cancel are unchanged.
- Internal: the server start-up reads each JavaScript module once and no longer resolves every import path on disk, so the page list is built in about the time of reading the files once.
- Internal: the counts of a whole project are kept through one helper with named keys; the write mark of the API client counts writes and ended jobs only, not the load of a screen.
- Internal: wrap a long comment in the Label CSS tests.
- Internal: the unused option to count bulk-accepted labels as examples is gone; the goal count reads the same rule as learning.
- Internal: the error for a path inside the data folder is named for what it is (a path, not only an export folder), and its message covers imports, CSV files and new folders.
- Internal: tests that the Label, Data and Boxes pages tell their review filter when a learning is paused.
- Internal: remove the unused option of a job that cannot go on from the middle; imports and exports always resume.
- Internal: scheduler tests no longer race the job's first progress report.
- Internal: tests for the refused, unlabeled, repeated and unsaved shapes of the polygon and mask import report.
- Internal: one reader for the required field of a manifest, one clearing helper for the kept Likely level and anomaly goal, one named unit for job progress, a plainer stamped_records, and three docstrings that were cut short.
- Internal: page test fixtures answer the teaching counts and the Labels card rows like the app.
- Internal: the Overview test answers the label summary like the API.
- Internal: tests no longer assert on elapsed wall-clock time; they count reads and waits instead.

## 0.5.17 - 2026-12-29

- Moving every image of a task to the trash no longer loses the task: restoring brings it back with its name, jobs and job states, and the empty Data page counts the images in the trash.
- Anomaly: pausing a learning while it builds the bank or scores the Normal images keeps that work; Resume goes on with the images left (PaDiM, PatchCore, AnomalyDINO, MuSc).
- PaDiM: learning from the Normal images takes seconds per image instead of about a minute; the covariance of each position is inverted on one thread.
- The training-set export takes the images learning uses: labels accepted in a batch and images in progress stay out, and of an image of boxes only the boxes learning learns from are written; the dialog and `export --training-set` help say so.
- A training that went on after a pause or a restart keeps showing the epochs and the chart it had already done in Models > Runs, says it resumed instead of "started again", and the CLI counts its epochs on from there.
- Overview offers "Learn" as the next step as soon as every class reached its goal, next to "Keep labeling".
- The image health scan that Curation starts by itself runs beside imports instead of making them wait until it ends.
- Label: on a narrow review strip the answers take short words and the file name gives way, so the suggested class stays readable at 1024 px.
- An export of boxes, polygons or masks lists its unlabeled and in-progress images in manifest.json, so importing the export folder again keeps them unlabeled or in progress in every format instead of reading them as images with no object (YOLO) or leaving them out (COCO, CVAT, VOC, LabelMe); the import preview counts them and the export dialog says how other tools read them.
- Label, Overview and Models no longer offer to suggest on images whose suggestion was rejected (the version already answered them), and the button reads "Suggest on the new image" for one image.
- Label: the sentence of an image with no label takes two lines on a narrow strip instead of being cut.
- Clear finished processes (Activity), `jobs clear` and `DELETE /api/jobs` keep the paused jobs and what they kept, so Resume still works.
- `jobs list --state` takes the words the list prints (`waiting`, `canceled`, `paused`, ...) and lists only the paused jobs with `paused`; `runs` help says paused, canceled or failed.
- Overview: after a first learning with every image labeled, the next step says why the version had nothing to suggest on; the Progress card says "All classes" and what is short of the goal, and "Not checked yet" and "Use kept images as examples" explain themselves.
- Data: starting a learning closes the report of the last import, so it no longer moves to the corner a moment later as if it were news.
- Label: the header says how many images are kept to measure next to the labeled count, the goal line says where more examples come from when no image is left to label, and "Learn again on its own" says what it does in its tooltip.
- Learn details start with a plain sentence: how many images kept to measure the version got right, and that it made no suggestion when no image was left to label.
- Activity: the page gives the project column more width and the popover is wider, so titles stay on one line and project names are not cut.
- A project archive export keeps its folder: Activity shows it with Copy path, and a paused export resumes while another export of the project to a different folder runs.
- The Browse window says so when the name filter keeps no folder or file, instead of showing a blank list.
- The titles of the Browse window list stay over their columns when the list scrolls.
- Classes: the palette has 24 colours instead of 12, so a project of many classes repeats a colour much later.
- New command `continuous-learning families` lists the ids that `learn --family` takes, and `learn --help` points to it instead of to an HTTP route.
- Curation: the similarity map opens fitted to its points, and cluster numbers no longer cover each other.
- Data reads the tasks and the jobs of a task once when it opens; it reads them again only when a save was still on its way or came after.
- Data: the toast of a move to the trash offers Undo, and the Trash button sits at the start of the header buttons, so Import and Export no longer move when it appears.
- The first defect class of an anomaly project, named Defect when the project was made in English, takes the language of the screen at once when the language changes, without a reload.
- Label shows large images from their screen-sized copy and loads the original only when a zoom needs more detail, so moving through big images is much lighter.
- Activity tells a resumed training's kept epochs out of the epochs it really runs, also when it runs more than asked.
- The Import a folder dialog has one short help line under the path; the steps to copy a path on each system are gone, since Browse picks the folder.
- The geometry checks of polygons answer at once for labels that did not change, and check a polygon that crosses itself much faster, so Label and Data open quickly on large segmentation images.
- The goal counts the images that teach: labels accepted in a batch (Accept all Likely) no longer count toward the goal in Train, Overview and Label, and the text on learning again no longer says it replaces suggestions when there are none.
- The goal line of Label and Models > Train counts images ("fewer than 10 images to learn from"), so in a type of boxes or shapes it no longer reads against the box counts beside it.
- Data: the folded version line says how many examples (or images) the version learned from, and no longer sits in a full-width box while nothing learns.
- Label: the Mark complete button names the action while the image is in progress and reads "Complete" once it is pressed, at every width.
- Models opens on Train, not on the remembered Versions tab, while the type has no version.
- Models: a type with no version opens on Train, even when Versions was the tab last open.
- Overview: the button of a step that starts a learning uses the same sparkle icon as Learn in Data and Label.
- Detection by example with OWLv2 takes the score threshold and the NMS IoU as free number fields, like the other families by example; an older saved `auto` still reads.
- Pause now shows the same pause-bars icon and wording on Models > Train, Learn, Runs and Activity; the stop square stays on real Cancel buttons.
- The Browse window now closes when the address changes (browser Back or Forward), and a path typed in it that is refused stays in the field, with the reason, so it can be corrected.
- Resumed trainings count epochs the same on every screen: the Train panel names the epoch being run and Activity tells the epochs a resumed training kept.
- App settings > Storage: the network weights have their own section after the caches, so Caches heads only what the app can make again.
- Models > Versions says "Suggest with this version" (no "again"), since a version may never have suggested.
- Models > Versions no longer suggests clearing downloaded weights while the type has no version yet.
- Internal: the archive API test checks the export folder kept in the job.
- Internal: the learn panel test is formatted.
- Internal: Curation keeps the files found on disk while the image index of the project is unchanged, so the health counts no longer ask the disk on each visit or threshold change (a file removed outside the app is seen within a minute).
- Internal: the label summary keeps the review and box state counts of the whole project until the next label write, as it already kept the class counts.
- Internal: the queue docstrings fit the line length again.
- Internal: whether the weights of a model are downloaded is read from one kept listing of the weights folder, so the list of the model families no longer asks the disk once per variant.

## 0.5.16 - 2026-12-29

- An anomaly learning or suggestion with EfficientAD, Dinomaly or WinCLIP keeps each image's score as soon as it is made, and MuSc keeps the features of each image it read, so a restart or a pause goes on after the images already measured.
- An anomaly learning or suggestion with AnomalyDINO, PatchCore or PaDiM keeps each image's score as soon as it is made, so a restart or a cancel goes on after the images already scored, with a time left.
- Importing an archive counts a segmentation mask the image store lacks among the images missing, so the report no longer counts too few when a mask was left out as damaged.
- Curation: while the embeddings are still being made, the Leaks, Duplicates and Similar tiles say that their count is on some images only ("On 768 of 2,055 images so far"), and the counts are read again when the embeddings are done.
- Models > Runs: a canceled or failed run has Delete in its card, and a button under the list deletes all of
  them; the confirmation says what goes (working files and checkpoint, the log, the Activity row) and what
  stays. The Storage help of the process working files says that clearing them removes what Resume uses.
- A cancelled or failed learning can be deleted with everything that is its own (its Activity row, working
  files, checkpoint and log), one at a time or all at once, through the API and the new `runs` command; it is
  refused while the process waits or runs, and embeddings, thumbnails, downloaded weights and versions stay.
- Curation Duplicates, Leaks and the images kept out of a measure as nearly the same now group only images that are near-copies of each other two by two: a chain of images, each a little like the next, no longer makes one large group of different images.
- Evaluate: the images kept to measure no longer count as left to label, so "In short" offers to use them as examples when every other image is labeled.
- A folder import stopped by a restart or a cancel goes on after the images it had finished, in the same task, instead of starting again.
- In NTT matching the score threshold (0.10 to 0.90) and the NMS IoU (0.30 to 0.90) are number fields that take any value in range; left empty, the model chooses them as before. A value out of range says so.
- The job list leaves out the file names an import keeps (refused, duplicate and ignored files), and the screens ask only for the jobs they show, so they open with a much lighter answer. A single job still has the names.
- Label: when another tab answered a suggestion first, the answer now keeps that tab's label and says so, instead of "Could not undo".
- Label fits a 1024 x 768 window in every annotation type, including the review of segmentation suggestions: the picture shrinks first and the page no longer scrolls.
- Label: with a narrow side panel and nothing under the bar below the image (classification, anomaly, To label without suggestions), the bar keeps a free row under it for the toasts, so they no longer cover Mark complete, Undo or the image number; under 1100 px the reason no suggestion is Likely takes the whole width of the suggestion bar.
- The "every suggestion is answered" advice now sits in the line under the image (boxes and masks) instead of a toast, and toasts over the bar under the image show one at a time, so they no longer climb onto the image.
- Label: the button that accepts every Likely suggestion in bulk is now named after its reach ("Accept all Likely (whole task)…", job or project as the scope bar says), sits at the end of the suggestion bar instead of the strip of the selected box, and gives way to one line with the reason while nothing is Likely; the same for masks, regions and whole-image types.
- Detection by example on large images is much faster and lighter: the masks found on an image stay at a working size of 1024 px and only their boxes are scaled to the image.
- Curation Possible mislabels lists an image only when another class clearly leads the given one, and each row says why: the probabilities of both classes and in how many of its most similar images the suggested class is.
- Stopping a process is now **Pause** everywhere (Activity, Models > Runs and Train, the learn panels of Data and
  Label, `jobs pause` in the CLI): it keeps what was done, the process shows as Paused with what it kept, and Resume
  in Activity or Models > Runs goes on from there. A running process that cannot go on from the middle asks first,
  saying it would start again from the beginning. Jobs paused before this change show as Paused too.
- A paused training says in Activity the epochs it kept out of the whole training, not the batches of one epoch.
- The Browse window filters by type everywhere: image folders show their images, and "Folders only" or "All files" can be picked. The upload button and the drop veil say that the files are copied in. The README says that in Docker the window sees only the mounted folders.
- The Browse button of every path field opens one window like the Open dialog of the system: quick places (Home, Desktop, Documents, Downloads, Pictures, drives, mounted volumes), recent folders per kind of field, a path bar that can be typed or pasted into, a filter, a file type choice, a sortable list with name, time and type, and full keyboard use.
- The Overview, Data, Models and Label pages read the queued and running processes of the project and only its last 50 ended ones, not its whole history.
- A job that resumes gives its time left from its new work only, and never shows more images kept than done.
- Small wording fixes: a Curation map cluster says "mostly" only above half of its taught images, a version with too few images kept to measure is called not measured in both places of Evaluate, the bars of the images kept to measure say their count and the floor to a screen reader, the Keep to measure dialog writes "class: count", and `import images --help` no longer names an option it does not have.
- Label: with a narrow side panel the messages after an answer (and their Undo) sit just under the bar below the image, over the line of the suggestions, so Mark complete, Undo and the image number stay in view.
- An upload import goes on after the files it already stored when the app restarts or a person resumes it after a pause; the uploaded files wait in the run folder of the job.
- Internal: the CLI state word is typed as text for the full type check.
- Internal: unused export planning and worker cancel code removed, and the detection workers share one reading of their matching settings.
- Internal: the import options of each kind have their own function.
- Internal: the interval dash test checks the loaded text of the words.
- Internal: the first progress line of each phase is no longer dropped by the throttle, and the data-grid e2e test looks for the "Select all" button by its current name.
- Internal: the mask threshold line names its answered keys literally.
- Internal: the folder listing of the picker gives the time and size of each entry, lists images or any file, and `GET /api/browse/places` gives the quick places (home, Desktop, Documents, Downloads, Pictures from the real folders of each system, drives, mounted volumes, /data).

## 0.5.15 - 2026-12-29

- Settings > Storage keeps the weights of click-to-segment in Label: they count as in use, so neither "Delete unused weights" nor the clean-up after each learning deletes them.
- Label: on an anomaly project the legend of the difference map floats over the bottom corner of the image, so turning the map on no longer makes the picture smaller.
- Label: the answers to a suggestion end the strip above the image, so Accept stays at one place from image to image whatever the length of the class name.
- Label: from 1024 to 1440 px Mark complete keeps its word on the one row of the bottom bar (the fill shows its icon and value), and the polygon hint under a segmentation image keeps the room of two lines instead of three, so the picture is taller.
- Label: a large image no longer shows on a black canvas while it decodes, and a jump never shows the previous picture in the new image's frame.
- Data and the side grid of Label dash a suggestion by its level, as the Label screen does (long for Likely, even for Uncertain, dotted for Don't know), on the thumbnails and in the image viewer; the corner mark of a suggested image counts its suggestions; Show everything stays on one line.
- Data and Curation fill the pixels of a mask on the thumbnails and in the image viewer, for a label and for a suggested mask or region (in a dashed frame), instead of drawing only its box; a suggested polygon keeps its fill.
- A COCO export marks an image in progress with `"complete": false`, so importing it again keeps it in progress, and the export counts images in progress apart from the labeled ones.
- An export to a folder whose path is too long, or whose name ends with a dot or a space, is refused before it starts with a message that says so; a failed write names the export folder, not the data folder; the command line refuses an empty path instead of using the current folder.
- Activity shows the state of a finished job as the same badge as Models > Runs (an icon and a word in the tone of the state).
- Activity names the versions a comparison weighs ("m2 compared with m1") and says when the app started a job by itself to show a page (the comparison of Versions, the first image check of Curation).
- Curation tiles: a check waiting for the embeddings says what it finds (the embeddings card says once how to make them), its tile is drawn as not run yet, the icon takes the colour of a warning only when the check found something, and the check shown first is one with results.
- Activity, errors and hints call background work a process (processo), so job only means a part of a task to label.
- Activity lists the running and waiting jobs first, then the ended ones by the time they ended, newest first; a cancelled or failed row says how long it ran; the embedding a learning or a suggestion reads first is in the row of that action, which gives the whole time; a running row shows a "Running · 16%" badge and Cancel as a regular small button.
- The anomaly beginner path says the same thing everywhere: the CLI names the masks kept with the imported images, a learn refused for lack of Normal images also gives the number the suggestions need, and Data asks for defect images to measure an anomaly model.
- Anomaly: the images kept to measure now help set the Likely levels, so a project imported from a folder with its classes gets Likely Normal and Likely abnormal answers instead of every suggestion Uncertain.
- Evaluate of an anomaly version draws the ROC curve of the images kept to measure, with the current threshold and the one being tried marked on it.
- "Suggest again with this version" and `suggest` now work for an anomaly version: it scores the images added after it against its own bank, threshold and levels and writes their suggestions and score maps, with no new version.
- `continuous-learning import labeled|csv|boxes|shapes` takes `--on-conflict keep|replace`, as the import screen offers: with replace, an image that already has a different label takes the imported one, and the result line counts the images that did.
- `continuous-learning learn` names the classes its version left out for having too few examples (with how many each has), as a line after the result.
- The map, the health check, the label check and the text search go on after a restart and can be resumed after a cancel.
- The dialog that asks to download a model says what its weights are and where they come from in plain words.
- The preview of a CSV import counts apart the rows whose file is not an image, as the import refuses them, and reads a large CSV much faster.
- Curation: the map says how many images of the scope are on it and offers to embed the rest; a scope with no embedded image shows an empty state with that action and its checks read as not run instead of 0.
- Data answers the suggestions of selected images for polygons and masks too, and answers every suggestion of an image, however many it has.
- Data: in a boxes project, Suggestions to review has "Answer suggestions…" in the selection bar, which accepts or rejects every suggested box of the selected images after one question, with Undo.
- After an import, Data keeps the progress card until the counts, chips and the Learn button are read again, so no wrong numbers or reasons show for a moment.
- Data shows a neutral placeholder on each thumbnail until its picture loads, and asks once more for a thumbnail that failed.
- The Data page shows an import that another tab or the command line started or finished, with its tasks and counts, without a reload.
- Switching segments in Data no longer shows "N of 0 labeled", thumbnails show no alt text while they load, and the import report does not move the tabs while the pointer is in use.
- A fine-tuning that goes on from its last epoch after a restart or a resume says in Activity how much of its training was already done.
- Evaluate: when a version has no numbers for lack of images kept to measure, the In short step now says how many more of each class are missing, and the Help loop lines no longer have two colons.
- Evaluate: while the measure of a version has too few images, the threshold, By group and Likely level sections each wait in one line instead of repeating the warning, and the anomaly warning says "defect images" as the rest of the app; on the Likely chart, "Now" on the target level gets one name and no name crosses the 100% line.
- Evaluate of a segmentation project with nothing kept to measure names its import "Import images with polygons or masks", as the dialog it opens.
- Evaluate opens with a plain verdict of the version shown, a caution when the result is perfect, and the next step, for every annotation type.
- An export folder with a name longer than 255 characters is refused with a clear message on every system.
- Export of polygons and masks: an output the chosen format cannot write is off with the reason instead of changing the format, and the folder error waits until the field is edited or the export is tried.
- Export: the check box to also export the images kept to measure now sits right under the scope that leaves them out.
- Jobs: an export (project archive, dataset, answers, training set, model) or a project archive import that the app stopped goes on at the next start, and one a person cancelled can be resumed; it is written again from the start, and an archive import keeps the images it had already stored.
- A learning that stops after it learned its examples (the bank of an anomaly family, the fit of a family by examples) goes on from the next phase instead of learning them again.
- Notes, flag notes, class and project descriptions, labeling instructions and version notes refuse control, text-direction and invisible characters, as names already did; such characters are dropped from the names of uploaded images.
- Label (boxes, polygons, masks): the geometry warning sits in a strip beside the state of the image instead of covering the top of the picture.
- Evaluate: when each import batch (or tag) holds one class and each class one group, "By group" says so in one line instead of a table that repeats the measure per class.
- The CVAT export help no longer says images still to label come back; a COCO import now tells how many images next to the file the file does not list (they are not imported); the To label tab of boxes and shapes says it also holds the images in progress.
- Box import preview: when the number of examples per class leaves nothing to measure, only that sentence is shown, not the margin and short-class notes that contradicted the total.
- A job that starts a model says it is loading the model instead of showing 0 of 0 until the first step.
- A cancelled or interrupted learning, prediction or measure keeps what it had done and can be resumed from where it stopped: Resume in Activity, `continuous-learning jobs resume JOB`, or `POST /api/jobs/{id}/resume`.
- The commands that answer without the models (help, stop) no longer load NumPy.
- The module doc of the kept phase fits the line length.
- The Data header counts the images kept to measure first and the labeling progress of the others, so the numbers add up; Evaluate "In short" says how many images kept to measure were left out as near-copies of examples, and its caution about a perfect result points to Curation, Leaks.
- The class list of Label says that the keys stop at the ninth class and the others are found by typing; the third step of a new version is called "Training options" so it no longer shares a word with the size.
- Label: the geometry filter is kept in the address, so a reload, Back or a shared link opens it on the same image; an address with only an image opens that image among every image.
- Label: Fix of a geometry issue zooms on the object, and the arrow to the next issue follows it on a zoomed image.
- Label: the Info tab no longer says there are no boxes while the label is still being read, and a segmentation image with a geometry warning keeps the name, the shape options and the warning on two lines instead of three.
- Label shows "Loading the image" over the canvas until a picture is there (nothing can be drawn meanwhile); the fill control reads "Fill 0%", not a bare number beside the zoom buttons; the folder import dialog says "Reading the folder" while the server answers.
- Label reads less on each next image: the suggestion of an image read ahead is not read again when it opens, the project tags are read only when the tag box takes the focus, the open notes of the job only when the job changes or the Notes tab opens, and the next originals are preloaded at a low priority.
- Label: while the label of an image is still being read, the strip above it no longer says "No boxes".
- Label: the image name and the state of the image share one row above the picture (and the geometry warning joins it when there is room), so the picture is taller on smaller screens.
- The Label empty state and header offer “Suggest on the new images” when the current version has not suggested on them, and the texts that point to suggesting name the real route.
- Label: after "Keep both changes", Undo takes back only what this tab did; the other tab's change stays.
- The import of a labeled dataset says in plain words which images teach and which are kept to measure, asks what to do with an image that already has a class only when the project has images, and scrolls as one page instead of three nested lists.
- The "Nothing new to learn" dialog keeps its three buttons on one row at tablet widths.
- Train no longer says that learning again replaces the suggestions when the newest version is current: they stay from it until the new version is made current.
- Learning from examples with a size the network does not offer, or with parameters (only an anomaly family has them), is refused with a clear message instead of an unexpected error.
- The images API names the import batch of an image (`group`) by its folder, never by its full path; the goal line says a class has fewer than N examples to learn from, so it no longer reads against the images kept to measure.
- A running learning has one name, the one Activity gives it, with the step it reports, on Data, Label, Overview and Models: the learn panel reads "Learning by examples · Reading the training examples" with the count and the time left, so a new step's count never reads as the learning starting again; Overview gives the same line; the steps of a learning by examples stay on reading while it reads its examples; on Label a running learning is one line; while a learning runs, the note before any suggestion says they come when it ends instead of asking to learn first.
- A single wrong answer among the examples (such as one mislabeled example) no longer removes the Likely level: the thresholds are checked in two sequences, the second starting where one wrong answer can pass, with the same promised precision. Likely now needs at least 30 right answers instead of 25.
- Models: a learning that goes on after a restart keeps the time its first attempt started in Runs, and a learning by example of boxes counts the examples whose regions it had already found as done.
- A learning from examples, the embedding it waits for and the prediction of a version of examples now go on after a restart or a **Resume**, from the step where they stopped.
- Settings: the disabled "Several classes per image" check box now says right under it that the choice is fixed once the project has labels or versions.
- Overview: the next step says when a learning is running (with a link to its progress) and, while labeling goes on with a current version, offers to suggest on the images that version has not seen.
- Overview: on a wide screen the Progress bars grow with the card, the notes and the Labels counts reach the right edge, and the Labeled bar spans its card.
- The prediction of a version builds the way it is made again once for every kind of version.
- The sidebar, the breadcrumb and the title follow the address at once when another project opens: while it is read they no longer show the project before.
- Jobs: an export (project archive, dataset, answers, training set, model), a project archive import or a folder import still waiting in the queue when the app stops waits again at the next start instead of failing as interrupted.
- The note about no images kept to measure says that learning still works and the model is not measured.
- The "Rename several classes" dialog keeps Rename off until a name changes, lists only the classes that change, opens at line 1 and no longer scrolls the list inside the dialog.
- Rename several classes: a swap or any permutation of names is saved, in one request.
- Settings: Rename several classes at once, pasting a list of names in the order of the classes, with a preview before saving.
- The images a worker kept between attempts as one file each are kept only for the same inputs, under the stamp the kept lines and the training checkpoint now share; the embedding counts the images already embedded as done and kept, so its count is of the whole project.
- Data > Images "To review": the "Show everything" control is a real button in a fixed place, the kept-to-measure bar no longer repeats while reviewing, and the level chips share one border.
- A picture larger than the screen gets its screen-sized view at import, so its first open in the lightbox no longer waits about a second, and the outlines of a grid page read their label files side by side.
- App settings: installed components use the whole row at tablet width, and downloaded weights are named like the Models page, with the versions that need them under the name and the revision in Details.
- Label: Shift+A accepts every suggested box, mask or region the slider shows on the image, Likely or Uncertain (it asks first and Ctrl+Z takes it back), so a version with no Likely suggestion no longer needs one key per box.
- Curation checks that are running show their progress (done of total) on the card instead of a bare word; Data uses one wording for "Select all"; the four model sizes sit in a 2 x 2 or 4 x 1 grid and a number stays with its "M"; Evaluate points to the kept images, not an empty queue, when every image is labeled.
- An EfficientAD or Dinomaly training stopped by a restart or a cancel goes on from its last saved step when the job is resumed, instead of training again from the first step.
- Settings opens faster on a project with thousands of images: the storage page no longer lists every thumbnail to count the files, and the counts stay right after an import, a clear or a delete.
- Learn again with nothing new, the Learn hint of Label and Models > Train and the export of results now offer to suggest on the images added after the current version, as Overview does.
- Box suggestions look the same on every screen: a dashed outline in the class colour, and in the Data grid the suggestion level joins the box count chip.
- The suggestion count on a thumbnail shows every suggestion of the image, not only the outlines drawn (at most 100).
- Label: with a narrow side panel (about 1024 px), the messages with Undo sit over the bar under the image, on one row, instead of over the class list.
- Trash: the note about a running process shows only when the trash has projects, names what runs, links to Activity and no longer repeats itself.
- Label: when another tab saved the boxes or shapes of an image first, the dialog says what each tab changed (for example "removed 1 box of car") and offers to keep both changes; a tab that comes back draws what another tab saved on the image on screen.
- A path on a network share that does not answer is refused within two seconds with its own message, instead of blocking the request.
- Accepting the Likely suggestions where there are none answers at once instead of starting a process that accepts nothing.
- An image damaged on the disk is left out of a project archive and reported as damaged, so the archive can still be imported.
- The Versions tab names a version once (the opened card no longer repeats its run) and explains the Likely level where it first appears.
- Activity names making a version current as "m1 made current", the Export menu names the three parts, the split warnings start closed and Storage says that clearing caches is safe.
- Importing a YOLO folder with no names file now proposes its numbered classes in numeric order, and says where the names file is looked for.
- The YOLO import message names where to rename the numbered classes (project Settings, Classes, Rename several).
- Internal: the make-current flow test expects the request of the suggest toast.
- Internal: det-owl keeps the stamp of its inputs, and the bench contexts take the count of kept images.
- Internal: wrap a test line so the lint passes.

## 0.5.14 - 2026-12-28

- The error for a missing project points to the Trash, and the one for a missing annotation type says where to add it.
- A learn job that was suggesting labels when the app was restarted now resumes from the images it had already done, for the detection by-example families. Activity and the run say how many were kept.
- Each project remembers its own folders in Import a folder, Import a labeled dataset and the import of boxes and shapes; a new project starts with an empty field.
- A project archive that lists a file an export never writes (another kind of file, or one in another folder) is refused before anything is imported.
- The role of an image (taught, kept to measure, in progress, unlabeled) is decided by one rule that Data, Curation and the reports share, and the images list filters by it with the same names Curation uses (`role=taught|measure|in_progress|unlabeled`).
- The Activity panel lists cancelled jobs among the recently ended ones, and a job that ended no longer keeps the note that it started again after a restart.
- The thumbnails of Curation (its gallery and the grid under the map) draw the boxes and shapes of the images and the dashed suggestions, as in Images; the gallery has the same **Show labels** switch.
- The image viewer of Data draws the boxes and shapes a model suggested (dashed, never filled), as the grid does, while **Show labels** is on.
- Curation shows an image with boxes or shapes that is not marked complete as In progress on the map, in its legend, in the selection summary and in the gallery chips, as in the groups.
- Curation: in a group of copies, a click on a thumbnail chooses the image that stays (the app suggests one), and "Move the others to the trash" removes the other copies from the project, with an Undo; groups of similar images no longer mark an image that stays.
- The list of three sizes after a click-to-segment click no longer repeats the key hint, so it is smaller and leaves the mask uncovered more often.
- Curation: a check with no count shows a dash and says what gives it, instead of "Not run"; the health checks run by themselves on images never measured; Possible mislabels has no chip on a type it cannot check.
- Curation groups call an image with boxes or shapes that nobody marked complete "In progress", not "No label", and suggest keeping it before an image with no label.
- In Portuguese the default defect class of an anomaly project shows as Defeito on Label, Data and Settings too, as it does in the project lists.
- The image viewer of Data reads each image again as it shows it, so a label saved in another tab since the page opened is told and drawn (no more old suggestion over a labelled image), and its tile in the grid follows.
- The Duration of a version learned from examples counts the embedding that came before it, not only the learning.
- Label forgets a kept task or job that no longer exists, so it stops asking for it at every opening.
- The delete dialog of a version counts the suggestions it removes without the images kept to measure, as the card of the version does.
- Ctrl+Z removes the last click-to-segment point while points are being placed, as Backspace does.
- The toasts of flagging an image and of removing the flag end with a period.
- Models reads the family catalogue once when it opens, not twice.
- The size of the DINOv2 fine-tuning family is labelled ViT-B/14, so the name no longer repeats DINOv2.
- The progress of a training in the terminal names its epoch, for example `epoch 2 of 60`, as the Models screen does.
- `versions --current N` on the version that is already current queues no job and says it is already current.
- The `learn` command of boxes and shapes with no `--family` trains with the same family the Train screen picks when the recommended one is not installed, instead of failing.
- Activity: Clear finished jobs is disabled while the list is empty.
- Activity: "Clear finished jobs" moves to the top of the page; the filters and the project share one row.
- The `--format` of `import boxes` and of `export` is checked by the command line, as the one of `import shapes` already was: a wrong value is a usage error that lists the formats.
- The `import` command also counts the images that kept a different label and the files listed twice, skipped or not found.
- Command line: `jobs list` and `jobs clear` refuse an unknown project, `--type` names the types of the project when it lacks one, and an import writes why boxes or shapes were refused.
- `export --model` ends by naming the ONNX files, their folder and whether the exported file was checked against the version.
- The `learn` and `suggest` commands no longer write "done" when their embedding step ends; only the end of the whole action says done.
- `versions --current`, `measure --model` and `export --model` refuse a version number below 1 by naming the option, like `--epochs`.
- Comparing two versions that gave the same answer to every image says they learned the same thing, instead of asking for more images.
- Keeping many images to measure, or teaching with them, in Curation now goes in pieces and the dialog says how many images are done.
- Curation counts an image whose boxes or shapes are marked complete as taught (in the selection line and Colour by role) and names the classes of its objects.
- Curation: the name of each check stands out on its tile.
- Boxes and shapes: Train, the CLI and the server now start on the same family, the first that can train as installed (the one recommended on the device, else by group, never one that needs an extra that is missing).
- The project list, its tiles and the class list of the overview show the first defect class of an anomaly project in the language of the screen (Defeito in Portuguese).
- Data: a Curation selection opened in Images is named "Curation selection" whatever its size, not "images from a link".
- Label of detection and segmentation says "Learn again" once a version exists, as Models > Train does.
- `learn --epochs` with no `--family` on a type whose default family does not train says to name a fine-tuning family, instead of naming the type as a family.
- Models > Versions: the Macro-F1 column head shows its explanation again, and the Macro-F1 glosses and chart titles start with a capital in both languages.
- The embed job stores the similarity map layout and its clusters when it ends, so the first time the map is opened it no longer clusters inside the request.
- Overview says how many images are kept to measure when the goal is short and no image is left to label, and offers to use them as examples instead of only importing.
- Label: Accept the Likely leaves out the images whose suggestion was marked wrong in the sample; they stay to review one by one.
- Importing a project archive whose name has an invisible character no longer fails: the project takes the name without it, and the import result says it was renamed.
- Project archives leave out the stored layouts of the similarity map, which the app makes again.
- Importing boxes, an image name with a drive inside it (`sub/D:a.jpg`) is looked for only by its file name in the chosen folders.
- Label of boxes and shapes: Show everything is no longer shown pressed while Geometry issues lists the images, and the Compare toggle names its key W.
- Label: in Check labels the bar says "Flag for review" like the Info tab, and both buttons show the Shift + M shortcut.
- Shortcuts: g then s opens the Settings of the open project, like the other g shortcuts.
- The message for a tag, view or region name with a hidden character no longer mentions dots, which only apply to project, class and task names.
- The import report counts "Masks found" and says they label no image (Segmentation reads them in Classes of the masks, Anomaly shows them as the defect region), instead of calling them segmentation masks in every project.
- The Learn button of Label and Data and the next step of Overview count an image of several classes once ("Learn from 30 examples" for 30 labeled images, not the sum of the classes).
- The legend of the similarity map lists the classes in their order, then the images kept to measure, then those with none.
- The outlines drawn on the thumbnails of Data have a light halo, so they show on a dark or a busy picture in every thumbnail size.
- Curation: changing a region's images or putting a deleted region back keeps only images of the project, and a region's layout must be one the map made.
- Label: in the Boxes and Shapes tabs, the Reject button of the selected suggestion no longer covers its level.
- The toggle of the Data toolbar and the check of the image viewer have one name, Show labels (Mostrar rótulos).
- The Data and Curation grids read the images shown again when the tab becomes visible, and the Curation viewer reads each image again, so a label saved in another tab shows without a reload.
- Label: the tag of a suggested box or mask that touches the top of the image sits inside it instead of being cut off.
- Label: messages over the side panel stay above the "Go to the next image" checkbox and "None of these" instead of covering them.
- A file read while it is being replaced on Windows is read again instead of being called damaged.
- The "Select all shown" button on Data > Images turns into "Clear selection" in the same place once every shown image is selected.
- The `--open` option of `serve` opens the browser only once the server is listening, however long the start takes.
- On a phone the Overview tasks keep Show images and Label, and a task or job count reads "200 images" where the column heads are hidden.
- Data: a saved filter also keeps Flagged, Open notes, Checked and Not checked.
- Runs counts suggestions in boxes or masks with the unit; the Precision card footer reads like the other metric cards; the research-only note is not repeated.
- Internal: the clusters of the Curation map are found in about half the time at 10,000 images, with the same result.
- Internal: the map job keeps the clusters it already made for the same images and clustering instead of clustering again.
- Internal: the ids of one API call have their own limit name in the JS, apart from the ids of an address; docstrings name the limits the code uses.
- Internal: a CSV text cell that starts with a tab or a carriage return is written as text, like one that starts with a formula sign.
- Internal: the Data page reads the jobs of a task once while it opens; the scope bar and the Tasks panel share that read.
- Internal: an image name with a drive in a later part is matched by the same file name on Linux and Windows.
- Internal: a test assert is formatted on one line.
- Internal: changing or deleting a region by the id of the kept Images selection answers 404, as the list does not hold it.
- Internal: the types of a project are read even when an answer lists a type with no classes.
- Internal: the two JS readers of a selection have names that say what they read (readSelectedImages, readSelectionSummary).
- Internal: the browser tests follow the Select all button that becomes Clear and the Curation check that runs by itself.

## 0.5.13 - 2026-12-28

- Export folder fields show one example path, the one of the system the browser runs on, so it fits a phone.
- The test of the map shortcuts in the docs is skipped, not failed, on a machine without Node.
- Label: in Portuguese at 1920 px the queue toolbar keeps Check labels on its one row.
- Label: from 1280 px, the confidence levels and "Accept the Likely..." wrap together, so the button never sits alone on a second row.
- Label reads the jobs of a task once when it opens on the job chosen last.
- The similarity map of a project whose map was not made yet opens at once after the app restarts: the instant layout and its clusters are kept with the project and made again only when the embedded images or the clustering change.
- Shorter example in the export folder fields, so it fits; Portuguese: "Transforme uma região em tag" in Curation.
- Curation: after the embeddings are cleared, Possible mislabels and Diverse picks say they need the embeddings again instead of "not enough labels" and "nothing to pick".
- Models > Train: in the side card of a fine-tuning, what learning again changes now comes after the class chips of the count.
- Data > Images: the search row fits on one line at 1280 px in Portuguese; the search menu is as wide as the choice it shows.
- An image name on a drive (`D:a.jpg`) in a COCO, CVAT XML, Pascal VOC or LabelMe file is matched only by its file name, so an import never reads an image outside the chosen folder.
- CLI: `jobs list` names the project a finished archive import made instead of "-".
- Tags, saved filter names and curation region names refuse control, text-direction and invisible characters, like project and class names, and a name written with a combining accent is the same name.
- The Activity page has Clear finished jobs, which takes the done, failed and canceled jobs of the chosen project out of the history.
- Settings > Trash no longer shows Empty the trash when it holds one project, where it repeated Delete for good.
- A wrong option of a command now shows the usage of that command, `projects delete --json` prints the id, and `--job-size` with a bad value gives the same message as the other numbers.
- Curation: Role, Send to review, Exclude, Restore, the selection summary and Save as region work on selections of more than 10,000 images, and "Select all" on a check tile selects every image it holds.
- The Updated column of the Projects list keeps each date on one line down to 1024 px wide.
- App settings > Templates: with no template, the empty line reads like the other empty lines of App settings.
- The message for a path that is not a full path also gives an example of a file, for the .zip, CSV and box files typed in Import.
- Data > Tasks: a task kept only to measure keeps its ⋯ menu in line with the other rows and says its count at the size of the others.
- Curation: after the embeddings of a project are cleared, the map offers Embed the images again instead of saying it needs at least 20 images.
- `versions`, `suggest`, `learn` and `notes list` use the only annotation type of the project when `--type` is not given, as `export` and `measure` do. On a project with several types they keep classification, or ask for `--type` when it has none; before, they said the project did not have the classification type.
- Models > Runs: the table fits its frame at every width; the family name ends in an ellipsis instead of pushing the Started column out of view.
- App settings: the breadcrumb and the browser tab title name the tab open (Shortcuts, Templates, Components, Storage, Trash), also after a click on another tab.
- The annotation type switcher of the top bar follows a change of language on Data and Label.
- The CLI says when a small project runs more epochs than asked, as the Models screen does.
- The CLI learn of a multi-label project ends with its micro-F1, as versions does.
- Two count texts take the singular for one image ("1 of 1 image").
- Curation: Open in Images works for a selection of any size (a long selection opens as a saved region).
- Curation: Open in Images of a long selection no longer adds a region to the Regions panel, and the chip in Images names the region or says "Curation selection".
- Curation: Create tag on a selection speaks of the selected images, and Enter confirms the tag, rename and region name fields.
- Data reads the jobs of the task once while it opens, and again only when the task's images or jobs changed.
- Models: a fine-tuning of boxes or shapes shows its epochs, loss and curves instead of the step list of a learning by example, and names its own measure (mAP50, mIoU or mask AP50) before the first epoch.
- Import previews leave out counts of zero and take the singular for one image, box, mask or row, in English and Portuguese.
- The Learn button on Label shows Loading until the versions are known, instead of a label that may be wrong.
- Models > Versions: a version with no Likely level no longer says it uses its own Likely level.
- The toast at the end of an export gives its message the whole width, with Copy path under it.
- Label: taking back the answer to a suggested box or shape closes its message with Undo; every Undo message stays 6 seconds.
- The Learn button of Label shows no help while it says Loading.
- `trash purge <id> --json` prints the deleted copy instead of `null`.
- Label: the Undo of an answer message takes back only that answer, while it is still the last change; Ctrl+Z or U closes the message.
- Models > Train: the short start counts the boxes the run trains on, as its button does; in English the box and object counts say "1 image".
- Internal: one fine-tuning submit and one stale-read fake for the tests.
- Internal: one copy of the fake environment and job context of the environment tests.
- Internal: one reader of the interface texts for the rule tests.
- Internal: one copy of the pixel grid and disc helpers of the shape tests.
- Internal: one copy of the project fixture and label helper of the curation API tests.
- Internal: one copy of the project, folder and mask helpers of the image API tests.
- Internal: one copy of the project and image fixtures of the label API tests.
- Internal: one copy of the shared helpers of the worker tests.
- Internal: one copy of the task test helpers and fixtures.
- Internal: one copy of the scheduler test fixture.
- Internal: the learning tests take their shared project and helpers from one conftest.
- Internal: the measure and mask-matching test helpers live in the conftest of their folder.
- Internal: the weights and resume test helpers live in the conftest of their folder.
- Internal: the model API and export tests take their shared helpers from the conftest of their folder.
- Internal: one copy of the project and image fixtures of the web API tests.
- Internal: one copy of the workspace and projects fixtures of the tests.
- Internal: the help of the ID of `trash restore` and `trash purge` is written once and names the two columns of `trash list`; the command line section of ARCHITECTURE.md says which type a command uses without `--type`.
- Internal: `POST .../curation/selection` by cluster or regions gives every id of the selection (no 10,000 cap, no `complete` flag).
- Internal: every interface module names its own path in its `@module` tag, checked by a rule.
- Internal: a test line over the line length is wrapped.
- Internal: the Label progress line drops the class legend no screen drew, with its styles and texts.
- Internal: the tool rail of Label drops the captions it never showed, the Classify tool it never listed, and their texts.
- Internal: the test of two learnings asked at once waits long enough for the first hardware probe.

## 0.5.12 - 2026-12-27

- Label: in Suggestions to review, None of these, a class picked with several classes per image, and a class picked over a Don't know suggestion now say so with Undo, like Accept and Correct.
- Segmentation in Label: the brush and the eraser work over the suggestions shown (a press there no longer selects the suggestion), and an eraser stroke that erases nothing says why: suggestions are fixed with Correct, or no mask was under the stroke.
- Labels: a start without the saved label index reads the label files several at a time, much faster on a large project.
- Ctrl+Z on Label goes back answer by answer on the same image: an answer to a suggestion is taken back even after the later changes of that image were undone.
- The goal line of Label and Models > Train names the classes under the goal (the first three, then how many more) and links to Overview, where the goal is set.
- The Curation selection line names only the parts above zero, each with its own plural, and the classes only when a taught image is selected.
- The map colored by Copies names the images without a copy "No copies", not "No class".
- Settings: the Trash page shows its list without waiting for the storage report, which counts every cache.
- Map options no longer repeat under the clustering help that HDBSCAN and Ward need Install UMAP layout; their options already say it.
- The terminal names a step alone until it counted something, instead of "0 of N".
- The import of a project archive refuses a file name that ends with a dot or a space, and checks the image index, the image trash and the model cards whatever the case of their names.
- Data: a fast scroll of a large grid no longer leaves tiles blank or slow to show; the thumbnails are asked for once the scroll stops.
- CSV exports write a class name, tag or file name that starts with =, +, - or @ with a leading ' so a spreadsheet shows it as text; the CSV import removes that mark again.
- The progress of `archive export` and of the Activity panel names the step of an export, as it does for an import.
- The command line import now says how many boxes or shapes it refused (a polygon in a box import, a box in a shape import).
- The command line box import can read YOLO-seg polygons as boxes (--polygons-as-boxes), as the import dialog can.
- In Data, the selection bar no longer offers Use as examples when no image of the project is kept to measure.
- Evaluate: when no image kept to measure gets a Likely answer, the sentence reads like the other Likely sentences, without a repeated Don't know count in brackets.
- Evaluate: the table of the images kept to measure is as wide as the rest of the page.
- A fine-tuned class version made while no version is current writes its suggestions, as every other family does, so Label shows the suggestions of the version it names.
- Compare by group says a group changed when the difference of the two versions is clearly away from zero, as it is judged; Evaluate by group no longer compares a group of every measured image with a rest.
- Label Info lists every class of an image that can have several, and says None of these instead of not labeled yet.
- Label: while the list is read again (a segment, Back, a reload) the position says Loading until its image opens, never "No image in this list" for an instant
- The report of an import of class folders now names the files it left out because they are not images.
- Importing class folders laid out under train, val and test no longer takes those split folders as the classes: the class folders under them are suggested.
- Curation: while the map job runs, Map options show the clustering asked for and say the map is being updated; an open panel follows the new map.
- Export to ONNX is not offered for a version of several classes per image, whose export failed; asking for it says why.
- Suggest on a current version of a project with several classes per image gives the new images a set of classes instead of failing.
- An image labeled "None of these" over a suggestion leaves Suggestions to review and counts as labeled.
- Overview: the Labels card is as wide as the other cards; its list keeps a readable width.
- The import of a project archive refuses a file name that is a Windows device name (CON, NUL, COM1 and the like, with or without an extension).
- `archive export` takes the folder as optional (the current folder by default) and refuses a `.zip` name with a clear message.
- Label: None of these in Suggestions to review says "Labeled with none of the classes." instead of "Corrected to None of these."
- The card of a cancelled or failed run no longer shows an empty measure tile.
- Click-to-segment answers a click quickly while the next image is prepared: the decoder and the encoder share the threads of the processor instead of each taking all of them.
- Label: in the sample of Accept the likely, Mark the others as right turns off once every card is marked.
- App settings, Storage: when one project holds the whole embeddings cache, its line no longer repeats the total and Clear all.
- The ML extras accept torch 2.16.
- `versions` writes the Created date as the local date and minute, like `jobs list` and `trash list`.
- Internal: one copy of the project helpers of the versions API tests.
- Internal: one copy of the anomaly parts helpers of the web API tests.
- Internal: the docstrings of the answers to class suggestions say they also take masks, and that a correction naming the suggested class is an accept.
- Internal: the archive package text no longer says the reader comes later.
- Internal: the tests of a fine-tuned version expect its suggestions in the live loop, the images kept to measure included, as for every other training.
- Internal: the Label screens read the labels summary once per refresh, and an Undo no longer reads the counts twice.
- Internal: the consent test of learn expects the consent only when torch and timm are both installed.
- Internal: the first read of the labels for an export or a training set opens the label files on 8 threads.
- Internal: a folder import no longer walks into a symbolic link or a junction to another folder, so a junction that points back to its own folder is not followed until the path is too long.
- Internal: the SegGPT worker test reads the support folder name from the shared region module.

## 0.5.11 - 2026-12-27

- Evaluate: the tiles of masks, anomaly and classification draw the interval bar the tiles of boxes draw.
- Data > Curation: the Regions panel takes the name of the new language when the language changes.
- Evaluate: the Likely level card draws no empty chart when no level answers enough images Likely.
- Several classes per image: the version card counts Likely and Uncertain as Label shows them after rejected classes and a rejected "None of these", and counts those rejections.
- Label on a phone: in a classification or anomaly project the panel under the image (Classes, Info, Notes and Go to the next image) can be reached again; it no longer stays under the image or the class buttons.
- Several classes per image: Label > Info shows the suggested set or "None of these" (no "Second option"), lists a rejected "None of these" with Forget and in the history, and the next suggestion says "You rejected “None of these” before."
- Label: the bottom bar of a detection or segmentation project keeps one row at a 1280 px window; Complete no longer drops onto a second row.
- Several classes per image: the saved label index is read again where an older version counted a rejected "None of these" as a rejection of a class, so the image list and filters follow the new rule.
- Several classes per image: after a person rejects a suggested "None of these", the next learning no longer suggests "None of these" again for that image; it offers its best class, at most Uncertain.
- Data > Curation: the map legend draws the images kept to measure as a ring, as the map does, and names them also when the map is coloured by task or copies.
- Data > Curation: the cluster buttons make one even list, each as wide as the column with its text starting at the left.
- Data > Curation: the role under each picture of a group (Taught, Kept to measure) is no longer cut in Portuguese.
- Several classes per image: "None of these" accepted from a suggestion, or chosen over one, now counts in the round review as accepted (or corrected when the suggestion named classes).
- The image grid stops reading the thumbnails of the rows a fast scroll has already passed, so the thumbnails on screen show sooner.
- Evaluate: the page of a type with no version yet shows the bar chart of the Evaluate section instead of the layers icon.
- Models > Versions: the measure column head starts in upper case (Macro-F1, Micro-F1) and the details of a version no longer repeat its Created date.
- Deleting a task or a job no longer lists its image count a second time under the text that already says it.
- Several classes per image: rejecting a suggested "None of these" no longer rejects the most probable class; the next learning can still offer it, and Info lists no rejection to forget.
- Evaluate: the class names over the columns of the confusion matrix stand upright, so ten classes of long names fit without a sideways scroll; on a phone the class of each row stays in view while the matrix scrolls.
- The field of a flag is its reason, apart from the notes that stay open until resolved.
- The plan of a task of one image reads "One job with the image".
- Models > Train: Choose another network lines up with the sentence above it.
- The command-line help names the value of each option in one short word (`--type TYPE`, `--task-name NAME`, `--job-size N`) instead of TYPES or TASK_NAME.
- Label and Data: no Job select when the task in view has a single job (both choices showed the same images).
- Evaluate: the tiles of boxes and masks say their 95% interval as the other tiles do, without writing the value twice.
- The command line exports polygons and masks as mask PNG per class, and `--output` chooses separate objects or the class of each pixel for the export of a project too.
- Accepting a "None of these" suggestion in a project with several classes per image now labels the image "none of these" instead of giving it the most probable class.
- Settings: the Labeled cell of Annotation types reads "70 of 70 (100%)" on one line, as in the Projects list; the whole sentence is its tooltip.
- Evaluate: the numbers of the confusion matrix line up at the end of their cells, under their class names.
- Detection and segmentation fine-tune versions keep their epochs: Versions shows their loss and checking-score charts and the best checking score in the measure of the type.
- Settings > Classes of a multi-label classification project no longer advise a "normal" or "other" class: an image can have none of the classes.
- In a project with several classes per image, classes chosen with a key or a click over a suggestion now count in the round review as corrected (or accepted when they are the suggested set).
- Fix: a malformed id (such as `x/y`) in any command line option that names a project now gets the usual "does not exist" answer.
- Evaluate and Models: every type says "Version mN, measured on N images kept to measure", the precision-recall table opens with the same button as the other charts, a compare sentence says "from a to b", the class note of Compare is inset, and a lone image AUROC is a tile
- Evaluate and Models: the 95% interval of a tile never breaks at its dash on a phone
- Label: the Note button sits on the line of the file name
- Label on a phone: the pinned image of classes ends above the docked classes, so undo, redo and remove are never under them
- The Projects list fits a 1024 px window: below 1400 px the Updated date wraps instead of pushing the row menu out of view.
- The command line answers "This project does not exist" for any malformed project, trash or job id (for example one with a slash), and `trash list` and `jobs list` show times as local date and minute (`--json` keeps ISO).
- The Projects list marks a multi-label project in its type tag, as the command line does, and the Overview of a project with no classes says so once.
- Importing back a YOLO-seg, masks or class masks export of this app no longer fails to tell its format: the export's manifest.json is not taken for a LabelMe file.
- `continuous-learning import shapes` finds the format of the source from the path, as `import boxes` does; `--format` is only needed when the folder shows more than one.
- The sentence that explains a task (under the task field when moving images, and in Tasks) calls it a group of images, not a batch added together.
- Internal: the metric tiles are defined once, in projects.css; models.css no longer redefines them.
- Internal: a test pins the per-class recall of instance masks as its own number next to the AP50 of the COCO API.
- Internal: the ml core, embeddings and search tests share one copy of their fakes and helpers, in their conftest.
- Internal: the ml/workers tests share one copy of the worker loader, the ML Python probe, the image maker and the `run.py` runner, in their conftest.
- Internal: the anomaly, detection and segmentation tests share one copy of their kits and helpers in a conftest.
- Internal: the helper that unwraps the answer of a batch of one image lives with the tests that use it.
- Internal: the app a command runs inside itself adds its routes in the order of the whole app, so each path reaches the same route.
- Internal: the test helpers and fixtures that were copied across the data tests live once, in the nearest conftest.py.
- Internal: the label tests share their helpers and fixtures from one conftest instead of copying them in each file.
- Internal: remove an unused constant of the measure by group and an export no module imports.
- Internal: wrap three lines that went over the line length.
- Internal: keep one blank line between the constants of two test conftests.
- Internal: keep one blank line between top-level statements in the ml worker tests.
- Internal: example archives refuse a colon in any path part, and the SAM-HQ weights load with weights_only.

## 0.5.10 - 2026-12-26

- Overview: the next step asks to learn without naming a button the band does not show.
- A mask file named with a drive or a colon in a label of an imported project is refused as damaged instead of being read from outside the project.
- Evaluate says "kept to measure" once, in the title of its section.
- The notes of "This run" in Models > Train share one text size and one gap.
- The Labeled column of the Projects list fits on one line ("72 of 74 (97%)"); the full sentence, with the images kept to measure, is its tooltip.
- The first paint of the page is already in the saved language and with the sidebar collapsed when it should be, instead of switching a moment later.
- A command with no server on its port starts faster: the app it runs inside itself builds only the API routes the commands call (77 instead of 227), without the pages.
- `serve`, `stop` and `bench` describe what they do in their `--help`, as the other commands do.
- `projects list` marks a multi-label classification type as `classification (multi-label)`.
- Moving images to the trash no longer shows more labeled images than images for a moment, the hint of the remove dialog is singular for one image, and the Trash dialog closes when its last image leaves.
- In Evaluate, the line of a version with no Likely answer names its own level, and the line of the level a target reaches says "would be answered", so the two no longer seem to contradict each other.
- Export: the dialog speaks of images in progress only when there are some, and offers what is kept to measure only when something is.
- Data: the Import menu opens from the right edge of its button, so it stays inside the window.
- Models > Train: a family whose license is not verified says it cannot be chosen, instead of repeating its chip.
- The Curation map is made sooner: the clusters are made while the map layout runs.
- The fine-tuning family of DINOv2 is named like the other fine-tuning families, the segmentation memory family says "example masks" like the others, and the measure note of every type says the count "drops".
- Label: in a project with several classes per image, Accept answers the suggestion like the other answers: the classes are stored as accepted from the model, so the review counts of each round include them, and Undo puts the image back to review.
- The third first-run step says to label a few images of each class, as many as the goal per class, instead of a fixed "about 30".
- Evaluate and Compare by group: when every group holds one class, the table says once that each number is the recall of that class, and its column and line name Recall instead of the metric of the whole measure.
- Overview: in a classification project where an image can have several classes, the first step says so instead of "Each image gets one class".
- The Delete project dialog says the files, thumbnails and embeddings of the images go only when the project is deleted for good; while it goes to the trash, the images line is a plain count.
- The Projects list shows a class name once when several annotation types of a project have it, and counts the distinct classes.
- A README or LICENSE text file no longer makes a Pascal VOC or LabelMe folder read as YOLO, and Roboflow's README.*.txt files no longer count as YOLO label files.
- A run that ended says in its card, in Train and in Runs, how long it ran, as the Activity list does.
- Click-to-segment: the network of the clicks starts loading as soon as the tool gets an image ready, next to the encoder, so the first mask no longer waits for a second load after the image is prepared.
- The Data, Label and Boxes pages no longer offer a Task select when the project has a single task: its jobs are listed directly.
- Thumbnails that did not load while the Data page was in a background tab load when the tab is shown.
- Models > Train: with a family that learns by example and no run yet, the side card says to start a learning instead of promising the charts of a training.
- A README.txt in a YOLO folder is no longer counted as a label file without an image, and the "cannot tell the format" message names every format a folder can be.
- Internal: the help of `export --format` lists every format, and `--task` and `--tag` say they need `--results`.
- Internal: three tests follow the round-11 behaviour (COCO folder preview, box screen type key, curation bar without Label for detection).
- Internal: wrap a docstring line that went over the line length.

## 0.5.9 - 2026-12-26

- Clearer wording in Components (environment note) and Evaluate (no Likely answer); the threshold switch of Evaluate and the job time limit of App settings keep a fitting width.
- Overview: the counts of the card Labels line up in one column, and a task's "Show images" keeps its place when the task has nothing left to label.
- CLI: the end of a detection or segmentation training says how many images it was measured on, instead of printing the raw count object.
- Curation: a project with a single task no longer shows the Scope choice, whose two options showed the same images.
- Curation: the embed and health lines say the images are queued when no job runs before theirs, and how many jobs they wait for otherwise, instead of always waiting for another job.
- The export dialogs write a refusal that is not about the folder (nothing to export, no result to export) at the foot of the dialog, and no longer mark the folder as wrong.
- An export refuses an option its annotation type does not read (a layout for boxes, polygons and masks; a format for classes; the output of a training set but for polygons and masks), and the terminal names the option, instead of exporting without it.
- A page of a project (Data, Label, Models, Overview, Evaluate) and Activity ask for all their modules at once when their address opens, instead of one level of imports at a time.
- The learn card and its command are named "Learn", in step with the button ("Learn again" once a version exists).
- Run charts and run tiles show scores with 2 decimals in the interface font, as the other tiles do.
- The Export menu names the training set "Training set (in three parts)" without repeating the word.
- Evaluate tables show the note column only when a row has a note.
- The next step of Overview shows "Next step" as a small label above the step title instead of "Next step: Review ...".
- Overview says the images kept to measure once, and a task or job made only of them has no Label button.
- The first screen shows the grey shape of a page from the first paint, and the page asks for the modules of the shell at once instead of one level of imports at a time.
- Evaluate and Compare by group (anomaly): a group of Normal images only says it has no defect image to rank, and a group of defect images only says under its name that it is ranked against every Normal image, without the mark of a much worse group.
- Activity and the terminal name the steps of the import of a project (checking the file, restoring the project) instead of showing nothing or the raw step name.
- Data and Curation: a selection of a detection project no longer offers Set class, which always failed (boxes are drawn in Label).
- A file upload whose body cannot be read is answered as a request that is not valid, as a broken JSON body already was, instead of an unexpected error.
- Data and Label: the "+ Class" filter button is hidden while the annotation type has no class, instead of opening an empty list.
- In the terminal, the error of a job and the reason a project folder could not be read follow CONTINUOUS_LEARNING_LANGUAGE, as the refusals do.
- CLI: export refuses --scope, --layout, --reference (and --format, except with --training-set) with --training-set, --results, --run-on or --model, instead of ignoring them.
- `import boxes` and `import shapes` no longer offer a `--type` that accepts only one value; `import labeled` and `import csv` list the types they take (classification, anomaly).
- The commands that run the app inside themselves (no server on the port) start faster: they no longer prepare the pages and routes of the web interface.
- `serve` and `bench` refused because the data folder is in use print only the message, without a raw log line holding the path.
- `notes list --job N` without `--task` is refused (exit 2) instead of listing every note of the type.
- `continuous-learning projects delete ID` moves a project to the trash from the terminal; `trash restore` brings it back.
- A command whose server stops answering while it runs says so in one line instead of printing a Python traceback.
- `serve --help` and `stop --help` name `CONTINUOUS_LEARNING_PORT` as the other source of the port, instead of "the settings", and every command describes `--home` the same way.
- Components: a component that others need says it stays installed for them; their names are in its details, with no request to remove them first.
- Delete dialogs (project, task) no longer list "0 images" and the project one no longer repeats the final option above its checkbox.
- Export: a format that cannot write the labels of the type (mask PNG for boxes, Pascal VOC for polygons and masks) is refused with a message about the export, no longer about an import source.
- Label: the geometry issues chip waits for its count instead of showing for a moment on a type with no problem.
- Label: the geometry issues count of segmentation splits each mask file once and keeps it while the file is unchanged, so the count after a save comes in a fraction of the time.
- Shortcuts: g then a letter always runs the sequence, also where the letter alone is a key of the page (g o on the box screen of Label opens Overview), and the shortcuts list shows it.
- `--home` (and CONTINUOUS_LEARNING_HOME) naming a file is refused with the usual message about the data folder instead of an error trace.
- A malformed `Range` header on an image file is answered with the standard JSON error (`invalid_request`) instead of plain text.
- Import: choosing the folder of a COCO or CVAT export reads its annotations.json or annotations.xml, for boxes and shapes, instead of finding nothing.
- `jobs list --kind` refuses an unknown kind and lists the valid ones, instead of answering "No jobs."
- Overview and Projects: a task or project whose images are all kept to measure says only that, not '0 of 0 labeled (0%)'.
- Label: the "Learn again on its own" line of the header no longer sits a little lower than the goal beside it.
- Label opened on a task or a job whose images are all kept to measure names that task or job, and says how to find those images in Data.
- Label (segmentation): the brush and eraser line says what the tool works on ("Brush: paints on person #2", "Eraser: erases from every mask shown") instead of repeating the selected shape, and the eraser shows its key like the other tools.
- Label (detection, segmentation, anomaly): an empty To label points to the suggestions waiting for review before offering the images kept to measure.
- Label: with no image on screen, Zoom in is disabled and the zoom keys do nothing.
- Label: the shortcuts list shows T (next annotation type) only when the project has more than one type.
- `learn --help` says that `--again` only matters when learning from the examples: a training always runs.
- `learn --help` says `--variant` defaults to the variant the family names for the device, not its smallest.
- Data: the image viewer closes when the screen changes, for example with the browser's Back button.
- A command whose data folder is held by the app served on another port says at once which port to give with `--port`, instead of waiting 30 s; a folder held by another command is refused at once too.
- Measuring a version again through the API no longer needs a request body; none means the default device.
- Creating a project with several classes per image but without the classification type says that classification is needed, instead of that the type may have been removed.
- Label: in a project with several classes per image, Accept Likely (and an accept through the API) gives each image every class of its suggested set, not only the first.
- Label: in a project with several classes per image, a class key on an image with a suggestion adds the class to the suggested classes or takes it out, instead of labeling the image with that class alone.
- Label: in a project with several classes per image, Reject rejects every class of the suggested set (the toast names them, Info lists each one, Undo gives the suggestion back whole), not only the first.
- A name that is too long is refused as "The name has N characters; the most allowed is M."; a description, the instructions or a version note that is too long has its own refusal, `text_too_long`.
- The command line says when the data folder is held by the app of another machine that shares it, instead of waiting for a server that is still starting.
- The command palette names an import once instead of "Import: Import a folder".
- Label: the hint of a polygon being drawn is shorter (the keys of Close and Remove last are in their tooltips), so it keeps to its room and the image no longer shrinks at the first point.
- A device probe that failed (for example timed out on a busy machine) is asked again after 30 seconds instead of leaving the workers unavailable until a refresh; a failed renewal keeps the good answer.
- Data: in Portuguese the summary of a finished export no longer nests parentheses around the format of a training set.
- The first visit to Models, Evaluate or Components on a new data folder no longer waits for torch to load when torch is missing or is a CPU build.
- Models, Compare: a screen reader announces only the verdict when a comparison comes in, not the whole result with its tables.
- Models, Runs: a run that made no version is announced without a version ("Run 11: Canceled").
- Models, Train: the address of a choice of family no longer repeats the tab (`?tab=train`).
- Models, Train: while a training runs, the side card gives only its time left, not also the estimate made before the start.
- Data: Export > Results on a type with no version says to learn first instead of letting the export start and fail.
- Label: when a click-to-segment mask fills the image, the list of candidates goes beside the clicked points (or to the corner away from them) instead of over them.
- Label: click-to-segment says a slow mask or one that covers almost the whole image in the hint under the image, so the image no longer moves under the pointer right after a click.
- "See mN" after a learning on Overview, Data or Label opens the card of mN in Models > Versions, also when another version is current.
- CLI: `serve` and `stop` on another port than the app of the data folder name the port it answers on.
- Label: a small selected box keeps only its corner handles, and they shrink with the box, so its middle still moves it; the handles of a selected suggestion follow the zoom and get the same hit area as those of a drawn box.
- A static file is kept for a year only when its address has the exact build parameter, not any query that ends in v=.
- Train: once a version exists, a fine-tuning family says what learning again creates and replaces and its button reads "Learn again", as the memory families and the learn button of Data.
- Import: choosing one part of a YOLO images folder (images/train) finds its labels in labels/train, as choosing labels/train already did.
- Importing boxes or shapes from the `labels` folder of a YOLO dataset, or one of its splits (`labels/train2017`), reads the images of the mirrored `images` folder and the class names of the dataset folder.
- Internal: the boxes and shapes sent to the label routes share one model for their id, class, source and flags.
- Internal: the SAM 2.1, MobileSAM and SAM-HQ adapters share their options and the decode of one prompt.
- Internal: the mask checks of the geometry scan have one entry point, the sizes of the parts of a mask.
- Internal: the image viewer stops watching the size of its picture and marks when it closes.
- Internal: the static files are matched before the API routes, so a module of the page is answered about three times faster.
- Internal: the request bodies of the class routes name their paths under the annotation type.
- Internal: a curation test line fits the line limit.
- Internal: the Docker build stage pins setuptools and setuptools-scm (`build-constraints.txt`, within the ranges of pyproject.toml).
- Internal: the template header test accepts a JSON data block, which never runs.
- Internal: the inline script check of the templates accepts only a real `src` or JSON `type` attribute.
- Internal: the rule that refuses issue numbers in comments reads the scripts with one pattern, in a fraction of the time.
- Internal: the project model test expects the multi-label refusal for a project without classification.
- Internal: the NumPy stand-ins of the semantic and instance fine-tuning share one module for their colour means.
- Internal: the family card test checks the word for masks in each language.
- Internal: the U-Net and SegFormer engines read their shared settings and input side in the base engine.
- Internal: an unused parameter of the shape import and two dead `noqa` comments are gone.
- Internal: the files that keep one setting per annotation type are written by one helper.
- CI: the Docker image workflow moves `:latest` only when the published tag is the highest release.
- CI: the image workflow moves `latest` only when the tag is the highest published release, ignoring tags that never got a release.

## 0.5.8 - 2026-12-26

- Activity: an empty list says what is empty: no job yet under All, nothing running under Running and queued.
- `learn` in the terminal ends by naming the version it made and its headline measure.
- Models and App settings: Compare has an icon of its own, and Copy path shows the copy icon so it reads as a button.
- The dialog of Delete version says it removes what the version learned from its examples, and that the examples stay.
- Models: the Delete version dialog says the suggestions it counts are the ones the images hold now, and the version card says its count is taken when the version learned, so the two numbers no longer read as a contradiction.
- Models: the list of the classes of a version and of the Train side card is titled "Examples per class", so "Examples" no longer shows twice.
- Data: the folder import help says how to copy a path on the system of the browser; the other systems are folded.
- Data: the duplicates of an import report say each reason once and name each file by its path inside the import.
- The tooltip of Learn before the first version says what the project gets: one class for each image, one or several classes (multi-label), or which images look abnormal (anomaly).
- Evaluate shows "Use this level for the next round" only when there is a level to keep: a target out of reach shows only the reason.
- Making a version current no longer promises suggestions when it has none to show (every image nobody labeled is kept to measure).
- Models follows the queue: a version made or made current from the terminal or the API shows in Train, Runs and Versions without reloading the page.
- Models: a click anywhere on a row of Versions or Runs opens its card; the open row is marked for the eye only (its name button keeps aria-current), no aria-selected on table rows.
- Models: side headings sit next to their list, and on a wide window the Versions table shows whole family names with the runs lined up.
- Label: on classification and anomaly screens a note no longer says "Whole image", as a note there is always about the image.
- Overview: the learn button names its examples as on Data and Label ("Learn from 70 examples").
- Projects: the Images and Labeled titles line up with their numbers; their sort arrow comes before the title.
- Promoting references to examples, or keeping examples to measure, now lets Learn again on its own start a learning, as every other label write does.
- Settings and Models: the Portuguese texts say 'máscaras' and describe the families that learn from examples in the words of Train; the empty Templates list no longer repeats its intro.
- Evaluate says once where to compare two versions: the Next step band, not also the note under the learning curve.
- Models, Runs: the card of a fine-tune shows its examples once, with how they were split under the count.
- App settings: on the General tab, Appearance and For developers stack beside Learning, with no empty block under Appearance.
- Compare writes the interval of a difference in words ("from −0.54 to −0.26"), never as a dash between two minus signs.
- Going Back and Forward quickly between two pages no longer leaves an empty page.
- Two requests at the same moment no longer queue two box trainings with the same settings or two measurements.
- Two requests at the same moment no longer queue two Curation map jobs.
- A learning or a training started from the short start of Models > Train keeps it: the full chooser no longer opens under the pointer.
- Cancel in the side card of Models > Train ends with its toast for a training started from the terminal or another tab too, and a later training is followed as the first one was.
- Internal: the workers warn about an image they cannot read through one helper and catch one set of decoding errors.
- Internal: D-FINE and DEIMv2 set their fixed input stride and self-check size as attributes instead of repeating the RF-DETR hooks.
- Internal: the export manifests share one `objects_key`, and the extras read package names with the helper of the orphan check.
- Internal: the jobs list no longer fails for trainings; their settings are carried as one text.
- Internal: asking for a version that does not exist no longer logs a damaged-file warning.
- Internal: mypy passes with the ML extras installed too (the sums of losses, two NumPy results and umap-learn, which has no type hints).
- Internal: one helper computes the SHA-256 of a file for the weights check, the version export, the image ids and the curation health.
- Internal: the single-image import methods that only tests used are gone; the tests call the batch import of classes, boxes and shapes.
- Internal: the PaDiM and PatchCore workers share the building of their ResNet, its patch grid and the width of their embeddings.
- Internal: the SAM-and-DINOv2 matching workers share their networks, their single load and the cache of the SAM embeddings.
- Internal: the SAM 2.1, MobileSAM and SAM-HQ adapters share one prompt decoding and one crop of the logits.
- Internal: the CLI tests no longer wait 30 s in a duplicate of the runner test, and the page tests ask once for each served module.
- Internal: the review levels, the run states and the box and mask prediction defaults are defined once.

## 0.5.7 - 2026-12-26

- The repeated Copy path buttons, Source links and Add this type buttons name what each one is for, for screen readers.
- The Activity page names the project of a job made after the page opened, and adds it to the project filter, instead of showing its id.
- On a Normal anomaly image, the Defect button of the Label rail keeps its name and adds that the mask marks no defect, instead of being renamed while pressed.
- A project archive with a damaged file inside is refused as damaged instead of failing with an unknown error, and the refusal of an incomplete archive says it may be a copy that did not finish.
- An archive export that fills the disk now says there is no disk space left instead of an unexpected error.
- Exporting a project of many images no longer blocks it: the Projects page and the project stay usable while the archive is written.
- The archive card titles a failed import "Import stopped by an error", like a failed export.
- Importing a project archive no longer lists the new project before it is complete, and an import stopped with the app leaves no half project behind.
- Box review: the count under the slider says "suggested boxes", not all the boxes of the image.
- A disk error while labelling a selection now fails only the image it hit: the others are labelled and the report lists that image, instead of an unexpected error.
- Labelling a selection, keeping images to measure, promoting imported references and moving the objects of a class are several times faster on thousands of images.
- Each "View as a table" button of a chart names its chart for screen readers and points at its table; the button of the training charts is as tall as the others on a phone.
- Label: Check labels is hidden while no label waits for a check and no image is flagged, instead of opening an empty walk.
- In the terminal, `import labeled` on a folder with no image ends with the same error as `import images`, not with a success that added nothing.
- The help of the import commands says what path is for each kind, and versions --no-wait says it only applies with --current.
- In the terminal, `jobs list --limit` out of range says the allowed range (1 to 500) instead of a generic request error.
- `jobs list`, `notes list` and `versions` print a header and columns, as `projects list` and `trash list` do.
- `continuous-learning measure` works on the project's one type of boxes or shapes when `--type` is not given (it used detection), and asks for `--type` when the project has several.
- In the terminal, `projects create --multi-label` makes a project whose images can have several classes.
- `trash restore` and `trash purge` also take the project id shown by `trash list` when it has one copy, and a name already in use says to restore with `--name`.
- Compare no longer says "127 groups of near-duplicates" when none of the images compared has a near duplicate: it says each image is its own group.
- Comparing a version with itself is refused (both the comparison and the comparison by group), and the comparison by group refuses a version number below 1 like the other routes.
- App settings > Components no longer says twice why the installed components cannot be removed; Portuguese texts that say what something needs use "de que".
- A box or shape save that meets a conflict no longer shows Saved while the conflict dialog is open.
- Curation: the health tiles say how many images are not checked yet (added since the check) and offer to check them, and show the progress of a check that runs over its first results.
- The Curation map stays smooth when zooming and hovering on a large project: points are drawn in batches and the ones off the view are skipped.
- Clicking the Curation map answers at once on a large project: the clusters and their outlines are worked out once per map.
- Changing the clustering method of the Curation map keeps its UMAP layout and only makes the clusters again, so it no longer waits for UMAP.
- Data: during the health check, a tile shows no empty progress bar before its count is known.
- The Curation tiles are marked busy while a check runs, and "Select the N images" of a health tile shows the same number as the tile.
- Data: the Select all button hides once every image shown is selected, so Clear selection no longer shows twice.
- Data no longer repeats the image count on a line of its own under the toolbar; screen readers still hear it.
- The Data header of an empty project no longer shows a line of zeros above the empty state.
- Data > Images: "Go to image" sits beside "Select all" instead of on a row of its own above the grid.
- Data: after an import, the New badge marks the images of that import in any order or filter, and "Show the new images" lists the newest first.
- Data: moving more than 10,000 selected images to the trash, deleting them or moving them to a task now works; the images are sent in pieces.
- Data: the sort-direction button is a square icon button like the ones of the other toolbars.
- Data: the Trash button shows only while the trash holds images, as on the Projects page.
- Deleting a version says that its card, its answers and what it learned are removed, instead of naming weights that a version learned from examples does not have.
- A finished job keeps the progress of its last step that had a size (for example 10 of 10 epochs) instead of 0 of 0.
- The Source links and Use this example buttons of the Example project dialog name their example, for screen readers.
- Dataset export copies several files at once, so large exports finish several times faster.
- Export: a picture that cannot be opened or turned upright is left out and listed as damaged, whatever the error, instead of ending the export with an unexpected error; an unexpected failure no longer leaves files behind in the export folder.
- Export: labels.csv gives the class kept to measure as reference_class_id and reference_class_name, like class_id and class_name; the import still reads the reference_class column of an older export.
- On a phone a fact list with a long name (the parameters of a training, the model environment) keeps its values readable instead of squeezing them to a few pixels.
- The keyboard focus ring is the same two-tone ring on every control; a selected card or tag no longer hides it.
- Geometry issues: Ignore this holds for the object as it was; a new object that takes the id of a deleted one, or an object changed since, shows its issues again.
- The Progress card of a project with a single class (the Normal images of anomaly) no longer repeats it in a row of the whole project.
- Evaluate and Compare show "Group by" as plain text, not a one-button selector, when only one grouping is available.
- Evaluate and Compare offer "Group by Tag" only in a project whose images have tags.
- The images deleted together are listed by name in the Trash of Data (and in `GET .../images/trash`), not in an arbitrary order.
- The import line says how many files were ignored because they are not images, so a folder with none no longer just reads "0 added".
- Install and Remove dialogs: the Details line names the Python packages and the technical name in plain words.
- A reload of a project page keeps the grey shape of the page on screen until the page draws itself, instead of a bare title over an empty page.
- Label: the Remove label button names its key (Delete) like the other buttons of the bar.
- Label: the position line says Loading while the list of a classification or anomaly project is read, instead of No image in this list; the shortcuts list says that the other letters start the class search.
- Label: the current class of the side panel is marked by its tint and left bar only, so a class name no longer breaks inside a word beside a check mark.
- Label: while the suggestion of an image is read, the strip no longer says the image has no label first.
- At 1024 px the four tabs of the Label side panel (Classes, Boxes, Info, Notes) fit on one row.
- The tabs of the Label side panel wrap on a narrow panel instead of hiding the last one behind a scroll.
- Label: an unlabeled image of a multi-label project asks for one or more classes, or None of these; the polygon hints name the New shape and Cut a hole modes as their buttons do.
- An import with classes sets the labels in batches: about 2.4 times faster in the labels step (a few thousand images: 74 s to 30 s).
- The learn line of Label and the family card of Models say how many classes already have enough examples, instead of a bare number.
- Opening Models > Train reads the versions of the type once instead of twice.
- The Likely level card of Evaluate says plainly what a stricter level changes instead of "see what it costs".
- Evaluate: once the Likely level of a target is kept, the same target no longer offers "Use this level in the next round" again nor repeats the sentence of the kept level.
- The Likely level card of Evaluate no longer repeats the Likely numbers that the measure of a classification version gives right above it.
- Making the same version current twice at the same time queues one job that writes its suggestions, not two.
- Making current the version that already is no longer records a second event in the version history nor queues a second writing of its suggestions.
- The mask review says the suggestions are hidden by the slider, as the box review does.
- Measuring again a version of a type that cannot be measured again (classification, anomaly) is refused with both types that can: detection and segmentation.
- A canceled training and a canceled "Make current" now each say what really happened, and Runs names its measure columns the same way in every type.
- Models: the card titles of Runs and Versions are second-level headings under the page title, so screen readers do not skip a level.
- Opening Models reads the review rounds, notes, weights and "Don't know" report of the Versions tab once instead of twice.
- A suggested box moved or resized before it is accepted is checked like a drawn box: a box under one pixel or outside the image is refused, so it can no longer block the next save of the image.
- When no version is current, suggesting again says that a version never becomes current by itself and how to make one current, on the screen and in the terminal.
- Runs and Evaluate no longer show "Suggestions (Likely: 0 · Uncertain: 0 · Don't know: 0)" for a version that made no suggestion, and a version card does not list those zero levels.
- A project with one class per image now says so when a set of classes is sent, instead of a vague invalid request.
- On the classification and anomaly Label screens the Note button and its shortcut speak of the image only, with no selected shape.
- An import with boxes, polygons or masks (and Label from masks) sets the labels in batches: about 2.5 times faster in the labels step.
- The project Overview says the images kept to measure once, in the Labeled tile, not again in the next-step text and the task row.
- On a phone a long answer under a suggestion ("Send to “To label”", "It is" a long class) wraps inside its button instead of running over the next one.
- Diverse picks no longer offers a count and Pick before the embeddings exist; it says to make them first, like the other checks that need them.
- In Portuguese the model families "Tipo CLIP", "Destilados" and "CNNs compactas" are no longer named in English.
- Label: the reference bar sentence wraps beside its buttons instead of being cut at narrow widths.
- Reserving selected images to measure says once that they stop teaching, not twice.
- The Shortcuts dialog now says which letters do not start the class search in Label.
- Export: the preview of the training-set split with the images kept to measure answers faster on a large project.
- Every API request body now refuses a value of the wrong type (`true` or `"5"` for a number, `1` or `"yes"` for a yes or no) and an unknown field with 422 `invalid_request`, instead of converting or ignoring it.
- The time limit of a job and the several-classes choice of a new project refuse a value of the wrong type (true, 1 or "yes") instead of reading it as a number or a yes.
- Two requests at the same moment no longer queue two box predictions of the current version.
- Two requests at the same moment no longer queue two embeddings of the same extractor, views and group threshold.
- Two requests at the same moment no longer queue two downloads of the same example project.
- Two requests at the same moment no longer queue two class trainings with the same settings or two class predictions.
- Two learn requests at the same moment no longer queue twin learnings or embeddings.
- Two requests at the same moment no longer queue twin image health, label check, text search or box comparison jobs.
- Two requests at the same moment no longer queue two embeddings or two predictions of a version of examples.
- Two requests at the same moment no longer queue two polygon and mask trainings with the same settings or two measurements.
- Two requests at the same moment no longer queue twin click-to-segment encodings or polygon and mask predictions, and making the current polygon and mask version current again queues no second prediction.
- The tasks table of Data fits a window of medium width: the progress wraps instead of pushing Label out of sight.
- A toast with an Undo button beside a narrow side panel puts its buttons under the message instead of squeezing the message into a thin column.
- Settings > Annotation types: on a phone each type is a card instead of a table that scrolls sideways.
- The measure column of Models > Versions no longer repeats in each cell the metric its header names.
- Internal: the overlay of the segmentation measure calls agreement_map directly instead of a one-line alias.
- Internal: the terminal lists of projects and of the trash share one column layout.
- Internal: the Learn button of Data finds a learning already running in the job list the page reads, instead of reading the list again.
- Internal: opening the Data page reads the project, its types and its job list once instead of two or three times.
- Internal: four functions of the split, the shape import and the segmentation measure no longer take a parameter they never read.
- Internal: the header of the example dialog no longer promises a download size the consent does not show.
- Internal: the docstring of the family card names its Remove button.
- Internal: the errors of example, component and manifest files share one base class.
- Internal: the export format names are defined once, in the boxes formats module.
- Internal: the archive and export cards share one running view and one way of drawing a job.
- Internal: unused imports and a dead constant removed from five interface modules.
- Internal: the fine-tuning workers write and read the description of a version through one helper.
- Internal: the notices of the container image state the real licences of its Python packages.
- Internal: one blank line between top-level constants, checked by a rule test.
- Internal: the Label and Boxes screens share one "Show everything" of the review filter.
- Internal: one union-find helper replaces three copies.
- Internal: the region workers that paint one image at a time share how they open an image and fill a folder of predictions.
- Internal: the run-log step names are defined once, next to the version states.
- Internal: the job queue can submit a job unless an equal one is waiting or running, as one step.
- Internal: the Mask R-CNN, SegFormer and U-Net engines share one base for the schedule, the best epoch and the weights file.
- Internal: the delete of a version and what it takes no longer answer the sizes of its files, which nothing showed.
- CI: the checkout steps of the CI and macOS workflows no longer keep the token in the local git config.
- CI: the Docker job starts the image through compose, the documented way, and a rules test keeps the port on the loopback of the host.
- CI: the browser tests wait up to 30 seconds for the server's answers instead of the 5 seconds httpx allows by default, which a busy runner sometimes exceeded.
- CI: the browser tests wait for the first image of Label before pressing a class key.

## 0.5.6 - 2026-12-24

- The Overview opens with fewer requests: the project and its types are read once for the page.
- Label: the line with the image position and size is no longer cut on a wide screen.
- Lists of images, the counts of the tasks and the learning state answer faster in a very large project, and the task of each image is kept between pages.
- Evaluate explains mAP50, IoU, Dice and recall in one short line each, and folds the definitions under the metric cards into one closed "What the numbers mean" disclosure for every type.
- Curation: the Regions card starts at the top of the map when there are no cluster buttons.
- Models opens faster in a project with many versions, and its cards read each version folder once.
- The Tasks tab no longer opens the only job of a new task, which repeated the row of its task.
- The Labeled column of the Projects list stays on one line on wide screens.
- Importing a large labeled dataset no longer slows down label after label.
- Adding a class with an empty name says so at once, and saving a project deleted in another tab closes the dialog and says the project no longer exists.
- The environment of the models has one name in Activity, in the export window and in the errors, as in App settings.
- Compare opens on the newest version against the newest other one that can be compared with it, in a segmentation project with both kinds of version.
- On an upright tablet the panel under the Label image is as tall as its content, so the list of classes shows its rows instead of one or two.
- The versions command refuses --no-wait without --current, instead of ignoring it.
- Components in App settings that cannot be removed now say which components they are shared with, instead of "Comes with".
- The delete-project texts point to Trash on the Projects page, and the two-tab conflict text no longer reads oddly when both counts are equal.
- A mouse drag on the image of the Label screen no longer opens the next or the previous image; only a finger or a pen swipes.
- The image health check no longer slows down on big projects: it saves its progress about twenty times a run instead of every 50 images.
- The command line waits for an app that is still starting or busy, for example importing a big dataset, instead of saying nothing answers on the port.
- App settings > Storage shows the data folder, with what it holds and a Copy path button.
- The export command refuses --task, --tag and --output when the kind of export that reads them was not asked, instead of ignoring them.
- Importing a folder, or reading a source of boxes or shapes, from the data folder of the app is refused, as an export into it is.
- The learning curve of Evaluate no longer writes version names on top of each other when several versions share the same point.
- Settings: the label of the job time limit, its help lines and the Change keys heading no longer touch their neighbours.
- The Components and Storage tabs of the settings say "Loading…" while the folders are read, a fraction in a choice list is written with the comma in Portuguese, and the warning of a lengthened training spells "optimizer".
- Moving between hundreds of boxes in Label is faster.
- In Label with boxes, Tab walks the boxes only from the image; from the page it moves to the next control.
- The tabs of Models and Data take Home and End, like the other tab strips.
- With the brush or the eraser, a screen reader says when the keyboard pen goes down and hears the keys of the pen for the image.
- `continuous-learning import images` on a folder with no image now exits with an error and a message, and the job lines say "canceled" as the app does.
- The Delete project dialog quotes the label of its option exactly, in English and in Portuguese.
- Components names the components that wait for the next rebuild after a rebuild was canceled.
- Exporting a large project of boxes or of polygons and masks starts at once: the boxes and shapes are read by the export itself, which shows its progress, instead of keeping the Export button waiting for minutes.
- Lists with hundreds of rows draw faster: dates and numbers no longer rebuild their formatter on every row.
- The install dialogs of components and model families no longer say that nothing else changes, since they also prepare the models environment.
- The plan of a new task reads "1 image" instead of "1 images" in English when a job holds one image.
- The Label header says once that everything is labeled.
- On a narrow Label review bar every "Not <class>" button of a suggested set stays in view; long names end in an ellipsis.
- The message "A polygon needs 3 points" goes away when a point is added or removed, and a click in Click to segment adds no point while the network is not installed.
- Try again after a failed save works on the box and shape Label screens, and a save conflict always shows what is saved now.
- Models: the licence a research-only family asks you to accept no longer says the code and the weights are both non-commercial.
- The first similarity map of a project with thousands of images opens several times faster: the layout and the clusters are the same as before.
- The mean average precision of a multi-label version no longer depends on the order of images with the same probability.
- With several classes per image, the Likely level is now chosen for each version on the images kept to measure (on the examples when too few are kept), so Likely suggestions appear even when the scores of the model sit close together.
- In Evaluate, the note on the thresholds of a multi-label version says where they are chosen: on the images kept to measure, else on the examples, else 0.5.
- In Portuguese, the Learn button says "1 novo" after one new label instead of "1 novos".
- Models: the MuSc licence reads MIT, as its authors state, instead of "MIT / commercial".
- The words "Automatic" and "Automático" are gone from the model options and helps: they say what the app does by default, and a choice left to the model reads "Set by the model".
- The precision-recall curve of a detector now reads the precision at each exact recall point.
- The first visit to Models or Components right after the app starts no longer waits for the ML Python: the last answer is kept and used while it is checked again.
- A project name the server refuses for its characters (for example an invisible one) is now written under the name field of New project and Edit project, and the focus goes to it, instead of in the line below the types.
- The Projects page opens faster with hundreds of projects: each project costs a third of the file reads.
- The search of the Projects page ignores accents as well as case (`cafe` finds `Café`), like the search of classes.
- The description of a class and the licence of the example are worded better in Portuguese.
- Models: the Learn bar of the This run card no longer covers the bottom of the auto-learn block.
- Evaluate and Curation: paragraphs sit closer together.
- Links without a style of their own (job names in Activity, Source in Components) use the brand colour in both themes.
- Data on a phone: Select all and the count start at the left edge.
- The runs table in Models shows all its columns on a wide screen, with the run card beside it on a wider one.
- The description of a project keeps its line breaks in Settings.
- Opening a project's Settings reads its summary once instead of three times.
- A box outline now carries a black ring between its class colour and the white halo, as a polygon does, so it keeps 3:1 against any part of a photo; a class tag shows its whole name instead of "blow..." and keeps to the width of its shape only when it sits inside it.
- Fine-tuning keeps an image of every class for training even when a group of near-copies holds several classes.
- Screen readers name the columns of the Evaluate and compare tables that had no visible title.
- A task name with no spaces wraps in its cell in Data and in the Overview, so the buttons of the row stay in view.
- Opening a project screen is faster with tens of thousands of images: the types are counted once, not six times.
- Undo in the toast after deleting a project works like Restore in the Trash: when another project took the name meanwhile, a dialog proposes another name instead of an error.
- Internal: one shared function each for the classes of a type, the seeded rank of a draw, the next object id and forgetting deleted images in the side files.
- Internal: the --type, --device and --no-wait options of the CLI commands are defined once.
- Internal: The layers guard also fails on a relative import.
- Internal: the class made in the class picker of the Label screen is created by one function, shared by the classification and the boxes screens.
- Internal: a project with excluded images now uses the saved label counts, so the summaries of Data, Label and Overview are no longer rebuilt on every call.
- Internal: the yes/no questions of the web pages share one dialog helper.
- Internal: the example-region worker no longer has a prompt chooser that only a test called.
- Internal: `--help` and `stop` no longer load numpy; `wait_for_job` is typed; a CLI test no longer depends on a free port.
- Internal: the progress and cancel callback types of a job are defined once in core; the changed-tests helper docstring no longer names a missing hook; the class picker test reads the module that sends the request.
- Internal: names of the Curation screens used only inside their own module are private.
- Internal: the empty-state check and the failed-save notice of the Label screens are written once.
- Internal: Curation and Data share one memory of the place an image was opened from in Label.
- Internal: tests of the Label, Data, Projects, Models, Evaluate and settings screens, the router, dialogs, sidebar and geometry checks now run the code on the rendered page, with a fake clock for timers, instead of reading the source; the DOM stub is covered by those tests.
- Internal: the callbacks of the Label screen are named after what they do.
- Internal: one helper tells whether an image is kept to measure; anomaly used a copy of it under another name.
- Internal: installing reads the package name of a requirement with the one helper the extras use.
- Internal: the fine-tuning workers share one lookup of the version a warm start begins from.
- Internal: helpers of the web pages that only their own module uses are no longer exported.
- Internal: plural texts no longer repeat their plural form for zero.
- Internal: the task summary accepts any collection of image ids, so the type check passes again.

## 0.5.5 - 2026-12-23

- Command line: `import csv` reads the classes of a CSV (also several per image), `archive export` and `archive import` move a whole project through one `.zip`, `learn --epochs N` caps the epochs of a training, and the weights a suggesting run downloads are counted in MB, not in images.
- Train and Evaluate of boxes: when the family asks for a minimum of boxes per class, the Train button and its count show only the boxes that will train, a line says how many classes are below the minimum and left out, and Evaluate shows Not trained for those classes instead of a zero AP50 and recall.
- Projects that allow several classes per image: a version is measured by micro-F1 with no interval (table header, cells and command line), `versions` lists it instead of failing with a traceback, and images imported with a class and kept to measure keep that class, so a version no longer says there are no images kept to measure.
- Activity: a done job reads as done ("Model trained"), and a failed or canceled job names the action without claiming it happened. The consent message to create, rebuild or delete the ML environment names that action, and a pip left running by a killed server is stopped at the next start, with the empty wheels it left.
- The first next step of a classification project points to the labeled-dataset import, and the dialog that says nothing new was learned tells where to get suggestions for the images added since.
- CI: a burst of merges to main no longer queues one full run per commit; only the run in progress and the newest one wait, on Linux, Windows and macOS.
- Command line: `continuous-learning jobs` alone lists the jobs, the server options (`--port`, `--home`, `--json`) are accepted before the action of every command group, and importing a YOLO or mask folder with no class names warns that the classes get numbers. `#/settings?tab=<tab>` opens that settings tab.
- Detection by example (SAM 2.1 + DINOv2) is the recommended detection family on every device, the Install buttons name the component they install, and a non-commercial licence accepted once for a family is not asked again for its other sizes.
- Internal: a comment of the Check labels button test fits the line length.
- Internal: the exports mark their project busy with one context manager, unused constants and test-only helpers are removed, the scripts share one helper for the class of an id and one for reduced motion, the SegGPT region worker reuses the shared example-region worker, and the row scaling of the embedding heads is typed as an array for mypy on newer numpy.
- The Check labels button stays on the first row of the queue bar at about 1300 px instead of wrapping and moving the content down.
- Label: after a mouse click on Complete, Undo, the arrows or the zoom buttons, Enter and Space act on the image instead of pressing that button again, and a side tab opened by a shortcut (Shift + T opens Notes) is scrolled into view.
- Label: the sentence under the sensitivity slider of the mask suggestions no longer covers the slider in a narrow window, the status of click to segment (loading the network, an error) takes two lines instead of being cut, and a class name keeps its room because the Not here button takes none until the row is hovered or focused.
- The label counts every screen asks for are kept until a label, the images or the classes change, instead of being counted again on each call.
- Rebuilding the ML environment is refused with the plain low-space message when the drive is short, like installing, and a rebuild that fails or is canceled keeps the extras it had, so pressing Rebuild again installs them.
- The Models page reads only the downloaded weights (a new light answer) instead of the full storage report, which counted the thumbnails of every image.
- Short explanations on hover for the network and its size, macro-F1, Export and Check labels, and a help line under the Likely levels; the training line says "Finishing" on the last epoch, and the learning card no longer announces "Waiting for its turn" after the job ended.
- Internal: the test of the Projects list sorting no longer repeats four cases.
- Static files (the modules, styles and icons of the page) are served from memory, and the text ones compressed, so a cold page loads in less than half the time with a third of the bytes.
- A running training shows the time left, measured from its epochs, why it runs more epochs than asked on a small project, and how to finish sooner. Evaluate names its import buttons as Data does.
- Removing an extra from the ML environment also removes the dependencies only that extra needed, so the disk space comes back.

## 0.5.4 - 2026-12-23

- Evaluate, By group of an anomaly version: a group of defect images only (a tag of one defect type) now gets an AUROC, ranked against every Normal image kept to measure, with the same bootstrap by physical part as the whole measure and a note saying so; a group of Normal images only says it has no defect image to rank.
- On Linux and macOS a data folder the app creates is private to its owner; a folder that already exists keeps its permissions.
- Importing a project archive is refused at once when its files would not fit on the disk, or when one of its JSON files is too large to read, instead of filling the disk or the memory halfway through.
- The folder an export or an import wrote to is written whole (it wraps, never cut) with Copy path, in the card of the export, the details of an import report, the Activity list and the messages of a model or data export.
- The task name no longer wraps one letter per line in Data > Tasks, and a task or job made of images kept to measure says so instead of "0 of 0 labeled".
- After a reload of the Models page, an ONNX export or an export of the data of a version that is still running is followed again, so its message still says where the files went.
- The folder picker of every export dialog has New folder: it makes a folder where you are browsing and chooses it, and it says when the folder browsed already has files (an export needs a new or empty one).
- The Results export dialog now says what it writes for every kind of model: one row per image in results.csv and the details in results.json.
- The export dialogs read the same: one Start exporting button, one destination folder label, and a folder help that points to Browse, then New folder; the note of the version data export names the version instead of showing m{model}, in plain words.
- Exporting an RF-DETR version (detection or instance) to ONNX no longer fails its check when the file takes two encoder proposals of near-equal scores in the other order: the check then runs the network on the same proposals, and still fails when they are not ones the network could take.
- A failed job with a decimal number in its error details no longer makes the job list answer 500.
- Install on a CUDA machine no longer leaves a CPU-only torch in the ML environment: torch and torchvision are installed first from the torch index alone, then the rest from the default index.
- In Label, the Labeled list (and any list opened right after labeling) waits for the labels being saved, so it lists every image just labeled instead of only the first.
- Browser end-to-end tests (Playwright, Chromium) run in their own CI job: they create a project of each type, import images, label in each type, walk the review of suggested boxes and shapes, check that the counts of Overview, Data and Label agree and that the arrow keys, navigation memory, selection and the language switch work, open every screen without console errors, and check that no Portuguese screen shows an English text. The `e2e` extra is not offered as an installable extra.
- A resumed run keeps its whole duration: Activity adds the time of the attempts before a restart, and a clean stop no longer uses up the one restart a job gets after a crash (a job written before the counter keeps the restart it already used).
- The Models page of a detection or segmentation type opens at once on a large project: the boxes and shapes per class of the learn state come from the label index instead of reading every label file. The first start after the update reads the label files with objects once to add the boxes that are not examples to the index.
- The Curation screen opens faster on a large project: the image health measures and the listing of the image folders are read again only when they change.
- Curation stores the label check and reads it again while the labels and the embeddings are unchanged, so a visit to a large project no longer checks every labelled image again; a large project is checked again by a light job (shown in the activity panel) while the list shows the previous check, and the possible mislabels load a page at a time as the list scrolls.
- Texts: the reject button names “To label” in quotes, and Portuguese uses one verb (gravar) for files and suggestions written.
- Activity names every job as one action in the same style ("Importing images", "Exporting the dataset", "Installing SAM 2.1"), and a step of a bigger action, such as the reading of the images a learning or a suggestion waits for, is named as that action instead of "Reading the images".
- The Activity panel and its button rewrite their texts when the language changes, without a reload.
- Activity page: the jobs that run or wait have their progress bar and Cancel, as in the top-bar panel, and the chip is named "Running and waiting" like the panel.
- The header Activity button opens a small panel on any screen with the running and waiting jobs (progress, time left, Cancel), the last 3 that ended and a link to all activity; it reads the queue only while open.
- The Activity panel names the project an import of a project made once it is done, and the Classes section of Settings says "Next: Import images" once the project has classes and no images.
- Activity rows for learning and model exports now open their own run or version.
- Activity rows of a finished learning or training say the version it made, and a finished row that was resumed after a restart keeps the note.
- Anomaly Label: the help, the empty strip and the Info panel explain Normal, the M map and the D region; the map
  starts at 40% opacity with an opacity slider in its legend, which sits beside the image; the defect region is a
  light tint with an outline, so a thin crack stays visible, and an empty mask says "No defect in this mask".
- Label: an imported label says "imported" in Info, the size under the file name and the reason on the map button follow a live language switch, the map and mask buttons expose their keys, and Enter or A pressed while the next suggestion loads says to wait instead of doing nothing.
- Evaluate of an anomaly version now says when images were kept to measure after it learned, and asks to learn again to measure a new version on them.
- Label: anomaly types can order the suggestions to review by how different each image is from Normal, Reject in a two-class anomaly type answers with the other class (with a separate Send to To label), and defect-labeled images keep their map from the learning.
- Answering a suggestion on the Label screen no longer shows "Saved" on the next image that opens.
- The API answers 422 for a version number below 1, for a notes list that asks for a job without its task, and for a measure that names a version in its body.
- Exporting a project archive reads the card of each model version once, so the export and its preview stay fast for versions with many files.
- Importing a project archive refuses a manifest larger than 64 MB before reading it, and a file whose size differs from the manifest before inflating it, so a small crafted archive cannot exhaust memory.
- Importing a project archive whose manifest has malformed types or skipped counts is refused as invalid, and a failure at the start or end of an import leaves no project behind. An exported archive is never named after a name Windows reserves (such as CON) and never overwrites a file created during the export.
- Importing a project archive refuses image records and model cards that name files outside the image store or the version folder, so a crafted archive cannot make the app read, export or delete other files.
- A project archive no longer changes ids or longer words that contain the user name; the name is replaced only as a whole word.
- The dependency audit skips a Pillow advisory about ImageMath, which the app does not use and which has no fixed release yet.
- Learn again on its own now works for a type of classes whose newest version was fine-tuned: it trains that family again with the same variant and parameters, instead of stopping with a damaged-file error. The run log of a fine-tuning says whether a person or the automatic learning started it.
- Label: "Accept as they are" closes with a message that has Undo, and Ctrl + Z takes the whole batch back; the sample has keys (1 right, 2 wrong, arrows), a "Mark the others right" button and a size that follows the batch.
- The card of a running training counts batches (not images) and the download of the weights stays in MB after the training starts.
- The click-to-segment bench places its clicks inside a photo turned by its EXIF orientation, as the encoder sees it.
- The box editor no longer redraws every box when the pointer moves from one box to another: only the two boxes that changed are redrawn, and the chip checks read all positions before writing, so hovering stays smooth on images with hundreds of boxes.
- The card "Labels" of Overview shows the same rows for a type of boxes as for classification: labeled by a person, suggestions with their levels, to label, not checked and flagged, counted in images.
- The version card of boxes or masks says why no suggestion can be Likely yet and what would help.
- Label: select several boxes with Shift or Ctrl + click (on the image or in the list) or Ctrl + A, then move, nudge, delete or change the class of all of them in one step.
- Label: Shift and a drag on empty space selects the boxes inside the area.
- By group no longer shows a mAP50 for a version of boxes whose headline is withheld, and the next step of Evaluate names the classes that lack reference boxes.
- Canceling a waiting job that was resumed after a restart now removes its leftover run folder.
- A job you asked to cancel says Canceling in Activity and on the export, archive, example download, comparison, measure, learning and training cards (the Runs list says Stopping) until it stops, also after the page is reloaded, and it does not run again when the application starts after closing while it was stopping.
- Internal: the run, version card, comparison and split preview routes have response models; their answers are unchanged.
- `changelog.py preview` and `notes` write UTF-8 on Windows when the output is redirected, so the notes can be previewed and saved.
- While checking labels, the check bar is one row (the sentence on the keys moved behind a ? at its end), the review row keeps only the Check labels button, on classes and anomaly the label of the image joins the name row, and the bottom bar of boxes and shapes no longer wraps at 1440 and 1920 px.
- Check labels: a flag counts as an answer, so a flagged image is checked and leaves the walk (it keeps its flag); one Ctrl + Z takes the flag and the check back; a new class filter counts the walk from 0.
- In Check labels, Ctrl+Z now takes back the last confirm in its turn among the other changes: the image comes back into the list, opens, and the progress goes down. Undoing a class change made while checking also brings its image back.
- CI: the macOS tests run in their own workflow, so a macOS runner that GitHub does not grant no longer turns the status of `main` red; `ci` keeps Linux and Windows, without coverage tracing on Windows (the Linux job keeps the coverage gate). Every CI, release and image job has a time limit, so a hung job fails in minutes instead of holding its runner for six hours, and the main tests job prints the 20 slowest tests.
- Evaluate shows the precision and F1 of each class, with their interval, next to its recall.
- Removing the label of an image that has none no longer raises its revision, so another tab stays up to date.
- The terminal can make a version current (`versions --current N`) and write suggestions for the images added since with `suggest`, and the "nothing new" hint points to them instead of a copy of the version.
- CLI: `learn` of boxes or shapes leaves the family and the variant to the server, as the app does: the
  matching family, in the variant of the device, unless `--family` or `--variant` says.
- `continuous-learning --help`, `--version`, `stop` and the commands that ask a running server start without reading the web app: it is read only when a command has to run the app itself.
- The command line shows more: `versions` lists the measure of each version (value, interval and n), `suggest` says how many images got a suggestion (or that none was new), and the summary of a labeled import counts only the images newly kept to measure, so a repeated import no longer overcounts.
- A command that runs the app inside itself no longer prints raw error codes and paths before the translated message.
- Stopping the app waits for its Label workers and job lanes together within one deadline, so a learning that can resume goes back to the queue instead of being cut.
- Selecting a cluster of the similarity map reads only the layout of the map, not the labels, groups and tasks of every image, so it stays quick on large projects.
- App settings: the Components tab shows the same "could not reach the app" line as Storage, with Try again, when the app cannot be read; Storage has Try again too.
- Label (boxes): after Copy previous the header says "Not saved yet" until Keep or Undo, and the tooltip of the button no longer stays on screen after Undo.
- The preview of a labeled import counts an image with several classes once in its totals and summary, and still counts it in each class.
- Back from Label returns to the same place in Curation: the check, the scope, the selection, the open gallery and the image.
- Each quality check of Curation (Blurry, Dark or bright, Odd shape, Unusable) now has "Select the N images" for everything under the current limits, with the usual action bar after it.
- Curation: the chips on the thumbnails and the labels of the scope and the checks follow the language when it changes.
- Curation counts the duplicates, similar images and leaks on the server and reads their groups a page at a time, so a large project no longer sends every group at once.
- Curation: **Open in Label** from the lightbox of a gallery now opens the Label screen; the gallery closes when the screen changes instead of staying over it.
- Curation reads the health chips only for the images the grid shows, so a large project no longer sends every flagged image with each health answer.
- Curation: Check the images shows its progress (waiting, then images done of total) with the button off and the tiles marked Running, also after a reload or a visit to another screen.
- Data and Curation draw less in passing: the Tasks tab shows no "0" while its tasks load, the Curation map card appears once the map is read (no toolbar over an empty frame first), the empty state before the embeddings is left aligned like the others, the Regions panel no longer says twice what a region is, and the import report names the refused files ("2 files refused").
- Internal: the curation API tests wait longer for the map job on a loaded machine.
- Curation stops waiting for a job when you leave the screen, so Projects no longer fires job requests in the background.
- Internal: the similarity map, health, findings, regions and text search routes of Curation have response models; their answers are unchanged.
- A managed environment of the models that lost files it needs (its pip) no longer fails every installation with "try again": the installation says it is damaged and points to Rebuild, and making the environment makes it again.
- Removing a network, clearing caches and adding an example no longer fail when one project is damaged; a project with a damaged data file keeps its name reserved.
- After "Select all", Set class, Tags, Flag and Keep to measure now reach every selected image, not only the ones already loaded in the grid; selections above 10,000 images are sent in pieces.
- Data and Curation: the header no longer mixes the filtered count with the labeled count of the whole project; Clear selection stays on the first row of the selection bar; the Tasks table fits at 1024 px; a small picture is enlarged in the lightbox (up to four times); the import report has one toggle for its lists; Curation tiles bring their panel into view, the gallery says Back, and pt keeps Clustering; the page is drawn in the language the user chose from the first paint.
- Data: a page of images that failed waits for Try again instead of being asked again at every scroll, so the message no longer flashes; the message says when the app cannot be reached, and Try again also loads the thumbnails that did not come.
- The Data header no longer says "No images" while the first page loads, the search box keeps its placeholder with a filter chip, and the open filter panel is the only place showing the class chip.
- A dialog whose buttons sit in its body (the class picker) no longer ends with an empty strip.
- Splitting a dataset with many classes is faster, and a labeled CSV larger than 1 GB is refused instead of read whole.
- A YOLO-seg folder with a label file that is not text is still read (the file is listed), a `data.yaml` with quoted commas or an inline map of names is read correctly, and a detection example may have a single class.
- The task or job shown in the Data grid is kept in the address (?task=2&job=3), so a reload or a copied link opens the same images.
- Data > Images has a sort next to Filters: date added, file name (numbers compared as numbers), image size or file size, with an arrow for the direction. The server sorts (`order_by` and `descending` of `GET .../images`), so paging a project of a hundred thousand images keeps the order and stays fast; the address keeps the sort and the file name search for a reload, a link and Back, and a reload opens the tab that was in use.
- Internal: the Data page test follows the tasks count that stays empty until the tasks are read.
- Deleting a project or a trash copy for good now says when another program keeps a file open, instead of reporting success.
- The dictionary of texts is kept by the browser (an `ETag` answers 304 with no body when it did not change) and the JSON answers of the API are sent compressed, so a reload no longer downloads 357 KB of text each time.
- The container image carries the project licence, NOTICE and the third-party notices, and the notices describe the base image.
- More browser end-to-end tests: Geometry issues and back, the lightbox arrows, Data and Curation "Open in Label" and back; the counts test waits for the page instead of a fixed time.
- EfficientAD is now shown as research-only: its penalty images (Imagenette, a subset of ImageNet) come under the ImageNet terms of non-commercial research, not Apache-2.0, and the consent shows them.
- Embeddings read large JPEG photos at a reduced scale, so each image is decoded more than twice as fast.
- Evaluate with no images kept to measure says why and the two ways in one paragraph, the Overview of a project without description shows only its types, and the colour button of a new class shows the swatch alone under its Color label.
- Evaluate no longer asks to learn again when the gap is images left out as nearly the same as an example; it names the classes that are short because of them and asks to keep more images of those classes to measure.
- Evaluate: a class short of images to measure in a classification project no longer speaks of reference boxes.
- A project made from an example is removed again when its import cannot start, so no empty project is left.
- Export follow-ups: the ONNX export closes its dialog at Start and remembers its folder for each project, the folder picker buttons are styled like the others, a version data export no longer says it is working once for each time the Versions tab was opened, and the COCO and YOLO help says that images/ holds every image of the scope while the annotations list the labeled ones.
- The ONNX export dialog has a Browse button, the model.json shapes name the batch dimension as the ONNX graph does, the labeled-folder path is selected on open, an import that already keeps images to measure teaches from all by default, and a LabelMe folder no longer lists the manifest of an export as unreadable.
- Data: every Export item of the header passes the grid selection, so The current selection is available and chosen when images are selected.
- A version that does not export to ONNX shows a disabled Export to ONNX with the reason, and a queued learning step says how many jobs run before it.
- The export dialog lists the weights of the versions without walking every file of the project, so it opens quickly on a large project.
- A version offers Export only when the app can export it to ONNX (a detector without its weights no longer offers it).
- The first page answers fast after the app starts: the routes, the template, the static build and the texts are prepared while the app starts, not by the first visit.
- In Label, Shift + M flags the image (or removes the flag) at once and says so with an Undo; the Info tab no longer repeats the heading above the Flag button.
- Times and percentages with a tenth are written in the language of the interface.
- Removing images for good while another project imports the same pictures no longer deletes the files that import reuses; they are freed by the next store clean.
- The list of geometry issues comes by page, with the counts of every image with issues.
- Geometry check thresholds edited by hand outside their range now fall back to the defaults.
- Where a class is said to be under the goal (Models > Train, Label), the sentence now says the unit of the goal, images, so it no longer reads against the box counts listed above it.
- The Curation health tiles and thresholds are counted by the server for the chosen task.
- The Curation health answer builds the paths of the originals as plain strings, so a large project opens in a fraction of the time.
- The image health lists on the Curation screen load a page at a time as you scroll, so large projects open them quickly.
- Curation health measures a 16-bit, 32-bit, float or transparent image as the app shows it, so a sensor picture is no longer flagged as a white, flat and blurry frame; images measured before are measured again once.
- A job started while caches, a project or excluded images are being cleared now waits until that ends, so it never reads files being removed.
- The Info tab of Label shows the folder a file came from (a subfolder of an upload, or the folder of an imported path), so files with the same name from different folders can be told apart.
- The notice of an ended project import or export shows once, and goes away when the imported project is deleted.
- An imported project that never had images no longer says the app already had them.
- A labeled import that teaches from a few keeps a margin above the floor of the measure in each class that can spare it, and the preview names the classes that still keep too few images to measure.
- Importing a project archive no longer hangs when its project name differs from an existing one only by Unicode composition; the import picks the next free name.
- A large import with labels no longer stays at 100% for minutes while its report counts geometry issues, and the project file is parsed once instead of once per image.
- The details of an import report from a folder no longer name the folder above the Source line that gives its whole path; the line keeps the date and the task.
- Opening a detection, segmentation or anomaly project no longer moves its "Updated" time when nothing changed.
- An image that disappears or is locked while an import copies it is listed as unreadable instead of stopping the whole import.
- An installation of a component, or the rebuild of the environment, that stops because the disk is full says so and points to the caches that can be cleared; a rebuild that fails without a connection, without git or by taking too long says why too.
- Internal: the answers of the Curation, by-group, version, threshold, trash and archive-preview routes are described in the API schema, and the geometry issues of a screen, the filters of the image list and the making of a project from a template moved out of the web layer.
- Internal: the box, Label, review and shape modules of the front end moved into their own folders with their tests, and the code that was copied between screens (key caps, the acceptance buttons dock, the delay helper, the ticks of a paged list, the Cancel button of a followed job, the Enter handler and texts of the import dialogs, the box size text, the summary of a Label scope, the review walk) is shared; the types, their traits and their label groups come from one table, kept equal to the server's by a test.
- Intervals read "low–high" the same way on Evaluate, Runs and Compare, and the Likely counts of Evaluate and the suggestion counts are two sentences instead of one.
- The Issues chip of Data and Label asks the server only for the count of images with geometry issues.
- A job that goes back to the queue when the app closes no longer shows the progress of its first run.
- Fine-tuning a classification model has a second action next to Cancel, "Stop and keep the best epoch": once an epoch was checked it ends the training there and makes a version from the best epoch so far (measured like any version), instead of throwing the trained epochs away. Cancel still makes nothing.
- Label at 900 to 1099 px wide (1024 x 768): the classes and the list of images stay beside the image instead of falling below it.
- Anomaly Label: the goal line is the one number of Normal images to reach, Learn names no count at zero, the map says why a labeled image has none, the Defect region tool hides on an image with no mask, and a new version with nothing to suggest for is taken at once.
- Label says how to change image while a box is selected or a suggestion is corrected: Esc lets go of it, then ← and → change image.
- The label check votes from the nearest images a block of rows at a time, so its memory no longer grows with the square of the labeled images.
- Label: in classification the Full screen button no longer names the F key (F searches classes); the side tab is remembered per project; long class names in the Classes list are cut with an ellipsis instead of wrapping.
- Label (detection and segmentation): the tag, flag and comparison texts, the polygon options and the mask brush follow a live language switch; a segmentation project says shapes in the filmstrip; the Boxes tab shows the size on its own line so the row buttons never cover it; Mark complete keeps one text and `aria-pressed`, and its title matches the state; the Classes count reads "n img"; a new box says which class it gets; Copy previous says when the image has another shape and the boxes were stretched; a run of arrow-key presses is one undo step; "Go to the next image after labeling" shows under every tab; Portuguese box and shape descriptions use the feminine form.
- Label: the last image of a project shows "Labeled as ..." right after it is labeled, and an image removed elsewhere leaves the list with its whole message and the next image opens.
- Label: deleting the last shape of a Complete image takes the Complete mark off instead of turning it into No object; a message offers No object, and Ctrl+Z puts back the shapes and the mark.
- Label with no classes and no images names both steps and its link opens Settings at the classes; the side list keeps the class chip whole at 1024 px; the Curation viewer offers the flag with its note and the tags like the viewer of Data.
- Label: the empty states (no classes, no images, all kept) follow the language when it changes, in every editor.
- Label: after a learning the end-of-list note offers the suggestions on their own segment; Data's "Review these in Label" with Show everything opens every image; the anomaly Normal-image messages name one number for suggestions and say that learning before it suggests nothing.
- Label keeps the image frame the same size from one image to the next: the notes, the copied-shapes bar and the geometry warning float over the top of the image, and the image takes the height the window leaves, so the bottom bar stays in view at 1366 x 768 in every type, with Check labels on too.
- Label keeps the geometry strip's room while the next image is read, so the image no longer grows and shrinks back on each image change, and it never shows the issues of the image before.
- Label goes back to the image that was open when Geometry issues is pressed again, not to the last image of the issues list.
- On the Label screen, an image kept to measure says so in one short line of the strip above the image, so the image no longer moves between images, and Show suggestion appears only once a version can suggest.
- Label keeps its place in the address: Back, Forward, a reload and the Label link of the sidebar open the same image again, with the same segment, Show everything or Check labels (and its choice of images); when the image left the list, the one now at its place opens.
- Label shows an image kept to measure as such however it was opened, Open in Label of Data included, and says that choosing a class makes it an example and takes it out of the measure.
- On the Label screen, Escape in the class search and Escape or Enter in the note box give the keys back to the image in one press.
- Label: after Go to and Enter the keys label the opened image again; the shortcuts list shows one row per meaning.
- Label: Learn ends the first row of the header in every state, its reason shows whole on up to two lines, the button says "Learn again" or "Learn again · N new" without a version name, and the folded version line no longer repeats the examples of the details.
- Showing the new suggestions after learning opens Suggestions to review when no image is left to label, and an empty To label list points to the suggestions waiting for review.
- Label: each class row has an eye-off button that marks the class as not here on the image (same as N), and a marked class shows muted with "not here" in the Classes tab.
- Open in Label from Data opens the image on the whole project and leaves the task chosen in Label as it is; Label without a task in the address goes back to the chosen task only while it has images to label, and a link with a segment keeps the whole project.
- Large projects stay responsive while the labeling pace and the review of a round are computed, and an unknown annotation type gives a clear "type not found" error.
- Label: the classification tool rail no longer shows a Classify button that is always on and switches nothing.
- Label: "Suggestions to review" before any suggestion shows only the "Learn first" empty state, without level chips, Order or a second note.
- Label: the SAM candidate list opens beside the whole object (right, left, below, above, else the bottom-right corner), points show no remove hint while it is open or right after a click, the pill says when the weights download, and the engine buttons have no licence tooltip.
- Label shows Saved only after a change on an image that has a label, and stopping Check labels stays on the image on screen; the position names its list, and the messages sit over the side panel, two at most.
- Label (segmentation): the click-to-segment hint uses "·" like the other hints and no longer lists the negative click twice, its Discard button has a title with the Esc key, and the hint strip is only as tall as its text; the multi-select line is short enough to read; the Eraser tool hides "New object"; the empty Shapes tab and the active tool say the same thing; the keys list names Space, the negative click and the SAM box and tells which of the two E keys applies; the Help describes boxes or shapes for the type of the project; Portuguese notes on a shape use "#".
- Label, segmentation: a selected or hovered mask has no frame around its box any more (its own outline shows it), a geometry issue outlines a polygon along its contour and a mask with four corners instead of a box, and a polygon with many close vertices gets small handles, so the object stays visible.
- Shift + drag draws the selection area wherever it starts, on a box or a shape too, so area selection works on dense images; Shift + click still adds or takes out the box or shape under the pointer.
- Label shows the image in a short window, such as a page zoomed to 200%: the class picker scrolls with the page instead of covering it.
- Label: on a thumbnail the class name of a label accepted in a batch shows in full (the tooltip says it), a box tag that would cover another box moves inside its box instead of hiding, the list heading names the list shown without repeating the number of its tab, and one class chip has only its x to clear it.
- Label (detection and segmentation): the shortcuts list says that Tab goes to the next suggestion first, and [ and ] keep moving the suggestion slider; the Check labels tooltip says what it is for (labels nobody has confirmed yet).
- Label: boxes, shapes and suggestions share one tag, flush on the corner of the outline, 12 px on 16 px, with the class name only (the place in the list and the source show on the selected or hovered shape). Outlines are 2 px, 3 px when hovered, and 3 px with a white halo when selected, so a selected group stands out. Every shape has a tag, the small ones too, and a tag that would cover another one folds into a colour tick until hovered.
- Label and Data: Check labels and Geometry problems stay out of sight while there is nothing labeled or nothing to fix.
- Label of boxes and shapes: when the open image leaves the project (the trash, another tab), the whole message shows in a toast, the image leaves the list and the next one opens.
- Settings counts the labeled images of a type by the same rule as Label: an image with only a class marked absent, or boxes not marked complete, is in progress.
- Pages, dialogs and the Storage card of App settings stop following the language once they are closed or left, so repeated visits to App settings no longer pile up listeners.
- The projects list draws sooner: each project page and its components load the first time the page opens.
- One name for the main learning button in every type: "Learn from N examples" (classification and fine-tuning), "Learn from N Normal images" (anomaly), "Learn from N boxes" (detection), with the same words in the shortcuts, links and notices that point to it (pt: "Aprender com N exemplos").
- The learn panel shows no byte count or full bar while the model loads after its weights came, only 'Loading the model'.
- The Learn panel reads only the model families of its annotation type to know whether it can learn, instead of the whole catalogue.
- Opening Data, Label, Models or Evaluate on a large boxes, polygons or masks project no longer re-reads every label, and other requests and saves no longer wait for that read.
- The licence table lists every shipped model family, the fridge example names the repository as the source of its licence, and the test environment declares PyYAML.
- Licence texts follow the language of the interface: the English phrases of the manifests ("not stated by torchvision", the DEIMv2 and ImageNet terms) are translated wherever a licence is shown, and the AnomalyDINO source link points to the live repository.
- The Data viewer keeps the thumbnail on screen until the original is decoded, so a very large image no longer shows a blank stage.
- The Data lightbox shows the picture at its final size at once: the thumbnail takes the place of the original, which only makes it sharper.
- The Data lightbox shows a very large image at the size of a screen: the server makes a 2560 px JPEG of it once and keeps it in the cache (freed with the image), so the picture appears quickly and is never sent whole; a smaller image is shown as before.
- Mask files with an alpha channel, class numbers written with characters such as "²", and CVAT masks with a box far larger than the image are refused or read instead of stopping the scan.
- The measure of separate masks now shows a small-sample warning and whether the reference lists every object, as the box measure does.
- The mask review bar says why no suggestion can be Likely yet and what would help, as the box review does.
- Label (masks): the selected mask is named with its number in the Shapes list ("Crack #2"), and the size of a mask in several parts stays on one line.
- The mask review test lines fit the line limit.
- The matching families of detection and instances no longer suggest the parts of an object next to the object, nor the background around objects.
- A class the version learned with no image (or mask) kept to measure is now listed in the measure at 0, and the
  version gets no headline number, as the Train panel says.
- Repository rules: every stylesheet and template needs its mirror test file (a list of the files without one can only shrink).
- A managed ML environment whose `state.json` predates the format version is read without a warning and rewritten once in the current format.
- Models and Evaluate: the learn-again row of boxes is no longer left hidden in the page of the other types; the This run card stays in view on a wide screen; a class with no boxes kept to measure has no See errors button; By group says when an anomaly group has one side only; the CNN group description matches what it lists; the ONNX export help describes what happens when the component is missing.
- Models, Evaluate and the project Settings no longer repeat the project name under the title (the breadcrumb names it), the short start of Train counts the examples once and says the weights are downloaded the first time without repeating it, and the family column of Runs and Versions reads whole on a normal width.
- In a project with several classes per image, `labels.csv` lists every class of an image joined by `;` and writes `_none` for an image with none of the classes, which the CSV import reads back, together with the images kept to measure; a CSV class cell may hold several names joined by `;`, and the preview counts those rows. Folders, training sets (an images folder with a labels.csv per part, "None of these" apart), the train, validation and test split and project archives keep every class of each image and the None of these images.
- Label: multi-label projects toggle classes with a click or their number key, mark an image as None of these (Shift + 0), accept the whole suggested set, and "Not <class>" takes one class out of a suggested set while the others stay to accept (Undo gives the set back); a rejected class never returns to the suggestion of that image. The Data grid tiles and the lightbox show every class.
- A classification project with several classes per image learns one yes/no answer per class with its own threshold and suggests the set of classes of each image (or none of them); the Models card and the Learn help say so. Images with several classes can be kept to measure and turned back into examples with all their classes.
- Evaluate, Runs, Models and Learn show the scores of a multi-label version: recall, precision, F1, AP and threshold of each class, and micro-F1, macro-F1, mAP, exact match and Hamming loss once every class has enough images kept to measure. Images kept to measure that are nearly the same as an example are left out and counted; the learning curve uses the micro-F1 and Evaluate says why the Likely level and By group cards do not apply; the micro-F1 is a plain value in Runs and the run card, since it has no interval. Compare weighs two multi-label versions on macro-F1 with a paired interval of the difference, plain micro-F1 and exact match; a multi-label version and one of one class per image are not compared.
- Classification projects can let an image have several classes: choose it when creating the project, or in Settings while the type has no labels; templates and archives keep the choice. An image keeps every class it is given, completing it with no class records "none of these", and counts, readiness, Models > Train and class filters count each class (an image once in a total).
- New project opens at once with the name field focused (keys typed right away are kept), "Start from" lists the projects newest first, a name another project has stays refused when a source is picked, and the type chips count only the projects the search finds.
- New project: every annotation type can be chosen again; none shows as "Arrives later".
- The base install no longer pulls in the system keyring package, which nothing used.
- Overview Labels gets an Open notes row like Flagged, the Open notes chip sits next to Flagged in Data, and flag and note say how they differ.
- Imports of boxes, polygons and masks keep the same margin above the floor of the measure as classification, and
  their preview names the classes that still keep too few to measure.
- A job is read by one poller per page, every half second at first and every one to two seconds on a long learning, and the runs list is read every two seconds, so a running learn no longer sends several requests a second.
- API: the caches have one route, `/api/storage`. Its report also lists each weights file and the embeddings of
  each project, `POST /api/storage/embeddings/clear?project=<id>` clears one project, and every clear answers
  the `kind` and the `bytes` it freed. `/api/cache` is gone.
- When an ONNX export is refused because onnx is missing, the export window offers to install onnx and ONNX Runtime and then exports.
- Overview: the next step for boxes and regions names the real control, Mark complete, for an image with nothing to find.
- Data: Show not checked, Show labeled and the other links of Overview that ask for a filter open Data on the Images tab, not on the tab used last.
- The project overview says why Change type is not offered for a type that holds labels or versions, and Models > Train of a project with no images points to Data instead of offering to keep images to measure.
- Overview: the Labels card and the Progress rows keep a readable width on wide screens.
- Overview: "Import images" is the name of the action everywhere, the next step ends at adding the classes when the project already has images, a project with no images shows no Labels card or 0 / 0 bar, "Complete images" has a short explanation, and the long help of the goal is now a tooltip on "Goal per class" with one short sentence above the table.
- A class the person picks or corrects on the Label screen (for example "It is Defect" on an anomaly suggestion), or an image they mark complete, counts as checked by them, so it does not join Check labels; an accepted suggestion still waits.
- The goal card reads the pace of labeling without opening every label of a recent import on each call.
- Deleting a project asks for its name only when it is also deleted for good; Enter confirms and the image line says the files stay on disk.
- Deleting a project now shows a toast with Undo that puts it back, the Projects page has a "Trash (n)" link while the trash holds projects, "Project not found" offers the trash for a deleted project, the focus moves to the next project after a delete, and the Delete dialog counts only the model suggestions waiting for review (those on images kept to measure are not counted).
- A project id in a URL must have the form of a project id (`p0001`); any other spelling, such as a path with backslashes, answers project not found instead of reaching a project under another name.
- Project screens no longer fetch the same project, types, tasks, label summary or jobs two or three times as they load: a read is kept for a second and dropped by any write or a job that ended.
- Projects: the table head stays at the top of its frame, so it no longer covers the first row.
- Back to the projects list keeps the search for the tab and returns to the scroll it was left at.
- The projects list shows "No images yet" for an empty project, keeps the id under the name and no longer squeezes the table for a long name.
- Searching the projects list shows how many projects match in the header, and an empty result offers to clear the search.
- Projects: the sort of the list is kept for the tab, like the search; a new visit starts with the newest first, so a sort chosen once no longer stays marked on later visits.
- The Portuguese overview and label texts call the images kept to measure reservadas para medir, as every other screen does.
- The README says where the logs are and how to remove the app and its data.
- Regions of the similarity map and images ignored in the unknown report are all kept when several are saved at the same time; parallel saves no longer lose each other or reuse a region id.
- CI: release builds pin their packaging tools and keep no repository token on disk, the Docker image is pushed to GHCR only once the release is published, and the image is built on a base pinned by digest.
- A request body with an unknown field, too many image ids or a project name over the limit is refused with a clear error on every route.
- A request body larger than the app reads is refused at once with 413 `request_too_large`, an upload with too many files names the limit (`too_many_files`) instead of an unexpected error, and the masks of one label or review are limited together before they are decoded.
- A fine-tune that resumes from its checkpoint keeps the training seconds done before the stop, so its card reports the whole training time.
- Curation: the "Embedding the images" line shows only once the job is queued, not behind the weights dialog; the tiles and checks draw without waiting for the map of a large type; the Possible mislabels tile says Running while its check runs; the finding chip on a thumbnail of the gallery is visible and no longer sits under the selection box; the clusters of a large set are chosen on a sample, so the first map of tens of thousands of images no longer takes minutes. Versions count their examples in images like Runs. Finished jobs in Activity use a past title ("Images imported"). The folded model line no longer repeats the version when opened.
- Accepting the likely suggestions, the bound of a checked sample, emptying the review queue and getting images ready for click-to-segment now answer 404 for a project, type or image that does not exist, before anything is queued or written.
- Internal: the queued learnings of the Runs list, the review queue and the role switch of Curation are worked out in the ML layer instead of the routes.
- A job sent back to the queue when the app closes is now marked as started again.
- While a version learns, the run card and the learn panel show the model weights download in MB and say the model is loading once the weights are in, instead of a count of images that stays put.
- A detection by example that is running shows, in its card in Runs, how many images are done and the time left, as the Train card does.
- Reading the runs of a type no longer writes: run logs are brought up to date when the app starts, when a project is imported and when a job ends.
- Moving to another image in click-to-segment stops the encoding queued for the image left, so the image on screen no longer waits behind skipped ones.
- Label (SAM): the network picker shows a licence chip only for research-only weights (the licence stays in the tooltip), and the progress pill shows its whole sentence with Cancel on one line.
- Click-to-segment keeps the SAM encoder loaded between images, so each new image costs only its encoding instead of reloading the network.
- The source archive of a release holds the tests, docs, tools, changelog and constraints whatever the build tool version, and the release checks it.
- The command line and the health check of the Docker image reach the local server directly, even when a proxy is set in the environment, so no request or answer goes to the proxy.
- Every answer now tells the browser that only the application's own pages may load its images and API answers, and that another site keeps no handle on a window of the application.
- The server now refuses a read of its API that the browser marks as made by a page of another site, so such a page cannot make it list a network folder through an image.
- Test: the version setups of the models API and segmentation measure tests are built once per process and copied for each test.
- Select all shown stays and reads Clear selection while every shown image is selected; a second click clears it.
- The ids that a selection of Curation gives stop at what the action routes accept, and the answer says when the selection holds more.
- Pressing Ctrl+C on `continuous-learning serve` stops the app quietly, without a traceback.
- `serve --host 0.0.0.0` is refused outside the Docker image (which sets `CONTINUOUS_LEARNING_CONTAINER=1`), and inside it the server warns at start that the API has no authentication and its port must be published on 127.0.0.1 of the host only.
- `serve` checks the port before it opens the workspace: a port taken by another program gives one translated line and exit code 1, and creates no data folder.
- Settings, Activity and Trash: the anomaly Classes intro says Normal is built in, pt says miniaturas everywhere, the Settings help names instructions and annotation types, Trash offers Try again, a restored project has an Open project link, tab titles follow one rule, the Activity page rows put result, time and date on one line, a waiting export names its folder, and the Activity tooltip hides while the panel is open.
- Starting: the first screen and the placeholders of the pages say Loading… in words (the first one when the start takes more than a moment), and the page no longer reads the whole static folder on every request (the first paint waited seconds for it on a slow disk). `serve` on a port where this app already runs says so and gives its address; the README describes `stop` and says that only `trash purge` deletes data for good.
- App settings opens General from its own address, and each tab reads its data the first time it is shown.
- Settings counts each annotation type out of its own images: the images kept to measure belong only to the type they were kept for.
- Settings lists again the annotation types that can be added to a project.
- A damaged mask (a bad run-length size, a label without its PNG, an empty file) now gives a clear error instead of a server error, and restoring a label from its backup keeps its masks.
- Label: polygons and masks can be selected together too (Shift or Ctrl + click, the list, Ctrl + A) and then moved, deleted or given a class in one step.
- Label: Shift and a drag on empty space also selects the polygons and masks inside the area (Select tool).
- Segmentation: masks move with the other selected shapes when dragged or nudged, the selection stops as one unit at the edge of the image, and the arrows move a single selected mask; each move is one undo step.
- Screens ask the server once when several parts of a page read the same data at the same time.
- The placeholders of the labeled dataset path fields are short enough to show whole, and the VOC and LabelMe path examples no longer show doubled backslashes.
- A damaged tags, notes, marks, exclusions, views or ignores file, or one written by a newer version, is no longer replaced on the next change; the change is refused and the file is kept.
- A project, its labels and its other files are always shown as last saved, even right after a quick edit, and a project's "Updated" time no longer jumps one second ahead of its edit.
- The toasts that start the embedding of the images, the quality check, the map and the install of the layout library no longer open with "Done": they only say what started, and the embedding says it waits when another job runs first.
- The top bar stays in view while the page scrolls.
- `stop` now ends the server and the processes it started when it does not stop by itself in time, and says so, instead of leaving them running.
- A running job that cannot resume (an export or an import) and is stopped because the app closes now ends as interrupted, as after a crash, instead of Canceled.
- Emptying the trash from Storage now counts the original images and thumbnails it frees, so the size shown matches what left the disk.
- Settings > Storage keeps the name of a weights file readable beside its long detail, and the dialog of a label saved in another tab offers only its two choices.
- Templates now keep the labeling instructions and the class descriptions, and a class named Normal in any case becomes the reserved Normal of the anomaly type.
- Models: the notes of the ConvNeXt or EfficientNet memory family say why it offers two sizes and which families to use for a larger network.
- A tooltip goes away when its control is removed, hidden or covered by a dialog, and the box Label screen reads the class counts again after a conflict between two tabs is settled.
- The ML extras install torch within a tested range (up to 2.15) and torchvision within its matching range, so a new torch release no longer breaks a model family; the weekly job checks the newest torch against that range.
- Models > Train opens on the network, size and parameters of the last run, not on a network that was only browsed in the picker.
- Transparent pixels of an image now show one fixed grey in the thumbnail, in Label and in every model input, instead of the colour the file keeps under them.
- Settings: the Trash tab shows how many projects it holds as soon as Settings opens.
- Restoring a project from the Trash when another project has its name now asks for a new name (proposing "Name (2)") instead of refusing; the API takes an optional `name` and the CLI has `trash restore ID --name NAME`.
- Move to trash no longer waits for a quality check of the images, and the reason shown for a busy project is a sentence for the quality check, the map, the text search and the click-to-segment preparation.
- The type switcher of the top bar lists the types of the project right after Add this type or Change type, with the type the page shows marked as current.
- The annotation types of `GET /api/types` and of a project carry their traits: the shape of the label (`class`, `boxes` or `shapes`), whether they work with masks, and whether a model learns or is trained.
- Every typed folder or file (imports, exports, archives, the CSV of a labeled import) must be a full path: a relative one is refused with `folder_not_absolute` instead of being read from, or written to, where the app runs. The folder of the images of a box or shape import now asks for the same confirmation as the source when it is a system folder or a drive root.
- The interface names the annotation types with the constants of one module instead of string literals.
- Creating a project or adding an annotation type with a type the app does not know now says the type is unknown, and a missing image no longer says that no project has it.
- The version card of a detection or segmentation version counts the images with suggestions, as the labels summary does, and says how many boxes or regions they hold.
- Internal: the coverage, Likely level, errors, segmentation measure, "Don't know" clusters, version history and version note routes have response models; their answers are unchanged.
- The split between teaching and measuring, in labeled imports and when keeping a share to measure, now keeps
  near-duplicate groups whole, so the images kept to measure are not left out as near-copies of an example.
- A failed model run says where its details are: the file logs/app.log in the data folder of the app.
- Two copies of the app started together on a workspace left by a crash can no longer both open it.
- Importing YOLO boxes uses the folder of the images as importing shapes does, and an import that finds no image says why instead of adding nothing.

## 0.5.3 - 2026-12-19

- Anomaly Label no longer shows two different minimums of Normal images: below the images the suggestions need, the learn reason only says how many more to label to learn.
- Classification and anomaly Label offer Accept the Likely (Shift + A): check a sample, then accept every Likely suggestion of the scope as it is.
- Curation: the class share of a cluster and the class count of a selection say they are taken from the images that teach.
- Curation's Excluded check shows every excluded image of the scope, a page at a time, instead of the first 200:
  its count follows the scope, each row has a tick, and Select all reaches every page so Restore brings back the
  whole list.
- Curation opens faster on a large project: the health check lists the folders of the image store once instead of checking every file.
- Curation and Storage: the map has one Fit to view button, the leak sentence agrees in number in pt, and the embeddings cache help and the unused weights confirmation say what happens.
- Data: with one image selected, the selection bar opens it in Label (**Open in Label**) to review its annotation, and coming back to Data shows the same filters, task and job with that image in view; the viewer opens from **View**.
- Data and Overview: the export dialog says how many images kept to measure the export leaves out, the finished export names the format as the menu does, the empty-project hint no longer points below, and Activity and task actions use plain titles.
- Data and Settings read their numbers again after an action: the filter chips, the header and the job ranges
  refresh after Restore, Keep to measure, Move to task and a role change in Curation, and the Storage and Trash
  sections of Settings re-read their counts when opened.
- Data: with one image selected, the selection bar has **View** (the viewer) beside **Open in Label**; "Label N selected" is now **Set class**, Export and Move to trash no longer repeat the count shown in the bar, and on a phone the bar stays above the bottom bar.
- Data: pressing Enter in the Save these filters dialog now saves the view, like the other name dialogs.
- Settings: deleting a class also removes the model suggestions that named it, so those images go back to To label instead of waiting in To review with an empty class.
- The app runs with Docker: a Dockerfile and a compose.yaml (data in a named volume, port on the loopback of
  the host only), and each release publishes the image to GHCR. `serve --host 0.0.0.0` listens on all
  interfaces, for use inside a container.
- The shortcut list says what Shift+M does: it opens the flag control in the Info tab.
- Import: re-importing a classification export (class folders or CSV) puts back the tags of its images.
- Label: Full screen stays in the bottom bar on a desktop while the image list is open, and the bar keeps one row.
- Switching the language on Label rewrites the class goal line, the Note button and the legend of the anomaly map at once.
- Label keeps its image bar on one row and in the window at 1366 x 768, also in Check labels; Mark complete has its own icon, distinct from Done in draw mode; the empty list of a touch screen names no key; Train names a network once.
- The heading of the Label image list counts as the open tab, and follows the labels at once.
- Label opens a large task or job at once: its numbers come counted from the server instead of reading every image
  first, and a task of more than 5,000 images now shows its images per class too.
- Label on a phone: in detection projects the Classes, Boxes, Info and Notes tabs under the image can be reached again.
- Classification and anomaly Label have Redo (button, Ctrl + Y and Ctrl + Shift + Z), as boxes and shapes do.
- Label: Last, First and a typed image number open that image at once in a long list; the image list reads only
  the part around it and the earlier images come as you scroll back.
- Label of boxes and shapes shows a training started in Models > Train, with its progress and Cancel, and keeps Learn and suggest disabled while it runs.
- Label: Open in Label on an image far down a long list in Data opens that image at once, and a list read again
  (a newer version's suggestions) keeps the open image without reading the pages before it.
- On start, suggested boxes and masks of a deleted class are cleared even when another suggestion of the image comes first.
- Suggestions that named a class deleted earlier are cleared when the app starts; they no longer show an empty class in To review.
- On a phone, Remove label stays in the bar under the image for classification and anomaly.
- Projects list: click a column header to sort by it (Name, Type, Classes, Images, Labeled, Updated) and click again to reverse; an arrow shows the order, and a compact sort control stays for the tiles and the phone.
- The `stop` command stops the app running on a port cleanly, only when it works on the same data folder; `serve`, `bench`, `stop` and the API commands take `--home` to choose the data folder of the run, like `CONTINUOUS_LEARNING_HOME`.
- `stop` waits until the server process has ended (and ends the workers it left), so the log files and the data folder are free when it says the app stopped; a browser tab left open no longer keeps the server from exiting.
- Data: the Trash shows a long trash a page at a time, with Previous and Next, and "Select all N images in the
  trash" restores or deletes every image of it, the pages not shown included.
- Import YOLO: images without a label file are imported as background images with no object.

## 0.5.2 - 2026-12-18

- Models > Train no longer shows a raw "weights: none" on a family that downloads no weights, such as boxes from maps.
- Evaluate's box-errors and mask views load the 8-bit view of each image, so 16-bit and TIFF images show there as they do in Label and Boxes.
- The terminal of `serve` shows only the start and stop lines, the warnings and the errors; the line of each request stays in `logs/app.log` (or shows with `--log-level debug`). The Projects page reads every project with its counts in one request instead of three per project.
- Data: the Flagged, Checked, Not checked and Open notes chips and the Flag button follow a change of language at once, with no reload.
- The Curation map toolbar, its zoom buttons and the key list follow a change of language without reloading the page.
- Anomaly: when a goal sets the threshold of a new version, its shares at the threshold are counted with cross-fitting (each image by the threshold the goal gives on the other images kept to measure), and a Likely level that came from a target share right is counted the same way, so neither is measured on the images that chose it.
- Smooth strokes is visible while painting: the ring stays where the brush paints and a dashed line joins it to the pointer it trails; its help says what it does. Fill holes stays one step of Undo (#1777).
- Painting apart from the selected mask makes a new object of the same class; hold Shift to add the stroke to the selected mask, whose row then counts its pieces.
- Curation > Similar says how the images are found (cosine similarity of their image embeddings at 0.90 or more, near-copies left out), and says what was compared when nothing is found.
- The map shows the name of a point at once and asks for its thumbnail only when the pointer rests on it, so sweeping over a large map stays light.
- The image grid of Data and of the map selection keeps only the rows on screen in the page and reads the images by pages as they near the screen, so tens of thousands of images scroll smoothly; the count says the whole list and a bar jumps to a position.
- The Curation map lets you choose how its clusters are made, in Map options: k-means with k chosen by the app (the default), k-means with a chosen k, HDBSCAN or agglomerative (Ward), each with one line of help. HDBSCAN and Ward come with the UMAP layout extra, which now declares scikit-learn; without it they show disabled and say which install adds them.
- Data opens its tabs in the order Images, Curation, Tasks, and the open tab is part of the address (`?tab=curation`), so it can be linked.
- The Label screens have a Note button and a Notes tab: write a note on the image or the selected shape (Shift + T), resolve it, and open the other images of the job that have open notes.
- Data has an “Open notes” filter chip, with its count, that keeps the images with a note still to resolve.
- The task and job rows of the Tasks tab show how many open notes annotators left on their images.
- Annotators can leave notes on an image or on one of its shapes and resolve them later; the API lists, writes and resolves them, and `notes list` lists them from the terminal.
- Boxes and shapes stay inside the image, and a box on the edge of the image is no longer a geometry finding (an object cut by the frame is a normal case). The preview of an import of polygons says how many are clipped to the image (#1770).
- Delete all boxes (or shapes), in the "..." menu of the editor, now asks first and names how many go; Undo still follows it. The toolbar keeps only the delete of the selected object (#1769).
- The box outline in the editor is thin at any zoom (1.5 px, 2 px when selected), drawn outside the box so the edge of the object stays visible; the selected box no longer gets an extra ring (#1768).
- Overview > Progress says in one line what each bar counts and what the goal per class sets.
- Anomaly Evaluate leads with the defect images found and the Normal images flagged at the threshold, with intervals; the image AUROC moves to the details. A new Threshold card chooses the threshold by the defects to catch or the false alarms to accept, previewed on the images kept to measure, and keeps the goal for the next version. A version that misses most defects says so as its next step.
- Data > Export can write the model's answers: each image's answer with its level and score (anomaly score for anomaly) as CSV and JSON, and boxes and shapes as COCO with a score.
- `continuous-learning export --results` writes the model's answers (with `--task` and `--tag`), and `--run-on FOLDER` imports a folder into a new task, answers it and exports its answers in one step.
- Data > Export > Results writes the model's answers for all images, a task or the selection, with their level and score.
- On Windows the log no longer fills with `ConnectionResetError` tracebacks each time the browser closes a connection (a reload, a tab closed).
- Models > Versions of an anomaly, detection or segmentation type no longer asks for the report of "Don't know" images, which exists only for classification (no 422 in the console or the server log).
- Label no longer shows a text key when the only images left are the ones kept to measure: the empty list says how many remain, in the singular or the plural.
- Learning with nothing new (no label changed since the newest version of the same family and settings) no longer adds a copy: the app asks first, with "Learn again anyway", and `learn` says so and exits with an error unless `--again` is given.
- `import shapes --format yolo` reads a labels folder together with `--images-folder`, and a YOLO-seg folder with no labelled image is refused with a clear message instead of finishing with nothing imported.
- Plainer words: each Curation tile says what it finds, the model sizes say what parameters are once, the maturity reads Tested, the Domain group reads For one kind of image, the API address and Python version say they are for developers, and the geometry checks speak of overlapping boxes and mask pieces.
- The command line uses the words of the app: versions are m1, m2, the help says "kept to measure", jobs read "Importing images: 12 of 16", projects list in columns with a header, and a learn that needs weights says to run again with --download.
- Help explains the words met on every screen: the levels of a suggestion, kept to measure, versions, task and job, tag and flag, cluster and region, leak, measure and family, each with a link to its screen.
- Lists in texts read as the language writes them, with "or" or "and" before the last name ("Detection, Segmentation, or Keypoints" / "Detecção, Segmentação ou Pontos-chave").
- Error messages say what happened and what to do in plain words, with no process, file format or setting names, and call the program "the app" and its folder "the data folder" everywhere.
- One rule for taking things away, written in docs/UX.md: Delete/Apagar destroys data ("Delete all boxes"), Remove/Remover keeps it elsewhere ("Remover o rótulo", never "Tirar"), Move to trash for images ("Move 3 images to trash"), Clear for caches.
- pt keeps batch, grid and cluster in English ("um batch de imagens", "no grid") and calls a run "execução" everywhere, as the Runs tab does; the glossary rule test catches "lote", "grade", "agrupamento", "quadro", "época", "etiqueta" and "run".
- Train no longer shows a Device field or sentences about the hardware: the server picks the device. The class colour button shows only the swatch until a colour is chosen, an anomaly version says its threshold was set from the Normal images, and the activity says it is checking the model.
- One name for the images kept to measure: pt always says "reservadas para medir" and en "kept to measure" (no more "guardadas", "held" or "Reference: N images"), and the rule test catches those variants.
- en uses American spelling everywhere ("canceled", "color", "license", "recognize"), as "labeled" already did, and a glossary rule test catches British spellings in en.
- Counts read in the singular for one item in pt and en ("1 image", "1 imagem", "falta 1"): texts choose their words inline by a count with `{n:one|other}`, and a rule test catches a count in front of a plural noun.
- The help of a control that was only a mouse tooltip now also shows on a keyboard focus and on a long press on a touch screen, in one shared tooltip that Escape hides and the pointer can rest on.
- CI: pull requests run the quick tests marked `ml`; main runs them all, with the pinned test weights kept in the Actions cache, and the test that downloads real weights is marked `network`.
- The weights hosted by PyTorch (Mask R-CNN, ResNet) download again: the redirect of download.pytorch.org to download-r2.pytorch.org is allowed.
- The Label header of an anomaly type counts the Normal images against what the suggestions need, never classes under a goal.
- Data > Images draws the boxes and shapes of each image on its thumbnail, in the colors of the classes, with an Outlines switch in the grid toolbar that is remembered per project; the corner mark shows the object count without the polygon icon.
- A new route gives the outlines of the boxes, polygons and masks of many images at once, light enough to draw them on the thumbnails of the grid.
- Evaluate with no images kept to measure: the buttons sit on one row with the primary first, and the link lines up with the text.
- Models > Versions no longer repeats the weights cleanup of App settings: it shows one line with a link to App settings when downloaded weights are used by no version.
- Curation map: each cluster number sits on a plate, beside the outline when it does not fit inside, also for clusters of one or two images; the dots of a small map are larger.
- Data remembers its tab (Tasks, Images, Curation) per project, and the import it last opened on per project; a project never opened in Data starts on Images.
- New project and Change type show the annotation types as cards: an icon, the same name as the type badge
  (Classification, Detection, Segmentation, Anomaly) and the sentence that says what it does.
- On a phone the primary action of Projects (New project) and of the Overview next step comes first, under
  the title.
- Label on a phone: the header is one row (title, task and a ⋯ that shows learning, the goal, the order and Check labels), and the class buttons are a strip fixed above the bottom bar, so an image and its classes fit the screen.
- On a phone the Data header keeps one row: Import, Export and a "more" menu with Trash and Learn.
- Command palette: a light panel with the search box, the results and their keys; no title bar, X or footer, and the kind of a result shows only when the list mixes kinds. Esc and a click outside close it.
- Help: a Read the guide link, the glossary holds terms only (Shift+N stays in the shortcuts) and both lists share one indent.
- App settings is split into sections (General, Shortcuts, Templates, Components, Storage) in a side list, a row of tabs on a phone; the page opens on the section seen last (#1689).
- A project keeps optional labeling instructions and each class an optional description: `PATCH /api/projects/{id}` takes `instructions` and `PATCH .../classes/{class_id}` takes `description`, and both are returned with the project and its classes.
- Settings has a Labeling instructions section, and each class in Settings > Classes gets a Describe button whose text shows under its name.
- Label has an Instructions button that shows the labeling instructions of the project and opens them by itself on the first visit and after they change; a class with a description shows it in its tooltip in the class list.
- Activity keeps the last finished, failed and canceled jobs under the running ones, with chips to filter them, the time each ended, the error of a failed one and a link to the run or page it changed.
- Evaluate > By group: the opening sentence is one plain line about what the groups show.
- Evaluate > Kept to measure: each class bar shows its progress to the floor of the measure, in the warning colour while below it.
- Versions > Compare with: with no verdict, one empty state says what is missing and links to keeping images to measure, with no McNemar line, cards or groups; the verdict box lines up with the selects and cards.
- Models > Versions shows the agreement of the examples as a percentage, named by what it counts.
- Models > Train: the Size cards share the row and a parameter check with its help uses the width of the step, so short help no longer wraps into a narrow column.
- The Label header keeps Learn at the top right for every type: why it is disabled is one short line before it, whole in its tooltip.
- Label > Shapes of a segmentation project shows "#1 · 612 × 286 px" on one line; the number of points is in the tooltip of the row.
- Label of a segmentation project keeps the image bar inside a 1440 x 900 window when an issue strip shows.
- Curation names the action that makes images teach "Use as examples", as Data > Images does.
- Data > Images shows each filter in use as a chip beside the Filters button, with an x that takes only that filter away, and a short sentence beside "Keep some to measure…" says how many images are kept to measure.
- Data > Images keeps its toolbar to two rows: the status segments with Review in Label and the size, then the search, a Filters button with the number of active filters, Select all shown and the count; the task, class, tag and flag filters open in a panel under it (#1677).
- Data > Images has one search field: a menu at its start chooses the file name or the content with one of the backbones, and only that box is shown (#1677).
- Overview: the classes are listed once, in Progress, with Manage classes in its head; a class under the goal links to Data to add images when no image is left to label.
- Projects > Tiles shows a cover on each tile: a 2x2 mosaic of the first images of the project, one image when it has fewer than four, or a placeholder when it has none (#1675).
- Data > Curation before the images are embedded shows one empty state where the map goes, with a single Embed the images button; the map toolbar, the Regions panel and the semantic search wait for the embeddings, and the checks that need them point to the map.
- Overview: with every image labeled and no version yet, the next step is "Ready to learn" and points to Models.
- Docs: the changelog header and changes/README.md name the real path of the changelog tool, tools/dev/changelog.py, and say how a fragment without an issue is named.
- Version: a build that is not exactly a release shows the number of the last release plus its short commit (for example 0.5.1+g1a2b3c4) in --version and in the app, so a development build is no longer mistaken for the release.
- CI: the package check builds the sdist too, which now leaves out the changelog fragments and the GitHub settings, checks that the wheel holds every tracked file of the app, and starts the server from the wheel to request its pages and every static file of the main page.
- CI: the checks install the tested versions of constraints.txt (also attached to each release), and a weekly job runs the tests with the newest release of every dependency, so a breaking release is seen before an install fails.
- Install: the package asks for Python 3.12, the version the tests run on, instead of accepting any newer Python nobody tested.
- CI: a push to main is no longer cancelled by the next push, so every main commit runs the full matrix, macOS included; pull requests still keep only their newest run.
- Release: a tag runs the whole CI first and stops on a red result, the package metadata is checked and carries the README as its description, and the notes of the draft release are the section of the version in CHANGELOG.md instead of a list of pull request titles.
- CI: every GitHub Action is pinned to a commit SHA and the CI token can only read the repository.
- A fine-tune on a small project that runs more epochs than asked (to reach its minimum of training steps) now says so under the epochs of its run, and its version keeps the note.
- Exporting a version learned by example (or derived) now says that its family has no network of its own to export and names the fine-tuning families that export, instead of asking to learn again.
- Each version keeps an editable note (`PUT .../models/{number}/note`), and `GET /api/projects/{id}/version-history` lists, newest first, when each version was made (and whether on its own), made current or deleted, and when learning on its own was switched on or off; the history outlives the jobs of the queue.
- Models > Versions shows the note of each version under its title and in the table, with Add note / Edit note, and Activity has a Versions chip with the history of the versions of the project open.
- App settings has a learning pace: Balanced, the default, leaves the app responsive while a version learns; Fastest gives the learning everything.
- A downloaded network is hashed again before use once its file changed on disk, and a damaged one is downloaded again; Settings has a button that verifies every downloaded network and deletes the damaged ones.
- A model export whose file answers unlike the model fails without writing anything; an export that could not be checked says so, and model.json carries the SHA-256 and size of model.onnx and the app version.
- A training, an import, an export, an install or a weights download is refused before it starts, with a plain message, when the drive has too little free space.
- A failed training, export or other job no longer leaves its run folder behind; folders left from before are removed at start, and Settings lists the job working files with the caches so they can be cleared.
- The data fingerprint of a version of boxes or masks now follows the class and place of every box and mask, so two versions trained on different labels no longer share it.
- Every new version keeps on its card the app version, the versions of the main packages of the ML Python and the pinned weights it started from, and the dialog that exports the data of a version says that the labels are the current ones.
- Fine-tuned instance segmentation versions (RF-DETR and Mask R-CNN) export to ONNX like the detection and region fine-tunes: RF-DETR gives the scores, boxes and mask logits of every query, Mask R-CNN the objects of one image with their masks pasted on it, and `model.json` says how to paste and threshold the masks. Each file is checked against PyTorch in ONNX Runtime before it is delivered (#1643).
- Models > Train of a detection or segmentation project lists every family at once, with its approach and licence, instead of the backbone groups of the classifiers (DINO, CLIP-like, Efficient CNNs), so D-FINE and DEIMv2 are no longer hidden and no tab changes the chosen network.
- The instance segmentation measure gives mask mAP50-95 (the AP averaged over the IoU thresholds 0.50 to 0.95, as COCO) next to mask mAP50, per class too, shown in Evaluate and on the version card.
- Box and instance fine-tuning (D-FINE, DEIMv2, RF-DETR, Mask R-CNN, RF-DETR segmentation) have an Augmentation setting (none, light, strong) with random crop, mirror and colour changes that the boxes and masks follow, and a setting for images with no right side up that adds 90-degree turns and a top-to-bottom mirror; the model card records both.
- YOLO-seg and LabelMe exports write a mask as a simplified outline (the largest tolerance up to 2 px that keeps an IoU of 0.99 with the mask) instead of the pixel staircase; the export dialog offers exact pixel edges.
- Click-to-segment no longer waits behind queued training or prediction jobs: its image encoding runs before them on its device, the pill says how many jobs it still waits for with a link to Runs, and the first mask says the network is loading.
- 16-bit and float images (12-bit X-ray or industrial pictures) are no longer almost black: the thumbnail, the picture in Label and the input of the models use the range of the pixels (0.5 to 99.5 percentiles), and TIFF pictures show in Label.
- An exported image with an EXIF turn or mirror is written upright without the tag, so its pixels match the boxes, shapes and sizes of every format.
- Compare by group judges each group by the paired difference B - A, with the bootstrap and the discordant floor of the verdict of the pair, instead of asking the two intervals not to overlap.
- The learning curve joins only versions measured on the same reference images, names the versions it leaves apart (measured before the images kept to measure changed, or on other images), and its table says what each version was measured on.
- The page loads its modules and stylesheets from addresses that name the build, kept by the browser for a year: a reload makes no request for them, and an update changes every address at once.
- A folder import hashes, copies and makes the thumbnails of its images on several threads (the cores but one), several times faster than before; the order of the images, the progress and the cancel stay as they were.
- A weight or example download stops at its expected size and follows a redirect only over https to the hub, its CDN or the hosts the catalogue downloads from.
- The minimum versions of the dependencies (setuptools for the build, torch, torchvision, Pillow, Starlette, python-multipart, Jinja2, h11, onnx, scikit-learn) and the tested filelock now start at the first release without known vulnerabilities, and CI audits the installed packages.
- Every page and answer of the server now carries a Content-Security-Policy, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff` and `Referrer-Policy: same-origin`: no other site can frame the app, and a page loads scripts and styles only from the server.
- An export of classes with Only the labeled images no longer drops the images kept to measure in silence: the manifest, the job result, the card and the CLI say how many were left out, and the reference option (`--reference`) exports them, under `reference/<class>/` in class folders.
- Models > Train: a way-of-learning filter that hides the chosen family now chooses one it shows (the recommended one and its size), so what is shown selected is what runs.
- `learn --family` and `--variant` now apply to classification and anomaly too: a fine-tuning family of classification trains, and a family that is not one of the type stops with the list of its families.
- The Import, Export, Trash and Learn buttons of the Data header keep their label on one line at any width
  from 768 pixels up; the title and its counts wrap instead.
- A double click on the primary button of a dialog (Create project and the others) or on Mark complete with Go to the next image on sends once and never marks the next image.
- Comments and docstrings no longer cite issue numbers, and two rules keep it so: no issue number in a comment, and a mirror test file for every script of the interface.
- `--port` errors name the option, and a command whose port has no server while another instance holds the workspace says that nothing answers on that port.
- A Trash page in the application settings lists the deleted projects with their name and date, and restores one, deletes one for good or empties the trash; deleting for good frees the image files no project lists. Components and caches gains Empty the trash, and the command line gains `trash list|restore|purge`.
- A project whose project.json, tasks.json or images.json is damaged is listed with the name of that file and can be moved to the trash from the Projects page; a damaged file now answers 409 instead of 500.
- The app now starts when a project's file is damaged; the project is skipped at start, logged, and shown in the list of folders that are not projects.
- The command line imports polygons and masks (`import shapes`), lists the versions of a type (`versions`) and exports a training set (`export --training-set`) or a version in ONNX (`export --model N`), all through the API (#1588).
- Each annotation format (COCO, CVAT, YOLO, Pascal VOC, LabelMe, mask PNG) now has one module in `data/formats/` that reads and writes it, and the imports with classes, boxes and polygons share one job skeleton (#1587).
- Answering suggestions is written once for boxes and for polygons and masks: the checks, the write and the undo in Python, and selecting, answering, Accept all, Retry, Undo, the outline and the level toggles in the interface.
- The predict, measure, export and bench jobs run their worker through one helper (`ml/core/operation.py`): the spec, the run folder, the caches after the run and the cancel are written once.
- Every measure names its main metric in `primary` (macro-F1, mAP50, mIoU or the image AUROC), as the comparisons do; a measure written before gets it from its version, and the Models screen reads it instead of guessing from the shape of the data.
- Removed code nothing used: an unused polygon helper, image filter helpers, a list of image states, a text search helper and a CSS class.
- After an upload or a folder import that kept masks with their photos, the Data page asks the class of each pixel value of the masks and what the labels are for, then labels the images; the unused `ml/sam/encode` and `ml/self-check` routes are gone (#1582).
- Classification fine-tuning lives with classification learning (`ml/learning/finetune*.py`), the parts every type shares (`finetune_choice`, `finetune_data`) in `ml/core/`, and the run folder of a job in `ml/core/run_folder.py`.
- Train, Label and Help explain more in plain words: the licence of the DINOv3 weights reads "DINOv3 License" instead of its raw id, the Check labels count and the Shift+N hint have a tooltip, the way filters (Fine-tuning) have one, and Help lists fine-tuning, embedding, Check labels and Shift+N under Terms used in the app (#1578).
- The `export` command has `--reference` to also export the boxes kept to measure, like the checkbox in the app.
- After an import, the Data page opens on the images instead of the tab of the last visit.
- The Data header now says how many images are kept to measure next to the labeled count, so the numbers add up.
- Train and the version screens use plain words: the method, augmentation and how-it-decides choices have names instead of ids, a run names its network by its label, a run started by you says so, and the macro-F1, recall and McNemar texts say what they mean.
- The import report now lists the duplicate and the ignored files with the reason, as it does for the refused ones, and the "See refused files" button no longer overlaps its tile on a narrow window.
- Overview, Label and Models no longer say "About 0.0 images a day" when nothing was labeled in the last 7 days (for example right after an import): the pace line shows only when there is a pace.
- The advice on the fine-tuning row of Models says the wanted verdict once, in lower case inside the sentence, and adds the current verdict only when it is another one.
- The manifests of the fine-tuning and matching families say "checking examples" ("exemplos de conferência") instead of "validation", in pt and en.
- After the app restarts, a fine-tuning that goes again shows no epochs of the first attempt (the status line says "Preparing" until the new one starts), and a stopped run that was restarted no longer says it still makes one version.
- The COCO export of a polygon that crosses itself gives the pixels it fills as `area`, no longer 0.
- The help of the Pascal VOC export says that `difficult` and `truncated` are 1 for a flagged box, as the files hold.
- The detail of a run by example in Runs no longer talks about epochs and checking examples, and a detection run still going is named by mAP50 instead of Macro-F1.
- The server answers /favicon.ico with the icon of the application, so a page load no longer logs a 404.
- The status line by Train names the step of a run by example (reading the images, finding boxes, measuring) instead of staying on "Preparing".
- The hint of the empty Data page of a detection or segmentation project names the button it has ("Import images with boxes", "Import images with polygons or masks") instead of the import of a labeled dataset.
- The preview of an import with polygons or masks counts only the regions the import keeps, and the images it can mark complete, not the ones the import then refuses (outside the image, too thin, a run-length of the wrong size).
- The terminal `learn` now runs a learn round of boxes and shapes (`--type detection` or `segmentation`, with `--family` and `--variant`; the smallest family that matches by example by default) instead of being refused.
- The example project now keeps enough images to measure: its sample is spread over the whole archive, teaches 20 images per class and keeps 80 to measure, so the first version is measured instead of ending in "Not enough data". Overview no longer says only "Up to date" when the current version has no measure: it says so and opens Evaluate.
- pt: "Aprender de novo cria a m{next}" uses the feminine article, as every other text about a version (#1516).
- Smooth scroll in Runs, the progress bar of Check labels and the Learn-again switch now follow the reduced motion setting of the system.
- Settings, Geometry checks: the three fields sit on one line at 1440 px even when a label wraps to two lines.
- On a phone, the info button of Learn again, the breadcrumb links and the link buttons (See all runs, Manage classes) are at least 24 px high (#1513).
- Progress bars of Overview, Data, Label and the text search have an accessible name (#1512).
- Label: Tab no longer traps the keyboard on the image; it walks the boxes (or suggestions) and, at the last one (the first, with Shift), moves on to the next control (#1511).
- "Leave out difficult objects" in Evaluate now also works for polygons and masks. A polygon flagged Difficult is not
  counted as a miss or in n, a mask that matches only it is ignored, and in regions its pixels are not counted; the
  measure reads the saved choice, says how many objects were left out, and a version measured with the other choice
  offers **Measure again**.
- Settings > Shortcuts no longer lets a shortcut be remapped to a single letter (A–Z): on classification Label every letter starts the class search, so the letter is refused with the reason (#1502).
- A shortcut that is a two-key sequence (for example "g d") can again be remapped to a letter: only a shortcut of a single key press clashes with the class search on Label (#1502).
- Settings > Shortcuts now also refuses a key that the Label page already uses (a digit, a tool letter such as S, Shift + 1 to 3 for the flags, the review keys), and names that command; the fixed keys of Label are listed once, in one place that Label's own keyboard reads too.
- Every button in a dialog is at least 44 px high on phones (under 768 px); the desktop size is unchanged (#1492).
- Settings no longer scrolls sideways at 375 px: long component names, ids, folders and the API address now wrap inside the Components and caches, Templates and API address cards (#1481).
- A fine-tuned classification version now turns the saved Likely target into its own level, on its images kept to measure, like the memory and anomaly rounds; its card keeps `likely_level`, and Evaluate says when the target could not be reached.
- The Likely level kept in Evaluate is now used: it is kept as a target share right, and the next classification or anomaly version turns it into its own level on its own images kept to measure and sorts its suggestions into Likely, Uncertain and Don't know with it. When no level reaches the target or the version has too few images kept to measure, it keeps its own level and Evaluate and Label review say so; each version card says which level it used. "View as a table" on the Likely level card and the learning curve is 44 px tall on phones.
- A closed dialog is now removed from the page right away, also in browsers (like the built-in one of the desktop app) that do not fire the close event.
- The training-set split now gives every part at least one image of each class that has 3 or more images, also on tiny sets and with the images kept to measure included, and the preview says plainly when a class cannot be spread.
- Curation: on a wide window the map fills the room left under the head, the checks and the toolbar, so the whole map and its zoom buttons show without scrolling (at least 480 px high).
- Phone: the gallery size buttons (S, M, L) and the Import, Export, Trash and Learn buttons of Data are 44 px tap targets.
- Curation gallery: a cluster or region opens with all its images ticked, so the bar count matches what is shown; Space takes one image out of the group or puts it back, and the bar acts on the ticked images.
- The Curation action bar is Label N, View images, a Role menu (Use to teach, Keep to measure), a More menu (Send to review, Open in Images, Save as region, Create tag) and Exclude N in red.
- Each button and menu item has a one-line help; an item that would change nothing is disabled with its reason, and one that changes only some images says how many ("3 of 10 change").
- "Ensinar com estas" is now "Usar para ensinar", and Save as region moved from the Regions panel to the More menu.
- With the clusters hidden, the empty selection line no longer mentions clusters.
- Clearing the selection with × or Esc also hides the bar when an image of the old selection was still ticked in the grid.
- UX.md describes the whole Curation window: the side column, the widths from a phone to 1920 px, the phone bar with More actions, and a table of the map shortcuts that matches the ? of the map.
- UX.md calls Views Saved filters and describes the tooltips, the help on top and the empty states of Tags and Saved filters; its list of words adds gallery, saved filters, Show clusters, Select and Exclude.
- The pt guide has a section on the Curation window (checks, map, side column, action bar, gallery, widths and the map shortcuts) and on Tags and Saved filters.
- Curation has a full-screen gallery of a cluster, a region or the selection. It opens from View images, a double click on a cluster, Enter on a cluster button or region, or Show images in a region's menu.
- The gallery head has the role chips (Taught, Kept to measure, Unlabeled), the sizes S M L and Back to map. Its bottom is the same action bar as the map, and it shows two columns on a phone.
- In the gallery, a click or Enter opens the lightbox, Space ticks an image, the arrows, Home, End, PgUp and PgDn move, [ and ] change group, and Esc gives the focus back to the group's button.
- A click on an image in the selection grid under the map opens the lightbox.
- On a wide window (1440 px and more) Curation shows the checks as one compact row of chips, the map fills the width and the height of the window, and a side column holds the cluster buttons, the regions and the selection line.
- From 1100 px the map fills the height of the window, never below 520 px; stacked, it stays a square.
- On a phone the checks wrap as chips, so the page never scrolls sideways.
- On a phone the action bar stays above the bottom bar with Label, View and a ⋯ menu, More actions, that holds Role, More, Restore and Exclude.
- The Curation map shows a crosshair on its whole frame for every tool, Pan included and while dragging.
- The hover tip keeps 16 px from the pointer, away from the nearest edge, so it never covers the crosshair.
- In Edit shape the handle under the pointer grows and gets a ring.
- The Curation map toolbar is one row of three groups: tools (Select, Box, Lasso, Pan with one-line tooltips), Colour by, and Fit to view with a Map options menu (layout, Recompute map, Install UMAP layout).
- The canvas has floating Zoom in, Zoom out, Fit to view and Map shortcuts buttons; V, B, L, H, Space, 0, +, − and ? work while the map has the focus.
- Clear selection leaves the toolbar and becomes the × at the start of the action bar (Esc still clears).
- The Curation map has a Show clusters switch (on by default, remembered per project, C on the focused map).
- Off, the map hides the hulls, the cluster numbers and the cluster list, Select picks points only, and a line says to draw a region on the clean map.
- Views on Data is now Saved filters (pt: Filtros salvos). Its tooltip says what it does, its panel starts with what a saved filter keeps, and with none yet it says how to make one.
- The Tags filter and the Tags button of the selection have a tooltip; the Tags panel starts with what a tag is, and with no tag yet it says to select images to tag them.
- The Regions help of Curation says a region can become a tag to use in the filters.
- On a phone the Tags and Saved filters panels open under the filter row, inside the screen.
- The Regions panel of Curation no longer shows a stray "null" line, and in pt the Data tab reads "Curadoria".
- A tag name with ";" is refused with a clear message, so the tags column of the CSV export can always be split.
- The busy message no longer repeats a reason when two jobs have the same words (#1411).
- On a phone the Label queue slides over the pinned image, so its filter row (+ Class and the Tags chip) is always in reach; its Tags panel opens upward, above the bottom bar.
- Renaming a tag that is chosen in the Tags filter (Data or Label) keeps it chosen under its new name, instead of a stale name with 0 images.
- Curation grid: each thumbnail has a chip of its finding, a line above the grid names the scope and where the selection came from, and the empty selection links each check that found something (#1393).
- Curation health lists: each slider has a line with its limit and the number of images found at that value, and shows as many decimals as its step (#1392).
- Curation: Exclude all but one keeps a taught image when the group has one, then one kept to measure, then an unlabeled one, and the card shows the kept image first (#1391).
- Curation map: Cancel of Edit shape and a too short lasso leave no stale drawing; new regions take the class colours in turn and their names no longer cover each other (#1389, #1394).
- Curation map: the theme colours written with light-dark() (selected, surface, text) are resolved before the canvas uses them.
- Curation regions: an excluded image stays listed in its region with the Excluded state and is counted apart, and a region made into a tag says "Tag: name" (#1388, #1393).
- Curation on a phone: every tap target of the tab and the tabs of Data are at least 44 px, and the Regions panel says regions are drawn on a larger screen (#1387, #1393).
- Curation: the arrow keys, Home and End move between the clusters of the list, and Esc on the map or the list clears the selection once no draft is left (#1386).
- Curation: a new region is named "Region N" in the language of the screen (the name field starts with it), also when the field is left empty or the region is made from the selection (#1385).
- Curation: a scope change keeps in the selection only the images of the chosen task and says how many left it; the selection line has singular forms ("1 selected", "1 class") (#1384, #1390).
- Curation before embedding: the panels and the map offer **Embed the images** (with the consent step for the weights), and Leaks, Duplicates and Similar say Not run until their groups exist (#1383).
- Label: on a short window or a zoomed page the picture keeps a floor of 60% of the window height (at least 320 px) and the page scrolls instead of collapsing it to a strip; the option strip of shapes gives its spare row to the picture on a short window.
- Change type in the project menu and in Settings puts another annotation type in place of one with no labels, suggestions or versions, keeping its classes.
- Projects: no annotation type is ticked when the New project dialog opens; Enter without a type moves the focus to the types instead of creating a classification project.
- Data: Show everything brings every image back and clears the filters, the segment on screen pressed again shows everything, and Back returns to the segment before.
- New anomaly family ano-embedding: the DINOv3 class token of the whole image, nearest Normal image, for defects of position and layout that the patch families miss (experimental).
- MuSc: the threshold now comes from the Normal images scored in the same pool as the images to suggest, so the scores of a larger pool are no longer all below it (every image used to get a defect share of 0).
- Anomaly: when the scores of at least 3 labelled Normal and 3 labelled defect images overlap (AUROC under 0.7), the version card says these defects are not told apart yet and points to the Classification type; docs/models/anomaly.md gets a section on defects of position with the measured AUROC of each family.
- Train (anomaly): the reason Learn is off names the Normal images the chosen family needs; the Learn button of Data and Label uses and names the family and size chosen in Train; Reset to defaults appears only when something differs and says it restored them; the Learn button and the device control fit the side column.
- Label shows the suggestion of an image listed in Suggestions to review even when the same image was opened before it had one.
- Label: the header wraps instead of letting the progress text overlap the job picker or cutting off Keyboard shortcuts.
- Data and Label: **Change version** in the model line opens a small picker of the versions with their measured score and the current one marked; choosing one runs the same Make current dialog, so an earlier version writes the suggestions again without learning again and no label changes, and the line says when the suggestions come from an earlier version than the latest (#1359).
- Data opens with a shorter header so the images start higher: the counts share the line of the title, the box of the version starts closed as one summary line, the reason of a disabled Learn button and the "Learn first" hint take one line, the filters, Select all shown and the count are one row from 1100 px, and the line about images kept to measure is one line that can be closed while nothing is kept to measure (#1358).
- On Data a clean import report leaves the page after ten seconds for a toast at the bottom corner, so the images start higher; Details brings it back, and a report that needs a look stays in the page (#1358).
- Label fits a 1440 x 900 window with a segmentation image and suggestions to review: the header and the review filter are one row each, the order explanation opens under the "?" instead of in the page, the suggestion slider and the Likely and Uncertain toggles stay on one row, and the image name shares the row of the state strip on a wide stage (#1358).
- Data: once every shown image is selected, Select all shown becomes Clear selection instead of turning disabled.
- A mark of state on a thumbnail of Data explains itself on hover and to screen readers: the state, what it means and the count of boxes or shapes, so the empty circle with 0 reads as an image marked complete with nothing to draw.
- The image viewer of Data has Open in Label: it opens the Label screen on the task of the image, with every image listed and that one selected. The viewer itself stays read-only.
- The image viewer of Data draws the label of the image over the picture for every type: the class of a classification or anomaly image as a chip, the boxes with their class names, the polygons and masks of segmentation. A Show labels check in its head hides the drawing and is remembered.
- Queued learnings in Runs say their place in line, phone cards show family and size, and the Train card moves on to the next training when the one it follows is removed.
- Segmentation: new experimental family `sem-finetune-segformer` fine-tunes a SegFormer (B0, B1 or B2, ADE20K weights, `transformers`) on all your masks, the sibling of `sem-finetune-unet` with the same parameters, tiles, warm start and ONNX export; install it with the new extra `segformer`. Its licence is research only.
- New detection family det-finetune-deimv2: DEIMv2 Atto, Femto, Pico and N (0.5 to 3.6 M parameters) fine-tuned on all the boxes of a project, with the model code vendored under its research-only licence, ONNX export and the ONNX Runtime check.
- Search images by text, backend (#1331): `GET/POST /api/projects/{id}/search/text` ranks the images of a project by the cosine between a short text and their stored embeddings of SigLIP 2, Perception Encoder Core or TIPS (no language model), and `GET .../search/text/options` lists those backbones. Missing image embeddings are computed once by the embed job's code and the text once by the new text worker, in the queue; the text towers are pinned in `ml/search/text_towers.json` and downloaded only with consent. The `openclip` extra now also installs `transformers` (the tokenizer file of SigLIP 2).
- Data: search the images by text (a box in the Images toolbar and in Curation) with SigLIP 2, Perception Encoder Core or TIPS; the ranked images are the ids filter in Images and the selection in Curation, the line under the box follows the queued job, and a short note says it finds what the backbone knows and works best on natural photos.
- Docs: the reasons for the networks left out no longer cite a research or non-commercial licence; DEIMv2, SegFormer, MobileCLIP2, AIMv2, C-RADIO, EdgeSAM and Sapiens are re-judged on cost, results and value, and an "LLM chat: not recommended" entry is added to the possible future tasks.
- Evaluate for boxes has the option "Leave out difficult objects" (off by default, remembered per project). When it
  is on, a reference box flagged Difficult is not counted as a miss and a box drawn on it is not counted as wrong;
  the measure, Compare and By group follow the choice and say how many boxes were left out.
- Importing and exporting boxes and polygons keeps the Occluded, Truncated and Difficult flags: Pascal VOC
  (`difficult`, `truncated`, `occluded`), COCO (`iscrowd` reads as Difficult; `attributes` on export), CVAT XML
  (`occluded` and attributes) and LabelMe (`flags`). The import preview and report count the boxes by flag instead of
  saying the marks are ignored, and a COCO crowd box is imported as a Difficult box instead of being refused.
- Boxes and polygons can carry the flags Occluded, Truncated and Difficult: three check boxes under the rows of
  the Shapes tab, `Shift + 1`, `Shift + 2` and `Shift + 3` on the selected object, and one-letter marks on the rows.
  The flags are stored only when on, so existing labels load unchanged, and they never change what a model learns.
- Progress, Label and Train now use the labeling goal: Overview and the Label header add the pace of the last 7 days and the time left at that pace (an estimate, from 20 labels), the Label header says how many classes are under the goal, and Models > Train shows the same as a quiet note that never blocks Start.
- Overview has a new card, Progress: for each class the labeled images, a goal (10 per class, you can change it), a bar and how many are missing; the classes under the goal link to Label on that class.
- Command line: `continuous-learning projects list` and `projects create` call the API from the terminal (the running server, or the app started for the command), with `--json`, `--port` and exit codes; Settings shows the address of the API (#1326).
- Command line: `import` (images, a labeled folder, boxes), `learn`, `measure` and `export` run from the terminal through the same routes and jobs as the app, with progress on stderr, `--json` and an exit code of 1 when a job fails (#1326).
- Label (boxes): Copy previous places the boxes of the nearest earlier labeled image on this one as the person's own, selected and not saved until they edit, mark or keep them; one Undo takes the whole copy back (Shift + D, Info tab line).
- Label (polygons and masks): Copy previous works in the segmentation types too (a mask is read from its stored PNG and saved with the copy), and Copy some copies only the objects ticked in a list or only one class, for boxes and shapes.
- A command palette (Ctrl or Command + K, or the search button of the top bar) finds projects and commands by name and runs them; every shortcut now has a name in one registry shared by the palette and the `?` list, and Label's Copy previous (Shift + D) and Copy some (Shift + S) are in both.
- Command palette: it also finds the classes of the open project (they open Data on that class), images by file name, and the actions of the page (Learn and suggest, Import, Export).
- App settings > Shortcuts: change the key of a shortcut (by physical key), see which command already has a key, and reset one key or all; the changes work at once and stay in the browser.
- Label: geometry checks (tiny, duplicate, nested and edge-cut boxes, self-crossing polygons, masks in many bits) as pure functions, with an endpoint that lists the issues per image and an "Ignore this" remembered per object; no label is ever changed.
- Geometry checks in the app: a strip under the boxes and masks editor with Fix and Ignore this, an Issues filter in Label, a Geometry issues chip in Data, the count in the COCO, YOLO and CVAT import reports, and the thresholds in the project Settings.
- Import and export LabelMe JSON, one file per image: `rectangle` shapes for boxes and `polygon` shapes for polygons, the image found from `imagePath` or next to the file with no `imageData` needed, circle, line and point shapes refused and listed with their reason; the format is `labelme` in the API (part of #1321).
- Add Pascal VOC and LabelMe to the import and export dialogs of boxes (and LabelMe to those of polygons) with a hint of the layout each expects, say how many VOC boxes are marked `difficult` or `truncated` in the preview and the report, list the unreadable LabelMe files in the polygon preview, and name the format in the import report (part of #1321).
- Import and export Pascal VOC XML for boxes: one file per image, the image found next to it, `difficult` and `truncated` counted as ignored in the preview and the report, and the same mapping, report and "kept to measure" choice as COCO, YOLO and CVAT; the format is `voc` in the API (part of #1321).
- Evaluate (classification and anomaly): `GET .../types/{type}/models/{n}/coverage?target=` draws the coverage of the Likely level from the answers a version kept: for each candidate level, how many images kept to measure are answered Likely and how many of those are right, with an interval and `n`, plus the level the version has now; `target` (for example 0.95) gives the lowest level that surely reaches it, or says it is not reachable. Below the floor it says `not_enough_data` and gives no curve; a level backed by fewer than 10 answers carries no percentage.
- Evaluate (classification and anomaly) has a **Likely level** card: a chart of the share of images kept to measure answered as Likely against the share of them that are right, with the interval band, the level now and a table; "I want 95% right" gives the level that reaches it or says it is not reachable with the images kept to measure; **Use this level for the next round** keeps it as a setting of the version (`PUT`/`DELETE .../models/{n}/likely-level`), shown in Train and Label review. It creates nothing by itself and never makes a version current. Below the floor the card says "Not enough data" and draws no curve.
- Models > Compare has a **Compare by group** section under the verdict: the two versions measured by tag, import batch or, for boxes and masks, object size on the images both answered, with each interval and **Better in**, **Worse in** or **No clear difference** per group (closes #1319).
- Evaluate has a **By group** section for every type: the measure of the version shown split by tag, import batch or, for boxes and masks, object size (cut-offs written), with "Not enough data" below the floor, **Much worse** and a **Show the errors** link that opens Data on that group's wrong images kept to measure; the anomaly type is split too, on the image AUROC, and a link with image ids now filters the first page of Data (part of #1319).
- The measure of a version can be split by tag, import batch or, for boxes and masks, object size (`GET .../models/{n}/groups?by=`): per group `n`, the metric of the type with its interval, "not enough data" below the floor, and `much_worse` when a group is clearly below the rest, on the images kept to measure only (part of #1319).
- A whole project can be written into one archive (`.zip`): a manifest (format version, app version, counts), classes, labels with their provenance, the images kept to measure, tags, versions and run logs. Local paths and the user name are left out, and an existing file is never overwritten.
- A project archive can also carry the original images (with their masks) and the weights of the versions, each by choice; the manifest lists the licences of the weights, and embedding caches are never included.
- A project archive can be imported as a new project, as a job with Cancel: the manifest and the hashes are checked first, an existing project is never overwritten, ids are remapped without collisions while version and snapshot numbers are kept, and the report says what was restored and what was skipped. A damaged or newer-format archive is refused and changes nothing. Exporting a project also runs as a job with Cancel.
- Projects: **Export project** in the menu of a project (a folder, the images and the weights of the versions as options, the licences of the weights listed) and **Import a project** in the header. Both run with a progress card and Cancel; the report says what was written or restored and what was left out, notes the images a file without images leaves missing, and a refused or damaged file says why.
- Data > Export: a "Training set" dialog with the shares, the seed, stratification, grouping and the images kept to measure, a live preview of images per part and per class that warns when a class has fewer than 3 images in a part, and the format of the type; the export runs in the queue.
- Models > Versions: "Export the data of this version" writes the images a version learned from in train and the images it was measured on in test; new versions keep the ids of their check images for it.
- Data export: a classification training set written as train, val and test class folders with a manifest.json (seed, classes, counts, app version and a sha256 of each part's file list); the same seed and labels give the same files.
- Data export: a training set of boxes written as train, val and test in COCO (annotations.json per part) or YOLO (images and labels per part, with data.yaml), with the same manifest and hashes.
- Data export: a training set of polygons and masks written as mask PNGs per part (class of each pixel or each object), and an anomaly training set in the MVTec AD layout (good and defect folders, masks in ground_truth), with the same manifest and hashes.
- Data export: a training set split into train, validation and test (stratified by class, near-copies and import batches kept in one part, fixed seed), with a preview of the images per part and class that warns when a class has fewer than 3 images in a part.
- Check labels covers boxes, masks and anomaly: C confirms after the last edit is written, a label change clears Checked at once, and Overview links straight into the check pass.
- Label (classes) gets **Check labels**: it walks the labeled images not checked yet (all, flagged, or one class) with "12 of 80 checked"; C confirms and opens the next image, a class key changes the label and checks it, Shift + M flags it, with Undo; Overview counts the labels not checked yet and the flagged images with links to the filtered grid, and Evaluate says when images kept to measure are flagged (#1316).
- Images can be flagged with an optional one-line note and their labels marked checked with the time (`POST /projects/{id}/flags/add|remove`, `POST .../types/{type}/checked/add|remove`, counts in `GET .../types/{type}/marks`); the image list filters by `flagged` and `checked` and carries each image's `flag` and `checked_at`. A change to a label clears its check and keeps the label history; flags and checks never change what a model learns or measures (#1316).
- Label flags the image on screen: a **Flagged** badge beside its name, a **Flag** section in the Info tab (optional one-line note, when it was flagged, **Unflag**), a **Checked** row with its time, and **Shift + M** to flag from the keyboard; the flag controls are 44 px tall on phones (#1316).
- Data flags images to look at again: a **Flag** button in the selection bar (with an optional one-line note, and **Unflag**), Flag and Unflag in the viewer, a **Flagged** badge on the tile with the note in its tooltip, and the filter chips **Flagged**, **Checked** and **Not checked** with their counts (#1316).
- Image tags, storage and API: tags per image, listed with counts, added, removed and renamed (`/api/projects/{id}/tags`).
- The CSV export (`labels.csv`) gets a `tags` column when some exported image has a tag (the tags of an image joined by `;`); COCO, YOLO and CVAT exports ignore tags.
- Data shows image tags as a compact chip on each tile, edits them from the selection bar and the viewer, and filters the grid by any or all of them.
- Label filters its queue by tags together with the state and the class, and its Info tab adds, removes and renames the tags of the image; in Portuguese a tag is now called "tag" (#1315).
- Filters of the Data page can be saved as views with a name, listed, renamed and deleted through the API (#1315).
- Data saves its filters as named views from a Views menu next to the tag filter: apply, rename, delete with Undo, and restore from the address (`?view=`) (#1315).
- Fine-tuned detection and segmentation versions now predict, measure and export with their own weights, so the pretrained weight they started from can be cleared with the unused ones; a new training downloads it again.
- Deleting images in Data offers Move to trash (the default, recoverable from a Trash view with labels and suggestions kept) or Delete for good; the trash can be restored, partly deleted or emptied, and every change is refused while a job uses the project (#1308).
- Data has a Curation tab: tiles for leaks, duplicates, similar images, possible mislabels, unusable, odd, dark or bright and blurry images, diverse picks and excluded images, each opening its list with a scope by task, sliders for the health limits, and an action bar to label, send to review, keep to measure, teach with, exclude or restore a selection (first screen part of #1307; the similarity map follows).
- Images can be excluded from a project without deleting them: an excluded image stays with its labels but is hidden from learning, measuring, counts, queues and exports, is listed under `image_state=excluded`, and can be restored (first step of #1307, no screen yet).
- Curation finds duplicate and similar images from the stored embeddings and flags leaks (a group of near-copies that holds an image taught and an image kept to measure); the embed job writes the groups and `GET /api/projects/{id}/curation/findings` reads them with the current roles (second step of #1307, no screen yet).
- Curation can check the health of the images: a job decodes each image once and `GET /api/projects/{id}/curation/health` lists unreadable, missing or changed files and tiny, odd-shaped, flat, dark, bright or blurry images at thresholds the caller moves, never excluding anything by itself (fifth step of #1307, no screen yet).
- Curation can list the labelled images whose class disagrees with a confident prediction from the stored embeddings (a vote of the nearest labelled images and a cross-validated head, never counting a near-duplicate as a neighbour); `GET /api/projects/{id}/curation/label-check` for classification and anomaly (third step of #1307, no screen yet).
- The Curation tab has the similarity map (click, box, lasso, pan and zoom, clusters and their list, colour by class, task, role or copies, PCA or UMAP with an install of the better layout) and the Regions panel: regions are saved selections that keep their images, can be renamed, recolored, reshaped, redrawn on a new layout, turned into a tag and deleted with an undo (second screen part of #1307).
- Curation has the backend of the similarity map: a deterministic PCA layout and clusters from the stored embeddings, UMAP in the ML Python when `umap-learn` is installed (PCA otherwise, and the map says so), a scope by task, and the embed job no longer embeds excluded images (sixth step of #1307, no screen yet).
- The Overview shows one line, when groups of near-copies cross images taught and images kept to measure, with a link that opens Curation; the README and the Portuguese guide list Curation and the trash for images (last part of #1307).
- Curation can pick diverse images to label next from the stored embeddings (farthest from the taught images and from each other, one per near-duplicate group first), before any model exists, and excluded images now count in no group (fourth step of #1307, no screen yet).
- Curation can save named regions of the similarity map with the images they held, their outline, colour and scope; the saved images do not change when the layout does, a region knows whether it was drawn on the layout of now, deleting one can be undone, and the selection takes regions (backend of the regions of #1307; the screen follows).
- Curation has the selection API (a page and a summary for a list of images or a cluster of the map), a review queue, a confirmed role switch (keep to measure or teach with), and a flag on the measure of versions made before the excluded images or the roles changed; the learning fingerprint includes the excluded images; and the better map layout (`umap`) can be installed through the same extras job (seventh step of #1307, no screen yet).
- A fine-tuned classification version no longer keeps its downloaded pretrained weights from being cleared, and a new setting in Components and caches (off by default) clears the weights no version needs after each learning; deleting a project for good now also removes the image files only it listed and its patch grids (#1305).
- The model docs now list, per task, the networks the app uses and the ones it leaves out with their reasons, and docs/models/README.md has a section on possible future tasks (pose, oriented boxes, panoptic, counting, OCR, depth, similar-image search).
- The rest of the Label selectors that were written in more than one stylesheet now have one home, with their `@media` and `@container` variants next to them: the class picker rules of `.label-classes` in `label-panel.css`; `.label-toolbar` in `label.css` (its phone, narrow-bar and touch rules come from `label-responsive.css`, `label-side.css` and `label-shapes.css`); the frames of `.queue-item` in `label.css`; `.review-levels` and `.chip-level` in `label-side.css`. Two rules of `.label-classes .picker-list` in `label-responsive.css` are removed: `label-side.css` set the same property later with the same weight, so they never applied. No computed style changes at 1440, 768 and 375 px.
- Each of these selectors is defined in one stylesheet, with its `@media` variants next to it: `.btn-link` in `app.css`; `.label-classes` in `label-panel.css`; `.label-toolbar`, `.label-work`, `.label-name` and `.queue-item` in `label.css`; `.review-filter`, `.review-order`, `.review-order-select` and `.review-levels .chip-level` in `label-side.css`; `.class-add` in `projects.css`; `.facts` in `models.css`.
- The `.facts` rules of `projects.css` are removed: they were fully overridden by `models.css`, so no computed style changes.
- The retry button, the four verdict sentences, "Open Label" and "Next step" each have one text key instead of several copies, and the compare panel and the model picker share one verdict map (part of #1301).
- Selecting the next or the previous box, shape or suggestion with Tab goes round the list through one shared function, with no change in behaviour.
- `CLICK_PX`, `DENSE_FROM` and `UNDO_TOAST_MS` of the Label screens are defined once, in `components/label/label-config.js`; the box outlines keep their own threshold under the name `DENSE_BOXES_FROM`.
- The remembered choice `import_folder_masks` is spelled once, in `folder-dialog.js`, and the labeled-import and add-files dialogs import it.
- The anomaly file names the server reads now come from `ml/workers/_common.py`, one `normalise` serves the workers and `dinomaly` takes its phase name from there too.
- `kill_tree` is defined once, in `ml/core/runner.py`; the install of an extra calls it with the pid of pip.
- The YOLO `label_path` is defined once, in `data/formats/boxes.py`, for boxes and shapes.
- `ACCEPTED = 202` is defined once, in `web/api/deps.py`, and every route that starts a job imports it from there.
- The visually hidden rule `.sr-only` and its undo `.sr-only-reset` live once, in `app.css`; the labels that are always hidden (the legend toggle word below 768 px, the scope field label of the Label screen) share that rule instead of a copy of it.
- The "and N more that are not listed" line of the import and report lists, "To label" in the Labels card, the "All projects" link and "Project not found" each read from one text instead of two or more copies.
- Internal: the anomaly worker file and phase names and the ONNX export constants are defined once in `ml/workers/_common.py`, the mask IoU once in `_instances.py`, and `ins_finetune.py` uses the average precision of `_det_metrics.py` (part of #1301).
- Model options: "Images with no right side up (textures, parts, top views)" replaces "Images have no orientation", the averaged copies list says "4: the 4 rotations" and "8: rotations and mirror images" (manifest key `x-enum-labels`), and "Keep images to measure" accepts a typed share from 5 to 90%.
- The language (EN | PT) and the theme (one button cycling System, Light and Dark) are direct controls in the top bar; under 768 px they stay in the menu.
- Label: First and Last join Previous and Next in one navigation cluster with a position field (`|< < [3 / 15] > >|`); Home and End are the shortcuts, and typing a number then Enter opens that image.
- Label: the progress bar of the header fills to the labeled share in every annotation type, including images marked as having no object.
- In Models > Runs, clicking the name of a run opens its card: it is selected, brought into view and its title takes the focus.
- The Data empty state and the "Import a folder" dialog point to "Import a labelled dataset" when the folders look like one folder per class, and the Evaluate empty state explains that it needs images kept to measure and how to get them.
- On the Overview, the "Labels" title is above its card, like "Classes", so the two cards line up.
- Models > Runs lists the learnings still in the queue, with Remove from queue; the waiting Train card has it too.
- In pt, the Models screens keep head, epoch and the family group names (Efficient CNNs, Distilled, CLIP-like) in English.
- On a segmentation project, the learn button of Label and Data opens Models > Train instead of failing, and the failure of a learning can be closed.
- Label: the bottom bar wraps instead of cutting Mark complete when it is narrow (a narrow window or a wide side column), its secondary buttons turn icon-only by the bar's own width, and the disabled More actions button says why in its tooltip.
- Every control of a toolbar row of the image grid (segments, filter chips, selects, search box, small buttons) has one height and one vertical centre, and the chosen segment no longer changes width.
- Every path field of the import dialogs has a Browse button that opens an in-app picker of folders and CSV, JSON or XML files, served by a read-only listing of one folder at a time; typing a path still works.
- The Label screen no longer says the model has not suggested anything while images hold suggestions of a deleted version, and the pt "go to Learn" button is in Portuguese only.
- Models > Versions has an action to clear the downloaded weights no version uses; the weights a version uses are listed and stay, and nothing is cleared while a job runs (closes #1278).
- Deleting a project can also delete its trash copy, its embeddings and thumbnails and the downloaded weights no remaining version uses (an option in the delete dialog, off by default, with the space it frees); Components and caches now shows the folder of each cache and of the trash (#1278).
- Suggestions whose version no longer exists can be cleared from the Label screen: the line of the model in
  Suggestions to review says so and offers Clear suggestions, which asks first and never changes a label.
- Deleting a version removes the suggestions it wrote that still wait on the images (every annotation type);
  labels never change, and the delete dialog says how many images lose a suggestion.
- The delete dialog of a version counts only the unlabelled images that lose a pending suggestion.
- When no version is current, the refusal to run a version again says so instead of naming a missing
  version, and a version card says when the suggestions on the images come from another version or from none.
- When every suggestion is reviewed and images still wait to be labelled, Label offers "Show To label", not "Include images kept to measure" (#1219).
- The tooltip of the Label progress line and of the class counts in classification and anomaly projects speaks of classes, no longer of boxes and "complete" (#1217).
- The three levels of a suggestion are written one way everywhere: "Provável: 58 · Incerta: 0 · Não sei: 2" (en "Likely: 58 · Uncertain: 0 · Don't know: 2") on the run card, the version card and Evaluate, with the capital also in the accept-all dialogs and Activity.
- In the image grid, a file name shown at the top of a tile starts after the selection check, so the check no
  longer hides its first letters (#1215).
- Text actions in the page look pressable: "Select all shown", "Show the new images", "Reset",
  "View as a table" and "Choose another format" are small bordered buttons, and "Manage classes" is a link (#1214).
- The learning-curve chart of one version is named "Learning curve of 1 version." (pt "Curva de aprendizado de 1 versão."), and the project tiles and the labelling progress sentence also use the singular for one image.
- The progress bars of learning, the example download and the export now have an accessible name (the line that says what is running), so a screen reader reads "Reading the images, 69 %" instead of a bare number.
- The phone menu drawer now keeps the keyboard inside it while it is open (the page and the bottom bar cannot take focus behind it), the menu button reports `aria-expanded`, a click on the scrim returns focus to the menu button, and the drawer no longer slides when the system asks for reduced motion.
- On a phone or a touch screen every button and link reaches the promised 44 px hit area: link buttons, the
  "Keep some" link, project names, the Learn and auto-learn buttons and the polygon Add, Cut and snap options
  (#1209).
- App settings headings use the subheading style of the other pages, and each cache is a heading one level under
  "Caches" (#1206).
- The class colour dialog is tidier and easier to use without sight: "Custom colour" now sits on its own line above its field, the 12 palette swatches are named ("Blue (#1f5fbf)") for screen readers and tooltips in Portuguese and English, and closing the new-class colour dialog without a choice leaves focus on the colour button.
- Adding images asks about masks only when one of the files may be the mask of another, and the option says it in
  plain words ("Keep mask images with their photos"); five photos dropped on a project with Segmentation get only the
  task fields (#1203).
- The export dialog of a project opens at once (the counts of the options arrive a moment later), the menu and the dialog no longer say ImageFolder, the example path is not "tiles", the file columns sit under "What is written" with a plain sentence above, and "The current selection" says to select images in the grid instead of "0 images" (#1202).
- Detection training no longer says there are no boxes when the images are only In progress: it says that boxes teach the model once their image is marked Complete, and Label says in the Shapes footer and in the tooltip of Mark complete what the mark does (#1200).
- A fine-tuning run says what its checking examples are ("105 teach the model, 135 are checking examples", with a line that they are not the images kept to measure), and the word "validation" is gone from the run, chart and version texts (#1198).
- Training a fine-tuned family shows its progress and a Cancel button next to the Train button, and after a cancel the Train screen says that no version was made and the labels did not change (#1197).
- On a phone, a project with all four annotation types no longer scrolls sideways: the type switcher and the bottom bar fit the screen from 320 px.
- When the app is restarted in the middle of a training, Activity and the run card say that the job started again, and a job that starts again no longer shows the progress of the run that was cut (#1190).
- After "Export to ONNX" the dialog shows that it is working and then names the folder and the two files (and says the file was checked); the message no longer only says that the version was exported (#1189).
- When a labelled import is cancelled while it writes the classes, the report says for how many images the class was set and how many have none yet, and that importing the same dataset again finishes them (#1184).
- Concepts have one name in the texts: "apagar" (not "excluir"), "treinamento" (not "treino"), a saved result is a "versão m2" (not "modelo m2" or "v2"), the model's answers are "sugestões" (not "predições"), "caixas" (not "bounding boxes"), "pasta de dados" instead of "workspace" in Portuguese, "left the measure" instead of "left the evaluation", the same sentence about the originals in every Export dialog, and the link on Label is named "Aprender e sugerir" like its button. The choices are recorded in docs/UX.md, Words.
- Every quoted name or button label in the texts now uses the same curly quotation marks in Portuguese and English (no more straight quotes or guillemets), and every ellipsis is the single "…" character.
- The empty states of Data, Label, Models and Evaluate follow one pattern: a title and a sentence (Data and Label
  now have a title), a primary button (Models > Runs and Versions no longer lead with a grey one), and the same
  full-width card (Evaluate is no longer a narrow centred card) (#1181).
- The project switcher and the "Open" button of a task now have an accessible name that starts with the words they show ("Project name: switch project", "Open Task 1"), so voice control and screen readers match what you see.
- Each icon has one meaning: "Open Data" shows the picture of the Data section instead of the Import tray, the
  Label tag and the Settings sliders are drawn as in the sidebar, Activity is a pulse line instead of the reload
  arrow, and App settings has a gear of its own (#1179).
- At 320 px Label no longer scrolls sideways (the Learn again on its own line wraps, so Set up is whole) and the bottom bar shows Overview in full on two lines instead of cutting it.
- On a phone, a long project name in the top bar ends with an ellipsis before the Activity button instead of running under it.
- Icons follow one scale (12, 14, 16, 20, 24 and 40 px) with one stroke: the sparkle of "Learn and suggest" matches
  the icons next to it, the "More options" dots are as heavy as the other icons, and dialogs, toasts and class chips
  close with the X icon of the set instead of the "×" character (#1174, #1176).
- In Portuguese a new anomaly project (or an anomaly type added to a project) names its first defect class "Defeito", not "Defect", and the import text says "imagem com defeito" (#1175).
- Every dialog ends its footer with the main button: Close comes first, and the two import previews share one
  footer with Back at the start and the import last (#1173).
- The tooltip of the Labeled tab in classification and anomaly projects no longer speaks of a "suggested box": it
  says "suggestion", as those types have no boxes (#1172).
- Data > Tasks: the menu of the last task or job opens over the table, so Delete task and Delete job are always visible.
- Data lightbox: a tall, wide or large image is scaled down to fit the stage, so Close and the arrows stay in view and the dialog does not scroll.
- Import with boxes: a COCO annotation of an image the file does not list and a box of a category (COCO) or class
  number (YOLO) the file does not declare are now counted and reported as refused, and no class is made from an
  unknown number (#1169).
- Settings draws Annotation types, Classes and the danger zone together instead of inserting the types section a
  second later, so the class table no longer jumps down under the pointer (#1168).
- After "Remove from project" the Labeled, To label and To review counts of Data move with the header at once, and
  the dialog says that the labels of the removed images are deleted with them and cannot be brought back (#1167).
- "Examples per class" gives every class that number of examples in an import with boxes or with polygons and masks,
  where an image shows several classes: an image teaches for every class it shows, the rarest classes are served first,
  and the preview counts the split the same way as the import (#1166).
- An image kept to measure that is a near-copy of an example a version learned from (same near-duplicate group) is
  left out of its measure, as the leakage rule says, for every type: the measure of a learning, Measure again, the
  errors view of boxes and Compare (which leaves out the near-copies of the examples of both versions). The measure
  counts them (`similar_to_example`) and Evaluate, Versions, Compare and the learn line say how many were left out
  (#1165).
- A dataset in the layout of MVTec AD (`ground_truth/<defect>/<name>_mask.png` for `<defect>/<name>.png`) is imported with each mask paired with its image, no longer as Defect images kept to measure (#1164).
- A polygon whose outline crosses itself (a "bow tie") is kept when it fills pixels, in the import and in the
  polygon editor, instead of being refused as having no area: its two lobes cancel in the signed area, so a
  ring under one pixel of it is now filled by the even-odd rule before it is refused (#1163).
- The import with polygons and masks says how many images teach and how many are kept to measure as the import does
  (each image counts once, for its rarest class), and the preview of mask PNG files counts each connected part as
  one region, as the import stores it (#1162).
- Import with boxes (YOLO): a label file that is not text no longer blocks the whole folder; its image is imported with
  no box, counted as refused, and the preview names the file (#1161).
- Import with boxes: when a file lists the same picture (same bytes) under two names, the boxes of both names are
  joined instead of keeping only the name that sorts first, the report names each extra listing with its box count,
  and a refused box is listed under the name the file gave it (#1160).
- A CSV saved by Excel in Portuguese (Windows-1252, semicolons) is now read for a labelled import instead of being refused; a file that is not text gets its own message, apart from the one for an empty file (#1159).
- A labelled import no longer leaves new classes with no image: a class that no image got (every file of it kept another class or was listed twice) is not kept, and the report names it and says why (#1158).
- The default test run passes on a machine with a GPU: the tests that checked where an embedding or SAM job runs
  expect the best device found, and the AnomalyDINO default size is checked on the CPU (#1156).
- A new project opens on its Overview once it is created, instead of leaving the person on the list; with a single
  version and none current, the next step asks to make that version current (it named a choice among versions), and
  the next step and Versions say that until a version is current each new learning replaces the suggestions (#1155).
- Evaluate says how many Likely answers are right as a count with its share ("58 of them (100%) are right"), draws
  the learning curve of one number of examples from 0 with round ticks instead of 119, 120, 121, names the axis in
  words, and ends with one next step (keep more images to measure, make the version current, label more, or
  compare) (#1154).
- Activity names a learning "Learning and suggesting" also while it prepares the images or downloads the weights, and
  shows that step as a small second line under the name.
- Data: the Legend popover stays inside the window, and closes with Esc, a click elsewhere or when a dialog opens.
- The test suite passes again after the loading shape change: the placeholder is drawn by a helper of its own (the
  size rules allow no named function inside another), and the Label page test expects the call that draws it at once
  (#1151).
- Data, Label, Models, Evaluate and the project pages show their loading shape as soon as they open, instead of a
  title on an empty page for the first moment.
- The Projects list counts the share labeled like Overview, Data and Label do: out of the images a person can
  label, leaving out the ones kept to measure the model (a project with 240 of 300 images labeled, 60 of them kept
  to measure, reads 100%, not 80%) (#1150).
- The rule test of the suggestion levels counts, like the version card, only the suggestions a person can review
  (images kept to measure are left out), so the suite passes again after #1149 (#1149).
- "Suggestions made" on a version card no longer counts the images kept to measure, whose suggestions Label never
  shows (a learning with 60 kept images said 60 there and 0 on Overview and Label); the card now says it counts
  the suggestions made when the version learned and that Overview and Label count only those still waiting for an
  answer (#1149).
- "Keep some to measure" says what the share keeps, with the images per class, while the share is chosen, and warns
  before anything is kept when a class would have fewer images kept to measure than its measure needs, instead of
  the person learning it from "Not enough data" after a learning (#1148).
- Models > Train and the version cards explain their words to a newcomer: the way a version learns says what it does
  ("ridge: a boundary between the classes"), sizes say that parameters are the size of the network, the maturity is
  a phrase, the groups describe the image models in plain words, and pt says fine-tuning as the tab does (#1147).
- Import a folder says how to copy the full path of a folder on Windows, Mac and Linux, the import dialogs and
  Overview say in one line what a task and a job are, and the labeled import no longer says "ImageFolder" (#1146).
- The "?" button of the top bar opens help for a first-time user: what the screen on display is for, what to do
  there, where the next step of the project is, and the loop of the app in five lines, with a button to the keyboard
  shortcuts; it now shows on phones too (#1145).
- Right after Cancel on the example download, a comparison or a measure, the button turns into "Cancelling…" and stays
  off until the job ends, instead of looking unchanged for a couple of seconds.
- The download consent dialog (model weights and the example project) now says how big the download is, in MB or GB,
  in Portuguese and English.
- The question "may this be downloaded?" no longer writes a red 409 error to the browser console and the server log:
  the app asks for it with a header and the server answers 200 with `X-Consent-Needed`; other clients still get 409.
- A score where every draw of the bootstrap gives the same number (every answer right, for example) no longer shows a
  range of no width such as "1.00 (1.00–1.00)": its 95% interval is then the Wilson interval on the number of groups
  it is counted on (30 of 30 right in 28 groups: 0.88 to 1.00), for classes, boxes, masks, regions and the anomaly
  AUROC; the measure marks it (`bound: "wilson"`) and Evaluate says so in one sentence (#1141).
- The label summary of a detection or segmentation type with images kept to measure counts the reference
  classes from the label index instead of reading every label file, and the Label screen asks for it once
  while it opens and shows its placeholder until the numbers are in, instead of an empty page. An index saved
  by an earlier version reads the files of its references once again and is saved with their classes.
- The card of a segmentation version states its own Likely rule, with the unit it scores (a mask or a region of a class) instead of the text of detection boxes; cards already written keep their text.
- The Activity panel says which step of a job is running ("Training the model · Predicting the images") and the
  percentage of that step, instead of a bar that fills up once per step; the steps the app does itself (the
  download of the weights, measuring, writing the version and the suggestions) are named too, so the row never sits at
  100% with nothing said. The time left is now counted per step. Every download of weights now reports bytes,
  click-to-segment preparation and the example download have a name in the panel, and the anomaly families
  EfficientAD and Dinomaly say they score the images, not that they read the Normal ones, while they predict.
- A fine-tuning that the app stopped goes on from its last finished epoch when it resumes, with its
  optimiser, learning rate, batch size and early stop as they were, instead of starting its epochs again.
- A training, a prediction or a measure that the app stopped goes back to the queue at the next start and goes
  on where it stopped: it keeps its job, its run folder and the number of its version, skips the images whose
  file it had written, and goes back once at most. The other jobs still end interrupted, at the time they were
  last written, and what they left behind (an empty version folder, a run folder) is removed at start.
- Measure again predicts only the images it measures: on a large reference it chooses the frozen subset of at most
  300 images before the version predicts, so the job asks for and counts those images instead of every reference
  image. The measure is the same as before: the same images, the same numbers and the same `subset` record.
- On the Label screen of a segmentation type, the hints of the progress line, of the Labeled tab, of the
  In progress chip and of the class counts, and the messages about suggestions left to answer, say
  shapes instead of boxes.
- A version keeps the warnings of its training that are meant for the person (a batch halved to fit, the version
  to start from not used, images that could not be read, a bank that keeps part of the patches), and Models >
  Versions and Models > Runs say them in words. "Parameters used" shows the batch the training used next to the one
  asked, for example "4 (2 used)", and a training that resumes with a halved batch says so again. Versions made
  before keep only the number of their warnings and show none.
- Overview no longer says "Ready to learn" once the project has versions: while none is current it says "Choose a current version" and opens Models > Versions, and once one is current and nothing is left to label it says "Up to date".
- The Open Models button of Overview uses the same cube icon as the sidebar and the bottom bar, not the Label icon.
- "Most useful first" (classification) now draws the last 2 images of each block of 10 at random, in a fixed
  order by a hash of their id, so the examples of a person who follows it are not only hard images and Likely
  stays reachable; the order saves about as many labels as before against a random order.
- Segmentation: a fine-tuned U-Net version (`sem-finetune-unet`) exports to ONNX from its version card, as its
  family declared; the request used to be refused with `model_not_exportable` and the card had no button. The file
  gives the softmax of the network with the background plane first, and `model.json` describes the classes in the
  order of the planes, the preprocessing (squash or tiles, with how the windows slide) and how the application reads
  the planes of the classes.
- The classification evaluation tools list each cached extractor as `<fingerprint> (<component> <variant>)` when `--extractor` is missing, and `--extractor` also accepts `<component>:<variant>` (for example `dinov2:vitb14`) when it names exactly one extractor.
- The test suite passes again in CI: the folder import test expects the `phase` that job progress now carries (#1119), and the Overview next-step test labels every image that can be labeled (#1109).
- The docs now match the code: the family tables, the components list, the install extras and the ONNX export (which versions export) agree with the manifests, `docs/RESEARCH.md` says for every network its purpose, what was implemented and what was left out and why, and no document names a machine or gives a duration of computation.
- A fine-tuning that does not fit the GPU memory halves its batch and goes on, with a warning, instead of
  running many times slower in system memory.
- The type documents now show how each family measured on public datasets through the application, with the 95 % interval of the primary metric, and point to the results issues.
- Opt-in GPU tests (`pytest -m gpu`): the device probe and `auto` with a CUDA device, a backbone worker on
  `cuda:0` against the CPU, and a fine-tuning on `cuda:0` whose weights answer the same on the CPU.
- The fine-tunes of RF-DETR and D-FINE no longer fail after a few steps with "429 Too Many Requests", and no
  network downloads compiled code from the Hub without asking: the workers turn off the hub kernels of
  transformers.
- On a window narrower than about 1,400 pixels the progress sentence of the Label screen wraps under
  itself instead of running over its box and the Learn button.
- The Models screen and the comparison of two versions no longer fail when the versions disagree on more
  than about a thousand images.
- A fine-tuning whose batch fits the GPU memory only just, so that each step frees and refills the memory cache,
  halves its batch after two such steps in a row, with the same warning, instead of running several times slower.
- The Models screen of a classification type opens without waiting for the comparison of the two newest
  memory versions again: its verdict is kept until the answers or the reference labels change.
- The model picker says "masks", not "boxes", for the region and object families that learn by example or
  come from boxes, and a text key written twice in a language now fails the tests.
- A training or a learning that runs while the computer sleeps goes on when it wakes up, instead of
  stopping with "The worker gave no sign of life".
- Predicting with a segmentation version and measuring it again use the backbone of its variant, as its
  learning did, instead of the default network of the family with no weights file.
- The training chart and the best-epoch tile show the measure of the run: mIoU for U-Net and mask AP50 for Mask R-CNN and RF-DETR segmentation.
- Detection: `det-derived-regions` can follow an anomaly version too: the patch map of the version, put on the scale of its score map (0.5 at its threshold), is cut into boxes for the defect class of the same name; the new parameter `source` chooses regions or anomaly (automatic by default), and the version records its source; fragments smaller than a share of the largest piece of the map are left out (`min_relative_area`, 0.15 by default), and an image whose map stays under the anomaly threshold gets no box (documented) (#973).
- Internal: the API routes are grouped in folders by area (projects, images, labels, imports, models, system) (#952, #967).
- Internal: the image routes are split by area (import routes), with their models and views in their own modules (#952, #967).
- Internal: the label and model routes are split by area (shape labels, comparing versions, version errors), with their models and the views of a label in their own modules (#952, #967).
- Internal: the learning routes are split by area (learning, suggestions, anomaly maps), with their models and the views of a suggestion in their own modules (#952, #967).
- The box editor, the review of suggested boxes and the box import dialogs are split into modules of functions over one state object each, in `web/static/js/components/boxes/`; behaviour and look are unchanged.
- Code: the box screens move to `components/boxes/`, and the box Label screen is split from one 2,000-line closure into a 61-line `box-screen.js` and eleven modules of functions over one state object; no change in behaviour.
- Code: the Data page (`components/data-library.js`, one 900-line function) is split into a short entry point and ten modules of functions over one state object in `components/data/`; no change in behaviour.
- The draw sheet, the task fields, the filter bar and the Versions tab are module-level functions over one state, with no nested functions.
- The class filter, the colour dialog and the panel of what the model does not know are module-level functions over one state, with no nested functions.
- The class panel of Settings, the Learn panel, the class picker and the image canvas of Label are module-level functions over one state, with no nested functions.
- The shape list, Train panel, task list and model picker are built from one state object and module functions.
- The box session, the box errors view and the batch accept dialog are built from one state object and module functions.
- The mask threshold bar, the mask brush and the mask layer are built from one state object and module functions.
- The auto-learn row, the box threshold bar, Draw mode and the Info tab of Label are built from one state object and module functions.
- The export card and the export dialog are built from one state object and module functions.
- The comparison panel, the mapping table of a labeled import and the Runs tab are built from one state object and module functions.
- The image strip of Label, the image grid of Data and the review filter are module-level functions over one state, with no nested functions.
- The previews of the labelled imports (classes, boxes) share the reading again, the prefix note and the list of new classes; the class preview is split from its source dialog.
- The Label stylesheet is split by area into `label.css`, `label-panel.css`, `label-responsive.css`, `label-learn.css`, `label-side.css` and `label-shapes.css`, linked in the same order, so the cascade and the look are unchanged.
- The Label screen (`label-screen.js`, one closure of 1400 lines) is split into modules in `web/static/js/components/label/` around one state object; behaviour and look are unchanged.
- The Label screens and the Data page read the review summary, build the segment filters and ask about conflicts through shared modules.
- The brush, click-to-segment and the mask review are split into modules of `web/static/js/components/shapes/` around one state object each; behaviour and look are unchanged.
- The polygon editor is split into modules under `web/static/js/components/shapes/` (state, elements, drawing, edits, pointer and API), and the mask and polygon modules moved to that folder; behaviour and look are unchanged.
- Internal: the data modules live in `data/formats`, `data/media` and `data/export`; the image store is split into its records, collecting helpers, store and ingest parts, and the dataset export into planning, manifest, files and the job (#952, #965).
- Internal: the importers live in `data/importing/classification`, `detection` and `segmentation`; each of the three large importers is split into its plan (and names) and the import job (#952, #965).
- Internal: the error classes are split by subject into `core/errors*.py`, and the project and task modules into their models and their stores (#965).
- Models (detection): the DETR fine-tuning worker keeps its engines and its box measures in two neighbour modules (#965).
- Internal: the label store is split along its seams into `labeling/classes`, `labeling/boxes` and `labeling/shapes` (store, edits, imports, answers, suggestions, queries, records, summaries, filters, box and shape parts); `Labels` keeps its methods and `list_images` picks its images in a helper (#964).
- Models: the click-to-segment bench is split into small steps, and the learning modules import the learn state and the memory family where they live (#963).
- Internal: `fit` and the leave-one-out scores of the heads move from `ml/embeddings/heads.py` to `ml/embeddings/head_fit.py` (#963).
- Internal: the detection and segmentation states import the learn state from learn_state, and learn.py no longer re-exports it (#963).
- Internal: the learn state and the memory family leave `ml/learning/learn.py` for `learn_state.py` and `memory_family.py` (#963).
- Internal: the properties of the box measure protocols document what they return (#963).
- Internal: the anomaly modules live in `ml/anomaly`; the learning module is split into its parts, choice and scores (#952, #963).
- Internal: the core ML modules (worker runner and protocol, caches, cleanup, delete, splits, groups, patch cache and bench) live in `ml/core` (#952, #963).
- Internal: the detection modules (detection learning, box matching and errors, fine-tuning, derived versions) live in `ml/detection`, and the detection learning is split into its choice, inputs, state, measure and predict parts (#952, #963).
- Internal: the ML modules of the environment and the catalog live in `ml/envs` (environment, files, rebuild, devices) and `ml/catalog` (families, components, extras, install, uninstall, weights, self check) (#952, #963).
- Internal: the measure and compare modules live in `ml/measure`, and the three long comparison functions give their class rows and their answer to helpers (#952, #963).
- Internal: the segmentation modules live in `ml/segmentation`, and the segmentation learning is split into its state, training, prediction and measure parts (#952, #963).
- Internal: the model version modules (versions, cards, promote, export) live in `ml/versions`, and the logic of the comparison of boxes and of the errors of a version moved out of the API routes into `ml` (#952, #963).
- Internal: the learning of the anomaly type is a short sequence of steps that share one run state; no change for people using the app.
- Internal: the fine-tuning of classes runs as steps that share one run state, like the training of boxes and regions (#962).
- Internal: the detection training is a short sequence of steps that share one run state; no change for people using the app.
- Internal: the learning of the classification type is a short sequence of steps that share one run state; no change for people using the app.
- Internal: the segmentation training is a short sequence of steps that share one run state; no change for people using the app.
- Internal: the job kinds, the run log of a training and the reading of a version card live with the shared training pipeline and the versions (#962).
- Internal: the three training jobs open their run log with one function, and the fine-tuning gives its card, its result, its margin calibration and its inputs to helpers (#962).
- Internal: the block the box and mask answers edit, the ranking of suggestions and the take-back of a rejection live in one module (`labeling/review.py`) instead of two copies.
- Internal: boxes and regions count the suggestions a person can review with one shared helper (#961).
- Internal: one `identity_migration` and one `utc_now` in `core/storage.py` replace the copies in the workspace, project, label and task modules, and the merge module uses the `name_key` of the project models.
- Internal: the store getters and their `*Dep` aliases live in `web/api/deps.py`, so routers stop importing each other, and one `CheckedTypeDep` replaces the repeated check that the project has the annotation type in the routes that take only the project and the type.
- Internal: `toImage` and the SVG element helper live in `shell/dom.js`, and `report` and `quietly` in `shell/api.js` replace the repeated toast-and-catch blocks.
- Internal: the workers read JSON lines and scale rows to unit length with one shared `_common` module instead of copies.
- Internal: the modules of data/formats, data/export, labeling/boxes and labeling/shapes drop the prefix that repeats their package, and the architecture and contributing guides describe the real layout (#952).
- Internal: the boxes and shapes modules of the labels live in `labeling/boxes` and `labeling/shapes`; the shapes module is split into geometry, mask pixels and shapes, and the two long review functions share their helpers (#952).
- Internal: the embedding, head, unknown-class and ranking modules live in `ml/embeddings` (#952).
- Internal: the learning, automatic learning, advice and round-review modules live in `ml/learning`, and the Likely calibration read from the model card moved there from the labels API (#952).
- Internal: the modules of ml/anomaly, ml/learning, ml/detection, ml/segmentation, ml/measure, ml/envs and ml/versions drop the prefix that repeats their package (#952).
- Internal: the folders of the package (workers, families, components, examples, web) come from one module, and the package data covers JavaScript two folders deep (#952).
- Internal: the size rule enforces the final ceilings (Python modules 800 lines, JavaScript 700, CSS 800, functions 120), and CONTRIBUTING says the reference sizes (#952).
- Internal: the size rule enforces ceilings (Python 500 lines and 70 per function, JavaScript 600 and 100) and keeps the lower numbers as targets (#952).
- Internal: a rule keeps files and functions small (Python 400 and 50 lines, JavaScript 500 and 80) and forbids nested definitions, with an allow-list of today's exceptions that can only shrink (#952).
- Internal: the development tools are grouped by use, `tools/dev` and `tools/eval/<task>`; the evaluations run with `python -m tools.eval.<task>.<name>` (#952).
- Label (segmentation): when the eraser leaves only a crumb of a suggested mask or region (under a thousandth of the image), the correction is not saved as a nearly empty object; it says no pixel is left, like an empty one (#944).
- A read of a JSON file of the workspace that meets a replace (a card during a Learn) is retried instead of logged as damaged_file (#942).
- Import by folders: a folder named Unlabeled, Unknown, no label and the like (in any case) is proposed as images with no label, not as Defect or as a new class (#941).
- Evaluate (segmentation): the table per class says images, pixels, IoU and Dice (or images, masks, AP50 and recall) and the class under the floor counts images or masks, not boxes (#940).
- Label (boxes): the header has the Learn button and the "Learn again on its own" bar, as in classification, and the empty-state action finds the button (#937).
- Evaluate: switching the language on the page now redraws the whole body in the new language, in both directions, instead of only the title and the sidebar (#936).
- Evaluate (anomaly): the learning curve draws the image AUROC of each version, not a macro-F1 the anomaly measure does not have (#934).
- Label (review) on a phone: the toast of an answer stays above Accept, Correct and Reject instead of covering them (#898).
- Label (segmentation): correcting a region with the eraser no longer saves the specks the stroke cut off as extra objects; the larger pieces stay (#897).
- Label (segmentation): Cut takes the polygon under the first point when none is selected, and says so before drawing when there is none (#877).
- Docs: the Evaluate page is no longer called Measure or Evolve (Measure is a section of it; Compare and the version timeline are in Models), and segmentation is no longer listed as a type without models (#863).
- Overview and Evaluate: the next step says to review the suggestions when they are what is left, and the Evaluate empty state offers to keep some labeled images to measure (#862).
- Models: the tab is in the address (`models/train`, `runs`, `versions`), so Back, a reload and a shared link keep it; the title is the new section as soon as the address changes, a project's pages show a placeholder while they load, and an import report is not shown again after the person leaves Data (#857).
- Segmentation: a version of `sem-memory-dense` exports to ONNX from its version card, the DINOv2 backbone and the dense head (logistic or MLP, with the standardisation and the remap of the threshold of each class) as one graph that gives the probability of each class on the patch grid, with `model.json` describing how the application stretches and thresholds the planes; the edge refinement stays in the application.
- Evaluate (segmentation): a version measured on images that have left the reference shows the strip "Measure again", which predicts on the images in the evaluation now and replaces the measure and the worst images (#787).
- Models: the card of an anomaly version links to the Normal images that score above the threshold of their own bank (when there are some); Data opens with them as the filter (#780).
- Data: `?ids=` in the address cuts the list to those images, shown as a chip with their count and a button that clears it; it composes with the other filters and an empty list offers to clear it (#780).
- Images: the list takes `ids` (a comma list, up to 500) as a filter that composes with the others; an id the project does not have matches nothing (#780).
- Segmentation: the region families by example (`sem-matching-patchknn`, `-insid3`, `-frost` and `-seggpt`)
  also score each image they learned from that is marked complete or has a class marked absent, leaving that
  image out (`support.regions/`), so the Likely level of regions can be calibrated with fewer validation
  images (#768).
- Segmentation: each training checks the images marked complete with no object or with a class marked absent, and a mask or region that contradicts the mark becomes a suggestion with `check: true` (accepting it takes the mark off, Undo puts it back); `ins-matching-ntt` scores each image it learned from leaving it out (`support.instances/`) and the levels count those images with the validation ones (#768).
- FROST regions family (#497): `sem-matching-frost` compares each class with the rest by a density ratio on frozen DINOv3 patches, with no training (ViT-S/16 on CPU, ViT-L/16 on GPU, experimental; an own, simpler version of the method). The `dinov3` component gains the ViT-L/16 weights.
- Anomaly: new family `ano-efficientad` (EfficientAD): a student network is trained per project to reproduce a frozen teacher and an autoencoder, and the patches where it disagrees are the defects; weights and the Imagenette penalty images are downloaded with consent and pinned by SHA-256, and a component file can now name the address of a file that is not on the hub (#494).
- Anomaly: EfficientAD leaves out at least 5 Normal images (at most half) to choose the threshold from, so 10 Normal images are enough to get suggestions and maps (#494).
- Anomaly: tests for the EfficientAD networks and losses (#494).
- Anomaly: the type check of the EfficientAD networks also passes where torch is not installed (#494).
- Anomaly: new family `ano-padim` (PaDiM): a ResNet-18 or WideResNet-50-2 describes every position of the Normal images, each position gets a mean and a covariance, and a patch scores its Mahalanobis distance; light and fast, for aligned images (#493).
- Anomaly: new family `ano-patchcore` (PatchCore): a WideResNet-50-2 describes the patches of the Normal images, a coreset of them is kept as the bank and a patch of a new image scores its distance to the nearest one; the comparison family when there are hundreds of Normal images (#492).
- New region family `sem-matching-matcher` (experimental, GPU only, research only): Matcher style, the patches
  of a few of your masks are matched one to one with those of a new image, sets of the matched points prompt SAM
  2.1, and the masks closest to the examples are joined, with no training. It shares the worker, the shots and
  the SAM 2.1 and DINOv2 components with `sem-matching-gfsam`, unchanged for GF-SAM. Its code is for academic
  use, so the model picker marks it research only.
- New region family `sem-matching-gfsam` (experimental, GPU only): GF-SAM style, a graph over the DINOv2 matches
  of a few of your masks picks the point prompts and SAM 2.1 cuts the region, with no training; it reuses the SAM
  2.1 and DINOv2 components and their downloads. The choice of the example images of a class is shared with
  `sem-matching-seggpt` (`workers/_shots.py`), unchanged for SegGPT.
- Click-to-segment: new experimental family `int-samhq` (SAM-HQ, Apache-2.0 code and weights) for thin structures and fine edges, with Light HQ-SAM (ViT-Tiny) on CPU and ViT-B, ViT-L and ViT-H; a Standard / Fine edges switch in the S tool selects it, `bench --family int-samhq` measures it, and the new extra `samhq` installs it.
- Click-to-segment: the download consent names SAM-HQ for its own weights (it said SAM 2.1), and on a narrow screen the networks stack so their licence chips stay inside the screen (#473).
- Anomaly: new family `ano-winclip` (WinCLIP): CLIP compares windows of the image with sentences that describe the normal and the defective object, so it works with no Normal image, and also with the windows of 1, 2 or 4 Normal images; a family may declare `needs.min_per_class` 0 and the anomaly learning then does not ask for a Normal image; new extra `winclip` (OpenCLIP) (#472).
- Anomaly: the learn state follows the family chosen (WinCLIP needs no Normal image), the parameters set in the picker (steps, coreset ratio, shots...) reach the learning, and a family trained per project says so in the picker (#472).
- Anomaly: on a phone the map legend sits under the image, the result line names what each family keeps (patch bank, distribution, trained network, sentences and windows), and a family that needs no Normal image learns with "Learn from the sentences alone" (#472).
- Anomaly: new family `ano-musc` (MuSc): each image is scored against the other images of a pool with no label, using DINOv2 features, so it works before any Normal image is labelled; experimental, MIT with a commercial licence offered by the authors (#469).
- Anomaly: the picker line of MuSc says it compares each image with the others of the set, no labels needed (#469).
- Anomaly: new family `ano-dinomaly` (Dinomaly): a frozen DINOv2 encoder with registers and a decoder trained per project on the Normal images to rebuild its tokens; where it cannot, the patch is abnormal; experimental (#467).
- Anomaly: the result line names what Dinomaly and MuSc keep, and the licence chip of MuSc reads "MIT / commercial" in both languages (#467, #469).
- SANSA regions family (#456): `sem-matching-sansa` follows the region of a few of your masks with SAM 2 Large and
  the SANSA adapters, as the frames of a video, with no training (GPU only, experimental). New components `sam2`
  (SAM 2 Hiera-L, Apache-2.0) and `sansa` (the universal adapters, MIT, from the release of the SANSA repository).
- docs: CountGD (#455), DE-ViT (#462) and SINE (#483) are listed under "Networks not included" in the detection and segmentation models pages, with why they were dropped.
- Regions by example: the recommended family changes. `sem-matching-frost` (ViT-S/16) is recommended on CPU and on an Apple GPU and `sem-matching-seggpt` on a CUDA GPU; `sem-memory-dense` is no longer the recommended one. On the images measured they did better than the dense head.
- SegGPT regions family (#454): `sem-matching-seggpt` paints the region of an example on new images from a few of your masks, with no training (SegGPT ViT-L/16, Apache-2.0 weights, experimental). New extra `seggpt`.
- TIPS memory family (#437): `cls-memory-tips` learns from examples on the image tower of TIPS S/14 (the default on CPU) or TIPSv2 B/14 and L/14 (L/14 the default on CUDA), Apache-2.0, experimental. The architecture is a compact copy in the backbone worker, the weights are the authors' vision-only checkpoints, and no remote code is run.
- BioCLIP memory family (#435): `cls-memory-bioclip2` learns from examples on the image tower of BioCLIP (ViT-B/16, the default on CPU) or BioCLIP 2 (ViT-L/14, the default on CUDA), MIT, for biological images only; experimental. The backbone worker builds OpenCLIP image towers (new `open_clip_torch` in the `ml` extra).
- OpenCLIP extra (#435): `open_clip_torch` is no longer in the base `ml` extra; Anomaly with WinCLIP and the BioCLIP memory family share one extra, `openclip` (it replaces `winclip`), so only the people who use those families install it.
- Perception Encoder Core memory family (#433): `cls-memory-pe` learns from examples like `cls-memory-dinov2` on the image tower of PE-Core, in four sizes (ViT-T and ViT-S at 384 px, ViT-B at 224, ViT-L at 336; ViT-S by default), Apache-2.0. A component variant can now fix its input size in its `config`.
- Classification family cls-memory-dinov3: learn from examples on the DINOv3 ViT-S/16 embeddings (timm copy, no account needed; DINOv3 License recorded in the card).
- Label (segmentation) on a phone: Draw mode shows the options of the tool in use over the bottom bar (brush size slider with S, M and L, eraser, polygon modes, click-to-segment) with 44 px targets, and Fill holes is in the more menu (#248).
- Segmentation family sem-matching-insid3: regions by class prototypes on frozen DINOv3 patches, in the style of INSID3 (experimental; DINOv3 License recorded in the card).
- New experimental family `ins-finetune-rfdetr` for polygons and masks: it fine-tunes the instance segmentation head of RF-DETR (Seg Nano, Small, Medium and Large, Apache-2.0) on the masks of the project, with the same training plan as the detector (#245).
- Click-to-segment has a fast mode: the S tool switches between SAM 2.1 and MobileSAM (`int-mobilesam`, new `mobilesam` extra), with the licence of the weights next to the name, and `bench --family int-mobilesam` measures it (#243).
- Detection: the family det-derived-regions takes boxes from the maps of the region model a project already has (connected components, no new network): parameters for the region threshold, minimum area and clean-up, the source version and class map recorded on the card, licences inherited and a stale mark when the source changes (#242).
- Learn (boxes): the family det-derived-regions comes first and Recommended when the project has a region version, and is disabled with the reason when it has none or no class shares a name; a version that follows an older region version shows a Source changed mark on its card and in the list, and the models API gives `state.derived`, `source` and `stale` (#242).
- Segmentation: new experimental family `ins-finetune-maskrcnn` fine-tunes the Mask R-CNN ResNet-50 FPN of torchvision (COCO weights, new box and mask heads) on all your objects with full replay, keeps the best epoch by validation mask AP50 and warm-starts from the previous version; install it with the new extra `maskrcnn`. The weights licence is not stated by torchvision and is marked unverified.
- Segmentation: new experimental family `sem-finetune-unet` fine-tunes a U-Net (`segmentation_models_pytorch` over a ResNet-18, ResNet-34 or EfficientNet-B0 encoder) on all your masks with full replay, keeps the best epoch by validation mIoU, reads large images in tiles, warm-starts from the previous version and exports the model to ONNX; install it with the new extra `segtrain`.
- U-Net fine-tuning finds the weights of its encoder again, and the top tile, the note and the column of a segmentation run name its own measure (mIoU or mask mAP50).
- Add the segmentation family `sem-matching-patchknn`: regions by k-NN of each DINOv2 patch against the labelled patches of the masks (a bank, nothing trained), with `k` and `bank_size` (stratified sample and a memory ceiling), comparable with the dense head on the same images.
- New family `ins-matching-ntt` for polygons and masks: instances by example (SAM 2.1 automatic masks and DINOv2 matching) that keep the masks, sharing the worker of `det-matching-ntt` (#238).
- New family `ins-derived-boxsam` for polygons and masks: each box of the current detection version becomes an object mask through a SAM 2.1 box prompt, with the box as fallback; it cannot run without a current detection version and a new one marks the version out of date (#237).
- Models (segmentation): the Compare panel and the "Compare with..." button of a version are shown, so two segmentation versions can be compared (#235).
- Compare works for segmentation versions: the paired group bootstrap on the mask mAP50 of separate objects or on the mIoU of the class of each pixel, with per-class differences, "Not enough data" and the verdict that never promotes a version (#235).
- Visually hidden labels (the library scope caption, the quiet review source line, the draw button names) share one rule in app.css with `.sr-only` instead of repeating it in each stylesheet.
- Activity: every row opens the page where its job shows, whatever its state; finished exports say how many images they wrote and where; the pager gains First and Last.
- An Activity page in the side menu lists every job with the filters of the top-bar panel (All, Running, Done, Failed or canceled, Versions), a project filter and pages; the top-bar panel links to it.
- The Activity control of the top bar lists only the jobs running or waiting, with progress and Cancel, and a link to the Activity page; with nothing running it opens that page.
- Activity rows of an import say what the job did ("Task 1: 60 added", "0 added, 1 duplicate") and how long it took, and an import with labels names its two steps (adding the images, then the labels) so the count of the command line never goes back.
- Overview > Progress counts the Normal images only for an anomaly project, so the defect images no longer ask for a goal.
- Label (anomaly): before the first version the screen no longer asks for the score map of each image, so the browser console stays free of not-found errors.
- Training with no family uses the default trainer of the type, and a family of another type is refused with the
  families of the type; the box and shape suggestion routes answer `type_not_available` for another type; the
  "nothing new" refusal says to make a version current first and, in the terminal, how to learn again; the
  terminal writes UTF-8; an import no longer counts as taught the images that kept their own label.
- The API answers in one shape: the lists of classes, types and click-to-segment networks come as an object (`{classes}`, `{types}`, `{engines}`); views and tags are renamed with `PATCH`; deleting images that are not in the project answers 404 `image_not_found`; a body that is not JSON names `body` and a value outside a fixed list names the allowed values; `HEAD` works on the image file and thumbnail; a busy project names an import or export once (#1598).
- The server writes a log: `<workspace>/logs/app.log` (rotated, five older files kept) and the console get one line per record with the time, the level, the logger and the job being run. `serve --log-level` or `CONTINUOUS_LEARNING_LOG_LEVEL` sets the level, and `GET /api/health` names the log file (#1597).
- A damaged data file with no previous copy logs only the file itself, not a missing `.bak`.
- The archive of a whole project is its own package (`archive/`), above the data and the models it packs.
- Import: a box import can bring in more images with no box and no mark, which wait to be labelled.
- Detection: with fewer checked boxes than Likely needs, the level calibration says too few (not unreachable), and Data > Suggestions to review says why no box is Likely and how the level is set.
- Label: a box tells its position as well as its size to a screen reader, in its name, in the Shapes list and after each move or resize by keyboard; the spoken line no longer keeps the old language after a switch.
- The folder picker and the hint of the folder import also read a path pasted with quotes around it.
- Evaluate By group and Compare now give a version of boxes the same mAP50 and recall as Measure: they read the boxes Measure scored, kept with the version, instead of its suggestions. A version measured before needs Measure again to be split or compared.
- Label and Curation: the image area and the similarity map are announced as interactive areas, with a short line that tells their keys to a screen reader.
- No "damaged_file" warning in the log while a version is being written: a version whose card is not there yet is left out of the list quietly.
- Change type is offered only when a type can change: the project menu and Settings > Types hide it for a type that already holds labels, suggestions or versions, instead of opening a dialog where nothing can be chosen.
- pre-commit no longer runs tests; CI runs the suite in parallel with pytest-xdist.
- Tests: the access-log check no longer depends on the order the tests run in.
- The test suite passes again in CI: the tests expect the plain-word error texts, the app address refusal, the parameter ranges without parentheses, and boxes clipped to the image.
- Deleting a class also removes the labels kept to measure that carry it, so no label points to a class that
  no longer exists, and the delete dialog says how many images kept to measure lose that label.
- In Settings > Classes the "name already in use" message wraps inside its field instead of running under the
  Color and Add class buttons.
- Label: the list of classes in the class picker has a name for screen readers.
- Clearer CLI and API answers: an export of results with nothing waiting for review says why, an out-of-range parameter gives its range, the reading of examples is named as the training examples, and an interval bound is never written as -0.0.
- A command refuses the app on its port when that app is open with another data folder, instead of changing the data of that folder.
- CLI: a learn round whose family lacks its component names the component and where to install it in the app, instead of pointing to a button; the families listed after a wrong --family leave out the test ones unless the server offers them.
- The import and export commands end with one line that says what they did: the images added, the duplicates, refused and masks, the labels, boxes and shapes set and the classes made, or the images, boxes and masks written and the folder.
- `export --results --run-on` keeps the current version: a learn round adds a version to the history, writes its answers for the export and makes the previous version current again.
- The card of a classification version, learned from examples or fine-tuned, records the licences of its family (code and weights) and whether it is for research only, as the cards of the other types do.
- A COCO or CVAT XML export leaves out the images still to label, so importing it back keeps them to label instead of marking them No object; the export dialog says so.
- Compare no longer counts near-duplicate groups that were never computed: it says each image is its own group. The en note on what the range does not cover now says plainly that no clear difference does not mean the two versions are the same.
- Installing a component shows its step (downloading, then installing) instead of a percent that stayed near the end; Activity and the CLI name the component of each install and removal job, and their errors name the component instead of its technical id.
- The Installed components help in App settings says an environment that runs with the app cannot be removed here because it runs with the app, not because the app does not manage it.
- Settings > Components: Install on a component row asks about the component (its name, the families it lets you use, the licences of what it installs); each row, installed or available, shows the licences and source of what the component installs instead of those of one of its families; every Install button is named after what it installs for screen readers. The DEIMv2 licence shows by its name only, with the restriction in the translated chip.
- Settings > Components has an Available list next to the Installed one, with the families that use each component, its license, its source and Install; a family that needs a component names it in Models, and "Others" in the details is replaced by what the families do.
- Settings > Components: Installed lists every component whose families work in the environment, also one whose packages came with another component, so each component is always in Installed or Available. A component whose packages are all used by another installed one has no Remove (removing it would remove nothing); its row says which component to remove first.
- Components have one naming rule (what they are, never a family name), are sorted by the name shown, leave families that cannot run here out of "Used by", and keep the action in a fixed column.
- Components: when the app runs from a Python environment that has no component yet, the first Install makes the app's own environment and installs there, so Remove, Rebuild and Delete work for what the app installed. An environment that already has components added outside the app keeps receiving them, and the note under Kind says that none can be removed there.
- Settings > Components: Remove on a component speaks of the component (what stops, Curation's embeddings and search by content for the image components) and says it is installed again on the same page; the toast reads "Removed: <name>". Installs, removals and changes of the environment show a Cancel button while they run, and the Remove button is off meanwhile. While Rebuild or Delete runs, Install and Remove on the rows are off with the reason as their tooltip, and the Rebuild question no longer says the components can be installed again later.
- Controls are named by their visible text: the purpose of an import, the types of a project, Snap to edges, Go to the next image after labeling, the filters of Label and the links of the side menu and the phone bar.
- Label: Copy previous also copies from the last image given boxes or shapes on the screen when no earlier
  image of the list has any, and its reason says so when there is nothing to copy.
- Curation diverse picks: a line explains the distance, the rows say what each distance is measured from (also when nothing is taught), the picks come back after a reload and the number field has the style of the other inputs.
- Curation says in place when embedding the images fails, with the reason and a button to try again.
- Curation: while the images are embedded the map says how far the job is and keeps its button off, also after a reload or a change of check, instead of offering to start the job again.
- Curation gallery: Esc clears the selection and goes back to the map, as the × does, and the bar no longer offers View images inside the gallery.
- Curation map on a phone: the zoom buttons sit in a row under the map instead of over its points.
- Curation: when the map needs a component that is not installed, it names the component and offers its Install button in place, then embeds the images once installed; the error of a missing component names it and points to App settings > Components.
- Curation: the Install UMAP layout dialog names the packages it installs from PyPI and their licenses, and says it also turns on the HDBSCAN and Ward clusters; those two methods say in the list that they need the install.
- Curation: clearer cluster method names, near-copy groups named as such with their group and image totals, "all" for a one-class cluster, the same thumbnail size letters as Images and one name per role and action.
- Make current removes the suggestions of other versions; a classification version measured before the images kept to measure now asks to learn again, and learning again with new images kept to measure is not a copy.
- Data opened with a class filter counts the images of the project, and a class in the command palette names its project and opens the Images tab.
- After a job or a task is deleted in Data, the chips, the banner about the images kept to measure and the counts of the page are read again.
- The import and export reports of Data are remembered as dismissed per project, so an old report no longer comes back after visiting another project.
- With a filter on Data, the Images tab badge counts the images shown and the header says how many of the project's images are shown (3 of 24 images).
- Data: Select all names every image of a long list and selects them all; the labeled import offers a class level once when two levels give the same classes; the export dialogs have Browse; the delete task and job dialogs say nothing goes for good before the trash is emptied, and the last job no longer says the next ones move up; in Label, Clear suggestions stays on one line on a phone.
- Each data file of a project (project.json, images.json, tasks.json, the labels) and the job queue keeps its previous copy as `<name>.bak`; a damaged file is restored from that copy on its next read, and the damaged one is kept as `<name>.damaged` (#1593).
- The reason Learn and suggest is off is written whole under the buttons of the Data header, and the subtitle no longer wraps to a second line.
- Data: boxes, polygons and masks have no Learn button in the header (Label and Overview open the training); classification keeps it.
- Data: the flag, check and open note counts follow the class filter, a long list offers "Select all N matching" (and a second Ctrl+A takes every match, not only the page read), and the search scope reads "In names" so it is not taken for a sort.
- On a phone, Data shows one result strip at a time (the export one while it is there) so the tabs are not pushed down.
- On a phone the Data header shows Trash and Learn as icon buttons next to Import and Export instead of a More actions menu, and the Trash button carries its icon on every screen.
- Data: the preview of a class folder import no longer says "0 masks", the examples-per-class advice does not ask to lower a value of 1, the pt text of "Use as examples" fits one image, the segmentation export is named "YOLO-seg" like the import, and the download question names the model as the person knows it instead of "dinov2 vits14".
- Data: "Use as examples" refreshes the Labeled and Not checked chips, the Projects list shows the last change of the images and labels as "Updated", each project remembers its own export folder instead of the one of another project, and the similarity map names the images kept to measure instead of calling them "No class".
- Data: the tabs read Tasks, Images, Curation. Trash has Select all and counts the ticked images; deleting every image empties it, so the separate Empty trash button is gone. Duplicate cards keep compact buttons with the "Stays" badge on the picture and "Hide the others" for the rest; the check chips lose the share line under them, and the gallery of a selection hides the group arrows.
- The Data page keeps a Trash button when the project has no images but its trash does, so trashed images can be restored or deleted for good.
- DEIMv2 detection: the model code of DEIMv2 (DEIMv2 License, research and other non-commercial use only) is no longer shipped with the application. It is downloaded unchanged from the repository of its authors, pinned to a commit and checked file by file, with the weights, only after the license is accepted: a check box in the consent dialog, or `--download` on the command line, which names the license first.
- The delete hint of the annotator now points to the trash at the top of the Boxes or Shapes tab, which deletes every box or shape of the image.
- The Delete project dialog says when other projects use some or all of its images, whose files then stay.
- The Delete project dialog and the danger zone say the project goes to the trash in App settings, where it can be restored.
- Masks from boxes say, before learning and in Evaluate, that they are measured only on the images kept to measure that the detection version answered, how many those are, and why the others have no answer: they teach the detection version.
- A segmentation version derived from boxes no longer shows "Source changed" as soon as a region version exists, and a version of boxes derived from regions no longer shows "Out of date" when a detection version is current: each check now reads only the versions of its own direction.
- Train no longer shows a parameter count or a size choice for a family with one way of working and no network, such as Boxes from maps. A derived family names what its button makes ("Make boxes from m1") and no longer promises training charts.
- Examples: a detection example project (fridge objects, MIT licence) joins the catalogue: 40 images with their boxes, of which 10 per class teach and the rest is kept to measure, and 85 images to label.
- Label review: A, Enter and X on a Don't know say that it offers no class and how to pick one, X answers a suggestion wherever one is on screen instead of typing into the class search, and the card of a version of the whole image always names its Don't know suggestions; a fine-tuned version counts only the suggestions Label shows, without the images kept to measure.
- The streamed, guarded download lives in the core (`core/download.py`): the weights and the example datasets share it, and the data package no longer imports the ML package for it.
- The suggestion reviews of boxes and masks no longer carry `setLevels`: the slider alone decides how many suggestions show, so the call and its tests are gone.
- EfficientAD starts with fewer steps where learning is slow, and its progress says the step and the time left.
- Settings > Components: after Rebuild the environment stays "Managed by the app" with Rebuild, Delete and Remove, also when the home folder is given in another spelling (a Windows short name, a relative path).
- Label: the eraser on a selected polygon now says it erases masks and offers Convert to mask, instead of doing nothing.
- Evaluate says that its Likely and Don't know counts are for the images kept to measure, and adds the suggestions of the version by level, counted the same way as in Runs and Versions.
- Evaluate draws the confusion matrix of a classification version again, with its counts/rows toggle.
- Every block of Evaluate reads the images a version was measured on: By group and the Likely curve keep the images kept to measure and the near-duplicate groups of when the version learned.
- A learned class with no box kept to measure is listed at 0 and the version gets no headline mAP50; Train names such classes.
- A fine-tune without a Likely level counts its checking examples, and the precision-recall curve says it pools every class.
- Evaluate hides the Group by buttons while a version cannot be split by group, says the intervals come from draws among images when no image was grouped with a near-identical one, and draws a learning curve for polygons and masks (mIoU or mask mAP50 by objects per class).
- Evaluate no longer says a version is not the current one while the suggestions come from it.
- Evaluate says why a share right cannot be promised next to the message (the surest level, how many of its answers are right and how low the true share could be), and the empty state reads naturally in pt and en.
- The example project has one consent step: the card is a picker ("Use this example") and the dialog that follows shows the size, license and source before anything is downloaded; the import card says "Classes set on 6 of 60 images" for the labels instead of a count that goes back from the images.
- The example project keeps 132 images with no near-copies of each other: 20 teach, 40 are kept to measure and 72 come with no label, so the first learning leaves suggestions to review and no leak warning.
- Code: the example projects are split into the catalogue (`data/examples.py`) and the download and unpack of an archive (`data/example_download.py`); nothing changes for a person.
- The export dialog of a project of classes no longer asks for the layout a second time: the title says it and Choose another format changes it.
- Exporting a project with images kept to measure no longer writes them as unlabeled images: every scope leaves them out and the result counts them, unless "Also export the images kept to measure" is ticked.
- The Export menu of Data opens inside the window, aligned to the right edge of its button, with every item readable.
- A failed run names the model whose weights could not be downloaded, instead of showing a placeholder. An anomaly run shows the image AUROC, never macro-F1, and Train shows the failure of the last learning by example with Try again.
- Projects: the first screen says what the app does for each type (classify images, find objects, outline regions, spot defects) and that the images are never sent anywhere; its steps no longer speak of sorting pictures only.
- Folder picker: the Folder field follows the folder being browsed, so it always shows what will be imported.
- The geometry checks also look at the images still in progress.
- Label: the Drawing issues filter is now Geometry issues, with a tooltip that says what it lists; pressed again
  it goes back to the list and the image it left.
- The Data grid draws the boxes a model suggested on the thumbnails, dashed, at every level, next to the boxes a person drew.
- Classification by examples leaves out the whole near-duplicate group of each example in its leave-one-out (head choice, ridge penalty, Likely and Don't know levels, accuracy on its own examples), so video frames and burst shots no longer make the head look better than on new scenes. A class with a single group has no leave-one-out.
- The near-duplicate groups of a project live with the data (`data/groups.py`), so the data package no longer imports the ML package for them.
- By group (Evaluate and Compare by group) gives no number for any group when the whole measure has not enough data, and says so; a classification group of one class gives the recall of that class, compared with the same class on the rest, instead of a macro-F1.
- Curation map: HDBSCAN clustering runs again instead of failing and falling back to k-means.
- The Help dialog opens at its first line with the focus on the Close button, instead of scrolled down to the
  link at the end.
- The record of an image in the index of a project lives with the projects (`projects/image_records.py`), so the projects and the labels no longer import the data package for it.
- The trash of the images of a project lives with the images (`data/media/image_trash.py`), so the projects package no longer imports the data package for it.
- Images: Not checked lists only the labeled images its count holds, and each flag chip has its own short tooltip.
- An import that brings a copy of an image kept to measure under another class keeps it kept to measure and lists the conflict, instead of turning it into an example of the other class.
- Importing an export of this app made with the images kept to measure keeps its split: the images under
  `reference/<class>/` (or with `reference_class` in `labels.csv`) are imported as kept to measure, whatever
  the labels of the rest are for, and the preview says how many.
- The Projects list says what a share is about (for example 9 of 9, 15 kept to measure) and the new-classes sentence of an import ends with one stop.
- Deleting a job or a task moves its images to the project trash, where they can be restored with their labels and suggestions, and the confirmation says how many go there.
- A job set to New in Data > Tasks stays New after a reload, even when all its images are labeled, so a finished job can be opened again.
- Tasks: each job has a state (New, In progress, Completed) set from a menu in its row; the states move up with the jobs when a job is deleted.
- Settings can stop a job of a model after a number of minutes, and a job that runs out of memory says so in plain words.
- Jobs: `GET /api/jobs` filters by `state` and `kind` and pages with `limit` and `offset` (the answer has `total`); `DELETE /api/jobs/<id>` takes a finished job out of the history and `DELETE /api/jobs` clears every finished one; the command line gets `jobs list`, `jobs cancel`, `jobs wait` and `jobs clear` (#1595).
- Map clusters with k-means keep the best of ten starts, so they follow the visible groups and no longer change with the seed.
- Label tells when every image of the project is kept to measure, instead of saying the project has no images, and the "Keep all to measure" option says how to get images to label.
- Label: Copy previous and the choice of what to copy are one split control (Shift+D and Shift+S); the image list has one Hide/Show control in the tool rail; Check labels keeps the bottom bar in a 1440 x 900 window; boxes and shapes no longer show the zoom cursor over the image.
- Segmentation: one hint per tool, in the band under the image; the brush strip has one size slider with its value (the left toolbar picks brush or eraser), and its end button reads "New object (Esc)".
- Settings: deleting a class in use in detection or segmentation moves its boxes or shapes to another class; the Trash says where a restored image goes; the train panel of segmentation no longer speaks of detection.
- Compare with a version works for a version learned with the automatic score threshold, says so when the comparison cannot be read, and is no longer offered in segmentation, where only boxes are compared.
- Label: Mark complete on an image whose only open suggestions are Likely ones asks once and can accept them and mark the image in one click; Uncertain or hidden suggestions still have to be answered first. A selected suggestion shows one frame (its dashed line with handles) instead of a second ring.
- Esc now leaves full screen in Label of boxes, polygons and masks, as F and the button do.
- Label: Flag is a yes/no mark for a review pass and the text goes in a Note (pt "Sinalizar", no longer "Marcada" like "Marcada como completa"); the new note field takes the whole width of the panel; ignored drawing issues stay listed on the strip with Show ignored and Show again.
- The Label screen has a Full screen button after fit in the bottom bar (and the F key on the screens of boxes, polygons and masks): it hides the app menu, the top bar and the rows over the image and asks the browser for real full screen; fit keeps the 0 key.
- Label: the image number field is wide enough to tap, even when the task has fewer than ten images.
- Label: an image with boxes or shapes that is not marked complete is in progress and stays under To label; the Labeled count, the job progress and the export of labeled images hold only Complete and No object. The chips under Labeled are All, Complete and No object, in one row for every type of objects, with what teaches the model in the tooltip of Labeled. A selected polygon has one thicker frame, and "Saved" appears only once an image is on screen.
- Label: the counters move only when an image is marked complete, the pace waits for two days of history, Check labels and Drawing issues count the task and job on screen, the list heading names the mode, and the job strip shows the job state with "Mark job completed".
- Label: the keyboard shortcuts list is grouped by what the keys act on, with one row per key in each group; Compare with the model is W, and the keys line of the image follows the mode while a suggestion is selected.
- Label: one button per action. *Mark complete* is the button for an image with nothing to find, and the keyboard shortcuts open from Help or the ? key.
- Label: the counts of the side panel tabs are badges on the same line, and the four tabs fit the panel.
- Label on a phone: the image starts higher because the status chips, their note and Issues fold behind the ⋯ button while they filter nothing; a status that is on stays in view.
- Label: plain names and tooltips for the review controls: the level chips explain themselves, Check is now No object?, Issues is now Drawing issues, Errors of m1 is now Compare with m1, and the line above the image no longer repeats the size of the selected shape.
- Label > Click to segment: a network whose component is not installed is marked Not installed in the picker; choosing it names the component in the bar with its Install button (no Try again), and the image is prepared once installed.
- Click to segment: no spinner behind the download question, no Points / Box toggle (a click adds a point and a drag a box), the footer counts points and the box in words, and `[` and `]` move the suggestion slider on any keyboard layout.
- Label: the rows of the Shapes tab show their Duplicate and Delete buttons (Reject for a suggestion) instead of a menu, *Delete all* moved from the bottom bar menu to the head of the Shapes tab, and the tab reads *Shapes* for polygons and masks.
- Label: the masks of a version of objects carry their scores, so the slider is offered; when the suggestions of an image come from an older version than the header, the bar names it and the slider and note follow that version.
- Label: the tag of a box or shape on the image reads "person #2", the name of the Boxes or Shapes list; the image chip says Not labeled or No object like the Labeled filters; an empty list says it once; a class search with no match shows one sentence and a hint about boxes or shapes; a very small object reads under its limit; Undo and Redo show their keys; "Drawing issues" is the one name of the drawing checks in Label, Data and Settings.
- Images kept to measure are counted with the labeled ones in one sentence on every screen (Projects, Overview, Settings), for example "60 labeled: 30 teach, 30 only measure".
- The next step of Overview says how many images are labeled in the same sentence as the list, the tile and the task row ("50 of 60 labeled: 30 teach, 20 only measure. 10 to go.").
- Data, Overview, the tasks and the Projects list say the labeled images one way for every type: the labeled images out of the ones to label, with the images kept to measure apart ("20 of 92 labeled (22%) · 40 kept to measure").
- The packages follow one layer order (core, projects, labeling, data, ml, archive, web, cli_api) and a rule test fails when a package imports a layer above it.
- Learn and Learn again no longer use a family kept from Models > Train once its components are missing; they use the default family instead of failing.
- The Learn tooltip names the installed family it uses in place of the recommended one, and the message of a family that is not installed points to the Install button next to it.
- Learn on Data and Label uses an installed family of the type when the recommended family is not installed, and offers Install for it when none of the type is installed.
- The main learn button is named Learn and suggest in every type, the detection side tab is Boxes, and undoing Complete reads Mark in progress.
- Licence: the README, the research notes and the Portuguese guide now say the same thing: Continuous Learning is under Apache-2.0, and some optional model families have their own licences (some for research and other non-commercial use only), listed in the licence table. A `NOTICE` and a `THIRD_PARTY_NOTICES.md` list the third-party code included and what is downloaded at run time; both go into the package with the licence.
- The Likely threshold of boxes and of classification answers is chosen as a fixed sequence from the best score down, stopping at the first score whose share of right answers is not backed by the bound, so the promised share of right Likely answers holds on new images.
- Training progress names what it counts (batches, steps or images) in the jobs API and in `jobs wait`, and a Likely level that is not on the curve is answered with the levels allowed.
- Evaluate gives the share right of the Likely answers only from 10 answers on, with its 95% interval and whether the interval reaches the target; with fewer answers it gives only the counts, as the coverage curve does.
- Two lines of the parameter range and results export changes are wrapped to the line limit.
- Importing PNG masks leaves out the tiny pieces (under 0.1% of the image) that rasterised edges split off a class, always keeping its largest piece; the preview says how many are left out.
- The Mask R-CNN fine-tune reads the official COCO weights again: the file is an older PyTorch pickle, read in full only when its SHA-256 matches the pinned one.
- A masks export with instance ids imports back as the same objects: an object cut in parts by a later one over it stays one object.
- Evaluate and Versions say when a version has no measure because it learned from every image kept to measure
  (or from near copies), instead of "measured on 0 images" and "no images kept to measure", and point to keeping
  other images or learning a new version.
- Measuring a version again leaves out the images it learned from, also when the project has no near-duplicate groups, and counts them as nearly the same as an example.
- The current version of examples suggests for images imported after it: "Suggest again with this version" (and `cl predict`) embeds them and runs its head, without adding a copy version.
- The comparison of two versions says whether the McNemar test agrees with the verdict, instead of always saying it confirms it.
- The weights download dialog names the model with its size (SigLIP 2 ViT-B/16), never by the size alone.
- The side of the image is called Image size in every family, Dinomaly and EfficientAD say they train a small network on a frozen image model, and the Mask R-CNN card shows no review placeholder.
- Models: the version in use says "Labels changed" when the labels of its type changed after it learned (a class, a box, a mask, a mark, an image kept to measure or excluded), so learning again would use them.
- Data: Move to task can also move the selected images to the end of a task that exists; they leave the task they were in.
- Overview: the next step has one button named like its action (Import images, Label images, Review N suggestions, Learn and suggest, Make m1 current) instead of the same links to Data, Label and Models.
- Dependency updates are no longer opened as automatic pull requests; security alerts stay on.
- Download consent dialogs (model weights, sample projects) show the licence, the source and where it is kept, without a size; the Curation help no longer promises one.
- Keep opentelemetry-api below 1.46, the version that breaks FastAPI's telemetry.
- Overview: the Labels card takes the whole row, as the Progress card, when it is the only card on its row.
- Overview counts the images with Likely boxes waiting for review in a detection project and links to them in Label.
- Overview Progress: the hint uses the full card width, anomaly defects list their labeled images (without a goal), and the pace says it averages over calendar days.
- Overview: after a learning, the step that asks to make a version current also says how good the newest version is (its main metric with the interval, or that there is not enough to measure yet), with a link to Evaluate.
- The page test of the learning curve layout is skipped when Node is not installed, like the other tests that run JavaScript in Node.
- Learn sends nothing while a parameter of the family is out of range, and a refused parameter is named as the interface shows it ("Training steps" of "Dinomaly"), in pt and en.
- The model picker shows the licence of the weights next to the code licence when they differ: FROST and INSID3 now read Apache-2.0 and the DINOv3 licence of their weights.
- Label: while a polygon is being drawn, Ctrl+Z removes its last point instead of undoing the last saved change, and changing image keeps the points and says how to close or cancel the polygon.
- The Delete project dialog counts the images in the project's trash too, and says how many are there: a delete for good frees their files as well.
- The menu of a project has one "Edit name and description" entry instead of two that opened the same dialog,
  "Change type" appears only while the project lacks a type, the Labeled column reads "0 · 0%" for a project
  without images like the others, and the Name column wraps by word instead of breaking inside a word.
- Project pages: when the app cannot be reached, they say Could not open the project with Try again, instead of Project not found; Data, Label, Models and Evaluate also offer Try again on their error.
- Projects can be saved as templates (annotation types, classes with colours and order, and type settings; never images or labels), and the New project dialog can start from a template or from another project's classes, showing the classes before creating.
- Projects: chips keep the projects of one type, with counts; each type has its own colour and icon; the id of a project is shown next to its name and found by the search.
- The Classes column of the Projects list counts the classes of every type of a project, so a project with all
  types no longer shows a dash when its first type has no classes.
- The tasks, the label store and the annotation types name only what they need of the image and label stores, so the projects and the labels no longer import the packages above them.
- A folder or file path pasted with quotes around it (Windows Explorer "Copy as path") is accepted in every dialog that takes a path: the quotes and the spaces at the ends are removed before the path is checked.
- Importing boxes the project already has, with the rounding of another format (within a pixel), counts them as the same: no conflicts and no boxes imported.
- Look: two style rules that no screen uses (`.picker-note` and the `.btn-small` alias of `.btn-sm`) are removed.
- Code: two constants that nothing read (`DAMAGED_CODE`, `NEW_LABELS_HINT`) are removed.
- Code: five methods and functions that nothing called are removed (the sync-folder check of the storage, the upload shortcut of the image import, the shortcuts of Projects, Classes and Tasks); their tests now use the general methods.
- A research-only family whose components carry no licence of their own, such as SegFormer or Matcher, now shows its licence and asks to accept it before the first download.
- Restoring images from the trash puts them back in the task and job they were in; images whose task is gone go together into one task named "Restored from trash".
- The result line of the learn panel names mask mAP50 or mIoU for segmentation models instead of failing.
- Results export keeps the version number as a number, so the latest version is picked right past version 9.
- Run cards: one Cancel, the size named once, each number once; a detection fine-tuning shows its epochs and curves; a learning by example shows its count and time left and says Learn.
- Click-to-segment: Enter accepts the candidate right after a click on the image, and an accepted candidate becomes editable polygons, one per separate part (specks left out), the same rule as an accepted suggestion; the "Keep as: Mask | Polygon" switch is gone.
- Label: a mouse click on a click-to-segment candidate or on the preparation pill now reaches its button instead of panning the canvas.
- Click-to-segment: Enter accepts the candidate right after a click on its thumbnail.
- Click-to-segment: the pointer is a crosshair over the image and shows busy only while the network works; the candidates read Small, Medium and Large with a tooltip each, Points and Box say what they do, the polygon modes read New shape and Cut a hole, and a selected mask shows one frame instead of three rings.
- Click-to-segment keeps a candidate as polygons simplified by their size, without crossing themselves, and the
  Simplify slider lowers its tolerance while the outline would cross itself or a hole.
- Code: the test-only `SamCache.fetch`, `Fetch`, `Encoder` and `temporary_of` are removed; the cache is written by the SAM worker.
- Accepting or correcting a suggested mask or region now adds a polygon traced from its pixels (holes kept), so its vertices can be edited like those of a drawn polygon; Undo still gives the suggestion back.
- A segmentation version learned from labels now records the licences of its family and whether it is for research only, as versions of boxes and anomaly do: every card takes them from the same rule.
- Segmentation runs name their own measure while running (not macro-F1), and the chart of an RF-DETR segmentation run says mask AP50, not box mAP50.
- A segmentation suggestion that covers separate areas now comes as one suggestion per area, each with its own box; specks smaller than 0.1% of the image are left out, and each area of a region gets its own score.
- Settings > Components names the SegFormer component in pt and en instead of showing its id.
- Ticking an image in Data no longer pushes the grid down: the selection bar sits after the grid and stays at the bottom of the window.
- App settings tabs are in the address (for example #/settings/storage), the Components help only tells to remove where Remove exists, and every cache row says what it holds.
- App settings has a Trash tab with the number of deleted projects, the command palette opens it, and the toast after a delete links to it; Storage keeps each folder behind a Copy path button, in its long form, and says how many projects the trash holds.
- Settings: each downloaded weights file names its pinned revision and the versions that need it, so you can see why a file is in use before deleting the unused ones.
- Label: a large image is drawn sharp again once a zoom or a move stops, in full screen too.
- The Help of Activity describes Activity, the palette finds Activity, New project, Import and Learn and suggest, and the buttons of Projects appear with the list so they no longer move under the pointer.
- In Settings > Shortcuts a key another command already has no longer ends the capture: the message appears
  under the row and the next key is taken without clicking Change again. The row of the `?` key is named
  "Show the shortcut list", and the shortcuts that go to a section of a project are not offered, and do
  nothing, on the Projects page.
- Settings > Shortcuts keeps a new key as it is pressed, with or without Shift (F2 alone opens the shortcut list after choosing F2), says before the key is pressed when the first key of a sequence or Ctrl / ⌘ stays, and writes named keys as they are written elsewhere ("g F4").
- A job keeps its images: moving, trashing or deleting images makes only their own job smaller, and the later jobs keep their images and their state. Images added to a task fill its last job only while it is New.
- The Storage page no longer says that labels, versions and images are never deleted: it says they go only with
  their project, through the Trash.
- Label: the bar of the suggestions keeps the slider and *Accept the Likely...*; the per-image accept button and the Likely / Uncertain toggles are gone (Mark complete accepts the Likely rest, Shift+A stays).
- Polygons and holes in Segmentation Label take their class colour again: the SVG helper now sets styles through the CSSOM, which the page security policy allows.
- Data: Move to task in the selection bar makes a new task of the selected images (a filter result or a saved view too); they leave the task they were in.
- Data > Tasks and Overview offer the same actions on a task row (Show images, Label); a fully labeled job shows its count instead of Done next to its state.
- The tasks and jobs routes of the API count in the project's own annotation type when `type` is not given, as the other routes do, instead of answering 404 for a project without classification.
- Overview: each task row shows Label as a button beside Open, in place of a menu with one item.
- Tasks and Overview: a job with every image labeled shows Finished, task and job rows share the same Label button and "N of M labeled" text, Overview hides links next to zero counts, the next-step text names the Learn and suggest button, and Storage tells how many files each folder holds.
- App settings lists the saved project templates with a confirmed delete, and the example project is now a small sample: a few dozen images, about half labeled to teach and half kept to measure.
- Search by content: in Curation only the best matches become the selection, the model names show in full, and the texts say "model" instead of "backbone".
- The top bar no longer repeats places: its menu, which held App settings and Keyboard shortcuts (in the sidebar and in Help), is gone on wide screens and keeps only theme and language on a phone, and a phone has no menu button that opened the sidebar as a drawer with the same places as the bottom bar.
- A polygon traced from a mask (an accepted segmentation suggestion, Convert to polygon) no longer crosses itself
  or touches its holes, and is simplified with a tolerance by its size: a large object keeps tens of vertices
  instead of hundreds, still filling at least 97% of the mask (IoU).
- Models > Train: a first learning starts short, with one sentence on what will happen (the examples and the recommended network) and the Learn button first; Choose another network opens the full chooser, which then stays open in that project.
- The Train page names the number of images in its summary of box examples.
- Models > Train keeps the family list while a learn is running, so detection projects show the same layout, and the short start now uses the full page width.
- An option that only works with another one (turned copies, LoRA size, trained blocks) is disabled until that option is chosen.
- Nothing changes for people: the steps that read the near-duplicate groups and the support lines of a training are now shared by the detection, segmentation and classification trainings.
- Models: the steps of Train (Family, Size, Parameters) are second-level headings, so the outline of the page has no gap.
- In the Trash of Data, Restore selected and Delete selected for good stay off until an image is ticked and are hidden while the trash is empty, and the tick box sits on the thumbnail.
- Data > Trash: *Delete selected for good* now asks first, saying how many images go and that it cannot be undone; Cancel has the focus.
- Importing a folder or files from Data keeps the mask images beside their photos apart in every project, as the command line does, instead of adding them as images when the project has no segmentation.
- Label: Undo and Redo walk each move, resize or class change of a suggestion in Correct, and the Undo
  button takes back a brush stroke on a suggested mask.
- The export of the data of a version lives with the versions (`ml/versions/version_set.py`), so the data package no longer reads model versions.
- Versions: the card shows Delete as a visible button and the list rows no longer have a menu; a version
  with no Likely level says why; runs of deleted versions say so and can be cleared; the Likely target starts
  at 90%; the download notice is hidden once the weights are here; sizes are named once; `model.json` lists
  every ONNX output under `outputs`.
- One-action menus became buttons and duplicated controls were removed: the job row has a Delete button, an installed network has a Remove button, Overview shows one *Add images* link on the row of the whole project instead of one per class, *Select all shown* no longer turns into a second *Clear selection*, and *Go to Learn and suggest* opens Models > Train in Data for boxes, polygons and masks (it did nothing) and is gone where the Learn button is next to it.
- Tests: the worker tests no longer fail when a heartbeat line comes before hello on a slow machine.
- A test keeps a YOLO folder with no class-names file importing its boxes under classes named by their number.
- A YOLO folder that has only polygons is first read with the polygons turned into their boxes in Import images with boxes, so its images are not marked No object.
- Label: the zoom value and the gamma of Adjust the view follow the language of the interface (2,5× in Portuguese, 2.5× in English), not the language of the browser.

## 0.5.1 - 2026-12-07

- Label: the note at the end of the list (images still not labeled, or all done) is written again when the counts change, so it no longer says images are left after every one was labeled (#925).
- Label (boxes and masks): pressing Ctrl+Z twice quickly after answering a suggestion no longer says the label was changed by another person; the second press says there is nothing to undo (#915).
- Evaluate: a version of the anomaly type that has a measure shows its image AUROC with the interval, instead of a script error (#911).
- Learn again on its own: the number of new examples is saved when the field is left or Enter is pressed, not on every keystroke, so typing 100 no longer starts a learning at 10 (#906).
- Settings: the network weights that a segmentation or an anomaly version runs count as in use, so "Delete unused weights" no longer removes them (#899).
- Anomaly Evaluate: a measure with not enough data shows the sentence with the Normal and abnormal counts and the floor instead of a raw script error (#891).
- Export (pt): the report reads "Exportação em Pastas por classe: ..." and the class folders note lists reference_class and images/_unlabeled (#890).
- Label: the auto-learn popover moves left when its button sits near the right edge, so it stays inside the window and its switch can be reached at 1280 px (#889).
- Label (boxes) on a phone: the status filters of the Labeled tab wrap onto a second row, so the last one (No object) is no longer cut off without a cue (#888).
- Data: the image viewer is a modal dialog for screen readers (role, aria-modal, name and description) and says what the image is next to its file name: its class, Kept to measure, the suggestion or the state of its boxes (#887).
- Label (boxes): after Ctrl+Enter (Nothing to find here) with the next image open, Ctrl+Z and the Undo button go back to the marked image and take the mark off, as in classes (#886).
- Data: a project without Segmentation or Anomaly is not asked about masks in the folder and labeled imports or in the class folders export (#885).
- Data: the Import and Export menus open from the left edge of their button instead of sliding under the sidebar (#884).
- Label: the last image labeled with a key keeps showing its class: a read of its label that began before the key no longer puts back 'Not labeled yet' (#883).
- Import with boxes: the preview counts how many images teach and how many are kept to measure the way the import draws them (each image once, for its rarest class name), and says "1 is kept" in the singular (#882).
- Evaluate of segmentation: when images are kept to measure but none could be scored (they show only classes the model did not learn), the screen says so instead of also saying that no images are kept, and the Runs row no longer offers to keep some (#881).
- Label: the progress of a segmentation or boxes project counts the images that have objects or are marked complete, so it agrees with the Labeled tab (#880).
- Label: a task or job that does not exist links back to the Label of the same project and hides the keyboard shortcuts button; an unknown address such as `#/foo` is rewritten to `#/projects` (#876).
- Import of polygons and masks: the path error is cleared when the format changes (#875).
- App settings: the cards use the whole width of the page (Appearance and Shortcuts side by side, Components and caches across) and stack in one column on a phone (#864).
- Import with boxes (YOLO): the option to turn polygons into boxes shows only when the folder has polygons, and the boxes per class of Models > Train are listed with the largest class first (#861).
- Anomaly Label: "Show where the image differs" no longer turns on while there is no map; asking for it says why there is none. An image that came with a mask now shows the defect region over it, with a new "Defect" button in the tool rail (key `D`, on by default, disabled with a reason on an image with no mask). The region is only shown, not edited (#860).
- Anomaly import of a labeled dataset: "Teach from a few" teaches with Normal images only. The number is "Normal images that teach", the table gives Defect no images to teach, and every Defect image is kept to measure (#859).
- Anomaly projects: importing a labeled dataset now proposes Normal for the folders named like Free, Good, Normal or OK and a defect class for every other folder, instead of a new class for each folder. A name that says "Existing class" with no class picked is no longer counted as assigned and Import waits until it has one (#858).
- Label (segmentation): the eye and "more" buttons of a shape row are named with its number, and the name and size wrap instead of being cut, so a screen reader and the eye can tell rows of one class apart (#856).
- Import with polygons or masks: the images are also found in an `images` folder beside the folder of the COCO or CVAT file, Enter works in the images field, "1 mask" is no longer plural, the button says the import is starting and the first dialog has the width of the preview (#855).
- Segmentation screens use their own words: Overview speaks of regions and has no second Tasks tile, Settings > Classes drops the "normal" class advice and says the Images column leaves out the images kept to measure, and Label > Info names the row Shapes; the Portuguese Label strings no longer mix in "mask" and "prompt", the key hint names its keys and the undo message is one status (#854, #852).
- Label (segmentation): masks drawn with the brush or click-to-segment have a thin outline in the class colour, so they are as visible as polygons (#853).
- Label (segmentation): the option strip keeps the height of two rows, so switching between Polygon, Brush and Eraser no longer moves or rescales the image (#850).
- Label (segmentation): on a phone the Classes, Shapes and Info tabs are no longer hidden under the image and its action bar (#849).
- Label (segmentation): Enter and Esc act on the image right after a tool is picked on the rail or an option of click-to-segment is clicked (#848).
- Label (classification): the strip of a suggestion no longer starts with the 'no label yet' sentence, so the chip and the note of the rejected classes are not cut at 900 px (#829).
- Delete project: the dialog, the menu and the toast no longer promise a trash the app cannot open; they say the app cannot bring the project back and that a copy of its data stays on disk, to be recovered by hand (#828).
- Folder import: a mask named like its photo plus _label, -label, _segmentation or -segmentation (the KolektorSDD convention, PartN_label.bmp) is kept as the mask of the photo instead of being imported as an image, a BMP mask is kept as a PNG, and the option to detect masks is offered in every view of a project that has a type other than boxes, such as Detection in a project that also has Segmentation (#827).
- Data: a search box finds images by part of the file name, and it works with the task, job, segment and class filters; the images list takes `q` for it (#826).
- Import with boxes: a YOLO-seg folder (one polygon per object) is no longer a dead end. The preview offers
  "Turn the polygons into their boxes", which imports the smallest box that holds each polygon
  (`polygons_as_boxes` in the preview and the import body); without it the polygons are still refused as
  `box_shape`, and the primary button is now disabled when nothing would be imported.
- Import with boxes: the Import button stays off only when the files hold polygons and no box (images alone, or marked No object, can still be imported), and the option to turn polygons into boxes goes back to off when the format changes (#825).
- App settings, Components and caches: every installed component shows a readable name in Portuguese and English, including D-FINE, RF-DETR and detection by example (OWLv2), instead of the raw extra name (#824).
- Anomaly family: the Portuguese help of the image size reads "custa cerca do dobro do tempo" (#823).
- README: the anomaly type is listed as available with the family `ano-anomalydino`, and the Quick start names the four annotation types (classification, detection, segmentation and anomaly); the models tables show AnomalyDINO as available and list only the families and types the application has (#822).
- Label (boxes): switching the language repaints the queue chips, Show everything, the dismiss button, the strip and the threshold bar at once (#821).
- Segmentation: "Most useful first" and rejected regions as negatives were measured offline on the family `sem-memory-dense` (`tools/eval_seg_data.py`, `tools/eval_seg_order.py`, `tools/eval_seg_rejections.py`); neither saved labels steadily, so a version of regions keeps no order (`ml/region_order.py` stays off) and a rejected region is still only hidden on its image (#816, #232).
- Segmentation review: "Accept the likely..." accepts the Likely masks and regions of a whole project, task or job after a sample was checked (crops with the pixels tinted, the error bound, `accepted_batch` objects that never teach), and the slider takes its steps from the scores of the scope, placed by rank as for boxes, with the place kept per project (#809, #810).
- Segmentation review: in Correct (E) on the Label screen, the person can paint and erase the pixels of a suggested mask or region with a brush and an eraser (R, Shift+E, `[` and `]` for the size, Ctrl+Z one stroke back, Restore, Esc), and the answer carries the edited pixels so the object is saved as `corrected` (#808).
- Anomaly: a version without enough reserved images says how many Normal and abnormal images are kept to measure and how many each side needs (#807).
- Anomaly: the Train panel names the bank of Normal patches instead of a prototype for a version without a head (#806).
- Anomaly: opening a project without a label index, or with a stale one, no longer logs damaged_file; the index is a disposable cache (#805).
- Dataset export: labels.csv gets a reference_class column, when an image has a class kept to measure, so the reference classes of an imported dataset (the Normal and defect folders of an anomaly project) are no longer dropped (#804).
- Anomaly: exporting a version says the anomaly type has no ONNX export instead of asking to learn again (#803).
- The overlay of the class of each pixel in the Measure tab draws the differences with the two-tone hatch of the design (the suggestion or reference colour next to its black companion line), as the legend does (#788).
- Anomaly: the measure and Compare resample the images kept to measure by physical part, as the leave-one-out scores do, not image by image or by near-duplicates alone (#739).
- Segmentation export: the result card and `manifest.json` count the objects that lose pixels under a later one in the mask PNG of object ids (`overlapping`) and the masks with several parts that YOLO-seg writes as several lines (`multipart`) (#729).
- Tests of the segmentation export read annotations.json and the run-length of masks and polygons with holes through the COCO API (pycocotools) instead of a hand-written decoder (#728).
- Data page of a segmentation project: the thumbnails count shapes instead of boxes, the batch class dialog ("Label N selected") that does not apply to regions is gone, and the image that opens in the viewer shows its polygons and masks in their class colours (#718).
- Label (boxes): the note of a flagged box shows on its own line at any width (#712).
- Segmentation tools on a phone: the HUD sits at the top of the image, left of the Fit button, instead of over the image status card (#711).
- Label (segmentation): click-to-segment can keep the candidate as polygons (Keep as: Mask or Polygon, remembered), traced by the new `POST .../ml/sam/outline` (#710).
- Label (segmentation): click-to-segment offers 'Use the region suggestion, then fix with the brush' when the image has a suggested region (#709).
- Label (segmentation): click-to-segment shows 'Next image ready' beside the image counter once the next image is encoded (#708).
- Draw mode on a phone: the message of a tool waits out of sight while the tool grid is open, so the tools can be tapped (#700).
- Segmentation tools: the HUD stays on one line from 768 px, its hint and counter shorten with an ellipsis before the Done button is pushed to a line of its own (#699).
- Label (segmentation): a selected polygon has Convert to mask in the option strip, and a polygon traced from a mask has a Simplify slider that redraws it with fewer vertices; each is one undo step (#696).
- Models: the warning of a long training also shows when the chosen GPU is marked slow for the family, not only for the CPU (#693).
- Export of boxes: an option in the dialog (and `reference` in `POST /api/projects/{id}/export`) also exports the
  boxes an import kept to measure, so a dataset leaves the app whole instead of leaving those images with no boxes.
- Export of boxes: the guides now say that the option also exports the boxes kept to measure, and a test covers a label with boxes of its own plus a reference (only its own leave, with the counts per class in the manifest) (#692).
- Label (boxes): the hint of the images missing for Likely says "about N" as an estimate that changes with each version, and says when the project probably holds too few images (#691).
- Label on a phone: the state strip is a row above the image instead of lying over it (#689).
- A disabled choice of a segmented control (the GPU option) is muted instead of struck through, and a long choice in the Models picker wraps inside its box (#688).
- Zero takes the plural form in counts of both languages, for example "0 imagens · 0 tasks" (#687).
- Label (boxes): the class chip of the review strip shows the class name instead of one letter (#686).
- Label (boxes): the answers and notices of an image close when another image opens (#685).
- Label (boxes): the tag of a box inside the selected suggestion stays readable (#684).
- Label (boxes): the review bar keeps its place when the last suggestion of an image is answered, so the image no longer moves (#683).
- Regions by example: the family `sem-memory-dense` learns the class of each pixel from a few masks on frozen DINOv2 patches with a logistic or MLP head, a threshold per class chosen on the examples, optional edge refinement and kept patch grids under a disk ceiling; the card of a version of regions also measures the position prior on the reference images (#233).

## 0.5.0 - 2026-12-06

- Label: the popover of "Learn again on its own" opens towards the right of its button, so it is no longer cut off at the left edge of the window below 1400 px (#812).
- Runs of the anomaly type: the note under the table names the image AUROC instead of macro-F1 (#800).
- Label on a phone: the chip with the suggested class and level shows above Accept, Pick another class and Reject (#798).
- Anomaly learn: the size asked for reaches the family as its resolution (it was dropped and the learning ran at the default), and 224 is a size AnomalyDINO accepts.
- Label screen for the segmentation type: suggested masks and regions are drawn over the image and answered with Accept, Correct (another class), Reject and Undo, with the keys of the boxes and "Accept Likely in this image"; the slider and the level toggles show only when the version gives real scores, and for hard masks the bar says every suggestion is Uncertain (#766, #786).
- Label: the legend of the score map sits at the bottom right of the image, so the undo toast at the bottom left no longer covers it.
- Label: a letter typed while the Info tab is in front opens the Classes tab and goes into the class search.
- Label: the image open while the first learning ends gets its chip, level, outline and score map at once, not after another image is opened.
- Learn again on its own works for segmentation: it counts the new images marked complete and queues the training of the newest version's family (#767).
- Models screen for segmentation: the examples are objects, a version shows its output (separate objects or class of each pixel), its measure and a Predict button, and the picker, the run card and Make current work for the type (#767).
- Segmentation: training, prediction, the list of versions and making a version current work through the API for polygons and masks; the Learn state counts objects, and a version made current writes its mask or region suggestions (#767).
- Segmentation review, core: a person can accept, correct (another class or edited pixels), reject and undo a suggested mask or region; a region is answered as one unit and becomes one mask object per connected part; "Accept Likely in this image" is one write; a rejected mask is kept and Forget takes it back (#766).
- Segmentation review, routes: the suggestions of an image list their masks and regions (no pixels) with the rejections and whether the version gives scores, the pixels of a suggestion have a route, and `review` takes edited pixels in a correction; an answer to a suggestion that a newer version replaced is refused (#766).
- The level chips of the review filter (Likely, Uncertain, Don't know) keep 44 px on a touch screen between 768 and 1099 px (#757).
- Version card of the anomaly type: the shares at the threshold as counts (defects found, Normal images flagged) (#653).
- UX.md: the Learn button count, Info Looks like and why, and the shares at the threshold of the anomaly card (#653).
- Label: the header strip wraps to a second row below 1400 px so the progress text never meets the Learn button, and the suggestion chip of Info wraps its name instead of cutting it.
- Runs of the anomaly type show the image AUROC of the version instead of the macro-F1 (#653).
- Measure tab for segmentation: the primary numbers with their interval, the table per class, the worst images first and, for the class of each pixel, the overlay of where the model and the reference differ (#733).
- Segmentation measure: a training measures the reference (mask mAP50 for separate objects, mIoU for the class of each pixel), writes it in the card and keeps the worst images; two read-only routes give them and the overlay of the regions (#733).

## 0.4.2 - 2026-12-06

- Label header: with a task open, the title, the scope, the Learn button and the progress wrap instead of overlapping below 1100 px (a broken CSS rule).
- Label and the top bar keep the 44 px of a touch target on a touch screen between 768 and 1099 px: toolbar, tool options, tabs, class search, keyboard button and type switcher (#757).
- Anomaly: the Learn button counts the Normal images it learns from, and Info says what a suggestion looks like and why in one sentence (#653).
- Anomaly Learn button: counts the Normal images from the reserved Normal class (it showed 0), and 0 reads right in Portuguese (#653).
- Tests: an image kept to measure gets no chip, level or map after learning, and the map is on the scale of the version that suggests (#653).
- Anomaly learning with every image labeled no longer fails: with no image left to predict the version is still made, with no suggestion (#744).
- Models of the anomaly type: the Train tab starts a learning (the "Learn" button) instead of posting to the training route, and the Versions list shows the image AUROC with its interval and n per side, the value of the version card (#738).
- Fine-tuning (RF-DETR): the class heads of the job start from the first rows of the pretrained heads, as the authors of RF-DETR do, instead of anew; a head started anew scored every query about 0.01, so the first stage kept proposals picked by chance and RF-DETR learnt nothing on a small set (#734).
- Fine-tuning (RF-DETR): the backbone learns with the layer-wise decay of the authors (each ViT block at 0.8 times the rate of the next, the patch and position embeddings the lowest); without it the first optimiser steps moved the embeddings so much that the pretrained features were lost and RF-DETR learnt almost nothing on a small set (#734).
- Fine-tuning (RF-DETR): each class head of the job starts from the pretrained class that scores its boxes highest on a few training images; the first pretrained row, used before, is a class that never fires (#734).
- Fine-tuning (RF-DETR, D-FINE): the pretrained weights load through the key renaming of `transformers`; the published RF-DETR weights are in the layout of their authors, so before almost none of them loaded and RF-DETR trained from random weights (#734).
- The mask brush and the SAM tool work the same in every segmentation project: a stroke paints the selected mask or a new object, and an accepted SAM mask is a new object. The "Protect other classes" option is gone.
- Export of a segmentation project: the dialog chooses the output, separate objects (COCO, YOLO-seg, CVAT XML or mask PNG with the id of each object) or the class of each pixel (mask PNG with the class of each pixel, or one mask PNG per class); `manifest.json` records it and a format that does not write the output is refused (`export_output_format`) (#730).
- The import of polygons and masks no longer reports overlapping regions: every object is kept as it is, and the export chooses whether the files describe each object or the class of each pixel.
- One **Segmentation** annotation type replaces instance and semantic segmentation: each polygon or mask is one object of its class, and instance or semantic is the output of the model (`ins-*` families give each object, `sem-*` families the class of each pixel, both offered in a segmentation project). A project of the old types is migrated when it opens: a project with both joins the classes by name, keeps the objects of both and writes the merge to `project.log` (#730).
- The import of mask PNG files also reads instance-id masks (with an `instances.json` that gives the class of each id) and one binary mask per class (`masks/<class>/<image>.png` or `masks/<image>_<class>.png`), the layouts the export writes (#717).
- Fine-tuning (RF-DETR, D-FINE): a small project steps the optimiser several times an epoch and a training makes at least 300 steps, running more epochs than asked when needed; before, about 14 images gave one step an epoch and the CPU default learnt almost nothing (#715).
- The "not enough examples" message says the minimum per class and how many classes reached it, instead of "0 so far" (#713).
- Detection docs say what to expect from a small reference, the tuned score threshold on a small support and the "more images" estimate of Likely (#701).
- Detection: after each Learn the new version also looks at the images marked as having no object (complete with no box, or a class marked absent). When it finds a box there, the image goes to the new chip Check under Suggestions to review in Data and Label, with the boxes as suggestions: accepting one takes the mark off, rejecting it keeps the label and the same version does not flag the image again (#695).
- Label: the image fits the free height between the review strip and the bottom bar on a short window, also when the strips are redrawn as an image opens (#682).
- A long step of a worker (one forward pass on a slow or shared CPU) no longer fails the job with `worker_timeout`: the worker writes a `heartbeat` line every 30 s from a thread of its own, and a worker that sends only heartbeats for 1 hour is stopped with `worker_stalled` (#680).
- Likely needs a stronger margin in every type: the Wilson lower bound of its precision is now one-sided 95% (`LIKELY_Z` 1.645), so a Likely cut rests on at least 25 answers when all are right (42 with one wrong). For the anomaly type the levels are also weighted by the share of defect images expected among the images to predict (estimated from their scores, or the labelled share), so Likely abnormal no longer holds only for the mix of the labelled images; the card keeps the share used (#668).
- The anomaly guide gives the levels measured on a second split of KolektorSDD and Magnetic Tile (#668).
- Version card of the anomaly type: says how the threshold was chosen ("automatic, from N Normal images", or why there is none) and, when no suggestion can be Likely yet, what is missing (#653).
- Label of the anomaly type: the suggestion chip says the side first, "Abnormal · Crack · Likely" or "Normal · Uncertain", in the answer bar and in Info (#653).
- UX.md describes the anomaly screens built so far: Models (Learn, AUROC, threshold lines), the suggestion chip and Show where (#653).
- Label of the anomaly type: "Show where" (key M) draws the score map over the image on the fixed scale of the version, with a legend in words; it is off by default, remembered per project, and says why when there is no map (#653).
- Anomaly type: "Learn again on its own" now works as in classification, counting the images newly labeled Normal or with a defect class, from 5 images labelled Normal and a first version (#652).
- Offline replay `tools/eval_ano_rejections.py` of anomaly rejections: with the mask no rejected image is flagged again on the rejected side, and adding rejected images to the bank does not improve the AUROC (#652).
- Anomaly type: a rejected "abnormal" is suggested Normal by the next versions, whatever defect class they would name, and a rejected Normal its defect class, both at most Uncertain; a rejection never enters the bank of Normal images nor the measure (#652).
- The Models screen and the result line of Learn no longer break on a version of the anomaly type: the card shows its image AUROC, the line names the bank of Normal patches, and Compare says it compares the image AUROC (#651).
- Anomaly versions can be compared: Compare runs a paired group bootstrap of the image AUROC on the images kept to measure that both versions scored, with the Normal and defect sides shown and at least 10 of each. A most useful order for the anomaly type was measured offline and stays off, because it did not save labels against random order (#651).
- The anomaly type learns: Learn builds the bank of the Normal images (from 1 image; suggestions from 5), scores each one leaving out its whole physical part (the import folder when the Normal images are spread over many folders, joined with its near-duplicates), calibrates the levels, measures the image AUROC with the shares at the threshold, and suggests side and level for the images nobody labelled; a read-only route gives their score maps, never of the images kept to measure, and the disabled Learn says how many Normal images are missing (#650, #619).
- On a narrow screen the reason next to Learn wraps under the button instead of running past the screen (#650).
- Test families fake-instance and fake-semantic (NumPy only) follow the segmentation contract: they learn a mean box per class from the masks and write instances/ and regions/ files, with shared contract tests (#231).
- The dataset view of a segmentation family: polygons and masks of the images marked complete, with the path of each mask, polygons painted into mask files when the family asks (#231).
- Suggestions of kind mask and region for segmentation projects: a model's guesses for an unlabelled image are stored as PNG files apart from the label, with a level, and a mask a person rejected is not suggested again (#231).
- Prediction files of a segmentation family (instances and regions) are read and checked by the core: file format, score and probability ranges, class and size checks, per-class mask NMS, and a per-class region threshold with bilinear upsampling in bands (#231).
- A manifest of a family that produces region_probs declares provides_scores (real per-pixel probabilities or hard masks), and the families list exposes it (#231).
- Segmentation jobs: a training of a family that gives separate objects or the class of each pixel reads its prediction files, calibrates the levels on the validation images, makes a version with its answers and card, and writes mask or region suggestions; predict refreshes them (#231).
- Instance segmentation measure: mask mAP50 by mask IoU matching with a seeded group bootstrap interval, floor per class, evaluation subset cap, images streamed one at a time, and the data of the worst-images view (#230).
- Semantic segmentation measure: mIoU, mean Dice, per-class IoU and pixel accuracy with a seeded group bootstrap interval, floor per class, streamed images, class maps from the probabilities or from the union of the objects of each class, and the data of the worst-images and overlay views (#230).
- Segmentation projects export their polygons and masks to COCO (polygons and run-length) and YOLO-seg from the Export menu, with the same subsets as boxes; importing the files gives the same pixels (#229).
- Segmentation projects export their polygons and masks to CVAT XML (#229).
- Segmentation projects export mask PNG files: the class of each pixel for regions, the id of each object (with the class of each id) for instances, or one binary mask per class (#229).
- The Export menu of segmentation projects offers COCO, YOLO-seg, CVAT XML and mask PNG, with the same dialog and result card as boxes (#229).
- Segmentation projects import images with polygons or masks from the Data page: COCO, YOLO-seg, CVAT XML or a folder of mask PNG files, with the regions found, how they are stored, the unknown names and the overlapping regions in the preview and the report (#228).
- Polygons and masks import from COCO (polygons, RLE, crowd), YOLO-seg, CVAT XML 1.1 and folders of mask PNG files into segmentation projects, as examples or as reference, with a preview of the classes, the conversions and the overlapping regions (the later one is kept in semantic segmentation) (#228).
- Click-to-segment API (`int-sam21`): `prepare` encodes the image on screen and the next one with SAM 2.1 as a job on the device lane, `decode` turns points and a box into candidate masks (smallest first, with the predicted IoU and a best guess) in a warm worker that keeps the network loaded, and `close` stops it; nothing is saved until the person accepts a mask (#227).
- `continuous-learning bench --family int-sam21` measures the SAM 2.1 encoder per image, the decoder per click and, on images with a mask next to them, the clicks needed to reach IoU 0.9 (#227).
- Segmentation types gain click-to-segment (S) in the Label workspace: positive and negative clicks or a box prompt, three candidate masks with thumbnails and "Best guess", Enter to keep the mask as a label of the person, Esc to discard, Backspace for the last prompt; the image is encoded once with a pill and Cancel, the next one ahead; a +/- toggle on a phone (#227).
- Segmentation types gain the brush (R) and the eraser (E) in the Label workspace: size in image pixels with slider, field, `[` `]` and S/M/L presets; smooth strokes; click to stamp, Shift+click for a straight line, Alt+click to fill inside an outline, Shift+F to fill holes; a keyboard pen (arrows and Enter); a ring above the finger on a phone; "Protect other classes" in semantic segmentation; one undo step per stroke and masks saved as 1-bit PNG at the size of the image (#226).
- Segmentation types open the Label workspace with a polygon tool: draw with clicks and close on the first point, Enter or a double click; cut holes; drag, add and remove vertices with mouse or keys; snapping to other polygons, edges and the border; undo, autosave and the phone draw mode as for boxes; imported masks show and can change class or be deleted (#225).
- Segmentation types: the masks paired with the images become polygons and masks of a class per pixel value (one per class for regions, one per part for instances), teaching from a few and keeping the rest to measure as for boxes; keep to measure and use as examples also move polygons and masks (#224).
- New annotation types `instance_segmentation` and `semantic_segmentation`: polygons with holes and masks (PNG or run-length) saved per image with their own `rev`, `complete` and `absent`, one mask file per object with orphan files removed, conversion between polygon and mask with a tolerance, regions as the union per class, and counts in the summary; the Label page shows a notice until the drawing tools arrive (#224).
- New detection family `det-finetune-dfine`: a D-FINE detector (Nano, Small, Medium, Large or X-Large, Apache-2.0 COCO weights pinned on the hub) fine-tuned on every box of the type, with the loop, the warm start, the ONNX export and the slow CPU note of the RF-DETR family, and the `dfine` extra installable from Models (#220).
- New detection family `det-matching-owlv2` (experimental): detection by example with the image queries of OWLv2 B/16 or L/14 (Apache-2.0 ensemble weights pinned on the hub), no text and no training; the regions are the patches of highest objectness, cached per variant, and the exemplars, negatives, tuning and levels are those of `det-matching-ntt`; the `owl` extra is installable from Models (#219).
- New detection family `det-finetune-rfdetr`: an RF-DETR detector (Nano, Small, Medium, Base or Large, Apache-2.0 weights pinned on the hub) fine-tuned on every box of the type, with epochs, early stop on the validation mAP50, cancel and the `rfdetr` extra installable from Models; the validation boxes now go to a family that trains, only to pick its best epoch (#218).
- `det-finetune-rfdetr`: ONNX export of a version (scores and boxes of every query, with the threshold, the suppression and the *Likely* score in `model.json`) and warm start from the current version of the same variant and classes (#218).
- Models > Train: a family slow without a GPU says so when the run is on the CPU, with the time it may take at most, estimated from the finished trainings of the project with the same family, size and kind of device (#218).

## 0.4.1 - 2026-12-04

- Detection by example: a new version looks again, with its own examples, at the images where the earlier ones found no box, and an object left without a box in an image marked complete no longer hides the boxes of every other image (#657).
- The anomaly levels follow the guarantee of classification and boxes: Likely normal and Likely abnormal are calibrated on the out-of-sample answers (leave-one-out Normal scores and the labelled defect images), with how many more defect or Normal images are missing when a side cannot be Likely, and the score map has one fixed scale per version (#649).

## 0.4.0 - 2026-12-04

- The errors toggle of the boxes review sits in the second row of the bar at 375 px, with undo, redo, more and Mark complete, instead of alone on a row above it (#647).
- Label (detection): with the Box tool a click on a suggested box or a box selects it instead of starting a two-click box (a drag still draws, also inside a box), and an image whose suggestions wait for an answer is no longer counted as labeled when a box is drawn on it.
- Web requests no longer fail with opentelemetry-api 1.46: the dependency stays below that version for now.
- Likely boxes are calibrated only on images marked complete (or classes marked absent), where a wrong box would be seen too: right boxes of other images alone made the boxes look right more often than they are. On the Label screen of boxes, when the version cannot call any box Likely yet, the line under the buttons says why and, when it can be told, about how many more images marked complete would be enough (#636).
- Projects has an Example project: a small public dataset of concrete surfaces (cracked or healthy, CC BY 4.0) with its source and licence shown, downloaded only after a consent (the dialog the model weights use), with a progress bar and a Cancel, checked against a pinned checksum and kept out of the package; it becomes a classification project with its classes from the folders (#635).
- The Label screen of boxes fits a 375 px phone: the review levels are one row, Accept / Correct / Reject stay above the bottom bar, the tool rail and the name line no longer cover the image, the bar has zoom out, zoom in and fit in one row and undo, redo and Mark complete in another, and a resize from desktop to phone closes the sidebar (#632).
- Label (detection): "Show everything" is a switch that goes back to the segment you came from and lights up while on, the screen opens on the segment you left, shows "Loading…" instead of the empty message while the list loads, a run of Undo toasts leaves only the last one, and a box chip near the right edge stays inside the image (#631).
- Label for boxes (#630): a corner dragged past the opposite edge flips the box and follows the pointer, the tabs, the header and the class counters move at once after an edit, the progress and the class counters say what they count, the Shapes rows carry a number and a size, the errors toggle has a name and a tooltip, and "Showing 1 of 1 box" is singular.
- On Label of boxes Enter accepts the selected suggested box with any tool (also after Correct), Mark complete waits until the suggestions of the image are answered, Correct shows its keys in the strip, the bulk button is named "Accept Likely in this image" and the image no longer moves when the selection changes (#629).
- Label for boxes reaches every overlapping box (#627): the smallest box under the pointer takes a click and a repeated click goes to the next one, a moved suggestion keeps its place when another one is selected, Delete rejects a suggested box, the Shapes tab lists the suggestions with select, hide and reject, and an Uncertain box mostly inside a better box of its class is no longer suggested.
- Images kept to measure are no longer work to do (out of To label, its queue and the counts), the app shows no disk space anywhere, a step title never reads null, singular box counts read right, the import dialogs of boxes have no masks option, and Compare never pairs a version with itself (#621).
- In the errors view of boxes, the panes now take the height the screen leaves, with a list and a viewer that scroll inside themselves, and the batch dialog of suggested boxes offers a sample no larger than the boxes that exist (#620).
- The card of a detection run never shows the Epoch and Loss tiles, also before its first step; the test family fake-detect can score boxes by their fit (`score_by_fit`) so Likely boxes exist to check the batch dialog (#620).
- Models > Versions has "What the model does not know" for classification: groups of at least 5 similar "Don't know" images with Create class, Merge into a class and Ignore (and "Show them again"), and a "This batch looks different" alert for an import batch whose share of "Don't know" is at least 20 points above the other batches (#618).
- Comparing two classification versions now also gives the exact McNemar test on the images only one version got right, shown with the verdict as a confirmation (Better or Worse also needs at least 6 such images in its favour); under each version, one line says how many suggestions of its round were accepted without edit, and from the third round the "Most useful first" order refines instead of exploring (#618).
- The install of an extra from the interface reads one table of requirements in the package (checked against `pyproject.toml`), works from a source checkout, uses its own pip cache, cancels the whole process tree, refreshes the probe after a cancel or failure and is refused with `ml_env_busy` while any ML job is active (#610).
- Installing the extra for detection by example (SAM) from Models now also installs timm, so a computer without the machine learning packages ends with the family ready; a failed installation names its general cause (no connection, git missing, too long) without any command.
- The app can prepare an ML environment of its own (`<home>/envs/ml`, `POST /api/envs/ml/create`) with the torch build for the device, installs extras into it and records them, describes the ML environment in `GET /api/envs` without paths or sizes, and gives the workers caches under `<home>/cache` (#610).
- App settings has a Components and caches section: the environment of the models (managed or external, Python version, Rebuild, Delete), the installed components with "Used by" and Remove, and a Clear for the weights, the install cache, the model library caches, the embeddings and the thumbnails, with no sizes; the install and remove dialogs in Models use plain words, with the technical names in Details (#610).
- Remove the extra of an installed family from its "⋯" menu, with a confirmation that lists the versions and projects affected; rebuild or delete the ML environment of the app; versions whose family lost its extra show "Needs reinstall"; a GPU is found for the torch build even before torch is installed; screens and errors point to the install guide instead of showing a pip command (#610).
- Drawing the first box (#608): the default tool of a detection project draws when the person drags (V still selects and moves), and the strip of an image without boxes carries the one-time hint on how to draw.
- Keep labelled images to measure (#608): in Data, "Keep some to measure..." draws a share of the labelled images at random inside each class and the selection bar keeps the images selected, for classes and for boxes, with Undo; the "Keep some" links of Train, Runs, Versions, Compare and Evaluate open that dialog, so a person who labels by hand can finally get a measure.
- Overview and Settings in a project (#608): "Add classes" opens Settings with the cursor already in the field that adds a class, and deleting a project is explained without folders or the workspace.
- Models in a detection project without a measure (#608): "Learn from 0 boxes" is disabled with its reason instead of asking to download weights, the time a learning took and the size of the weights are no longer shown, Compare says "m2 and m1" (and "Base version (A)" / "Version to judge (B)"), names the version that was not measured with a "Keep some" link and queues no job for a pair that cannot be compared, the Versions table keeps its "Current" column inside the frame, a version of a job that still runs is never listed as "Rebuilt", and the run card no longer calls a just made version deleted.
- Evaluate says "No version yet" with a link to Models when the type has no version, instead of an empty screen, in classification and in boxes (#603).
- A family that needs an extra (such as Detection by example) can be installed from the app: `POST /api/ml/install` queues a job that installs the extra in the ML environment after consent, and the not-installed errors give the exact command (#603).
- Detection screens: the import preview adds up to the table, the Versions card has no extra gap, the Compare title can reach the top, the learn-again row is drawn once, the Draw button is an icon on a phone, the levels of Runs, the split of examples and the sizes of a family are said in plain words, and a resize starts the sidebar over (Refs #601, #608).
- Label, Overview, Data, the task rows and the jobs count progress against the images a person can label (those kept to measure are left out), so a finished job no longer sits in a task at 50%; the review bar wraps instead of clipping its level toggles and accept buttons, toasts stay above the zoom bar, the Train choice and the Data tasks table fit a phone, the Label error layer no longer fails on mount, and classes of boxes, device hint and toast wording are fixed (Refs #601).
- Ctrl+Enter (Nothing to find here) on an image kept to measure now gives the same notice and Undo as the button, and the button and the shortcut use one code path (Refs #601).
- No error message, error response or job failure shows a path of the file system or the raw text of a failure any more (paths, worker output and exception texts go to the log only); the damaged-file, folder, file, export and worker messages say what to do without naming the file.
- A family by example (`det-matching-ntt`) also calibrates the Likely level of its boxes on the support boxes it scored leaving each image out, so a few-shot support can back Likely boxes when they are precise enough (#590).
- On a phone the reference strip of Data is one compact row (the sentence and the switch side by side), the sidebar links keep their names when it is collapsed, and the app name is announced (Refs #589).
- Evaluate, Versions and Compare draw numbers in the system face (no monospace), Evaluate shows "See errors" next to the version and in each class row, the reference section gives way to the chip of the measure, and Compare shows its limits as neutral notes with a plot that is a line with end ticks and a dot (#589).
- In Label of boxes, the rejected-classes list shows the model as m8 and its Forget button has a tooltip, and marking a held image as complete with no boxes says it left the measure (#586, #589).
- The Label screen of boxes is clearer: the type switch stays at 375 px, the review keeps the image large (one slider row, the accept buttons in the strip, one strip for an image kept to measure), a list with nothing to label says why, suggestion tags show only for the selected box, the batch dialog is one scroll with a bright crop and Right / Wrong marks, and the filter chips and touch targets are the same size (#589).
- The Runs table fits its frame (the duration and the origin moved to the card of the run, the start shows only the day) and, for boxes, names mAP50 in the column and in the note (#589).
- Models screens, minors: the pt texts say limiar and média por classe instead of threshold and protótipo, Runs no longer shows a duration or a train/validation split that do not apply, Versions counts the Don't know suggestions and opens on the newest, the download consent names the model by its size label, Models follows a language switch, Compare opens with its title at the top and the tiles keep to the page width (#586, #589)
- Train has the same steps for every annotation type (Family, Size, Parameters; the groups are a filter row inside Family and the type is not chosen a second time), size cards are titled by what changes with a "Recommended" chip, the breadcrumb keeps its last two parts on one line, and an empty run card says when other families have runs (#589).
- Learn again on its own no longer pauses while the current version is the newest; it pauses only when a person kept an older version current (#586).
- Marking an image kept to measure as complete with no boxes says it left the measure from any list; the Rejected list of the Info tab shows the class and Forget on one row with a short date, and the status chips no longer widen the page on a phone (Refs #586, Refs #589).
- The message for an unusable machine-learning Python no longer shows its path (the path and the reason go to the log only) (#586).
- Measure again now works for boxes, Data sends a project of boxes to Models > Train instead of failing, trained versions say where the suggestions come from, the phone layouts of Train and review fit the width, review toasts no longer stack, disabled batch buttons look off and say why, and the texts no longer mention the machine, time or a local path (#586).
- Detection API minors: `GET .../images` and `POST .../export` without `type` use the first type of a project that has no classification, the bound of a checked sample rounds `k` down, a stale answer to a suggested box names the suggestion that replaced it, and the reference counts of a type of boxes are per class (#584).
- Detection review is safer and its numbers agree: a box with a number that is not finite is refused, Undo of an accept with a moved box gives back the box the model made, the counts of a version card count only the boxes Label shows, `rejected_boxes` skips forgotten rejections, and the screens and messages of anomaly no longer talk about boxes or about what is not available yet.
- The Models screens no longer talk about the computer or say "Auto": no processor or GPU name, speed words, cost line or "here" wording; the device choice is a control Automatic / CPU / GPU, and Automatic never falls to the CPU for a GPU-only family; a GPU-only family shows "Requires a GPU" and is refused with a generic message when no GPU can be used; a run that started on its own shows the name "Learn again on its own" in Started from, with no chip (#579).
- No screen, help text, doc or comment refers to the computer the app runs on any more: folders, files, downloaded weights and privacy are described without naming the machine.
- New anomaly family `ano-anomalydino` (not offered yet; the anomaly type comes next): k-NN of DINOv2 patches against a bank of Normal images, top-1% aggregation and an automatic foreground mask, with the threshold chosen from the Normal images, levels in words and the image AUROC with a group-bootstrap interval; `tools/eval_anomaly.py` checks it against the AnomalyDINO paper on MVTec AD.
- The anomaly annotation type can be added to a project: it starts with the reserved class Normal (fixed name, always first, shown with a lock) and a first defect class Defect; learning for the type arrives with its family.
- Touch targets of the segmented controls and the class colour and name reach 44 px, the trash icons of the classes stay muted until hover or focus, the automatic colour has a palette swatch, App settings is one column, the error view gives the panes more room, and a disabled GPU segment says why (Refs #541, #586, #589).
- Label with boxes: while reviewing suggestions, E corrects the selected suggestion and no longer also toggles the error layer.
- The errors of a version of boxes are kept in memory per version, so filtering, sorting and paging do not read the reference again; they are worked out again when the reference or the answers change.
- Label for boxes has a read-only layer of errors (toggle "Errors of mN" or the E key): the boxes of the model that are extra, duplicated, of the wrong class or badly fitted, and the boxes the model missed, each with an icon and a word; it never shows an image still kept to measure and writes nothing.
- Evaluate for boxes can measure a version again: a new prediction on the reference images it has now, with Cancel, kept next to the card (the card of the day it was made stays as it was).
- After Undo every row of the Label queue says the same total in its spoken label (#386).
- The Undo message of the Label screen sits at the bottom left above the toolbar, off the class panel, and above the bottom bar on a phone, as on the boxes screen (#382).
- "Suggestions to review" without a model stays focusable (aria-disabled) and says why in a visible line with a link to Learn; the legend of the queue shows only once there is a label or a suggestion (#381).
- The "Kept to measure" chip of Data shows its count, is hidden when no image is kept, and the sentence about those images shows while it is on; the segments of the phone filter keep label and count centered (#379).
- Compare two versions of boxes on mAP50 with a paired group bootstrap: classes known to both, the subset of the measure, recall at the saved thresholds, the guard of discordant boxes, a disposable cache and the light job `ml_compare` (202 past 2 s).
- Compare shows two versions of boxes by mAP50: the verdict strip, the difference bar on a ±0.2 scale that widens when needed, the notices, the recall at the saved thresholds, the table per class with the classes only one version has, and the progress with Cancel while the comparison runs (#584).
- A type of boxes learns again on its own (#215): after the chosen number of new Complete or No object images (at least 10, after a first version) the server trains the family, variant and parameters of the newest version again with origin Auto, pausing while a version is pinned or a weight is missing; the row sits in the Train side column. A detection version now writes its suggested boxes when it ends while no version is pinned as current, as classification does.
- `continuous-learning bench --family det-matching-ntt` measures images/s and peak RAM of the detection family by example (#215).
- Detection by example (#215): the family `det-matching-ntt` finds boxes without training, with SAM 2.1 automatic masks and DINOv2 tokens scored against the exemplars of each class and the negatives of complete images; threshold and NMS are tuned on the support, regions are cached per image, one consent covers both weights, and the Train screen runs it as a background job.
- Label for boxes has "Most useful first" (#215): a detection version by example keeps the images least like the ones drawn first, one per group of near-copies, and the ones kept to measure last; a rejected box is measured as hidden only (a negative of its class lowered the mAP50).
- Rejected box suggestions weigh on the next version (#215): a box of the same class that overlaps a rejected one is not suggested again on its image, and Info lists the rejected boxes by class with Forget and Undo; the offline harnesses `tools/eval_det_data.py` and `tools/eval_det_rejections.py` replay the family on real images.
- The Label screen of boxes has "Accept the likely...": a sample of 30 boxes to mark right or wrong, the sentence that says how many may still be wrong, and a job that accepts the rest as they are, never as examples unless asked (#212).
- The Label screen of boxes shows a strip above an image kept to measure ("Saving boxes takes it out of the measure") and draws no suggested box on it until Show suggestions is pressed (#212).
- The slider of the Label screen of boxes has toggles for the Likely and Uncertain levels: a level that is off is hidden from the image, the count and Accept all, and the choice is kept per project (#212).
- The Label screen of boxes offers the suggestions of a newer version with "Updated by mN" and Show (Shift+N): nothing on screen moves until Show, and an answer to a suggestion a newer version replaced is refused (#212).
- Box suggestions can be reviewed on the Label screen: dashed boxes with the class and the level in words, accept, reject or correct them with the keyboard or the mouse, with Undo (#212).
- The Label screen of a box type has the same review queue as classification (To label, To review, Labeled), keeps an image in review while one of its suggested boxes waits, and has a slider that shows fewer and surer or more and riskier boxes, with Accept all in this image (#212).

## 0.3.3 - 2026-12-03

- Label shows the suggestion chip once, choosing the class the model guessed counts as accepting it (`confirmed`) in the API too, the Order menu explains "Uncertain first" and "Most useful first" behind a **?** button, the queue toolbar is one row from 1280 px, and Settings separates the types of the project from the types it can add.
- Smaller fixes from a QA round: the auto-learn setting refuses a switch or number that is not a boolean or an integer, processor names keep EPYC, Threadripper and Snapdragon, a learning started by a person says Manual with its device, Runs fits at 1280 px, a forgotten rejection leaves the suggestion too, the box import preview follows "every object listed" and counts boxes with no area, and the auto state shows the version a running learning builds on.
- After a person rejects the classes a suggestion lists, the next class is offered while one is left (the model keeps the whole ranking it needs), still at most Uncertain, and the level counts of version cards, Runs and job results use the same capped levels as the Label list.
- Label header: "Learn again on its own: Off · Set up" opens a popover (a sheet on a phone), the toolbar has at most two rows and the model line is a tooltip, so the stage starts at most 200 px from the top at 1280 x 800.
- Label has the same 20/28 page title as the other screens, keeps the sidebar the person chose, shows the answers as 32 px buttons, keeps the class names aligned from the tenth class on, hides the keyboard badges and gives tabs, rows and the "go to the next image" check a 44 px target on touch, and the activity button has a tooltip (#541, #539).
- Models > Train: the card "This run" keeps its main button at the bottom right, always in view, and says Off once; the auto-learn block is one component in Label and Models (96 px field with stepper, state line, explanation in an info popover), and class chips use 8 x 6 gaps with a "+N" popover past 12 classes.
- Models: Versions is a table of one-line rows with no scroll box (the validation moves into the version card), Runs has 40 px rows, no underlined links and no empty measure column, Train keeps the family cards choosable and puts the Learn button at the right of a sticky footer, and number tiles use the system face (#541, #539).
- Overview and Data: the Tasks table is full width above Labels and Classes with one Open button and a menu; the Data toolbar is two rows (segments with Review in Label and the size, then task and filters), every tile has the same solid frame, the filter for images kept to measure is a neutral chip, the model line is one folded strip, a finished import is green unless something needs attention, and the reason a disabled Learn button gives sits under the buttons.
- Versions are cards under 768 px, with labelled values and one fill for the selected one, and the answer bar of a suggestion on Label is in the flow under the image with 44 px buttons and short labels.
- Label: the note about a class you rejected before stays inside the answer strip on wide screens and ends in an ellipsis, with the full text on hover.
- Train family cards show two badges (Recommended, speed) and one line with the rest behind Details, Evaluate with no images kept to measure is one empty state that opens the import in Data, and every screen draws its loading shape only after 150 ms with a Try again after 8 s.
- Label keeps the auto-learn setting in a one-line header bar with a popover and the queue toolbar in two rows, so the image starts near the top; a "Don't know" suggestion no longer offers Reject (the server refuses it too).
- The Models tabs no longer scroll sideways on a phone and the Accept, Other class and Reject bar on Label no longer covers the photo.
- Wording: one name for the images kept to measure ("reservadas para medir") and one meaning each for current and latest, plain-word glosses for macro-F1, recall, head and ONNX, the leave-one-out figure labelled as the version's own examples, a note on why n differs between Runs and Compare, stable Label segment counts, and learning again on its own now starts as soon as the new examples reach its number (#539, #541).
- CI runs macOS only on main; pull requests and other branches use Linux and Windows.
- Planned families for PatchCore, PaDiM, EfficientAD, AdaCLIP, AnomalyVFM and FROST (#492 to #497), a "Networks not included" table for classification, and corrected reasons for networks left out of the anomaly and segmentation pages.
- Segmentation docs add five planned families (GF-SAM, SINE, Matcher, YOLO-seg, SEEM) and corrected reasons in "Networks not included" for the networks checked again.
- The anomaly and interactive model pages list the new planned families (issues #467 to #474, #476 to #478, #488 to #490) and a table of the networks checked and left out, each with its reason.
- Detection docs list six more planned families (CountGD, YOLOX, DEIMv2, Grounding DINO, DE-ViT, Slim-DETR) and the networks checked and left out (#455).
- Segmentation docs list ten more planned families (EoMT, D-FINE-seg, SegGPT, SANSA, Grounded SAM 2, CLIPSeg, nnU-Net, BiRefNet) and a "Networks not included" table with the reason for each network left out.
- The model docs no longer list a random-projection size (`rp_dims`): on real cached embeddings it did not improve the memory head.
- ONNX export of memory versions (#448): a version of a memory classification family (`cls-memory-dinov2`,
  `cls-memory-siglip2`, `cls-memory-timm`) exports like a fine-tuned one, from Models > Versions or `POST
  .../models/{n}/export`. The learning keeps the head of each version (`models/m<N>/head.npz`), and the export
  fuses the backbone (same size and rotation averaging) with that head into one `model.onnx` whose outputs are
  the scores of the classes and the distance to the nearest examples; `model.json` carries the classes, the
  preprocessing and the thresholds of the levels. A version learned before the head was kept is refused with
  `model_not_exportable` (409, pt and en).
- Most useful first: every learning from examples keeps the most useful order of the images it answered for (`models/m<N>/order.json`), and `GET .../images?sort=useful` lists To label and Suggestions to review in that order, each image with its reason in words; images kept to measure stay last and never get a reason.
- Label: the menu Order of To label and Suggestions to review offers Most useful first, explained in words, with the reason of each image (Unsure, Looks new, Adds variety) on its thumbnail; the choice is remembered per project.
- Most useful first: `ml/ranking.py` orders the images nobody labelled (k-center before the first version, then Don't know and low margins spread in blocks), measured by an offline replay against a random order on three datasets.
- Label: when a newer version writes other suggestions, the line of the model changes in place to "Updated by mN. Show the new suggestions" with Show (Shift+N); nothing under the hands of the person moves until Show, which reloads the list at the same place, and an answer to a replaced suggestion is refused and redrawn.
- Docs: the guides describe the line that offers the suggestions of a newer version in Label and the refusal of an answer to a replaced suggestion.
- An answer to a suggestion that a newer version replaced meanwhile is refused (409 `suggestion_changed`) and writes nothing; the summary says which version the suggestions come from (`suggestions.model`).
- Rejections: the index keeps the classes a person rejected on an image, and the mask that offers the next class of a suggestion instead of a rejected one (at most Uncertain; "Don't know" with no class when every class was rejected).
- Rejections count in the next learning: a class a person rejected on an image is not offered again there (the next class, at most Uncertain), the version card counts those images, and a rejection can be forgotten.
- Rejections: an offline harness on real images measures four ways of using them in the next learning; only the mask of the rejected class meets the rule, the anti-prototype and the complementary-label ridge were measured and not adopted.
- Label: a suggestion that skips a rejected class says "You rejected Snow before.", the Info tab lists the rejections with Forget and Undo, the history lists them, and the version card counts the images whose suggestion used a rejection.
- Learning again on its own now starts after 20 new labels by default instead of 10: it stays close to learning at every label (mean macro-F1 gap about 0.01 in an offline replay on a real project) with half the versions.
- Models > Train and the Learn card of Label have a row "Learn again on its own": a switch, the number of new examples (5 to 1000) and a state line that always says why nothing is happening, with the buttons of the paused states.
- Runs marks the learnings that started on their own: the Started from column says Auto (Automático) and the run shows an Auto chip next to its name.
- A project type can keep a setting to learn again on its own after a number of new examples (off by default, 5 to 1000, 10 suggested): GET and PUT .../auto-learn save it, and nothing starts yet.
- A project type can learn again on its own: when the setting is on, after N new examples the server queues a light learning behind what runs, only with at least 30 examples, no pinned version, every image embedded and the weights present, never touching a label, and the Learn state says what it is doing.
- Detection training reads only Complete and No object images: an In progress image may miss objects, which would be taught as background, so it is left out.
- Import with boxes (COCO, YOLO, CVAT XML): the new option "These files list every object in each image", on by default, marks every imported image Complete, or No object when the file lists no box; off, the images stay In progress.
- Models, Train: a note says how many In progress images detection training leaves out, with a link to show them in Data.
- The guides describe the families and networks of Train, the grouped and flat modes, the recommendation and the choice kept in the address.
- The DINOv2 fine-tuning family is shown under the DINO family of Train.
- With six or more networks in two or more families, Train first shows the families as cards (the recommended one first and marked, how many networks each has and how many can run here), then the networks of the chosen family with a filter of the ways of learning; the arrows move between cards.
- Each model family names its group (DINO, CLIP-like, Distilled, Efficient CNNs, Domain) and the devices it is recommended on, and the families API gives both.
- The picker knows when to show networks under families, the order of the groups, which network to start with on each device and how to keep the choice in the address.
- The networks of Train are one list in the order of the recommendation, each with a Recommended chip where it applies, the range of its sizes and its licence, and the note of a research-only licence.
- The choice of Train (family, network and size) stays in the address without filling the history, and each part of the summary on top goes to its step.
- Models > Train names the devices CPU or GPU with a short name and the GPU memory, says when no GPU is found, and a family that needs a GPU says so on a computer without one.
- The runs API pages by run number, gives one run with its history, joins what each version measured and suggested, and every version says which run made it.
- Every learning from examples writes its run from the start, with a number per type that never changes, its steps and, when it fails, the reason; trainings carry the same fields.
- Runs rebuilds the run of every version made before runs were kept, numbers the old training logs, and marks a run left running when the app closed as interrupted.
- Each version links to the run that made it in Versions, and the guides describe Runs as the history of every learning.
- Models > Runs shows every learning of the type, newest first: learnings from examples and trainings in one table with the reference measure, examples, duration, state, version and where it started, cancelled and failed runs with their reason, paging, keyboard moves, a link to open a run and a list of cards on a phone.
- Models > Train lists only the annotation types of the project in its first step, follows the type switcher, and skips the step for a project with one type.
- DINOv2 ViT-B/14 fine-tuning family (#428): `cls-finetune-dinov2` trains DINOv2 ViT-B/14 with a linear head on
  all the examples, by LoRA (rank 4, 8 or 16 updates of the attention layers of every block, written in plain
  PyTorch and folded into the network after the training, so prediction and the ONNX export read a plain timm
  network) or by its last blocks, with the training, cancel, measure, card and export of `cls-finetune-timm`.
  Models > Train shows the rule of the family on its row: recommended once every class has about 50 examples
  and the last two memory versions showed No clear difference, with how far the type is from it (`advice` in
  the state of `GET .../models`).
- ConvNeXt or EfficientNet memory family (#426): `cls-memory-timm` learns from examples like
  `cls-memory-dinov2`, on the frozen ImageNet features of ConvNeXt-T (component `convnext`, 114 MB) or
  EfficientNet-B0 (component `efficientnet`, 21 MB), both Apache-2.0, downloaded once with consent. The variant
  of the family chooses its backbone (`POST .../learn` with `{"family": "cls-memory-timm", "variant":
  "efficientnet-b0"}`), the backbone worker now runs CNNs too, and the family is listed in the family step of
  Models > Train.
- Fix: comparing two versions of a detection type answers a clear 409 (in pt and en) instead of a 500, until the detection comparison exists.
- Fix: the label of one image no longer gives the suggestion of an image kept to measure (classification and boxes) until the person uses "Show suggestion".
- Overview, Label and Data now count the progress the same way, labeled images out of all the images, through one shared function; the Data header no longer flashes "0 tasks, 0 labeled (0%)" while it loads.
- The Overview card Labels lines up its rows on a four-column grid (marker, name, count, link), puts the link under the name on a phone and no longer repeats the markers in a legend.
- Images of a type of boxes have four exclusive states (To label, In progress, Complete, No object) in the images list (status) and the labels summary; the old marks filter stays for one release.
- Data for boxes opens, under Labeled, a row of states with counts (All, In progress, Complete, No object) instead of the Complete, With boxes and Empty chips, and thumbnails show the state of each image with an icon and a tooltip.
- The export dialog of a type of boxes says how many of the labeled images are in progress, complete and with no object, and the guides describe the four states of an image of boxes.
- The image filter of the browser knows the four states of an image of boxes with the same table as the server, so an image leaves a list at once when a write changes its state.
- The class filter of Data and Label takes several classes: + Class opens a picker with checkboxes, each class is a chip with its x, Clear removes them all, and the counts of the segments follow the classes chosen.
- The image filter holds a list of classes (any of them) that combines with the other filters, and Data keeps them in the address (?class=c001,c004), so a reload or a link opens the same view.
- On a phone the class filter keeps its chips on one line (they scroll inside their row, never the page) and the class filter is described in the UX guide.
- The images list and the labels summary take several classes (repeat class_id, any of them, up to 50) and the class filter now combines with state, suggested, level, task and job instead of replacing them.
- Model docs: DINOv3 weights are ungated through the timm copies (custom licence), so INSID3 and the DINOv3 classification family are no longer marked gated; the YOLO-seg and Grounded SAM 2 segmentation rows are split into two.
- The guides describe Train and Evaluate for a type of boxes, the errors view and the setting that offers the test families.
- Evaluate shows the errors of a version of boxes, read only: Extra box, Duplicate, Wrong class, Poor fit and Missed with icon and word, the images worst first, the reference and the model side by side or overlaid, a score slider that only looks, and the keys J, K, 1 to 5 and H.
- Models > Train learns for an annotation type of boxes: boxes per class, licence and cost chips read from the manifest, a visible reason when a family cannot be used, the steps of the training and a line with what the version learned and measured; Versions shows mAP50, mAP50-95, recall and precision of a detection version.
- Evaluate measures a version of boxes: mAP50, mAP50-95, recall and precision with their interval drawn, the table per class beside the precision-recall curve, the classes under the floor of reference boxes named, and precision counted only on images whose reference lists every object.
- SAM 2.1 component (#214): the shared network `sam21` (tiny, small, base+, large; Apache-2.0, pinned checkpoints) downloads only with consent and a SHA-256 check, encodes images once into a disk-capped embedding cache (`cache/sam/`), decodes point and box prompts and generates automatic masks; `GET /api/ml/sam` shows the weights, the cache and the `sam` extra install command.
- Review of suggested boxes can be read and answered through the API: the suggestions of an image come with their level, a stale answer is refused, and a batch-accepted box teaches only with the explicit "use as example" flag (#212).
- Detection: the whole path is checked through the API with `fake-detect`: boxes, training, a card measured on the reference boxes, box suggestions reviewed one by one and kept blind on the images kept to measure.
- The runner tests that watch time use a clock the test moves itself, so a busy CPU cannot make them fail (#165).
- App settings has a Storage card: it shows the size of the embeddings cache (per project) and of the downloaded weights, and clears the embeddings of one project or of all and the weights no version uses, after a confirmation that says how much it frees; it is refused while a job runs, and labels, versions and datasets are never deleted. `tools/clean.py` removes the caches the development tools leave in the repository.

## 0.3.2 - 2026-12-01

- Images kept to measure no longer reveal their level: even with Include images kept to measure, they match no level filter, go last in the review order and are in no per-level count.
- Images kept to measure no longer leak their suggestion: a list never gives the class or level of the guess (not even with Include images kept to measure), Data shows only the Reference tag and the dashed frame, the Label queue draws no level icon, and the suggestion is read only after Show suggestion.
- The legend draws a model suggestion as a neutral dashed chip (swatch and short bar, no level icon, so a lone green check no longer reads as accepted), and the Data legend button is a help circle with the word Legend from 768 px up.
- Suggestion chips in Data and the queue keep the class name first: it takes the room that is left, and the level word only shows in a cell wide enough for both (the icon and the accessible name stay).
- Label and Data: an empty list (no label yet, everything reviewed, a level with none) no longer keeps the previous image or the Saved mark; it shows one sentence and one button (for example Show To label), and the class list is off.
- Label on a phone: the model banner folds into one line with Details, the title and task share a line, the progress and Learn again share the next, the segments are one line (To review) and the answer strip stays above the bottom bar, so the image and Accept are in the first screen.
- Label on a tablet or small laptop (768 to 1099 px): the image keeps a usable height and the page scrolls, instead of the image shrinking to a sliver or the list drawing over it.
- The Shapes tab has an eye in its header that hides or shows every shape at once (shortcut H: tap to toggle, hold to peek), and the state resets on the next image.
- The box outline is thinner (2 px, thicker only on the selected or hovered box) and the class tag sits above the box and steps aside when it would cover another box.
- In a project with more than one annotation type, Data says that the import and export are for the type chosen at the top (boxes for Detection, classes for Classification) and where to switch it.
- The box import preview now counts a box entirely outside its image as refused (as the import does) and no longer says more images teach than the import has.
- On a phone the wide dialogs (the preview of a labelled import and of an import with boxes) now span the whole screen as a bottom sheet, instead of leaving a gap on the right.
- Data has the same To label, Suggestions to review and Labeled filter with counts and a link to review them in
  Label, and the Overview card Labels shows labelled by a person and model suggestions as two separate numbers.
- Label has a "Suggestions to review" view: To label, Suggestions to review and Labeled with counts that add up,
  level chips, Accept, another class or Reject that take the image out of the list at once with Undo, and images kept
  to measure held back unless included (#315).
- Every label write records how it was made (clicked, with a key, accepted, corrected, in a batch, imported,
  undone); Label shows the history of a label in the Info tab and a toast with Undo when a class is replaced, or a
  warning when a class changed that the screen did not edit.
- On phones and touch screens the review keeps big targets: segments that share the width, level chips with icon
  and count, and Accept, Pick another class and Reject as one row of three buttons under the image.
- Label and Data tell a person's label from a model suggestion at a glance: a solid chip in the class colour with a
  person glyph (and a mark when it came from a suggestion) against a neutral dashed chip with the level icon and
  word, solid and dashed thumbnail frames, and a legend under the queue.
- Data and Label can list only the images whose model suggestion is waiting for review (any level or several
  levels, Uncertain first) and count the images to label, to review and labelled in a project, task or job;
  images kept to measure are held back from the review and their suggestion is hidden unless asked (#315).
- One review write for a suggestion: accept, correct with another class or reject, with the model, run and
  level the person saw kept in the label, and an undo that makes the image pending again.
- In Draw mode a bottom sheet with three heights shows the class picker (from the Class slot or from a selected box), and a selected box has Class, Duplicate and Delete in an action bar over the image.
- Label on a phone has a Draw mode for boxes: a full-screen state with a top bar, a bottom bar (Tool, Class, Undo, Complete, Done), a Peek button, the back gesture to leave, and a double tap on the image to enter.
- A box drawn on a phone is kept however small, by dragging or by two taps; only a zero-area box is ignored, as on desktop.
- On a phone a second finger never draws or moves a box (two fingers pinch and pan), a touch needs 8 px to count as a drag, the nearest handle wins and a small box keeps only its corners.
- Detection: the dataset view a detection family learns from (`dataset.jsonl`), with the support boxes, the path, size and group of each image; classes with too few boxes are left out with their `complete` mark.
- Detection: suggested boxes (kind `box`) with a Likely or Uncertain level, reviewed one box at a time: accept, correct the class or reject, and undo; images kept to measure stay blind.
- Detection: the core reads the boxes a detection family predicts (`boxes.jsonl`), refuses a file that breaks the format and applies the score threshold and non-maximum suppression per class.
- Detection: a detection family trains a model version of a type of boxes, with Likely boxes from a score calibrated on the validation, a card with the counts, mAP50 and mAP50-95 on the reference boxes, timing and licences, and box suggestions once a person makes it current.
- Detection: the test family `fake-detect` (NumPy only) and the shared contract tests every detection family passes without a download: `self_check`, the shape of `boxes.jsonl`, determinism, cancel and a bad image.
- The embeddings refusals test fakes the device probe, so it gives the same answer with or without torch installed (#156).

## 0.3.1 - 2026-12-01

Fixes from a QA and design review and a label-integrity fix (a person's label changes only on request; batch selection cleared; A only accepts), box references usable as examples, detection mAP metrics in the core, a Data page with compact result strips and clearer import and export dialogs, and a calmer Models page. Also: import and export boxes in COCO, YOLO and CVAT XML (as examples or hidden reference), learning again is obvious in Models, Data and Label, and model versions can be deleted. Also: no white focus box after navigation, the CVAT option translated in pt, and image names matched by their exact case on disk.

- Models > Versions: "Compare with..." is disabled, with its reason as tooltip and description, while there are fewer than two versions; it works with numbers that are not contiguous after deletions (#342).
- On Label, A pressed before the suggestion of the next image has loaded no longer starts a class search that the following Enter applied as a class nobody chose; a label keeps the classes it had before (who replaced each one and when, also in the label API); and Data clears its selection after a selection label, so earlier images never ride along into the next one (#341).
- The actions menu of a row in a table opens on top of the page next to its button (below it, or above when there is no room), so it is no longer clipped by the scrolling frame of a table with few rows.
- The New project dialog names its type checkboxes and the box import dialog its format radios with their visible text, the "choose at least one type" error clears when a type is chosen, and the footer of every dialog stays in view while the body scrolls.
- The box import preview says why nothing would be imported (and what was looked for, including label files with no image) and disables Import then, and lists images whose name matches more than one file apart from the ones not found, pointing to the image folder field.
- Models and Evaluate of a type with no learning family (detection) read the family list first and no longer call the models route (the 422 in the console is gone), and Compare sends one request for a pair instead of repeating it (#330).
- Models: Learn again is disabled with its reason when no family can be used and is the primary button of Train, with one summary above it; a failed learning is a red notice with Try again and See details; Versions has one Make current (in the row menu and the card), the line about the current version is an info line, and Delete version is in a visible "more" menu next to the title of the card (#329).
- Models and Evaluate of a type with no models yet (boxes) show the standard empty state, centred, with a title, one plain sentence, an "Open Label" button and an "Open Data" link, instead of a 12 px notice without padding and the word "version" (#328).
- The box import preview keeps the class table and the purpose cards in view: the examples-per-class table shows only under "teach from a few", the task name, images per job and existing-boxes choice sit in a closed Advanced section, counts say their unit, numbers are right aligned, the footer has only Back and Import, and boxes that will be clipped to the image are counted.
- Exporting boxes asks for the format once: the dialog is titled by the format chosen in the Export menu (with a link to change it), the written files are one quiet line plus a closed disclosure, the Start button stays enabled and answers an empty folder under the field, and the folder error names folders instead of full paths.
- Filters of Data and the Label queue for boxes: the 240 px queue gets one row (a Show select plus By class), the Data toolbar separates its two groups with a divider and a Status caption and collapses behind Filters (with a count) up to 1099 px, thumbnails at M and L show the complete mark and box count, and a queue image that no longer matches the filter is faded instead of staying as if it did.
- Label with boxes: the Classes list starts right under the search field, the Shapes tab reads "Shapes 45" and its rows follow the design (eye to hide a box, Shift+click to show only one class, a "more" menu with Duplicate and Delete box) with the actions visible only on hover, focus and the selected row instead of a trash icon on every row.
- Label with boxes: the toast no longer covers Mark complete (it stays above the bottom bar), the fill step shows beside the Layers icon, the bar keeps one row at 768 px, and Remove all boxes moved to a "more" menu with Undo, so the Delete box button only deletes the selected box.
- Label with boxes: the strip under the file name keeps one 36 px line (the button no longer wraps and the image no longer jumps when the first box is drawn), shows the key of "Nothing to find here", and the how-to line stops after the first drawn box.
- The import report and the export result on Data are now one-line strips with the counts inline and the figures under Details (zeros left out, blue for information, amber only for something to act on), so the image grid stays on screen; the header counts are read once more after the page opens.
- pt wording of the detection screens: "caixa/caixas" everywhere a box is meant (import, export, labeling, reports), "Sem caixas" for the Empty filter, zero counts use the plural ("0 caixas exportadas"), and "Modelos > Versões" replaces the English "Models > Versions" in the Learn again hint.
- Double-clicking "Add this type" in the project Overview adds the type once: the button is disabled while the request runs, and a second request for a type the project already has no longer shows an error toast.
- The Overview of a detection project speaks of boxes in its next-step band (it reused the wording of classification), and the Label header counter of a type of boxes moves with each change instead of trailing it by one action.
- Compare says why two versions cannot be compared in words ("they were not measured on the same reference images") instead of the internal reason code (#316).
- The Projects list shows the image and labeled counts of a detection-only project (it asked for the classification type and got a 404) and always counts the first annotation type of a project, the one its classes and labeled numbers belong to.
- On a phone the Models > Versions table becomes a compact block per version (version and family, examples and reference macro-F1, then Make current and the row menu), with no horizontal scroll; the desktop table is unchanged.
- Models and Evaluate of a project whose annotation type has no models yet (detection) show a calm notice with links to Label and Data instead of a red error that sends the person to Projects.
- Imported reference boxes can be turned into examples from Data with "Use as examples": the boxes and the "all drawn" mark become the image's own boxes (import provenance), the image leaves the evaluation, and a confirmation says how many images change.
- Detection: boxes are matched to the reference boxes and scored with COCO-style average precision (mAP50, mAP50-95, AP per class with n), the building block of the detection measure.
- Detection: a detector is measured on the reference boxes with mAP50 and mAP50-95 (group-bootstrap 95% interval), recall and precision at a score threshold, AP per class with n, "Not enough data" under 10 boxes per class, a frozen subset of at most 300 images, and per-image matches and misses for the errors view.
- Detection: an image named by an annotation file with other letter case (`ROOT.JPG` for `root.jpg`) is found under the name it has on disk, so the box import gives the same path on macOS, Windows and Linux.
- Export and box import: the CVAT XML option is translated in Portuguese ("CVAT XML (para imagens 1.1)" in the export dialog, "CVAT XML (para imagens)" in the menu and the import format); the English text stays as it was.
- Models and the other pages: the page title moved to by script no longer shows a white box in the dark theme; the keyboard focus ring on tabs and buttons stays.
- Models > Versions: a version that is not current can be deleted from its card or the row menu, after a dialog that says what goes; the current version and one that a job uses are refused with the reason, and numbers are never reused (`DELETE .../models/{n}`).
- Models, Data and Label: once a version exists the learn button reads "Learn again (m2)" and a line says how many examples are new, what the button creates, what happens to the suggestions and that labels are never changed; a toast links to the new version, and the Versions line says what Make current does.
- Detection: export boxes to COCO, YOLO or CVAT XML (flat images folder plus the annotation files and the manifest); exporting and importing again gives the same boxes, and reference boxes are never exported. The screen follows.
- Detection: the Export menu of Data offers COCO, YOLO and CVAT XML for boxes, with a format choice in the dialog and a card that counts images and boxes.
- Detection: import images with their boxes from COCO, YOLO and CVAT XML (API with a dry-run preview, mapping of names to classes, teach/measure choice and a report of refused boxes); the screen follows.
- Detection: Data has "Import images with boxes" (COCO, YOLO, CVAT XML): format and path, preview with the names found and refused boxes, mapping to classes, teach/measure choice and a report that lists refused boxes and why.
- Detection: boxes that come with an imported dataset can be kept as hidden reference labels (their own `reference` block with the boxes), never shown in Label and never read by the training dataset view.

## 0.3.0 - 2026-12-01

Detection starts: a detection annotation type with box labels in storage and API, the box editor in Label (draw, select, move, resize, keyboard, shapes list, undo) and complete images with "not here" per class. Also: the CI runs the ML tests for real again, and Learn and suggest says why it waits for a type with no learning family yet.

- Learn and suggest in the Data and Label headers now gives its reason (title and accessible description) for an annotation type with no learning family yet, since the families answer is read through its list.
- Learn and suggest on the Data and Label pages is disabled, with a short text, for an annotation type whose kind has no learning family yet (detection, for now): the models route is not called, so the 422 is gone.
- The bottom bar of the Label workspace for detection fits one row at 1280 px: Undo, Redo, Delete and Fill show their icon only between 768 and 1399 px (the text stays for screen readers and in the tooltip), and Mark complete keeps its text.
- The CI job "ml workers" runs the `ml` tests again (#278): it installed torch from the CPU index but torchvision
  from PyPI, the two did not match and `import timm` failed, so every `ml` test was skipped. Both now come from
  the CPU index, and a step fails the job when torch, torchvision or timm cannot be imported.
- Detection images can be marked complete (Ctrl+Enter, or "Nothing to find here" on an image with no boxes) and a
  class "not here" (N); only these are ever negatives. The state shows in the strip, the Shapes footer and the queue,
  Label and Data filter Complete / With boxes / Empty, and the overview counts the complete images.
- Label draws boxes for detection: Select and move (V), Box (B, drag or two clicks) and Pan (hold Space), handles to
  resize, the Shapes tab, keys 1 to 9 for the class, a keyboard-only flow (Enter adds, arrows move, Ctrl and arrows
  resize, Tab walks the boxes), undo and redo per image, the fill cycle (O), Peek (hold H) and autosave with the
  revision of the image.
- Detection is an annotation type: a project can have it next to classification, and the boxes of each image
  (with "complete" and the classes marked "not here") are saved, counted and filtered through the API with their
  own revision and provenance.

## 0.2.2 - 2026-12-01

- SigLIP 2 backbone component (#272): `ml/components/siglip2.json` pins the SigLIP 2 ViT-B/16 image tower (timm `vit_base_patch16_siglip_224.v2_webli`, 372 MB, Apache-2.0) by commit and SHA-256; its alias `siglip2-b` works with `continuous-learning bench --component siglip2-b`. The backbone worker reads the pooling from the component (`cls` class token for DINOv2, `map` attention pooling for SigLIP 2) instead of always taking the class token, and the embedding spec carries it. The component is part of the extractor fingerprint, so DINOv2 and SigLIP 2 vectors never share a cache.
- SigLIP 2 memory family measured on Magnetic Tile (#272): with 20 examples per class and 1,224 reference
  images, macro-F1 0.59 (0.53 to 0.65) for `cls-memory-siglip2` against 0.63 (0.57 to 0.68) for
  `cls-memory-dinov2` ViT-S/14, Compare verdict No clear difference, at several times the embedding cost on CPU;
  written in `docs/models/classification.md`, where DINOv2 stays the recommended family.
- SigLIP 2 memory family (#272): `cls-memory-siglip2` learns from examples like `cls-memory-dinov2` (frozen
  embeddings, prototype, ridge or k-NN head chosen as before, Likely / Uncertain / Don't know, measure on the
  reference labels) with the SigLIP 2 ViT-B/16 image tower as the backbone. It is listed by `GET
  /api/families` and in the family step of Models > Train, and the first learning asks for the consent to
  download its weights. `POST .../learn` takes `family` (default `cls-memory-dinov2`, so Label and Data learn
  as before) and the card records the family that learned; a family that does not learn from examples is
  refused with `family_not_memory` (422, pt and en).
- SigLIP 2 keeps the near-duplicate groups of DINOv2 (#272): embedding a project with the SigLIP 2 component no
  longer replaces its near-duplicate groups. The 0.95 threshold was chosen on DINOv2 embeddings and joined almost
  every image under SigLIP 2 (1,313 of 1,344 on Magnetic Tile), which made the measure of a SigLIP 2 version and
  the Compare verdict bootstrap over a handful of groups. A component file can now say `"near_duplicates":
  false`; its embed job then leaves `groups.json` as it is.
- Changelog fragments: each pull request adds one file in `changes/` instead of editing `## Unreleased`, so pull
  requests no longer conflict on CHANGELOG.md. `python tools/changelog.py` previews, checks and releases the
  fragments, and a pre-commit hook validates the ones under `changes/`.

## 0.2.1 - 2026-11-30

Delete a task, a job or a project, label a whole project, task or job, a continuous colour picker, fine-tuning with versions, comparison and ONNX export, the new dense design across every screen, and the fixes found by QA.

- Data counters during an import (#258): while an import runs the header says the images, tasks and labels are counted when it ends, and the Tasks and Images tab counters are empty, instead of showing numbers that lag behind (for example "272 images · 0 tasks"). The "1 tasks" plural was already fixed in #180.
- Delete dialogs and model versions agree (#256): every version made now, by examples or by fine-tuning, keeps the list of its training images (`support.json`), so its card says how many no longer exist after a delete. A version made before the list was kept now says on its card that the list was not kept, and the delete dialogs say that only a version that kept the list reports the missing images.
- Learning curve with few points (#257): the x axis of Evaluate > Learning curve labels whole examples per class (no 10.8 or 11.2), and its range leaves half a step of room on each side, so the points of two versions with close example counts sit inside the plot instead of on its edges.
- Data and Label show the current model (#259): the line under Learn and suggest describes the version a person made current in Models, not the newest one, and the newest while none was chosen. `GET .../models` now also answers `current`.
- ONNX export dialog (#255): it no longer repeats the dataset-export note about `labels.csv` and `manifest.json`, which do not apply to a model export, and its help line says the install command appears only when the onnx package is missing. New wording in pt and en.
- Projects at 375 px (#209): the actions menu of a project row (Open, Rename, Edit description, Delete) opens fully visible on a phone; the list no longer clips it, in light and dark.
- Delete while a job runs (#254): the Delete task, Delete job and Delete project dialogs read the project first (`busy` in `GET .../impact`) and, when a job of the queue uses it, open with the reason in words ("a training is running") and the button off, so nothing is confirmed in vain and no 409 reaches the console. The reason of `project_busy` is now the job kind put in words (`ui.reason.<kind>`, pt and en) instead of `ml_train j0005`.
- Progress counts only the images a person can label (#201): the Label header progress in the project scope and the per-job progress of Data > Tasks no longer count reference-only images as unlabeled, the same rule as Overview. The jobs route (`GET .../tasks/{tid}/jobs`) gives a `references` count per job.
- Models opens at once after a server start (#253): the probe of the ML Python (the cold import of torch, 10 to 20 seconds) now runs in the background as soon as the server starts, instead of on the first call to `/api/devices` or `/api/families`; a request that comes while it still runs waits for the same run. Tests and library use of `create_app` do not start it (`warm_probe`).
- Language switch without a reload (#164): the "Reference" badges on the Data grid and the import banner's screen-reader text follow the new language at once, instead of staying in the previous one until a reload.
- Label: Learn and suggest is enabled as soon as the page opens when the project can learn (#252). The panel reads the state of the type when it is created, instead of waiting for a label write, an undo or a window focus.
- Delete a task, a job or a whole project (#188): the Tasks table has **Delete task** and, on every job row, **Delete job**; the Projects row menu and the Settings danger zone delete the project. Every confirmation reads first what goes (images with their files, thumbnails and embeddings, labels, reference labels and suggestions), a project delete asks to type its name, and the button is refused with the reason while a job of the queue (import, learning, training, prediction) uses the project. A task or job delete frees the original, masks, thumbnail and embeddings of the images no other project (or project in the trash) lists; the model versions stay as they are and their card says how many training images no longer exist (`support.json` is kept next to the card of new versions). New routes `DELETE .../tasks/{tid}/jobs/{n}`, `GET .../tasks/{tid}/impact` and `GET /projects/{id}/impact`; new code `job_not_empty_confirm`; the job queue now also marks its project busy, so deleting a class or a type is refused while a job uses it.
- Label scope (#187): the Label header has the Task and Job selects, so labeling can cover the whole project (`#/p/<id>/label`), one task (`#/p/<id>/label/<task>`) or one job (`#/p/<id>/label/<task>/<job>`); the queue, the filters and the progress count only the scope, reference labels stay hidden in every scope, and Label opens on the scope the person left for each project (a task or job that no longer exists is not reopened). On a job the previous and next job buttons stay.
- Avoidable errors in normal flows (#179): the New project and Edit dialogs check the name (empty, or more than 80 characters) and the description (more than 500) as you type, the message goes under the field with the server's text and the button stays disabled, so no request is sent for them; the Export dialog does the same for an empty folder path. Training a family whose weights are not on this computer asks for the consent first (the dialog with the size and the licence) instead of sending a request that the server refuses with 409; `GET /api/families` says for each variant whether its weights are here (`weights`). Server validation is unchanged.
- Import and weights progress say what they count (#180): the import banner counts images only, so a mask kept with its image no longer doubles the count (1,344 images, not 2,688); the classes set after the images show as "Setting the classes…" with their own count, so the banner no longer sits at 100% while they are written; the header reads "1 task" and "1 image" in the singular. The first Learn step, when the model weights are downloaded, is titled "Downloading the model weights" with the size in MB and the percentage instead of "Reading the images" with byte counts. New texts in pt and en.
- Models draws at once (#183): the page shows grey skeleton rows in the shape of the tabs and of the Train layout as soon as it opens, instead of a "Loading…" line until every request has answered; the project and its types are read together, and the content takes the place of the placeholder when the data has arrived. A slow answer (a device probe, or a busy computer during an embedding) no longer leaves the screen blank.
- Label queue panel (#186): the list of images scrolls inside the panel with a thin scrollbar that is always visible (before, it grew past the window and could not be scrolled), the All, Unlabeled and Labeled filter shares the panel width and wraps instead of being cut, and two thumbnails fit beside the scrollbar. Checked in pt and en, light and dark, at 1440 px.
- Label at 375 px (#177): the suggestion chip sits under the name line and to the right of the tool rail (no longer over them), the current-label bar wraps so the chip is not cut, and the Overview number tiles keep "64 / 1,344" on one line.
- Names instead of internal ids (#182): the Activity menu shows the project name, Runs names its rows "Run 1", "Run 2"... (the job id stays as a tooltip), the picker's family and size radios and the project type checkboxes are named by their visible title, the functionality segments by their label (not the "arrives later" tooltip), and the class table of Compare has a clear heading and caption.
- The ONNX export error gives the command that installs the missing package into the ML Python (`"<python>" -m pip install ".[onnx]"`), in pt and en (#178).
- Label: the `g` then letter shortcuts (`g m`, `g o`, ...) navigate instead of typing into the class search (#176). `g` waits a moment for the second key; if it is not a section letter the search opens with `g` and the key typed after it, so class names that start with g still work.
- Learn and suggest is followed again after a reload or a visit to another screen (#173): the card shows the running (or waiting) learning with its progress and Cancel, and the button stays disabled. The server also answers a second request for the same learning (same type, component, variant, head and views) with the job that already waits or runs instead of queuing it twice.
- Class colour: any colour with the mouse, not only the palette (#189): the colour dialog of the new-class form and of Settings > classes keeps the 12 palette colours as the quick choice and adds **More colours**, a continuous picker (saturation and brightness area, hue slider and the hex field, in step) built without a library; the handles are labelled sliders that follow the mouse or a finger and move with the arrow keys (Shift by 10, Page Up and Page Down, Home and End), and are bigger on touch. The server accepts any `#rrggbb` and now rejects a colour with a trailing newline. New texts in pt and en.
- Evaluate learning curve draws one line per model family (#181): a fine-tuned version and a memory version are no longer joined by one line that reads as "more examples made it worse"; each family has its colour and marker from the chart tokens and a legend, versions that learned from the same number of examples sit side by side, the drawing takes the full width of its container, and the table has the family column. New texts in pt and en.
- Models follows a training that was already running when the page was drawn (#174): after a reload or a visit to another screen the Train card shows it again, Train stays disabled, and when it ends the Versions and Runs lists are read again, so the new version appears without a reload.
- Overview no longer counts hidden reference labels as work to do (#175): the next step, the Labeled tile and the bars count against the images a person can label; when all of them are labeled the step is Ready to learn, with Open Models.
- Label workspace chrome in the new design (#149): a 40 px header strip, a 44 px icon-only tool rail (the name is the tooltip), a side panel of 280 px that can be resized with a splitter (mouse or arrow keys; the width is kept), 32 px tabs, 28 px class rows without tints, a 40 px bottom bar with quiet buttons, the dark neutral canvas, and on phones the progress and Learn and suggest on their own lines. Keys, search, undo, suggestions, the job scope and the image adjustments work as before. The shortcuts dialog is written again when the language changes while it is open (#164).
- Data in the new design (#149): a header with an Import menu (files, folder, labeled dataset), an Export menu and Learn and suggest, compact banners for the import progress and report, and two tabs, Tasks and Images (remembered). Tasks is one table with expandable job rows (progress per job, Show images, Label this job); Images has one toolbar with the task and job selects, the filters as segmented controls, the size as S, M and L, a selection bar that appears only with a selection, and the first row of images above the fold at 1440 x 900; on phones the controls sit behind a Filters button. The mask option moved into the dialog of the files. Fixes #164 for Data: the Export menu and the selection hint change language at once.
- Models > Versions and Compare, and Evaluate (#153, #149): Versions lists the versions with their reference macro-F1 (interval and n) and the current badge, opens the card of a version (measure, examples, training charts, timing, parameters), makes a version current only after a confirmation, runs the current fine-tuned version again, exports it to ONNX in a folder (the dialog says when the `onnx` package is missing) and compares two versions with the verdict of the paired bootstrap, its interval and n. Evaluate shows the reference set per class, the measure of a version (accuracy, macro-F1 and balanced accuracy with intervals, recall per class, confusion matrix) with an honest "Not enough data", and the learning curve across the versions. The measure of a version now keeps its confusion matrix.
- Project Overview and Settings in the new design (#149): Overview has a flat next-step band, four number tiles (images, labeled with a bar, classes, tasks), the tasks as a table and the classes with their images; Settings has General, Annotation types as a table (types that arrive later are no longer advertised), a dense class table (36 px rows, no tinted rows, images per class, move up, move down and delete) and a Danger zone with Delete project.
- Models > Train and Runs (#153, #149): the first screens of the Models section. Train is a picker in four steps (functionality, family, size, parameters) with the summary and Reset, the parameters drawn from the schema of the family (advanced ones folded, defaults of the chosen device, limits checked before anything is sent), families that cannot be used disabled with the reason written (not installed, licence, too few examples, no device), the device choice, the consent for the weights and the button that starts a fine-tuning or the learning by examples. The run card follows a training live with the loss and the validation macro-F1 as inline SVG charts (with a table of the same numbers), the epoch, the time left and Cancel; Runs lists every training with its card. New texts in pt and en.
- Train, version, compare and export fine-tuned models (#153): `POST .../train` queues `ml_train` on the device
  lane with the family `cls-finetune-timm` on every example of the type (full replay, never reference labels;
  classes with fewer than 4 examples left out), split into training and validation by class and near-duplicate
  group with a recorded seed; the history per epoch is in `GET .../runs` while it runs; a cancel makes no version.
  The version `m<N>` keeps its weights, its answers and a card (family, variant, parameters, data fingerprint,
  split, history, best epoch, validation metrics, the measure on the reference labels with intervals, timing).
  Only the current version writes suggestions, chosen by a person (`POST .../models/{n}/current`, which writes
  the answers the version kept; the learning by examples keeps its live loop until a version is made current);
  `POST .../predict` runs the current fine-tuned version again; `GET .../models/compare?a=&b=` judges two
  versions on the reference images both answered (paired group bootstrap of the macro-F1: Better, No clear
  difference, Worse or Not enough data, with n); `POST .../models/{n}/export` writes `model.onnx` and `model.json`
  to a new or empty folder (extra `onnx`, which now also installs the `onnx` package). New codes
  `family_not_trainable`, `model_not_found`, `model_not_current`, `model_not_predictable`,
  `models_not_comparable`, `export_not_installed` (pt and en).
- Fine-tuning family for classification (#153), first part: the family `cls-finetune-timm` (manifest, parameters
  with defaults per device, licence Apache-2.0) and its worker, which fine-tunes the last blocks and a new head of
  EfficientNet-B0 (new component `efficientnet`, weights pinned by commit and SHA-256) or DINOv2 ViT-S/14, keeps
  the best epoch by validation macro-F1, predicts and exports to ONNX. The worker protocol has a new line `epoch`;
  `GET /api/families` gives the variant and the parameters a job gets on each device kind.
- Projects in the new design (#149): the list is a table by default (name, type, classes as swatches, images, labeled, updated, actions menu) with a search, a sort by updated, name or images, and a List | Tiles switch that the browser remembers; tiles are 280 px with the whole tile as the link; on phones a row has three lines; the types of the New project dialog are a compact list.
- App shell and per-project routes (#149): a collapsible sidebar with the project switcher and the sections Overview, Data, Label, Models, Evaluate and Settings (Models and Evaluate say they arrive later), a 48 px top bar with the breadcrumb, the annotation type switcher (only with two or more types), an activity button for the queue and one menu for theme and language, and on phones a drawer and a bottom bar with Overview, Data, Label, Models and More. Every page of a project has its own address, `#/p/<id>/<section>` (Label opens on a job with `#/p/<id>/label/<task>/<job>`), so reload and links work; the old addresses (`#/data`, `#/label/<task>/<job>`, `#/projects/<id>`) lead to the same pages with the project opened last, and an unknown project shows a page with a link to Projects. The project page is split into Overview and Settings, and Data and Label no longer ask which project to use. The shortcuts `1` to `4` are replaced by `g` then `o`, `d`, `l`, `m` or `e`.
- Base components restyled (#149): buttons (primary, secondary, ghost, danger, link; sizes 28, 32 and 36 px), inputs and selects, a segmented control for the label filter, underline tabs, dense tables, badges, chips and counts as three different things, 4 px progress bars, dialogs in three widths with a bottom sheet on phones, a drawer, toasts, strips and empty states. A class colour is only a 10 px swatch next to the name: class rows, tags, picker options, tiles and cards lose their coloured fills and borders, and the colour stripe of the project card is gone.
- Better learning from examples (#157): the new option "Images have no orientation" (learn body `no_orientation`, with `symmetries` 4 or 8; also a parameter of the family `cls-memory-dinov2`) averages the embeddings over the 4 rotations (or 8 symmetries) of every image, for examples and queries, and is part of the extractor fingerprint so both variants stay cached; the automatic head is now always ridge unless every class has 10 examples (then leave-one-out as before); "Likely" is calibrated by leave-one-out with a lower confidence bound on its precision (0.75 standard errors), needs 30 examples and says in the card (`head.likely`) when it does not exist; an automated incremental test (10, 20, 30 examples per class, a new class in round 3) checks that nothing learned is lost.
- Design tokens for a dense, professional look (#149): a 14 px type scale (13 px in tables and toolbars), a 4 px space scale, radii of 3, 4, 6 and 8 px, shadows only on what floats, control heights of 28, 32 and 36 px (40 with a 44 px hit area on touch), neutral grey light and dark themes, one brand blue for every primary action, the area colour reduced to a navigation accent, the class swatch at 10 px with a ring and a dark neutral canvas for images. The contrast test measures every pair of the new palette in both themes.

## 0.2.0 - 2026-11-30

Learn and suggest for classification: label a few examples per class, the app embeds the images with DINOv2 (on GPU or CPU, weights downloaded only with consent), learns from the examples, suggests a class for the other images with Likely / Uncertain / Don't know, and measures itself on the reference labels kept from an imported dataset. Labelled datasets can keep their labels as hidden reference labels. Under the hood: worker processes, one queue lane per device, the family plugin contract, an embedding cache and near-duplicate groups.

- Learn and suggest for classification (#34, #35): the family `cls-memory-dinov2` fits prototype, ridge (closed form, float64, Cholesky, lambda by leave-one-out) or k-NN on the DINOv2 embeddings, chosen by leave-one-out, with the levels Likely, Uncertain and Don't know calibrated on the examples. The job `learn_and_suggest` (light lane; it queues `ml_embed` first when images have no embedding and asks for the weights consent) writes a suggestion with the three best classes and the three nearest examples into every unlabeled image, never touching labels or `rev`, measures on the reference labels (accuracy, macro-F1, recall per class, seeded group-bootstrap interval, "Not enough data" below 10 per class) and stores an immutable card `models/m<N>/card.json`. New routes `POST .../learn`, `GET .../models`, `GET .../suggestions/{image}` and `POST .../suggestions/{image}/accept` (`confirmed`); `PUT .../labels/{image}` takes `source: corrected`; the image list has `suggestion` and the filter `level`. Label shows the suggestion on the image (Enter or A accepts, a class key corrects, Looks like these, level filters, hint to learn again) and Data shows the dashed chip and the filters.
- Reference labels (#111): a labelled import asks what the labels are for (teach from N per class and keep the rest to measure, the default with 10; keep all to measure; teach from all). References live in their own block of the label file, never reach the support, and stay hidden in Label; Data has a Reference filter, a "Show reference labels" switch (off) and "Use as examples". The summary reports the references and how a person's labels agree with them; the image list filters by `role`; `POST .../labels/promote` turns references into examples.
Machine learning plumbing, before any real model: workers, devices and model families.

- Worker protocol and runner (#29): every heavy operation runs as a worker subprocess
  (`ml/workers/run.py <workspace>/runs/<job>/spec.json`) that writes JSON lines (`hello`, `progress`, `log`,
  `warning`, `segment`, `done`, `error`), validated by the server. A worker that stays silent for 120 s is
  stopped with its whole process tree (`worker_timeout`), a malformed line stops it (`worker_protocol`), a crash
  is `worker_crashed` with the last lines of its log (tokens masked), and cancel goes through a file in the run
  folder, then stops the tree after 5 s. The workers never import the server (rule test). A test family
  `fake-memory` embeds with a hash of the bytes and needs no PyTorch.
- Devices and lanes (#30): the device probe runs in the ML Python (the server's own Python by default, or
  `CONTINUOUS_LEARNING_ML_PYTHON`) and lists each CUDA device with name and memory, Apple MPS and the CPU; `auto`
  is cuda > mps > cpu. The queue has one lane per device (`cpu`, `mps`, `cuda:N`) beside `light`, one heavy job
  at a time per device; a job records its `device`. New route `GET /api/devices`.
- Model families (#124): each family is a folder `ml/families/<id>/` with a `manifest.json` validated against the
  contract (licence, devices, data, operations, variants, parameters in a JSON-Schema subset with texts in pt and
  en); a damaged manifest is listed, never offered. `GET /api/families?functionality=` gives each family its
  status on this computer (`installed`, `needs_extra`, `not_available`, `licence_gate`) and its parameters
  schema; `POST /api/projects/{id}/ml/self-check` runs a family's self check as a job, end to end. New codes
  `worker_crashed`, `worker_timeout`, `worker_protocol`, `worker_protocol_mismatch`, `worker_error`,
  `worker_operation_unknown`, `device_unavailable`, `ml_python_unavailable`, `family_not_found`,
  `family_not_installed`, `family_device_not_supported`, `family_licence_gate`, `family_params_invalid` (pt and
  en).

- Backbone component and bench (#31): shared networks are components (`ml/components/<id>.json`); the first is
  `dinov2` (ViT-S/14 by default on CPU, ViT-B/14 on CUDA and MPS, Apache-2.0) with pinned weights (commit,
  SHA-256, size) per variant. `continuous-learning bench [--device] [--n] [--component dinov2-s] [--images]
  [--download]` measures images per second and the peak RAM of the worker on real or generated images and records
  the result in `<workspace>/bench.json`. Optional CI job `ml workers` runs the real worker with CPU PyTorch and
  random weights (no download; not a required check).
- Embedding cache (#32): `EmbeddingStore`, one vector per (image hash, extractor fingerprint) for the whole
  workspace, in atomic segments; the fingerprint covers the network, the weights and every preprocessing choice
  (decode mode, resize, filter, size, normalisation), so changing one never mixes vectors. `missing(ids)` makes
  every embed job incremental and a cancel or crash keeps every committed segment.
- Embed worker and weights with consent (#33): job `ml_embed` on the lane of its device embeds the images of a
  project not cached yet (CLS token, fp32, L2-normalised; whole image squashed to 224 px by default). Weights are
  downloaded only with `consent` (else `weights_consent_required` with size and licence), checked against their
  SHA-256 and cached under the workspace. Routes `POST /api/projects/{id}/ml/embed` and
  `GET /api/projects/{id}/ml/embeddings`. New codes `component_not_found`, `component_not_installed`,
  `weights_consent_required`, `weights_download_failed`, `weights_checksum_mismatch` (pt and en).
- Near-duplicate groups (#126): the embed job groups the images of a project (connected components of cosine at
  least 0.95, chosen on the Magnetic Tile dataset) into `groups.json`; `GET /api/projects/{id}/ml/groups` gives
  the group of each image, and the labelled import spreads its examples over these groups instead of the import
  folders when they exist.

## 0.1.6 - 2026-11-29

Tasks and jobs as in CVAT: each import is a task split into jobs of N images, shown in Data with their progress;
Label works on one job at a time. Projects choose their annotation types. A project page with the next step,
a one-line import report, and the old routes of the interface removed.

- Removed the old routes without the annotation type (`/api/projects/{id}/classes...` and `/api/projects/{id}/labels...`), the `tasks` and `classes` fields of the project response and the `task` field of the project creation body; use `/api/projects/{id}/types/{type}/...`, `types` and `GET /api/projects/{id}/types`. Workspaces that still have `tasks` in `project.json` open as before.
- Tasks and jobs (#134, frontend): the Data page has a Tasks panel (images, jobs, labeled of total, date, "upload cut off" badge; jobs with a progress bar each), rename, delete (the dialog shows the image count and sends it as `confirm`), export of one task, **Label this job** and Task and Job selects for the grid. Folder, files, drop and labeled import ask the task name and the images per job (remembered per project); an upload in batches follows the open / task / close protocol and closes its task when cancelled or failed. Label opens on a job (`#/label/<task>/<job>`) with the job progress, a header with the previous and next job, and the next job offered at the end.
- Annotation types (#123, frontend): all calls use `/api/projects/{id}/types/{type}/...` and no page reads the deprecated `tasks` or `classes` fields of the project, so the backend aliases can go. The new project dialog chooses types (classification; the others disabled, "Arrives later"); the type switcher is built and appears with two or more types. The words are Task and Job in pt and en; the type is Tipo.
- Project page (#119): next-step card with Open Data and Open Label, counts, types and tasks with progress; Delete moved into a menu.
- Import report (#120): one line when all went well, details on demand, the folder name instead of its path; one **Add images** menu on narrow screens.

## 0.1.5 - 2026-11-29

A Label workspace that fits the window (large canvas, tool rail, canvas layers, image adjustments, create a
class from the search), a class palette visible on images, overlay styles ready for boxes and masks, and the
colour of each area on top. Underneath: annotation types per project and image tasks and jobs as in CVAT,
read from existing workspaces without migration (their screens come next).

- Tasks and jobs (#134, backend): a project holds **tasks** (every import or upload makes one, named `Task <n>` unless given, unique in the project, up to 100 characters) and each task is read in **jobs** of a fixed number of images chosen when it is created (1 to 100000, empty for one job; job *k* is `images[(k-1)*N : k*N]`, computed, not stored). Every image is in exactly one task, a duplicate never enters a new task and a task is never empty. New `tasks.json` per project; a project made before tasks reads as `Task 1` with all its images in import order on first read, with no file of the released format touched. New routes `GET/POST /api/projects/{id}/tasks`, `GET/PATCH/DELETE /api/projects/{id}/tasks/{tid}` (deleting needs `confirm=<number of images>` and removes the task's images and labels) and `GET .../tasks/{tid}/jobs?type=` (images and labelled images of each job, from the label index); the imports (folder, upload, labelled folder and CSV) take `task_name` and `job_size`, an upload in batches fills one open task (`open`, `task`), the job result has `task`, the images list takes `?task=&job=` and tells each image's `task`, and the export takes `task` and its manifest records the tasks and their job size. New codes `task_not_found`, `task_job_not_found`, `task_name_empty`, `task_name_too_long`, `task_name_taken`, `job_size_invalid`, `task_closed`, `task_not_empty_confirm` (pt and en).
- Label workspace (#113, #114, #115, #121, #122, frontend): Label fits the window from 768 px up and the page no longer scrolls; at 1280 x 800 the image area is 793 x 515 px (it was 314 x 268 on a page of 1,885 px), 62% of the width. The title, project and progress share one header strip (the progress is one line); the queue is collapsible (open by default only from 1600 px, the choice is kept) and is a filmstrip under the image on tablets; a tool rail lists only the tools that exist (Classify today, plus the queue and the image adjustments); the canvas is a stack of layers (image, labels, suggestions, heatmap, handles) in one frame in image coordinates, ready for shapes and maps; the right panel has the tabs Classes and Info (Shapes and Model appear when they have content). On a phone the image takes 46% of the height (375 x 812: 373 px) with four classes visible under it. **Adjust the view** gives brightness, contrast and gamma sliders for low-contrast images, view-only, kept per project, with **Back to the original** and a badge on the image while it is adjusted. A class search with no result offers **Create the class "name"** (Enter too), which adds the class and sets it on the image without leaving the screen. The Label calls use the routes of the classification type, and the queue takes extra query parameters (`scope`) to show only part of the project. New pt and en texts, page tests for the structure.
- Label workspace (#113, #114, #115, #121, #122, frontend): Label fits the window from 768 px up and the page no longer scrolls; at 1280 x 800 the image area is 793 x 515 px (it was 314 x 268 on a page of 1,885 px), 62% of the width. The title, project and progress share one header strip (the progress is one line); the queue is collapsible (open by default only from 1600 px, the choice is kept) and is a filmstrip under the image on tablets; a tool rail lists only the tools that exist (Classify today, plus the queue and the image adjustments); the canvas is a stack of layers (image, labels, suggestions, heatmap, handles) in one frame in image coordinates, ready for shapes and maps; the right panel has the tabs Classes and Info, under the image on a tablet held upright (79% of a 768 px window, 88% of the area beside the rail) and beside it when held sideways (Shapes and Model appear when they have content). On a phone the image takes 46% of the height (375 x 812: 373 px) with four classes visible under it. **Adjust the view** gives brightness, contrast and gamma sliders for low-contrast images, view-only, kept per project, with **Back to the original** and a badge on the image while it is adjusted. A class search with no result offers **Create the class "name"** (a click, or a second Enter: the first Enter only highlights it, so a typo never makes a class), which adds the class and sets it on the image without leaving the screen. The Label calls use the routes of the classification type, and the queue takes extra query parameters (`scope`) to show only part of the project. New pt and en texts, page tests for the structure.
- Visual system (#116, #117, #118): the 12 class colours are a new palette chosen for grey images and colour-blind separation (closest pair at least 28.6 apart for normal vision, 16.2 deuteranopia, 14.0 tritanopia, 6.7 protanopia, between classes 4 and 11, which are 7 places apart); new classes take it, existing classes keep their colour. A class swatch is a colour dot in a ring (visible on any surface) and the class name is always next to it; there are no icons or codes on classes. Text on a class colour is black or white by luminance (at least 4.5:1). New overlay tokens (outline with halo, fills, `--suggest`, `--reference`, `--selected`, a seven-stop heatmap ramp) with `overlays.css` and a legend component; each area has a full-width coloured bar and a tinted header, and the focus ring is two-tone (light inside, dark outside). `tests/rules/test_contrast.py` measures all of it, including halos on grey image backgrounds and the three colour-vision simulations.
- Annotation types per project (#123, backend): a project is a dataset with one or more annotation types (`classification`, `detection`, `instance_segmentation`, `semantic_segmentation`, `anomaly`; only classification can be added now, the others give `type_not_available`). Classes and labels belong to a type: class ids stay unique in the project, names are unique in a type, each type has its own label block and `rev` in the label file (`types.<type>`), its own label index (`labels.<type>.index.json`) and its own counts, filters, support, import with classes and export (`type` in the body, the manifest and the job params). New routes `GET /api/types`, `GET/POST /api/projects/{id}/types`, `GET/DELETE /api/projects/{id}/types/{type}` (removing a type with labels needs `confirm=<count>`, `type_has_labels`; a project keeps one, `type_last`) and `/api/projects/{id}/types/{type}/classes...` and `.../labels...`; the routes without the type are deprecated aliases of classification and the images list takes `?type=`. New codes `type_not_found`, `type_exists`, `type_required`, `type_last`, `type_has_labels`; `task_not_available` is now `type_not_available`. Workspaces of 0.1.x are read without migration: `tasks` in `project.json` is read as `types` (and no longer written), and files with only classification keep format 1, readable by 0.1.x; a file with another type is format 2. The word *task* is kept for the image packages (see the entry on tasks and jobs).

## 0.1.4 - 2026-11-29

QA round of the Label theme, tested with two personas and the real Magnetic Tile Defect dataset: 17 fixes in
import and export, labelling, texts, dialogs and phones; import about 38% faster.

- Error texts (#97): no text shows an internal id (`p0019`, `c004`, an image or job id) or an untranslated token (`(import)`): `project_busy` names the project and says why in words (`an import is running`), the `not_found` ones say that the thing may have been deleted; the params keep the ids for the interface. On the Label screen a save that fails because the project is gone offers **Go to Projects** (which also forgets it as the current project) instead of **Retry**.
- One import at a time (#98): a second import into a project that has one queued or running (folder, upload or import with classes) is refused with `import_in_progress` (409) before anything is copied or created, and the check and the queueing are one step; after a reload the Data page follows the import that is running, not the queued one behind it. New `jobs.submit_import`, `jobs.ensure_no_import`.
- Export and import back (#92): an export folder is recognised when imported (`export` in the folder preview) and the class folders under `images/` and `masks/` (`root` level 2) are suggested, so the masks stay paired and no class `images` or `masks` is made; choosing only `images/` or a flat (CSV layout) export says what to choose instead. The preview checks the masks by content as the import does (`masks.confirm_pairs`, cached), so a picture named like a mask (`dataset.png` next to `dataset.jpg`) counts as an image and in the new `masks_unsure`, and preview and result agree. A choice for a name the scan did not find no longer creates a class.
- CSV import (#91): the file and class columns are recognised by their usual names in Portuguese and English (`arquivo`, `nome_arquivo`, `caminho`, `imagem`, `classe`, `rótulo`, `rotulo`, `categoria`, `y`... ignoring case, accents, spaces and hyphens); when none is usual the preview proposes the first two columns (`guessed: false`) and the dialog says so above the column selectors, which are always there; `column_missing` lists the columns the file has, and a one-column file is `csv_too_few_columns`.
- Export errors (#100): a folder this program may not write in (for example inside the Windows folder) is refused before the job with `export_folder_not_writable` (a permission error while writing gives the same code; `write_failed`, the file in use by another program, is kept for a sharing violation and other failures), and a new folder whose parent does not exist gives `export_parent_not_found`, with the folder as typed and its parent in the text, instead of `folder_not_found`.
- System folders (#105): choosing a system folder (the Windows folder, Program Files, `/usr`, `/System`, `/bin`...) or the root of a drive to import (plain or with classes) or to export into is warned with `folder_is_system` or `folder_is_drive_root` (409) before anything is scanned or queued; sending `confirmed: true` goes on (the dialogs do it when the button is pressed again for the same path). New module `system_folders.py`.
- Import speed (#105): the copy of a photo is decoded from the bytes already in memory (up to 32 MB) instead of opening the file just written, which an antivirus scans on open (about 25 ms against under 1 ms), and thumbnails use WebP effort 2 instead of 4 (about 4x faster to encode, 4% bigger files of about 2.6 KB). Measured on the whole Magnetic Tile dataset (2,690 files, 1,344 photos + 1,344 masks + 2 pictures): 128.5 s before (47.8 ms per file), 79.6 s after (29.6 ms per file), 38% less.
- Import speed (#105): the copy of a photo is decoded from the bytes already in memory (up to 32 MB) instead of opening the file just written, which an antivirus scans on open (about 25 ms against under 1 ms), and thumbnails use WebP effort 2 instead of 4 (about 4x faster to encode, 4% bigger files of about 2.6 KB). Measured on 400 files of Magnetic Tile (200 photos + 200 masks): 22 s before (56 ms per file), 12 s after (30 ms per file).
- Names (#103): project and class names are saved and compared in Unicode NFC (`Ação` composed and with combining marks is one name, also against names saved before); control characters, text-direction (U+202E...) and other invisible format characters, and `.`/`..` are refused with `name_invalid`; the export folder names (`safe_name`) also drop those characters, so no class name can become `..` or a path.
- Labels (#104): setting the class an image already has from the same source writes nothing and keeps the `rev`, so a second tab does not get a false `label_conflict`.
- Phones (#101, #102): a project name with no spaces wraps instead of making Data and Label scroll sideways at 375 px, and on Label the sticky image panel is compact (about 40% of the screen height instead of 64%; the file name is shortened with the full name in its tooltip) so four or five classes show under it; pinch zoom is unchanged.
- Texts (#96, #99, #106): the error of a class in use no longer says "1 labels" (it gives the count after a colon), pt says "rótulo" everywhere (no "label"), en spells "labeled" with the American spelling in every text (two tests keep both rules), the shortcuts dialog lists only what works on the page on screen (no "1 Go to Projects" on Label), and Label separates the position from the dimensions with a middle dot.
- Dialogs and selectors (#90, #93, #94, #95): the "By class" picker of Data shows the real image count of each class (from `/labels/summary`); the project selector of Data and Label lists every project, newest first, with a search box from 8 projects on; the open dialog closes when the browser's Back or Forward changes the page; deleting a class says first how many images have it and offers **Label N images as...** (ids read by class in pages, sent to `/labels/bulk`; the delete confirmation follows) and **Show these images** (Data filtered by the class), instead of a confirmation that then fails.

## 0.1.3 - 2026-11-28

Import and export labelled datasets: class folders (choosing which folder level is the class, with a preview
and a mapping to the project classes) and CSV; export as class folders or CSV with a manifest, never
overwriting. Photos and masks chosen or dropped in the browser stay paired. The pre-commit test hook runs only
the tests of the changed files.

- The pytest hook of pre-commit runs only the tests of the changed files and the repository rules (`tools/changed_tests.py`); CI still runs every test.
- Browser uploads keep photo and mask together: the files are grouped by the pairing rules before they are split into batches of 200 files or 64 MB (a group bigger than the limits goes alone), the relative path of each file (chosen or dropped folders) is sent in `paths` and the server pairs by it, and **Detect segmentation masks** is offered for chosen and dropped files (checkbox on the Data page, on by default, remembered). Checked on the Magnetic Tile dataset: 1,904 files in 10 batches give 952 images and 952 masks, 0 unsure.
- Import with classes (#27): from a folder, the person chooses which folder level is the class (right under the chosen folder, the parent, the grandparent...; `MT_Crack/Imgs/a.jpg` needs the grandparent), or from a CSV (file and class columns, delimiter `,` `;` tab detected, UTF-8 with or without BOM, paths relative to the CSV or absolute). A dry-run preview lists each name with its images and masks and maps it to an existing class (matched ignoring case and accents), a new class (created on apply) or ignores it; a prefix shared by all names (`MT_`) is only suggested, never applied silently. The apply imports as before (masks kept) and labels each image `human` with `via: import` (D5 has no "imported" provenance); an image that already has another class keeps it unless Replace was chosen, and every conflict is listed in the report. New modules `labeled_import.py`, `labeled_folder.py`, `labeled_csv.py`; API `POST /api/projects/{id}/labeled-import/{folder,csv}[/preview]`; the `import_images` result gets `labels`; `Labels.import_class`; `ImportReport.resolved`; new error codes `file_not_found`, `file_not_readable`, `table_not_readable`, `column_missing`.
- Export (#27): `POST /api/projects/{id}/export` runs the job `export_dataset` to a new or empty folder (never overwritten, outside the workspace): `images/<class>/<file>` (or one folder of images) with `labels.csv` (`image_id,file,class_id,class_name,source`) and `manifest.json`, masks in a sibling `masks/` tree, all, only labelled or the selection; progress, cancel (everything written is removed) and a result with the folder and the counts. Exporting and importing back into a new project gives the same images, class names and labels. New module `dataset_export.py`; error codes `export_folder_not_empty`, `export_folder_inside_workspace`, `nothing_to_export`.
- Data page: **Import a labelled dataset** (source dialog, preview with the level or columns, mapping table with the class picker, live summary, report with the labelling) and an **Export** menu plus **Export N selected**, with progress and result cards; pt and en texts.
- Checked on the Magnetic Tile Defect dataset: grandparent level, six folders mapped to six classes, 1,344 images labelled (115, 85, 57, 32, 103, 952) with their 1,344 masks; exported and imported again into a second project with identical images, classes and labels.

## 0.1.2 - 2026-11-28

Label images with one class each: keys 1-9, typing to search (also for hundreds of classes), recent classes,
undo, batch labelling from the grid, progress per class; every label records where it came from. Segmentation
masks next to the photos are kept with them instead of being imported as images.

- Static files are served with `Cache-Control: no-cache`, so an update never runs old and new modules together. On phones the classes sit right under the image.
- Label area (`#/label`, `pages/label.js`, `components/label-*.js`, `class-picker.js`, `label.css`): label the images of the current project one class per image. Progress on top (N of M labeled, a bar with one coloured segment per class, the biggest classes with counts); three panels across the full width (queue with the filters All / Unlabeled / Labeled / By class and the class colour and name on each labelled thumbnail, the big image with wheel and pinch zoom, pan, double click and swipe, the classes); on a phone the image stays on top and the classes scroll under it. Choose a class by click, by `1` to `9` (number on the chip), by typing (accents and case ignored, best match first, arrows and Enter, Esc clears; `/` also opens the search), or from the recent row (last nine per project in the browser, `Shift + 1` to `9`); with more than 30 classes the panel becomes a compact list under a sticky search (tested with 300 classes). The next image opens after a label (a setting turns it off); `Ctrl/Cmd + Z` and the Undo button undo the last changes; `Backspace` removes the label; the current label shows its provenance. Every action is saved at once and drawn at once; the save state says Saving, Saved or a failure with Retry; a 409 `label_conflict` opens a dialog that says what is there now and offers Keep or Use mine. The Data grid shows the class chip of labelled images, has the filters Labeled and By class, and **Label N selected** opens the same picker and calls `/labels/bulk`, listing any failure. One-key shortcuts of a page are scoped (`registerScopedHotkeys`), listed under `?` and follow the Settings switch. API: `GET .../images` takes `class_id`. pt and en texts, contrast and i18n rules extended.
- Segmentation masks next to images are no longer imported as images (#72). A PNG or TIFF with the same base name as a photo in the same folder (or ending in `_mask`, `-mask`, `_gt`, `-gt`, or in a `masks` folder parallel to `images`) that has the photo's size and only a few pixel values (at most 8, or a binary mask with smoothed edges: two values hold 95% of the pixels) is stored in `store/masks/` and listed in the `masks` of its image in `images.json`, ready for segmentation, and never reaches the grid; when in doubt it is imported as an image and counted. New module `masks.py`; the import takes `detect_masks` (default on; API `import-folder` body and `upload` form field); the job result `counts` has `masks` and `masks_unsure`; the folder dialog has a **Detect segmentation masks** checkbox and the report card shows both numbers. Checked on the Magnetic Tile Defect dataset: 1,344 masks kept with their 1,344 photos, no duplicates, and the figure of the dataset README the only other image.
- Labels backend (`labels.py`, `label_index.py`, `web/labels_api.py`): one JSON per image and project under `labels/` with `format_version`, `rev`, the class of the image with its provenance (`source`: `human`, `corrected`, `confirmed`, `accepted_batch`; `model` and `rejected` stay in the suggestion lists), `updated {by, at}` as light history, and room for `objects` (boxes, polygons, masks) without a migration. Every write of one image takes the `rev` it saw; another value answers 409 `label_conflict` with the current label in `params.current`. Model suggestions are stored apart and never change a label or its `rev`; a bulk acceptance never replaces a label a person made or reviewed (`label_protected`). `support(project)` derives the training support (human + corrected + confirmed, `accepted_batch` only on opt-in) from the labels and never stores it. A per-project in-memory index, saved to `labels.index.json` (disposable), keeps counts, filters and the support fast for tens of thousands of images; damaged label files are listed and never break a list. Classes with labels cannot be deleted (`class_in_use` with the real count); removing images removes their labels; deleting a project takes them to the trash. API: `GET/PUT/DELETE /api/projects/{id}/labels/{image_id}`, `POST .../labels/bulk` (each image is one write; failures are reported), `GET .../labels/summary`, and `GET .../images?state=all|labeled|unlabeled` now filters for real and each image carries its `label`. New error codes `label_conflict`, `label_protected` and `invalid_provenance` with pt and en texts; error `params` may now carry JSON values.

## 0.1.1 - 2026-11-28

Import images into a project and browse them: from a folder or by choosing or dropping files, with progress,
cancel and a report of duplicates and refused files, in a grid over the full width with a viewer.

- Data area (`#/data`, `web/static/js/pages/data.js`, `components/data-library.js` and friends, `data.css`): for the current project (with none, a prompt that lists the projects to pick), import a folder by its path (a dialog that says the server reads it from this computer) or choose files, or drop files and folders anywhere on the page (the images of a dropped folder are found, the other files are only counted); a selection is sent in batches of at most 200 files or 64 MB, one import at a time. A progress card (done of total, bar, the time left only when the API gives one, a Cancel that says the images already imported are kept) polls `/api/jobs/{id}` every 500 ms and stops when the person leaves, and a running import is found again after a reload. The report card after it shows added, duplicates, refused and ignored, "cancelled after N images" or `interrupted`, and lists every refused file with its translated reason. The image grid fills the whole width (a size slider, 2 to 3 per row on phones), loads more pages on scroll, filters All or Unlabeled, selects with click, Shift and Ctrl or Command, and by keyboard (arrows, Home, End, Space, Enter, Ctrl+A), removes from the project after a confirmation that says the files stay in the workspace store, and opens a lightbox with the original, its name, size and dimensions. pt and en texts with plurals, numbers and sizes by `Intl`; new tests check the template, the accepted extensions and the stylesheet tokens.
- Job queue (`scheduler.py`, `jobs.py`, `web/jobs_api.py`): an in-process scheduler with a `light` lane (one worker, FIFO), job records with progress, ETA (only after 5 s and 5% of the work), result and the error code and params of a failure, cooperative cancel (a queued job is cancelled at once, a running one at its next check, leaving the project consistent), and the last 200 finished jobs kept. The queue is persisted in `queue.json` (atomic, progress writes throttled); after a restart jobs that were queued or running become `failed` with the code `interrupted` and are never run again by themselves, and a clean shutdown cancels and joins the running job. API: `GET /api/jobs?project=`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`. Importing a folder or uploaded files is now the job `import_images`: the import routes answer 202 with the job. New error codes `job_not_found`, `job_finished` and `interrupted` with pt and en texts.
- Image ingestion backend (`images.py`, `thumbnails.py`, `web/images_api.py`): ids are the first 16 hex digits of the SHA-256 of the bytes; originals are stored once per workspace under `store/`; each project keeps `images.json` (names, aliases, size, EXIF-upright dimensions, group, import time); the same bytes under other names become aliases; corrupted, truncated, empty, not-an-image, unsupported and too-large files are refused with a reason in the import report; 256 px WebP thumbnails are made atomically (JPEG `draft` and `reduce` for huge pictures) and the decompression-bomb limit is set explicitly. `Images.ingest` takes a progress callback and a cancel check, writes the index in batches and marks the project busy; removing images only edits the index. API: import a folder, upload files, list with pagination, remove, and serve `file` and `thumb` with caching headers and 304. New error codes with pt and en texts.

## 0.1.0 - 2026-11-28

First release: create and organise projects and their classes in a local web app (pt/en, light/dark, phone to wide
screen), on Windows, Linux and macOS with Python 3.12.

- Repository skeleton: package, `continuous-learning` command line, CI and repository rules.
- Error codes with pt and en texts (`errors.py`, `i18n/*.json`), atomic JSON files with `format_version`, migrations and a sync-folder check (`storage.py`), and settings read from `CONTINUOUS_LEARNING_*` (`config.py`).
- Workspace with `workspace.json`, id counters and a single-instance `workspace.lock` with orphan takeover (`workspace.py`); projects with stable ids, unique names, busy refusal and a recoverable trash (`projects.py`); classes with stable ids, palette colours, reorder and a label-count hook (`classes.py`); new error codes with pt and en texts.
- Local web server: `create_app` (workspace opened on startup, lock released on shutdown), the `LocalOnly` guard (foreign `Host` and cross-site `Origin`/`Referer` get 403), the `{detail, code, params}` error contract translated by `Accept-Language`, and the API for health, projects and classes (`web/`); the project list reports damaged folders apart instead of failing; `Projects.scan`, `Projects.edit` and `Classes.edit`; new error codes with pt and en texts.
- `continuous-learning serve [--port] [--open]` runs the server on `127.0.0.1` only, with a friendly message when the workspace is in use.
- UI shell (`web/pages.py`, `web/static`, `web/templates`): colour tokens with `light-dark()` and one colour per area, layout across the full width with a rail that becomes a bottom bar on phones, buttons, cards, chips, dialogs (always with Close, focus trap, Esc), toasts and empty state; pt/en texts with plurals served by `GET /api/i18n/{lang}`, light/dark/system theme and shortcuts by `event.code` that can be turned off; `test_contrast` checks WCAG AA in both themes. The class palette is darkened to mid-tones that keep 3:1 on both themes.
- CI runs the tests on Linux, Windows and macOS with Python 3.12, the only supported version.
- Projects page, New project dialog, project page with the classes panel and the onboarding empty state (`web/static/js/pages`, `web/static/js/components`, `projects.css`): cards with class-colour stripes and chips, create, rename, edit the description and delete (to the trash) with errors written next to the field, classes added, renamed in place, recoloured (palette or `#rrggbb`), reordered by drag and drop or with buttons, and deleted after a confirmation; the current project shows in the rail; damaged folders are listed apart; dates by `Intl`; pt and en texts; `test_contrast` also checks the text on the class-colour tints.
