from tests.continuous_learning.web.page_helpers import (
    needs_node,
    node_json,
    read_component,
    read_data_page,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR


def test_a_label_address_with_no_such_task_or_job_links_back_to_the_label_of_the_project():
    """The error keeps the project and hides the keyboard shortcuts button (#876)."""
    scope = read_static("js", "components", "label-scope.js")
    assert "export function showLabelError(root, message, projectId, scoped)" in scope
    assert 'link.href = projectHref(projectId, "label");' in scope
    assert 'root.querySelector("#label-keys").hidden = true;' in scope
    for name in ("label-screen.js", "box-open.js"):
        screen = read_component(name)
        assert "s.project.id, s.scope !== null);" in screen and "showLabelError" in screen, name
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="label-error-link"' in page


@needs_node
def test_the_label_scope_is_kept_per_project_as_text_and_read_back():
    names = "formatScope, parseScope"
    expression = (
        "[formatScope({task: null, job: null}), formatScope({task: 3, job: null}),"
        " formatScope({task: 3, job: 2}), parseScope('project'), parseScope(null), parseScope('7'),"
        " parseScope('7/12'), parseScope('7/x'), parseScope('')]"
    )
    seen = node_json(("components", "label-scope.js"), names, expression)
    assert seen == [
        "project",
        "3",
        "3/2",
        None,
        None,
        {"task": 7, "job": None},
        {"task": 7, "job": 12},
        None,
        None,
    ]


@needs_node
def test_an_image_with_objects_or_marked_complete_counts_as_labeled_in_the_scope_progress():
    expression = (
        "[hasLabel({label: {class_id: 'c1'}, boxes: 0, complete: false}),"
        " hasLabel({label: null, boxes: 3, complete: true}),"
        " hasLabel({label: null, boxes: 0, complete: true}),"
        " hasLabel({label: null, boxes: 0, complete: false}), hasLabel({label: null})]"
    )
    seen = node_json(("components", "label-scope.js"), "hasLabel", expression)
    assert seen == [True, True, True, False, False]


def test_every_progress_counts_against_the_images_a_person_can_label():
    # the Label header, Overview, Data, the task rows and the jobs leave out the images kept to measure
    scope = read_static("js", "components", "label-scope.js")
    assert "export async function readProjectSummary(base)" in scope
    assert "labelableImages(summary.total_images, summary.reference?.total ?? 0)" in scope
    for name in ("box-screen.js", "label-screen.js"):
        assert "readProjectSummary(" in read_component(name)
    for name in ("task-list.js", "project-summary.js"):
        assert "labelableImages(task.images, task.references ?? 0)" in read_static("js", "components", name)
    assert "labelableImages(s.projectImages," in read_data_page()
    assert "progressBar(counts.labeled, work)" in read_static("js", "components", "project-summary.js")


def test_a_label_screen_asks_for_the_summary_once_while_it_opens():
    """Issue #1123: the numbers of the scope and the review buckets come from one `labels/summary`."""
    scope = read_static("js", "components", "label-scope.js")
    opening = scope.split("export async function readOpening(base, project, scope, classIds, includeHeld)")[1]
    opening = opening.split("\n}\n")[0]
    assert opening.count("/labels/summary") == 1 and "summaryQuery(null, classIds, includeHeld)" in opening
    assert "readLabelSummary(base, scope, classIds, includeHeld)" in opening  # a task or a job: its own scope
    assert "export function summaryQuery(scope, classIds, includeHeld)" in read_static(
        "js", "components", "review-scope.js"
    )
    boxes = read_component("box-open.js")
    open_scope = boxes.split("export async function openScope(s)")[1].split("export function initReview(s)")[
        0
    ]
    assert "readOpening(s.base, s.project, s.scope, s.classIds, s.includeHeld)" in open_scope
    assert "s.counts = reviewOf(opening.review);" in open_scope
    assert "readReview(" not in boxes and "readSummary(" not in boxes
    assert "await" not in boxes.split("export function initReview(s)")[1]
    assert (
        "  initReview(s);\n" in read_component("box-screen.js").split("export async function mountBoxes")[1]
    )
    classes = read_static("js", "components", "label", "label-init.js")
    load = classes.split("export async function loadSummary(s)")[1].split("\n}\n")[0]
    assert (
        "readOpening(s.base, s.project, s.scope, s.classIds, false)" in load
    )  # this review never counts held
    assert "s.review = opening.review?.suggestions ?? null;" in load
    assert "loadReview" not in classes and "readReview(" not in classes and "readSummary(" not in classes
    mount = read_static("js", "components", "label", "label-screen.js").split(
        "export async function mountLabel"
    )[1]
    assert mount.index("initReview(s);") < mount.index(
        "await loadSummary(s)"
    )  # the classes of the route first
