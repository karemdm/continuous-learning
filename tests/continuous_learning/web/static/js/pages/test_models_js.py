from tests.continuous_learning.web.page_helpers import read_data_page, read_static


def test_a_training_started_before_the_page_was_drawn_is_followed_again():
    models = read_static("js", "pages", "models.js")
    assert "findActiveJob(project.id" in models and "job.kind === TRAIN_JOB" in models
    assert (
        "train.adopt(job)" in models
    )  # the card, the disabled button and the versions read again at its end
    train = read_static("js", "components", "train-panel.js")
    assert "adopt: (job)" in train and "await s.ctx.reload();" in train
    poll = read_static("js", "shell", "poll.js")
    assert "export async function findActiveJob" in poll and "FINISHED_STATES.includes(job.state)" in poll


def test_the_train_panel_says_how_many_in_progress_images_are_left_out_and_links_to_them():
    models = read_static("js", "pages", "models.js")
    assert "summary?.status?.in_progress" in models and "inProgress: data.inProgress" in models
    train = read_static("js", "components", "train-panel.js")
    assert "ui.models.train.in_progress" in train and 'status: ["in_progress"]' in train
    library = read_data_page()
    assert '"labeled", "status"' in library  # Data opens with the state a link asked for


def test_models_is_drawn_at_once_with_a_skeleton_and_reads_the_project_and_its_types_together():
    models = read_static("js", "pages", "models.js")
    # the shape of the screen is on the page before any data arrives; the tabs replace it when they are ready
    assert "startLoading(body," in models and "stopLoading();" in models
    loading = read_static("js", "shell", "loading.js")
    assert 'role: "status"' in loading and 'host.setAttribute("aria-busy", "true")' in loading
    assert 'host.removeAttribute("aria-busy")' in loading
    # the types need only the project id, so both requests go out at once (no chain of two round trips)
    assert "loadTypes(projectId).catch(() => [])" in models and ".then(withTypes)" not in models
    css = read_static("css", "models.css")
    assert ".models-skeleton" in css and ".skeleton-layout" in css and "@keyframes skeleton-pulse" in css
    assert "@media (prefers-reduced-motion: no-preference) {\n  .skeleton {" in css


def test_a_click_on_a_models_tab_is_a_step_of_the_history_and_the_first_tab_replaces_the_address():
    models = read_static("js", "pages", "models.js")
    assert 'window.history[opening ? "replaceState" : "pushState"]' in models
    assert "tabs = createTabs(project, panels, (name) => placeTab(project.id, name, opening));" in models
    assert "parseHash(window.location.hash).tab" in models
    assert "readQuery(window.location.hash).tab" not in models
    train = read_static("js", "components", "train-panel.js")
    assert 'modelsHref(projectId, "train", writeChoice(choice))' in train  # the family choice keeps the tab


def test_models_and_evaluate_check_the_families_before_they_call_the_models_route_of_a_type():
    for page in ("models.js", "evaluate.js"):
        source = read_static("js", "pages", page)
        check = source.index("learnsKind(families, project.type)")
        load = source.index("(project, families);")
        assert check < load, "the models route is read only after the family check"
        assert 'api("/api/families"' in source and 'drawTypeSoon(shown.id, "' in source


def test_models_loading_has_the_shape_of_the_tab_that_opens():
    script = read_static("js", "pages", "models.js")
    assert "skeleton-row" in read_static("js", "shell", "loading.js")
    assert 'TABS.includes(expected) && expected !== "train" ? "rows" : "train"' in script
    assert ".skeleton-row { block-size: 2.5rem; }" in read_static("css", "models.css")
