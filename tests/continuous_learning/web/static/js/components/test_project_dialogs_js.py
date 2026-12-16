from tests.continuous_learning.web.page_helpers import read_static


def test_the_new_project_dialog_chooses_types_and_disables_the_ones_that_arrive_later():
    dialog = read_static("js", "components", "project-dialogs.js")
    assert "types }" in dialog and "disabled: !item.available" in dialog and "soon: !item.available" in dialog
    assert "ui.type.soon" in read_static("js", "components", "type-card.js")
    assert "loadCatalogue" in dialog and 'codeText("type_required")' in dialog


def test_the_new_project_dialog_ticks_no_type_and_enter_without_one_goes_to_the_types():
    # Enter in the name created a classification project without the type ever being chosen
    dialogs = read_static("js", "components", "project-dialogs.js")
    assert "checked: first" not in dialogs
    assert "submitOnEnter(body, () => cards.hidden || typeChosen(body, general));" in dialogs
    chosen = dialogs[dialogs.index("function typeChosen(") : dialogs.index("function placeError(")]
    assert 'general.textContent = codeText("type_required");' in chosen
    assert "body.querySelector('input[name=\"np-type\"]:not(:disabled)')?.focus();" in chosen
    create = dialogs[dialogs.index("async function create()") : dialogs.index("const dialog = openDialog(")]
    assert "if (!cards.hidden && !typeChosen(body, general)) {" in create


def test_deleting_a_project_shows_what_goes_and_asks_for_the_name():
    dialog = read_static("js", "components", "project-dialogs.js")
    assert "/impact`" in dialog and "impactList(impact)" in dialog
    assert "ui.project.delete_type" in dialog and "!matches()" in dialog


def test_the_forms_disable_the_button_while_a_field_is_wrong_and_check_consent_before_training():
    dialogs = read_static("js", "components", "project-dialogs.js")
    assert "watchFields" in dialogs and "nameProblem" in dialogs and "descriptionProblem" in dialogs
    export = read_static("js", "components", "export-dialog.js")
    assert (
        "isBlankPath(s.folder.value)" in export and "disabled = blank" not in export
    )  # the Start button stays enabled
    train = read_static("js", "components", "train-panel.js")
    assert "!agreed && weights && !weights.cached" in train
    assert 'askConsent(weights, "ui.models.train.consent_accept", variantLabel(' in train
