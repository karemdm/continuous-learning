# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("shell", "job-names.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
WORDS = json.dumps(
    {
        key: text
        for key, text in texts("en").items()
        if key.startswith(("ui.activity.", "ui.learn.progress", "ui.models.run.left", "ui.duration."))
    }
)
SETUP = (
    "globalThis.fetch = async () => ({ ok: true, json: async () => ("
    + WORDS
    + ") });\nawait (await import("
    + I18N_URL
    + ')).setLanguage("en", false);\n'
)


@needs_node
def test_a_learning_is_named_as_one_with_the_step_it_reports_and_its_embedding_as_its_action():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const learning = { kind: "ml_train", state: "running", params: { family: "det-matching-ntt" }, progress: { phase: "embeddings" } };
        const embed = { kind: "ml_embed", state: "running", params: { step_of: "learn_and_suggest" }, progress: {} };
        return [mod.jobName(learning), mod.jobStep(learning), mod.jobName(embed), mod.jobStep(embed), mod.kindOf(embed),
          mod.jobStep({ ...learning, state: "done" })];
        """,
    )
    assert shown == [
        "Learning",
        "Reading the training examples",
        "Learning",
        "Embedding the images",
        "learn_and_suggest",
        "",
    ]


@needs_node
def test_a_running_job_says_its_step_its_count_and_the_time_left_and_a_waiting_one_nothing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const job = { kind: "ml_train", state: "running", params: { family: "det-matching-ntt" }, progress: { done: 9, total: 31, phase: "embeddings" }, eta_seconds: 120 };
        return [mod.jobProgress(job), mod.jobProgress({ ...job, eta_seconds: null }), mod.jobProgress({ ...job, state: "queued" })];
        """,
    )
    assert shown[0].startswith("Reading the training examples · 9 of 31 · ") and "2 min" in shown[0]
    assert shown[1] == "Reading the training examples · 9 of 31" and shown[2] == ""


@needs_node
def test_a_learning_has_one_name_in_every_state_and_a_failed_job_is_named_with_a_noun():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const job = (state) => mod.jobName({ kind: "ml_train", state, params: { family: "cls-linear-x" } });
        const install = mod.jobName({ kind: "ml_install_extra", state: "failed", params: { extra: "opencv" } });
        return [job("running"), job("done"), job("failed"), job("cancelled"), install.startsWith("Installation of")];
        """,
    )
    assert shown == ["Learning", "Learning", "Learning", "Learning", True]  # the badge says the state


@needs_node
def test_an_import_that_lists_its_folder_says_how_many_images_it_found():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        return mod.jobStep({ kind: "import_images", state: "running", params: {}, progress: { done: 1200, total: 0, phase: "listing" } });
        """,
    )
    assert shown == "Looking for images: 1,200 so far"


@needs_node
def test_an_accept_from_a_score_is_named_by_the_score_and_not_as_the_likely_ones():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const above = (state) => mod.jobName({ kind: "box_accept_likely", state, params: { type: "detection", min_score: "0.9" } });
        const masks = mod.jobName({ kind: "mask_accept_likely", state: "running", params: { min_score: "0.8858" } });
        const likely = mod.jobName({ kind: "box_accept_likely", state: "running", params: { use_as_example: 0 } });
        return [above("running"), above("done"), masks, likely];
        """,
    )
    assert shown == [
        "Accepting the boxes above 0.90",
        "Boxes above 0.90 accepted",
        "Accepting the masks and regions above 0.8858",
        "Accepting the Likely boxes",
    ]
