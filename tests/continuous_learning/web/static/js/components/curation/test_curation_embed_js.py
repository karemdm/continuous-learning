from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-embed.js")


@needs_node
def test_the_empty_state_of_the_map_has_a_lead_one_button_and_a_note():
    shown = dom_run(
        MODULE,
        """
        const block = mod.embedBlock(async () => {});
        return {
          classes: block.className,
          paragraphs: block.querySelectorAll("p").map((p) => p.textContent),
          buttons: block.querySelectorAll("button").map((b) => b.textContent),
          icon: block.querySelectorAll(".empty-icon").length,
        };
        """,
    )
    assert shown["paragraphs"] == [
        "ui.curation.map.empty_lead",
        "",
        "ui.curation.map.empty_note",
    ]  # the alert is empty
    assert shown["buttons"] == ["ui.curation.embed_run"] and shown["icon"] == 1
    assert "cur-embed-block" in shown["classes"]


@needs_node
def test_the_embed_button_is_disabled_while_the_job_runs_and_works_again_after_it():
    shown = dom_run(
        MODULE,
        """
        let finish;
        let runs = 0;
        const block = mod.embedBlock(() => new Promise((done) => { runs += 1; finish = done; }));
        const button = block.querySelector("button");
        button.click();
        const during = button.disabled;
        finish();
        await tick();
        return { during, after: button.disabled, runs };
        """,
    )
    assert shown == {"during": True, "after": False, "runs": 1}


@needs_node
def test_the_embed_button_is_enabled_again_when_the_job_fails():
    shown = dom_run(
        MODULE,
        """
        const block = mod.embedBlock(async () => { throw new Error("failed"); });
        const button = block.querySelector("button");
        process.on("unhandledRejection", () => {});
        button.click();
        await tick();
        return button.disabled;
        """,
    )
    assert shown is False


@needs_node
def test_a_failed_embed_job_says_why_in_the_block_and_the_button_retries():
    shown = dom_run(
        MODULE,
        """
        const block = mod.embedBlock(async () => "no network");
        const button = block.querySelector("button");
        const alert = block.querySelector("[role=alert]");
        const before = alert.hidden;
        button.click();
        await tick();
        return { before, hidden: alert.hidden, text: alert.textContent, button: button.textContent };
        """,
    )
    assert shown == {
        "before": True,
        "hidden": False,
        "text": "ui.curation.embed_failed",
        "button": "ui.retry",
    }


@needs_node
def test_the_checks_that_need_the_embeddings_say_they_are_made_from_the_map():
    shown = dom_run(
        MODULE,
        """
        const note = mod.embedNote();
        return { text: note.textContent, buttons: note.querySelectorAll("button").length };
        """,
    )
    assert shown == {"text": "ui.curation.embed_on_map", "buttons": 0}
