from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-save-error.js")


@needs_node
def test_a_failed_save_offers_retry_when_it_may_work_again_and_says_when_offline():
    shown = dom_run(
        MODULE,
        """
        const calls = [];
        const box = document.createElement("div");
        const offline = { status: 0, code: "offline", message: "down" };
        box.replaceChildren(...mod.saveErrorNodes(offline, () => calls.push("retry")));
        const button = box.querySelector("button");
        button.click();
        return { text: box.textContent, label: button.textContent,
          links: box.querySelectorAll("a").length, calls };
        """,
    )
    assert "ui.label.save.offline" in shown["text"]
    assert shown["label"] == "ui.retry"
    assert shown["links"] == 0 and shown["calls"] == ["retry"]


@needs_node
def test_a_save_in_a_project_that_is_gone_sends_the_person_to_projects():
    shown = dom_run(
        MODULE,
        """
        globalThis.location = { hash: "" };
        localStorage.setItem("cl.project", "p4");
        const box = document.createElement("div");
        const gone = { status: 404, code: "project_not_found", message: "gone" };
        box.replaceChildren(...mod.saveErrorNodes(gone, () => {}));
        const link = box.querySelector("a");
        link.click();
        return { buttons: box.querySelectorAll("button").length, href: link.getAttribute("href"),
          remembered: localStorage.getItem("cl.project") };
        """,
    )
    assert shown == {"buttons": 0, "href": "#/projects", "remembered": ""}
