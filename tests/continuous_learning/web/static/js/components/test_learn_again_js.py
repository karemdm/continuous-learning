# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "learn-again.js")


@needs_node
def test_a_learning_with_nothing_new_asks_before_learning_again_on_purpose():
    shown = dom_run(
        MODULE,
        """
        const ask = () => {
          const answer = mod.askLearnAgain({ model: 2 });
          const dialog = document.querySelector("dialog");
          return { answer, dialog, buttons: [...dialog.querySelector(".dialog-foot").querySelectorAll("button")] };
        };
        const agreed = ask();
        const texts = [agreed.dialog.textContent.includes("ui.learn.same.title"), agreed.buttons.at(-1).textContent];
        agreed.buttons.at(-1).click();
        const yes = await agreed.answer;
        const closed = ask();  // closing the dialog learns nothing
        closed.buttons[0].click();
        return { texts, yes, no: await closed.answer };
        """,
    )
    assert shown == {"texts": [True, "ui.learn.same.confirm"], "yes": "again", "no": False}


@needs_node
def test_the_dialog_offers_to_suggest_for_the_new_images_first():
    shown = dom_run(
        MODULE,
        """
        const answer = mod.askLearnAgain({ model: 2 }, { model: 2, count: 5 });
        const buttons = [...document.querySelector("dialog .dialog-foot").querySelectorAll("button")];
        const labels = buttons.map((button) => button.textContent);
        buttons.at(-1).click();
        return { labels, answer: await answer };
        """,
    )
    assert shown == {
        "labels": ["ui.close", "ui.learn.same.confirm", "ui.next.suggest.action"],
        "answer": "suggest",
    }
