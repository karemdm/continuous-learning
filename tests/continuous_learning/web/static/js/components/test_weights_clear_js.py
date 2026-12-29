# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "weights-clear.js")

SETUP = """
let answer = { files: [] };
let fail = false;
const asked = [];
globalThis.fetch = async (url) => {
  asked.push(String(url));
  return { status: fail ? 500 : 200, ok: !fail, headers: { get: () => null }, json: async () => (fail ? { code: "boom" } : answer) };
};
const used = (flags) => ({ files: flags.map((flag) => ({ used: flag })) });
"""


@needs_node
def test_the_line_reads_the_weights_of_the_storage():
    code = SETUP + "const line = mod.createWeightsClear(() => true); await line.refresh(); return asked;"
    assert dom_run(MODULE, code) == ["/api/storage/weights"]


@needs_node
def test_the_line_stays_hidden_when_every_downloaded_weight_is_used_by_a_version():
    code = (
        SETUP
        + """
        answer = used([true, true]);
        const line = mod.createWeightsClear(() => true);
        const before = line.element.hidden;
        await line.refresh();
        return [before, line.element.hidden];
        """
    )
    assert dom_run(MODULE, code) == [True, True]


@needs_node
def test_unused_weights_are_counted_and_the_line_links_to_the_settings():
    code = (
        SETUP
        + """
        answer = used([true, false, false]);
        const line = mod.createWeightsClear(() => true);
        await line.refresh();
        const link = line.element.querySelector("[data-weights-settings]");
        return [line.element.hidden, line.element.children[0].textContent, link.getAttribute("href")];
        """
    )
    hidden, text, href = dom_run(MODULE, code)
    assert hidden is False and text == "ui.models.weights.unused_count" and href == "#/settings"


@needs_node
def test_a_failed_read_keeps_what_was_drawn_and_a_later_read_hides_it_again():
    code = (
        SETUP
        + """
        answer = used([false]);
        const line = mod.createWeightsClear(() => true);
        await line.refresh();
        const shown = line.element.hidden;
        fail = true;
        await line.refresh();
        const afterFailure = line.element.hidden;
        fail = false;
        answer = used([true]);
        await line.refresh();
        return [shown, afterFailure, line.element.hidden];
        """
    )
    assert dom_run(MODULE, code) == [False, False, True]


@needs_node
def test_before_the_first_version_the_line_stays_hidden_and_reads_nothing():
    code = (
        SETUP
        + """
        answer = used([false, false]);
        let versions = 0;
        const line = mod.createWeightsClear(() => versions > 0);
        await line.refresh();
        const before = [line.element.hidden, asked.length];
        versions = 1;
        await line.refresh();
        return [before, line.element.hidden];
        """
    )
    assert dom_run(MODULE, code) == [[True, 0], False]
