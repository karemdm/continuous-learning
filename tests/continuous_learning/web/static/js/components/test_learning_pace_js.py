# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "learning-pace.js")

CARD = """
const requests = [];
let settings = { learning_pace: "balanced", job_max_minutes: 30 };
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : undefined;
  requests.push([init.method ?? "GET", String(url), body]);
  if (body) settings = { ...settings, ...body };
  return { ok: true, status: 200, json: async () => settings, headers: new Headers() };
};
const card = document.createElement("section");
for (const pace of ["balanced", "fastest"]) {
  const chip = document.createElement("button");
  chip.dataset.paceChoice = pace;
  card.append(chip);
}
const limit = document.createElement("input");
limit.id = "job-limit";
limit.min = "0";
limit.max = "1440";
limit.reportValidity = () => requests.push(["invalid"]);
card.append(limit);
const pressed = () => [...card.querySelectorAll("[data-pace-choice]")].map((chip) => chip.getAttribute("aria-pressed"));
await mod.showLearningPace(card);
"""


@needs_node
def test_the_pace_card_shows_the_pace_in_use_and_saves_the_choice():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const first = pressed();
        card.querySelector('[data-pace-choice="fastest"]').click();
        await tick();
        return { first, after: pressed(), requests };
        """,
    )
    assert shown["first"] == ["true", "false"] and shown["after"] == ["false", "true"]
    assert shown["requests"] == [
        ["GET", "/api/storage/settings", None],
        ["PUT", "/api/storage/settings", {"learning_pace": "fastest"}],
    ]


def test_the_words_of_the_pace_card_name_no_hardware():
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        shown = " ".join(texts[f"ui.pace.{key}"] for key in ("label", "balanced", "fastest", "help")).lower()
        assert not any(
            word in shown for word in ("cpu", "core", "thread", "núcleo", "processador", "processor")
        )


@needs_node
def test_the_card_shows_and_saves_the_time_limit_of_a_job_in_minutes():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const first = limit.value;
        limit.value = "45";
        limit.dispatchEvent(new Event("change"));
        await tick();
        limit.value = "2.5";
        limit.dispatchEvent(new Event("change"));
        await tick();
        return { first, kept: limit.value, requests: requests.slice(1) };
        """,
    )
    assert shown["first"] == "30" and shown["kept"] == "2.5"
    assert shown["requests"] == [["PUT", "/api/storage/settings", {"job_max_minutes": 45}], ["invalid"]]
