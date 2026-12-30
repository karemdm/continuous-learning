# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "grid", "grid-score.js")


@needs_node
def test_a_suggestion_chip_reads_its_score_once_when_the_pointer_rests_on_it():
    shown = dom_run(
        MODULE,
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(url);
          return { ok: true, status: 200, json: async () => ({ has_suggestion: true, score: 0.73, threshold: 0.5 }), headers: new Headers() };
        };
        const cell = document.createElement("li");
        cell.setAttribute("data-id", "i1");
        cell.className = "thumb";
        const holder = document.createElement("span");
        holder.className = "thumb-suggest";
        const chip = document.createElement("span");
        chip.className = "suggest-chip";
        chip.title = "Suggestion";
        holder.append(chip);
        cell.append(holder);
        document.body.append(cell);
        const s = { projectId: "p1", scope: { type: "anomaly" } };
        await mod.readTileScore(s, { target: chip });
        await mod.readTileScore(s, { target: chip });
        await mod.readTileScore(s, { target: cell });
        return [asked, chip.title, chip.getAttribute("aria-label")];
        """,
    )
    assert shown == [
        ["/api/projects/p1/types/anomaly/suggestions/i1"],
        "Suggestion. ui.learn.score.said_anomaly",
        "Suggestion. ui.learn.score.said_anomaly",
    ]


@needs_node
def test_the_marks_chip_of_a_tile_of_objects_lists_the_scores_best_first():
    shown = dom_run(
        MODULE,
        """
        const items = [{ suggested: true, score: 0.4 }, { suggested: false, score: 1 }, { suggested: true, score: 0.9 }];
        const cell = document.createElement("li");
        const chip = document.createElement("span");
        chip.className = "thumb-marks is-suggested";
        chip.setAttribute("data-said", "Suggested");
        const reader = document.createElement("span");
        reader.className = "sr-only";
        chip.append(reader);
        cell.append(chip);
        cell.dataset.scores = mod.outlineScores(items, {});
        mod.showOutlineScores(cell);
        return [cell.dataset.scores, chip.title, reader.textContent,
          mod.outlineScores(items, { reference: { seen: false } }), mod.outlineScores([{ suggested: true, score: null }], {}),
          mod.outlineScores([{ suggested: false }], {})];
        """,
    )
    assert shown == [
        "ui.learn.score.list",
        "Suggested · ui.learn.score.list",
        "Suggested · ui.learn.score.list",
        "",  # kept to measure: never a score
        "ui.learn.score.said_none",  # hard masks
        "",
    ]
