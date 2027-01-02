import json

from tests.continuous_learning.web.dom_stub import dom_run, js_url, page_script
from tests.continuous_learning.web.page_helpers import (
    LABEL_FIXTURE,
    REVIEW_FIXTURE,
    read_box_screen,
    read_label_css,
    read_static,
)

from continuous_learning.web.pages import STATIC_DIR

SCREEN = ("components", "label", "label-screen.js")


def label_run(script):
    """Run a script with the Label screen of a classification project ready to open (``openLabel``)."""
    hotkeys = f"const hotkeys = await import({js_url('shell', 'hotkeys.js')});\nhotkeys.initHotkeys();\n"
    return dom_run(SCREEN, page_script() + LABEL_FIXTURE + REVIEW_FIXTURE + hotkeys + script)


def test_the_label_page_registers_every_shortcut_it_documents():
    """One class per image picks; several classes per image toggle and have "none of these"."""
    single, multi = label_run(
        """
        const keys = () => hotkeys.listHotkeys().map((row) => row.description)
          .filter((text) => text.startsWith("ui.label.keys.")).map((text) => text.slice(14)).sort();
        await openLabel();
        const single = keys();
        await openLabel(labelRoutes(), { ...PROJECT, multi_label: true });
        return [single, keys()];
        """
    )
    common = {
        "recent",
        "previous",
        "next",
        "first",
        "last",
        "clear",
        "undo",
        "search",
        "zoom_in",
        "zoom_out",
        "fit",
        "frame",
        "type",
        "accept",
        "accept_likely",
        "confirm",
        "flag",
    }
    assert set(single) == common | {"pick"}
    assert set(multi) == common | {"toggle", "none"}


def test_an_empty_list_clears_the_image_and_offers_one_button():
    empty, asked = label_run(
        """
        const summary = { total_images: 3, labeled: 3, unlabeled: 0 };
        const root = await openLabel(labelRoutes({ pictures: [], summary }));
        const action = root.querySelector("#label-empty-state-action");
        const empty = {
          shown: !root.querySelector("#label-empty-state").hidden,
          text: root.querySelector("#label-empty-state-text").textContent,
          action: action.hidden ? null : action.textContent,
          picture: root.querySelector(".canvas-img").getAttribute("src"),
          save: root.querySelector("#label-save").hidden,
          picker: root.querySelector("#label-picker-host").inert,
        };
        const before = calls.length;
        action.click();
        await settle();
        return [empty, calls.slice(before).map((call) => call.url).filter((url) => url.includes("/images?"))];
        """
    )
    assert empty == {
        "shown": True,
        "text": "ui.label.empty.unlabeled",
        "action": "ui.label.empty.show_labeled",
        "picture": None,
        "save": True,
        "picker": True,
    }
    assert asked and all("state=labeled" in url for url in asked)  # the button opens the labeled images


def test_a_class_is_saved_under_the_classification_type_and_the_next_image_opens():
    writes, position, reads = label_run(
        """
        const root = await openLabel();
        root.querySelector('.picker-option[data-id="c2"]').click();
        await settle();
        const writes = calls.filter((call) => call.method !== "GET");
        return [writes.map((call) => [call.method, call.url, call.body.class_id]), shown(root),
          calls.map((call) => call.url)];
        """
    )
    assert writes == [["PUT", "/api/projects/p0001/types/classification/labels/i0001", "c2"]]
    assert position == "2"
    untyped = ("/api/projects/p0001/labels", "/api/projects/p0001/classes")
    assert not [url for url in reads if url.startswith(untyped)]


def test_reject_is_not_offered_on_a_dont_know_and_the_key_does_nothing_there():
    likely, dont_know = label_run(
        """
        const root = await openLabel(reviewRoutes());
        await settle();
        const look = async () => {
          const answers = root.querySelectorAll("button")
            .filter((b) => /^ui\\.review\\.(accept|reject)$/.test(b.textContent));
          const before = calls.length;
          pressKey("KeyX");
          await settle();
          const sent = calls.slice(before).filter((c) => c.method === "POST");
          const where = (c) => c.url.split("/").slice(-2).join("/");
          return { answers: answers.map((b) => b.textContent), sent: sent.map(where) };
        };
        const likely = await look();
        pressKey("Home");  // the rejected image left the list: the "don't know" is first now
        await settle();
        return [likely, await look()];
        """
    )
    assert likely == {"answers": ["ui.review.accept", "ui.review.reject"], "sent": ["i0001/review"]}
    assert dont_know == {"answers": [], "sent": []}


def test_the_end_of_list_note_of_label_is_written_again_when_the_counts_change():
    notes = label_run(
        """
        let labeled = 0;
        const summary = () => ({ type: "classification", total_images: 3, labeled, unlabeled: 3 - labeled,
          per_class: {}, reference: { total: 0, per_class: {}, seen: 0, paired: 0, agree: 0, floor: 0 },
          damaged: [], suggestions: null });
        const root = await openLabel(labelRoutes({ over: {
          [`${BASE}/labels/summary`]: summary,
          [`PUT ${BASE}/labels/*`]: ({ body }) => {
            labeled += 1;
            return { rev: body.rev + 1, class_id: body.class_id };
          },
          [`DELETE ${BASE}/labels/*`]: () => { labeled -= 1; return { rev: 9, class_id: null }; },
        } }));
        const note = () => root.querySelector("#label-note");
        const notes = [];
        for (let i = 0; i < 3; i += 1) {
          root.querySelector('.picker-option[data-id="c1"]').click();
          await settle();
          notes.push(note().hidden ? null : note().firstChild.textContent);
        }
        root.querySelector("#label-undo").click();  // one image is to label again
        await settle();
        notes.push(note().firstChild.textContent);
        return notes;
        """
    )
    assert notes == [None, None, "ui.label.end.done", "ui.label.end.more"]


def test_label_has_the_task_and_job_selects_and_keeps_the_task_chosen():
    options, hash_, kept = label_run(
        """
        location.at = "#/p/p0001/label";
        const root = await openLabel(labelRoutes({ over: {
          "/api/projects/p0001/tasks": { tasks: [{ id: 1, name: "T1", images: 3 }] },
          "/api/projects/p0001/tasks/1/jobs": { jobs: [] },
        } }));
        const task = root.querySelector(".label-scope-host .scope-bar #scope-task");
        const options = task.options.map((option) => option.value);
        task.value = "1";
        task.dispatchEvent(new Event("change"));
        await settle();
        return [options, location.hash, localStorage.getItem("cl.label_scope_p0001")];
        """
    )
    assert options == ["", "1"]
    assert (hash_, kept) == ("#/p/p0001/label/1", "1")


def test_the_task_and_job_bar_takes_its_place_in_the_label_stylesheet():
    """A stylesheet contract: no script run shows where the bar sits."""
    css = read_label_css()
    assert ".label-scope-host .scope-bar" in css and ".label-scope-host[hidden]" in css


def test_home_and_end_open_the_first_and_the_last_image():
    positions = label_run(
        """
        const root = await openLabel();
        const total = root.querySelector("#label-goto-total").textContent;
        pressKey("End");
        await settle();
        const disabled = (id) => root.querySelector(id).disabled;
        const end = [shown(root), disabled("#label-last"), disabled("#label-first")];
        pressKey("Home");
        await settle();
        return [shown(root), total, ...end];
        """
    )
    assert positions == ["1", "3", "3", True, False]


def test_the_image_navigation_is_one_cluster_with_first_last_and_a_position_field(client):
    """|< < [3 / 15] > >| in one cluster, Home and End as shortcuts, nothing in the More menu.

    The order of the template, the stylesheet and the texts are contracts no script run sees.
    """
    page = client.get("/").text
    cluster = page[page.index('<div class="label-goto-cluster"') : page.index('id="label-zoom-out"')]
    order = [
        'id="label-first"',
        'id="label-prev"',
        'id="label-goto"',
        'id="label-goto-total"',
        'id="label-next"',
    ]
    positions = [cluster.index(name) for name in [*order, 'id="label-last"']]
    assert positions == sorted(positions)
    for key in ("ui.label.first", "ui.label.last", "ui.label.goto"):
        assert f'data-i18n-aria-label="{key}"' in cluster and f'data-i18n-title="{key}"' in cluster
    assert 'inputmode="numeric"' in cluster
    screen = read_box_screen()
    assert 'pageKey("label.first")' in screen and "s.queue.goTo(0)" in screen
    assert 'pageKey("label.last")' in screen and "s.queue.goTo(Infinity)" in screen
    assert "wireGoto(" in screen and "paintGoto(" in screen
    queue = read_static("js", "components", "label", "label-queue.js")
    assert "if (s.loading && s.reading) {" in queue  # First and Last wait for the page being read
    css = read_label_css()
    assert (
        ".label-toolbar > .label-goto-cluster { order: 0; flex: 1 0 100%; justify-content: space-between; }"
        in css
    )
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert texts["ui.label.first"].endswith("(Home)") and texts["ui.label.last"].endswith("(End)")
        assert "Enter" in texts["ui.label.goto"]


def test_the_answers_are_buttons_of_the_normal_size_and_all_images_is_a_segment():
    answers, everything = label_run(
        """
        const root = await openLabel(reviewRoutes());
        await settle();
        const answers = root.querySelectorAll("button")
          .filter((b) => /^ui\\.review\\.(accept|reject)$/.test(b.textContent));
        return [answers.map((b) => b.className), root.querySelector(".review-everything").className];
        """
    )
    assert answers and not [name for name in answers if "btn-sm" in name]
    names = set(everything.split())
    assert {"review-segment", "review-everything"} <= names and "btn" not in names


def test_the_toasts_sit_over_the_side_panel_and_a_restored_image_counts_in_the_total_again():
    anchored, steps = label_run(
        """
        const root = await openLabel(reviewRoutes());
        await settle();
        const total = () => root.querySelector("#label-goto-total").textContent;
        const steps = [[shown(root), total()]];
        root.querySelectorAll("button").find((b) => b.textContent === "ui.review.accept").click();
        await settle();
        steps.push([shown(root), total()]);
        root.querySelector("#label-undo").click();
        await settle();
        steps.push([shown(root), total()]);
        return [document.getElementById("toasts").classList.contains("toasts-anchored"), steps];
        """
    )
    assert anchored
    assert steps == [["1", "3"], ["1", "2"], ["1", "3"]]  # accepted, it leaves the list; undone, it is back


def test_the_strip_of_a_suggestion_drops_the_no_label_sentence_to_give_room_to_the_chip_and_the_note():
    # at 900 px the sentence took the room and the chip and the rejection note were cut
    with_guess, without = label_run(
        """
        const sentence = (root) => root.querySelector(".current-state")?.textContent ?? null;
        const guessed = await openLabel(reviewRoutes());
        await settle();
        const first = sentence(guessed);
        return [first, sentence(await openLabel())];
        """
    )
    assert with_guess is None
    assert without == "ui.label.current.none"
