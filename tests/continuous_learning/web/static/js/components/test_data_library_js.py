# ruff: noqa: E501 (lines of JavaScript)
import re

from tests.continuous_learning.web.dom_stub import dom_run, page_script
from tests.continuous_learning.web.page_helpers import DATA_PAGE, needs_node, read_data_page

from continuous_learning.core.errors import texts


def data_run(script):
    """Run a script with the Data page ready to mount (``mountData``)."""
    return dom_run(("components", "data-library.js"), page_script() + DATA_PAGE + script)


def test_the_data_view_has_the_menus_the_tabs_the_drop_zone_and_the_grid(client):
    page = client.get("/").text
    assert 'id="view-data"' in page
    # the header has the Import and Export menus (drawn by the script); the empty state has the three buttons
    assert "data-import-menu" in page and "data-export-menu" in page
    assert page.count('data-import="files"') == 1 and page.count('data-import="folder"') == 1
    # the tabs Images, Curation and Tasks, and the checkbox for masks is no longer on the page
    assert (
        re.findall(r'data-tab="(\w+)"', page) == ["tasks", "images", "curation", "map"]
        and 'id="upload-masks"' not in page
    )
    markers = (
        'id="data-empty"',
        'id="data-library"',
        'id="data-grid"',
        'id="drop-overlay"',
        'id="data-busy"',
    )
    for marker in markers:
        assert marker in page, marker
    # the progress and report slots (the project is always the one of the address, so there is no picker)
    assert 'id="data-picker"' not in page and 'id="data-progress"' in page and 'id="data-report"' in page
    # the filter chips are drawn by components/filter-bar.js into this slot; a selection can be labelled
    assert 'id="data-filters"' in page and 'id="selection-label"' in page
    # the Tasks panel and the Task and Job selects have their slots (the type switcher is in the top bar); a
    # phone gets one "Add images" menu in each place that has the three buttons
    for marker in ('id="data-tasks"', 'id="data-scope"'):
        assert marker in page, marker
    # the toolbar is two rows (the segments, "Review in Label" and the size; the search, the Filters button,
    # Select all and the count) and the panel of the filters (the task, the class filters) opens under them
    for marker in (
        "data-row-top",
        'id="data-in-label"',
        "data-row-search",
        'id="filters-count"',
        'id="data-class-filters"',
    ):
        assert marker in page, marker
    assert 'id="data-type"' not in page
    # a project with two or more types says that the import and export follow the type chosen at the top
    library = read_data_page()
    assert (
        'id="data-type-hint"' in page and 'q("#data-type-hint")' in library and "ui.data.type_hint" in library
    )
    assert page.count("data-add-menu") == 1 and page.count('class="add-buttons"') == 1


@needs_node
def test_the_data_page_remembers_its_tab_and_size_and_draws_its_menus_again_on_a_language_change():
    shown = data_run(
        """
        const first = await mountData();
        const opened = tabState(first);
        first.querySelector('[data-tab="curation"]').click();
        first.querySelectorAll("#thumb-size button")[2].click();
        const again = await mountData();
        const sizes = [...again.querySelectorAll("#thumb-size button")].map((b) => b.getAttribute("aria-pressed"));
        const menus = again.querySelectorAll("[data-import-menu], [data-export-menu]");
        menus.forEach((holder) => holder.replaceChildren());
        document.dispatchEvent(new Event("cl:language"));
        return { opened, kept: tabState(again), sizes, redrawn: menus.map((holder) => holder.children.length) };
        """
    )
    assert shown["opened"] == ["images"] and shown["kept"] == ["curation"]
    assert shown["sizes"] == ["false", "false", "true"] and all(shown["redrawn"])


@needs_node
def test_the_filters_of_the_data_page_are_segmented_controls():
    shown = dom_run(
        ("components", "filter-bar.js"),
        """
        const bar = mod.createFilterBar({ projectId: "p1", classes: [], levels: true, onChange() {} });
        return bar.element.querySelectorAll(".segmented").map((group) => [group.className, group.querySelectorAll("button").length > 1]);
        """,
    )
    assert shown == [["segmented", True], ["segmented segmented-levels", True]]


@needs_node
def test_the_tasks_panel_is_a_table_with_a_row_for_each_job_of_an_open_task():
    shown = dom_run(
        ("components", "task-list.js"),
        """
        globalThis.fetch = async (url) => {
          const data = String(url).includes("/jobs") ? { jobs: [{ n: 1, images: 3, labeled: 1, state: "open" }, { n: 2, images: 3, labeled: 0, state: "open" }] }
            : { tasks: [{ id: "t1", name: "Task", images: 6, labeled: 1, jobs: 2 }] };
          return { ok: true, status: 200, json: async () => data, headers: new Headers() };
        };
        const list = mod.createTaskList({ project: { id: "p1", type: "classification" }, signal: new AbortController().signal, onShow() {}, onExport() {}, onChanged() {}, onTasks() {} });
        await list.reload();
        return [list.element.querySelector("table").className, list.element.querySelectorAll("tr.job-row").map((row) => row.dataset.job)];
        """,
    )
    assert shown == ["table tasks-table", ["1", "2"]]


@needs_node
def test_the_data_page_searches_by_file_name_and_the_address_keeps_the_search():
    shown = data_run(
        """
        const root = await mountData({}, "#/data?q=red");
        const opened = [root.querySelector("#data-search input").value, imageCalls().at(-1)];
        const input = root.querySelector("#data-search input");
        input.value = "cat";
        input.dispatchEvent(new Event("input"));
        await new Promise((done) => setTimeout(done, 600));
        const typed = [imageCalls().at(-1), location.at];
        input.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Escape" }));
        await tick();
        return { opened, typed, cleared: [imageCalls().at(-1), location.at] };
        """
    )
    assert shown["opened"] == ["red", "offset=0&limit=120&state=all&type=classification&q=red"]
    assert shown["typed"] == ["offset=0&limit=120&state=all&type=classification&q=cat", "#/data?q=cat"]
    assert shown["cleared"] == ["offset=0&limit=120&state=all&type=classification", "#/data"]


@needs_node
def test_the_file_name_search_waits_for_the_typing_to_stop_and_escape_clears_it():
    shown = dom_run(
        ("components", "image-search.js"),
        """
        const asked = [];
        const search = mod.createImageSearch({ onChange: (text) => asked.push(text) });
        const input = search.element.querySelector("input");
        const key = (name) => input.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: name }));
        input.value = "ca";
        input.dispatchEvent(new Event("input"));
        input.value = " cat ";
        input.dispatchEvent(new Event("input"));
        const typing = asked.length;
        await new Promise((done) => setTimeout(done, mod.SEARCH_DELAY_MS + 50));
        key("Escape");
        return { type: input.type, typing, asked, label: input.getAttribute("aria-label") };
        """,
    )
    assert shown == {"type": "search", "typing": 0, "asked": ["cat", ""], "label": "ui.data.search"}


@needs_node
def test_the_data_page_shows_the_ids_of_a_link_as_a_chip_that_clears_the_filter():
    shown = data_run(
        """
        const root = await mountData({}, "#/data?ids=i1,i2");
        const chip = root.querySelector(".ids-chip");
        const opened = [chip.hidden, imageCalls().at(-1)];
        chip.querySelector("button").click();
        await tick();
        return { opened, cleared: [chip.hidden, imageCalls().at(-1), location.at] };
        """
    )
    assert shown["opened"] == [False, "offset=0&limit=120&state=all&type=classification&ids=i1%2Ci2"]
    assert shown["cleared"] == [True, "offset=0&limit=120&state=all&type=classification", "#/data"]


@needs_node
def test_the_ids_chip_says_how_many_images_the_link_names_and_can_be_cleared():
    shown = dom_run(
        ("components", "ids-chip.js"),
        """
        let cleared = 0;
        const chip = mod.createIdsChip({ onClear: () => { cleared += 1; } });
        const hidden = chip.element.hidden;
        chip.set(["i1", "i2"]);
        const button = chip.element.querySelector("button");
        button.click();
        const text = chip.element.querySelector(".ids-chip-text").textContent;
        chip.set(["i1"], "", { name: "Garden" });
        const region = chip.element.querySelector(".ids-chip-text").textContent;
        chip.set(["i1"], "", { name: null });
        const kept = chip.element.querySelector(".ids-chip-text").textContent;
        chip.set([]);
        return { hidden, text, region, kept, clear: button.textContent, cleared,
          gone: chip.element.hidden, empty: mod.idsEmptyText("") };
        """,
    )
    assert shown == {
        "hidden": True,
        "text": "ui.data.ids.chip",
        "region": "ui.data.ids.chip_region",
        "kept": "ui.data.ids.chip_selection",
        "clear": "ui.data.ids.clear",
        "cleared": 1,
        "gone": True,
        "empty": "ui.data.ids.empty",
    }


def test_an_import_report_is_shown_until_the_person_leaves_the_data_page():
    library = read_data_page()
    assert 'signal.addEventListener("abort", () => {' in library
    assert "writeSetting(dismissedKey(s.project.id), s.shownReport.report.jobId);" in library


def test_data_shows_no_lagging_counts_while_an_import_runs():
    library = read_data_page()
    assert "const importing = s.session !== null;" in library
    assert (
        't("ui.data.context.importing")' in library
        and 'importing || !s.tasksKnown ? "" : formatNumber(s.tasks.length)' in library
    )


def test_files_with_no_possible_mask_are_not_asked_about_masks_and_the_option_speaks_plainly():
    """Five photos dropped on a project with Segmentation got a long, technical mask option."""
    library = read_data_page()
    assert "masks: offersMasks(s.project) && mayHoldMasks(files)," in library
    for language in ("en", "pt"):
        words = texts(language)
        assert "segmenta" not in words["ui.data.folder.masks"].lower()
        help_text = words["ui.data.folder.masks_help"]
        assert len(help_text) < 160 and "_mask" not in help_text and "PNG" not in help_text, language


@needs_node
def test_the_data_page_draws_the_views_after_the_tag_filter_and_opens_the_view_of_the_address():
    shown = data_run(
        """
        const view = { id: "v001", name: "Reds", filter: { kind: "all", class_ids: [], level: null,
          include_reference: false, tags: [], tag_mode: "any", search: "red" } };
        const root = await mountData({}, "#/data?view=v001", { "/api/projects/p0001/views": { views: [view] } });
        const views = root.querySelector(".data-views");
        return { first: imageCalls()[0], before: views.parentNode.children.at(views.parentNode.children.indexOf(views) - 1).className, label: views.textContent,
          at: location.at };
        """
    )
    assert shown["first"].endswith("&q=red")  # the first list is read with the filters of the view
    assert "tag" in shown["before"] and "ui.views.applied" in shown["label"] and "view=v001" in shown["at"]
