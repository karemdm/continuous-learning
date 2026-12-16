import re

from tests.continuous_learning.web.page_helpers import read_data_page, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_the_data_view_has_the_menus_the_tabs_the_drop_zone_and_the_grid(client):
    page = client.get("/").text
    assert 'id="view-data"' in page
    # the header has the Import and Export menus (drawn by the script); the empty state has the three buttons
    assert "data-import-menu" in page and "data-export-menu" in page
    assert page.count('data-import="files"') == 1 and page.count('data-import="folder"') == 1
    # the tabs Images, Curation and Tasks, and the checkbox for masks is no longer on the page
    assert (
        re.findall(r'data-tab="(\w+)"', page) == ["images", "curation", "tasks"]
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


def test_the_data_page_remembers_its_tab_and_size_and_draws_its_menus_again_on_a_language_change():
    library = read_data_page()
    assert 'tabFromRoute(window.location.hash, readSetting(tabKey(project.id), ""))' in library
    assert "writeSetting(tabKey(s.project.id), next)" in library
    assert "SIZES = [6, 8, 12]" in library and 'showTab(s, "images")' in library
    # one function builds the Import, Add images and Export menus; it also runs on a language change
    assert 'document.addEventListener("cl:language", () => paintLanguage(s)' in library
    controls = read_static("js", "components", "data", "data-controls.js")
    assert "paintMenus(s);" in controls[controls.index("export function paintLanguage(") :]
    assert "[data-export-menu]" in library and "[data-import-menu]" in library
    filters = read_static("js", "components", "filter-bar.js")
    assert 'class: "segmented"' in filters and "segmented-levels" in filters  # filters are segmented controls
    tasks = read_static("js", "components", "task-list.js")
    assert 'class: "table tasks-table"' in tasks and "job-row" in tasks and "jobRows(s, task)" in tasks


def test_the_data_page_searches_by_file_name_next_to_the_scope_and_composes_it_with_the_filters():
    page = read_data_page()
    assert "createImageSearch(" in page and "...searchQuery(s.nameText)" in page
    assert page.count("grid.setScope(gridScope(s, ") >= 4 and 'q("#data-search")' in page
    assert (
        "imageSearch.refresh()" in page and "ui.data.search_empty" in page and "imageSearch.clear()" in page
    )
    box = read_static("js", "components", "image-search.js")
    assert 'type: "search"' in box and "SEARCH_DELAY_MS" in box and '"Escape"' in box
    assert 'id="data-search"' in (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")


def test_the_data_page_shows_the_ids_of_a_link_as_a_chip_that_composes_with_the_filters_and_can_be_cleared():
    page = read_data_page()
    assert "createIdsChip(" in page and "...idsQuery(s.ids)" in page and 'q("#data-ids")' in page
    assert "setIds(s, [])" in page and "idsEmptyText(s.idsText)" in page and "idsChip.refresh()" in page
    assert 'id="data-ids"' in (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    chip = read_static("js", "components", "ids-chip.js")
    assert "ui.data.ids.chip" in chip and "ui.data.ids.clear" in chip and "ui.data.ids.empty" in chip


def test_an_import_report_is_shown_until_the_person_leaves_the_data_page():
    library = read_data_page()
    assert 'signal.addEventListener("abort", () => {' in library
    assert "writeSetting(DISMISSED_KEY, s.shownReport.report.jobId);" in library


def test_data_shows_no_lagging_counts_while_an_import_runs():
    library = read_data_page()
    assert "const importing = s.session !== null;" in library
    assert (
        't("ui.data.context.importing")' in library
        and 'importing ? "" : formatNumber(s.tasks.length)' in library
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


def test_the_data_page_draws_the_views_after_the_tag_filter_and_opens_the_view_of_the_address():
    library = read_static("js", "components", "data-library.js")
    assert "buildTags(s);\n  buildViews(s);" in library.replace("\r\n", "\n")
    assert "await restoreView(s);" in library
    assert library.index("restoreView(s)") < library.index("openPage(s)")
    views = read_static("js", "components", "data", "data-views.js")
    assert "s.tagFilter.element.after(element);" in views
    paint = read_static("js", "components", "data", "data-paint.js").replace("\r\n", "\n")
    assert "paintViews(s);\n}" in paint
