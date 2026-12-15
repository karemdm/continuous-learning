import re

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_settings_draws_the_classes_and_the_danger_zone_only_after_the_types():
    # the Annotation types section arrived a second later and pushed the class table down
    page = read_static("js", "pages", "project.js")
    draw = page[page.index("async function draw()") : page.index("setCurrentProject(project);")]
    assert draw.index("await showSummary();") < draw.index("mountClassPanel(panel, project")
    assert 'q("#project-danger").hidden = true;' in draw and 'q("#project-danger").hidden = false;' in draw


def test_add_classes_of_the_overview_opens_settings_on_the_field_and_deleting_speaks_plainly():
    page = read_static("js", "pages", "project.js")
    assert 'focus: "classes"' in page and 'readQuery(window.location.hash).focus === "classes"' in page
    for language in ("en", "pt"):
        for key in ("ui.project.danger.body", "ui.project.delete_recover"):
            assert not re.search(r"folder|pasta|workspace", texts(language)[key], re.IGNORECASE), (
                language,
                key,
            )


def test_the_overview_has_the_line_that_points_to_curation():
    page = read_static("js", "pages", "project.js")
    template = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    link = read_static("js", "components", "curation", "curation-link.js")
    assert 'id="curation-link"' in template and 'mountCurationLink(q("#curation-link"), project)' in page
    assert (
        "counts.leaks" in link
        and "ui.curation.overview_open" in link
        and 'writeSetting(tabKey(project.id), "curation")' in link
    )
