from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "reserve-link.js")


@needs_node
def test_the_address_opens_the_data_page_of_the_current_project_with_the_reserve_dialog():
    code = """
    localStorage.setItem("cl.project", "p0007");
    return mod.reserveHref();
    """
    assert dom_run(MODULE, code) == "#/p/p0007/data?reserve=1"


@needs_node
def test_without_a_project_the_address_leads_to_the_projects_page():
    assert dom_run(MODULE, "return mod.reserveHref();") == "#/projects"


@needs_node
def test_the_link_carries_the_class_text_and_address():
    code = """
    localStorage.setItem("cl.project", "p0001");
    const plain = mod.reserveLink();
    const custom = mod.reserveLink("btn-secondary");
    return [plain.tagName, plain.className, plain.getAttribute("href"), plain.textContent, custom.className];
    """
    tag, plain, href, text, custom = dom_run(MODULE, code)
    assert tag == "A" and href == "#/p/p0001/data?reserve=1"
    assert plain == "btn-link reserve-link hit" and custom == "btn-secondary reserve-link hit"
    assert text == "ui.models.boxrun.reserve"
