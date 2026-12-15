from tests.continuous_learning.web.page_helpers import read_data_page, read_static


def test_the_mask_option_follows_the_types_of_the_project_not_the_one_on_view():
    """Detection first in a project that also has Segmentation still offers the masks (#827)."""
    types = read_static("js", "shell", "types.js")
    assert "export function offersMasks(project)" in types
    assert "ids.some((id) => SHAPE_TYPES.has(id) || id === ANOMALY)" in types
    library = read_data_page()
    assert "masks: offersMasks(s.project)" in library
    assert "folderDialog(project.id, tasks, (job) => followJob(s, job), offersMasks(project)," in library
