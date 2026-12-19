from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.projects.projects import Projects


def test_a_new_project_has_no_images_and_keeps_its_projects(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        project_id = projects.create("Flowers").id

        assert images.projects is projects
        assert dict(images.load(project_id)) == {}
