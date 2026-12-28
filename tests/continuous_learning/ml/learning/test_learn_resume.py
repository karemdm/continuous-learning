"""Tests of ml.learning.learn_resume."""

from continuous_learning.core.restart import Resume
from continuous_learning.ml.learning.learn_resume import with_step


def test_the_step_is_added_and_the_other_arguments_are_kept():
    resume = Resume("learning.learn", {"project_id": "p0001", "step": "ml_embed"})
    again = with_step(resume, "learn_and_suggest")
    assert again == Resume("learning.learn", {"project_id": "p0001", "step": "learn_and_suggest"})
    assert resume.args["step"] == "ml_embed"  # the Resume given is left as it was
