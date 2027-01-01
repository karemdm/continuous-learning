import pytest
from pydantic import ValidationError

from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.web.api.imports.class_choices import ChoiceIn, SuggestionOut, choices_of


def test_choices_of_gives_the_domain_choices_in_order():
    body = [ChoiceIn(name="car", action="existing", class_id="c001"), ChoiceIn(name="van", action="new")]
    assert choices_of(body) == [
        ClassChoice("car", "existing", "c001", None),
        ClassChoice("van", "new", None, None),
    ]


def test_a_choice_with_an_unknown_action_or_field_is_refused():
    with pytest.raises(ValidationError):
        ChoiceIn(name="car", action="merge")
    with pytest.raises(ValidationError):
        ChoiceIn.model_validate({"name": "car", "action": "new", "colour": "red"})


def test_a_suggestion_may_name_no_class():
    assert SuggestionOut(action="new", class_id=None, name="car").model_dump() == {
        "action": "new",
        "class_id": None,
        "name": "car",
    }
