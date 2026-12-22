from dataclasses import dataclass, field

from continuous_learning.data.media import image_filters
from continuous_learning.data.media.image_filters import MarkFilter, TagFilter

PROJECT = "p0001"
TYPE = "detection"
ORDER = ("a", "b", "c", "d")


@dataclass
class FakeStores:
    """Stand in for every store a filter reads, with fixed answers."""

    tagged: dict[str, set[str]] = field(default_factory=lambda: {"red": {"a", "c"}, "big": {"c", "d"}})
    flagged: frozenset[str] = frozenset({"b", "c"})
    checks: dict[str, str] = field(default_factory=lambda: {"a": "2026-01-01", "c": "2026-01-02"})
    labelled: dict[str, int] = field(default_factory=lambda: {"a": 1, "b": 1, "c": 2})
    noted: dict[str, int] = field(default_factory=lambda: {"d": 1})

    def load(self, project_id):
        return dict.fromkeys(ORDER)

    def matching(self, project_id, names, every):
        sets = [self.tagged.get(name, set()) for name in names]
        return set.intersection(*sets) if every else set.union(*sets)

    def flags(self, project_id):
        return dict.fromkeys(self.flagged)

    def revisions(self, project_id, annotation_type):
        return self.labelled

    def checked(self, project_id, annotation_type, revisions):
        return {image: at for image, at in self.checks.items() if image in revisions}

    def open_images(self, project_id, annotation_type):
        return self.noted

    def limits(self, project_id):
        return None


def fake_shown_issues(labels, ignores, where, limits):
    """Stand in for the geometry checks: image ``b`` alone has an issue to show."""
    return {"b": ["tiny"]}


def tags(stores, *names, every=False):
    return TagFilter(stores, stores, names, every)


def marks(stores, names=(), **asked):
    return MarkFilter(
        tags(stores, *names), stores, stores, stores, asked.get("flagged"), asked.get("checked"),
        asked.get("geometry"), (stores, stores), asked.get("notes"), stores,
    )  # fmt: skip


def test_no_tag_keeps_the_list_as_it_is():
    stores = FakeStores()
    assert tags(stores).narrow(PROJECT, None) is None
    assert tags(stores).narrow(PROJECT, ("d", "a")) == ("d", "a")


def test_the_tags_keep_any_or_every_one_in_the_order_of_the_list():
    stores = FakeStores()
    assert tags(stores, "red", "big").narrow(PROJECT, None) == ("a", "c", "d")
    assert tags(stores, "red", "big", every=True).narrow(PROJECT, None) == ("c",)
    assert tags(stores, "red").narrow(PROJECT, ("c", "b", "a")) == ("c", "a")


def test_the_flag_and_the_check_compose_with_the_tags():
    stores = FakeStores()
    assert marks(stores).narrow(PROJECT, TYPE, None) is None
    assert marks(stores, flagged=True).narrow(PROJECT, TYPE, None) == ("b", "c")
    assert marks(stores, flagged=False).narrow(PROJECT, TYPE, None) == ("a", "d")
    assert marks(stores, ("red",), flagged=True).narrow(PROJECT, TYPE, None) == ("c",)
    assert marks(stores, checked=True).narrow(PROJECT, TYPE, None) == ("a", "c")


def test_not_checked_keeps_only_the_labelled_images():
    assert marks(FakeStores(), checked=False).narrow(PROJECT, TYPE, None) == ("b",)


def test_the_geometry_and_the_notes_filter_the_list(monkeypatch):
    monkeypatch.setattr(image_filters, "shown_issues", fake_shown_issues)
    stores = FakeStores()
    assert marks(stores, geometry=True).narrow(PROJECT, TYPE, None) == ("b",)
    assert marks(stores, geometry=False).narrow(PROJECT, TYPE, ("d", "b", "a")) == ("d", "a")
    assert marks(stores, notes=True).narrow(PROJECT, TYPE, None) == ("d",)
    assert marks(stores, notes=False).narrow(PROJECT, TYPE, None) == ("a", "b", "c")


def test_a_filter_without_the_stores_of_the_checks_or_notes_finds_none():
    stores = FakeStores()
    bare = MarkFilter(tags(stores), stores, stores, stores, None, None, geometry=True, notes=True)
    assert bare.narrow(PROJECT, TYPE, None) == ()


def test_the_checked_times_are_those_still_valid():
    stores = FakeStores(labelled={"c": 2})
    assert marks(stores).checked_times(PROJECT, TYPE) == {"c": "2026-01-02"}
