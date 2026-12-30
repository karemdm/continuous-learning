import json
import random

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.data.importing.reference_split import (
    KEEP_TO_MEASURE,
    MEASURE_FLOOR,
    examples_of,
    plan_sets,
)


@needs_node
def test_teaching_from_a_few_in_an_anomaly_project_gives_defect_no_example():
    totals = "[{key: 'id:c001', name: 'Normal', images: 14}, {key: 'id:c002', name: 'Defect', images: 12}]"
    only = "Infinity, new Set(['id:c001'])"
    expression = (
        f"[splitCounts({totals}, 'teach_some', 10, {only}), splitCounts({totals}, 'teach_some', 10), "
        f"splitCounts({totals}, 'teach_all', 10, {only})]"
    )
    anomaly, plain, everything = node_json(("components", "labeled-purpose.js"), "splitCounts", expression)
    assert [(row["name"], row["taught"], row["reference"]) for row in anomaly["rows"]] == [
        ("Normal", 10, 4),
        ("Defect", 0, 12),
    ]
    assert (anomaly["taught"], anomaly["reference"]) == (10, 16)
    assert plain["taught"] == 20 and everything["taught"] == 26


@needs_node
def test_the_split_of_an_import_with_several_classes_per_image_is_the_one_of_the_apply():
    """PlanSets of the preview gives every class its examples with the counts of plan_sets."""
    rng = random.Random(1166)
    for _ in range(20):
        keys = [f"k{index}" for index in range(rng.randint(1, 5))]
        sets: dict[frozenset[str], int] = {}
        for _ in range(rng.randint(1, 8)):
            members = frozenset(rng.sample(keys, rng.randint(1, len(keys))))
            sets[members] = sets.get(members, 0) + rng.randint(1, 15)
        per_class = rng.choice([1, 3, 5, 10])
        keep = rng.choice([0, KEEP_TO_MEASURE])
        names = {key: key.upper() for key in keys}
        ordered = list(sets.items())
        body = json.dumps([{"keys": sorted(members), "images": count} for members, count in ordered])
        totals = json.dumps(
            [
                {"key": key, "name": names[key], "images": sum(n for m, n in ordered if key in m)}
                for key in keys
            ]
        )
        split = node_json(
            ("components", "labeled-purpose.js"),
            "splitCounts",
            f"splitCounts({totals}, 'teach_some', {per_class}, Infinity, null, {body}, {keep})",
        )
        plan = plan_sets(sets, per_class, names, keep)
        assert split["taught"] == sum(plan.values())
        for row in split["rows"]:
            expected = sum(count for members, count in plan.items() if row["key"] in members)
            available = sum(count for members, count in ordered if row["key"] in members)
            assert row["taught"] == expected and expected >= examples_of(available, per_class, keep)
            assert row["lowered"] == (examples_of(available, per_class, keep) < min(per_class, available))


@needs_node
def test_teaching_from_a_few_with_more_examples_than_images_keeps_nothing_and_the_dialog_says_so():
    shown = dom_run(
        ("components", "labeled-purpose.js"),
        """
        const chooser = mod.createPurposeChooser({ onChange() {} });
        chooser.paint([{ key: "id:c001", name: "a", images: 8 }, { key: "id:c002", name: "b", images: 8 }]);
        return [mod.splitCounts([{ key: "id:c001", name: "a", images: 8 }], "teach_some", 10).reference,
          chooser.element.querySelector(".purpose-note").textContent];
        """,
    )
    assert shown[0] == 0 and shown[1] == "ui.labeled.purpose.keep_none"


@needs_node
def test_each_purpose_radio_is_named_by_its_title_and_not_by_its_value():
    shown = dom_run(
        ("components", "labeled-purpose.js"),
        """
        const chooser = mod.createPurposeChooser({ onChange() {} });
        const title = (radio) => radio.closest("label").querySelector(".purpose-title").textContent;
        return chooser.element.querySelectorAll("input[type=radio]")
          .map((radio) => [radio.getAttribute("value"), radio.getAttribute("aria-label"), title(radio)]);
        """,
    )
    assert [value for value, _, _ in shown] == ["teach_some", "measure_all", "teach_all"]
    assert all(label and label == title and label != value for value, label, title in shown)


@needs_node
def test_a_number_of_one_example_does_not_advise_lowering_it():
    expression = "[1, 2].map((n) => purposeNote('teach_some', true, n))"
    shown = node_json(("components", "labeled-purpose.js"), "purposeNote", expression)
    assert shown == ["ui.labeled.purpose.keep_none_one", "ui.labeled.purpose.keep_none"]
    assert node_json(
        ("components", "labeled-purpose.js"), "purposeNote", "purposeNote('teach_some', false, 1)"
    ) == ("ui.labeled.purpose.hidden_note")


@needs_node
def test_the_images_an_export_kept_to_measure_never_teach_whatever_the_purpose():
    crack = "{key: 'id:c001', name: 'Crack', images: 6, kept: 2}"
    totals = f"[{crack}, {{key: 'id:c002', name: 'Free', images: 3}}]"
    expression = f"[splitCounts({totals}, 'teach_all', 10), splitCounts({totals}, 'teach_some', 3)]"
    everything, some = node_json(("components", "labeled-purpose.js"), "splitCounts", expression)
    assert (everything["taught"], everything["reference"]) == (7, 2)
    assert [(row["taught"], row["reference"]) for row in some["rows"]] == [(3, 3), (3, 0)]


@needs_node
def test_the_preview_keeps_the_margin_of_the_apply_and_names_the_classes_still_short():
    cases = [(images, per_class) for images in range(1, 70, 3) for per_class in (1, 3, 5, 10, 20, 50)]
    expression = f"{json.dumps(cases)}.map(([n, p]) => examplesOf(n, p, {KEEP_TO_MEASURE}))"
    shown = node_json(("components", "labeled-purpose.js"), "examplesOf", expression)
    assert shown == [examples_of(images, per_class, KEEP_TO_MEASURE) for images, per_class in cases]
    totals = "[{key: 'a', name: 'Rose', images: 20}, {key: 'b', name: 'Tulip', images: 14}]"
    split, note, none, margin = node_json(
        ("components", "labeled-purpose.js"),
        "splitCounts, shortNote",
        f"[splitCounts({totals}, 'teach_some', 10, Infinity, null, null, {KEEP_TO_MEASURE}),"
        f" shortNote([{{name: 'Tulip', reference: 4}}], 'teach_some', {KEEP_TO_MEASURE}),"
        f" shortNote([{{name: 'Tulip', reference: 4}}], 'teach_all', {KEEP_TO_MEASURE}),"
        f" shortNote([{{name: 'Tulip', reference: 11}}], 'teach_some', {KEEP_TO_MEASURE})]",
    )
    rows = [(row["taught"], row["reference"], row["lowered"]) for row in split["rows"]]
    assert rows == [(7, 13, True), (10, 4, False)]
    assert note == "ui.labeled.purpose.short" and none == ""
    assert margin == "ui.labeled.purpose.short_margin"
    constants = node_json(
        ("components", "labeled-purpose.js"),
        "MEASURE_FLOOR, KEEP_TO_MEASURE",
        "[MEASURE_FLOOR, KEEP_TO_MEASURE]",
    )
    assert constants == [MEASURE_FLOOR, KEEP_TO_MEASURE]


@needs_node
def test_an_import_that_already_keeps_images_to_measure_teaches_from_all_by_default_and_says_so():
    shown = dom_run(
        ("components", "labeled-purpose.js"),
        """
        const checked = (chooser) =>
          chooser.element.querySelector("input:checked")?.getAttribute("value") ?? null;
        const make = () => mod.createPurposeChooser({ onChange() {} });
        const kept = [{ key: "id:c1", name: "a", images: 8, kept: 3 }];
        const plain = [{ key: "id:c1", name: "a", images: 8, kept: 0 }];
        const first = make();
        first.paint(kept);
        const second = make();
        second.paint(plain);
        const third = make();
        third.element.querySelector("#labeled-purpose-teach_some").dispatchEvent(new Event("change"));
        third.paint(kept);
        const note = first.element.querySelector(".purpose-note").textContent;
        return [checked(first), note, checked(second), checked(third)];
        """,
    )
    assert shown == [
        "teach_all",
        "ui.labeled.purpose.teach_all.warning_kept",
        "teach_some",
        "teach_some",
    ]


@needs_node
def test_a_number_that_keeps_nothing_says_so_once_without_the_margin_or_short_notes():
    shown = dom_run(
        ("components", "labeled-purpose.js"),
        f"""
        const chooser = mod.createPurposeChooser({{ onChange() {{}}, keep: {KEEP_TO_MEASURE} }});
        const names = ["a", "b", "c", "d"];
        const totals = names.map((name) => ({{ key: name, name, images: 2 }}));
        chooser.paint(totals, 8, null, names.map((name) => ({{ keys: [name], images: 2 }})));
        const visible = (selector) => !chooser.element.querySelector(selector).hidden;
        return [chooser.element.querySelector(".purpose-note").textContent,
          visible(".purpose-margin"), visible(".purpose-short"),
          chooser.element.querySelector(".purpose-total").textContent];
        """,
    )
    assert shown[:3] == ["ui.labeled.purpose.keep_none", False, False]
