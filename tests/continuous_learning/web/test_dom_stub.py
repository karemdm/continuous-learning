from tests.continuous_learning.web.dom_stub import dom_run, template_script


def test_the_fake_clock_runs_timers_in_order_only_when_it_is_advanced_and_keeps_cleared_ones_quiet():
    seen = dom_run(
        ("shell", "debounce.js"),
        """
        const clock = fakeClock();
        const ran = [];
        setTimeout(() => ran.push("late"), 300);
        setTimeout(() => { ran.push("first"); setTimeout(() => ran.push("inside"), 50); }, 100);
        clearTimeout(setTimeout(() => ran.push("cleared"), 10));
        const before = [ran.length, clock.pending()];
        await clock.advance(120);
        const halfway = [...ran];
        await clock.advance(200);
        return { before, halfway, ran, pending: clock.pending() };
        """,
    )
    assert seen == {"before": [0, 2], "halfway": ["first"], "ran": ["first", "inside", "late"], "pending": 0}


def test_a_template_becomes_elements_with_its_ids_attributes_and_nesting():
    shown = dom_run(
        ("shell", "debounce.js"),
        template_script("view-projects")
        + """
        const root = fromTemplate();
        const head = root.querySelector("#projects-buttons");
        return [head.hidden, head.querySelector("#new-project").localName,
          root.querySelectorAll("th[data-sort]").length, root.querySelector("#project-rows").localName];
        """,
    )
    assert shown == [True, "button", 6, "tbody"]
