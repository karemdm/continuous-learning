import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("shell", "format.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

SETUP = (
    "const i18n = await import("
    + I18N_URL
    + """);
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({}) });
"""
)


@needs_node
def test_a_report_names_the_folder_and_not_its_whole_path():
    names = dom_run(
        MODULE,
        r"""
        return [
          mod.folderName("C:\\Users\\you\\MT_Crack"), mod.folderName("/home/you/MT_Crack/"),
          mod.folderName("/"), mod.folderName(null),
        ];
        """,
    )
    assert names == ["MT_Crack", "MT_Crack", "/", ""]


@needs_node
def test_the_zoom_follows_the_language_of_the_interface():
    # the zoom used the language of the browser: 2,5× in the English interface of a Portuguese browser
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await i18n.setLanguage("en", false);
        const en = [mod.formatZoom(2.5), mod.formatDecimal(1.5, 2)];
        await i18n.setLanguage("pt", false);
        return { en, pt: [mod.formatZoom(2.5), mod.formatDecimal(1.5, 2)] };
        """,
    )
    assert shown == {"en": ["2.5×", "1.50"], "pt": ["2,5×", "1,50"]}


@needs_node
def test_a_list_joins_its_names_with_and_or_or_as_the_language_writes_it():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await i18n.setLanguage("en", false);
        const en = [mod.formatList(["A", "B", "C"], "disjunction"), mod.formatList(["A", "B"])];
        await i18n.setLanguage("pt", false);
        return { en, pt: mod.formatList(["A", "B", "C"], "disjunction") };
        """,
    )
    assert shown == {"en": ["A, B, or C", "A and B"], "pt": "A, B ou C"}


@needs_node
def test_numbers_and_durations_are_written_in_the_language_of_the_interface():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await i18n.setLanguage("en", false);
        const en = [mod.formatNumber(5000), mod.formatDuration(40), mod.formatDuration(180),
          mod.formatPercent(0.3)];
        await i18n.setLanguage("pt", false);
        return { en, pt: [mod.formatNumber(5000)] };
        """,
    )
    assert shown["en"][0] == "5,000" and shown["en"][3] == "30%"
    assert shown["pt"] == ["5.000"]


@needs_node
def test_a_date_that_cannot_be_read_stays_as_it_was_and_a_name_of_a_format_is_the_one_people_know():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await i18n.setLanguage("en", false);
        return {
          raw: [mod.formatDate("soon"), mod.formatDay("soon")],
          day: mod.formatDay("2026-11-28T12:00:00Z"),
          formats: ["voc", "labelme", "masks", "coco", null].map(mod.sourceFormatName),
        };
        """,
    )
    assert shown["raw"] == ["soon", "soon"] and "2026" in shown["day"]
    assert shown["formats"] == ["Pascal VOC", "LabelMe", "PNG", "COCO", ""]


@needs_node
def test_a_time_of_day_and_a_percentage_with_a_tenth_follow_the_language_of_the_interface():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const moment = new Date(2026, 10, 28, 15, 4, 5);
        await i18n.setLanguage("en", false);
        const en = [mod.formatTime(moment), mod.formatPercent(0.995, 1), mod.formatPercent(0.995)];
        await i18n.setLanguage("pt", false);
        return { en, pt: [mod.formatTime(moment), mod.formatPercent(0.995, 1)] };
        """,
    )
    assert shown["en"][0].startswith("3:04:05") and shown["en"][1:] == ["99.5%", "100%"]
    assert shown["pt"][0] == "15:04:05" and shown["pt"][1].startswith("99,5")


@needs_node
def test_the_size_of_a_box_is_written_in_whole_pixels_for_the_language():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const texts = { "ui.boxes.size": "{width} x {height} px" };
        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => texts });
        await i18n.setLanguage("en", false);
        return [mod.boxPixels([0.1, 0.2, 0.5, 0.25], { width: 9000, height: 6000 }),
          mod.boxSizeText([0, 0, 0.1234, 0.5], { width: 1000, height: 801 })];
        """,
    )
    assert shown == [{"width": "4,500", "height": "1,500"}, "123 x 401 px"]


@needs_node
def test_a_date_follows_the_language_when_it_changes_back_and_forth_after_the_formatter_was_kept():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const when = "2026-11-28T12:00:00Z";
        const write = async (code) => { await i18n.setLanguage(code, false); return mod.formatDay(when); };
        const first = await write("en");
        const other = await write("pt");
        return { first, other, again: await write("en"), kept: mod.formatDay(when) };
        """,
    )
    assert shown["first"] == shown["again"] == shown["kept"]
    assert shown["other"] != shown["first"]


@needs_node
def test_a_frame_of_a_video_says_its_number_and_its_time_as_a_clock():
    shown = dom_run(
        MODULE,
        """
        return [mod.formatClock(7.9), mod.formatClock(750), mod.formatClock(3725), mod.formatClock(-1),
          mod.videoFrameText({ id: "v", frame: 250, time: 10 }), mod.videoFrameText(null)];
        """,
    )
    assert shown == ["0:07", "12:30", "1:02:05", "0:00", "ui.data.video.frame", ""]


@needs_node
def test_a_model_score_is_cut_to_two_decimals_and_never_reads_one_below_one():
    # a score of 0.998 read "1.00" beside Uncertain: sure and unsure at once
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await i18n.setLanguage("en", false);
        const en = [0.998, 0.826, 0.29, 1, 0].map((score) => mod.formatScore(score));
        await i18n.setLanguage("pt", false);
        return { en, pt: mod.formatScore(0.998) };
        """,
    )
    assert shown == {"en": ["0.99", "0.82", "0.29", "1.00", "0.00"], "pt": "0,99"}
