from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_label_flags_the_image_on_screen_with_a_badge_the_info_tab_and_shift_m():
    # issue #1316 part 3: the badge beside the name, the flag row and the Checked row of the Info tab, the key
    flags = read_static("js", "components", "label-flags.js")
    assert 'createFlagRow({ id: "flag-note-label", describe: flagState' in flags
    assert "applyFlagChange(images, change)" in flags and '"ui.flags.flagged_at_note"' in flags
    assert 'keyMatch("label.flag"' in flags and 's.tabs.show("info")' in flags
    info = read_static("js", "components", "label-info.js")
    assert "s.flag?.show(image);" in info
    assert '"ui.flags.info_checked", formatDate(facts.image.checked_at)' in info
    for module, badge in (
        (("label", "label-init.js"), 'labelFlagSection(s, q(s, "#label-flag-badge"))'),
        (("boxes", "box-build.js"), 'labelFlagSection(s, s.q("#label-flag-badge"))'),
    ):
        built = read_static("js", "components", *module)
        assert badge in built and "flag: s.flag });" in built
    wire = read_static("js", "components", "label", "label-wire.js")
    assert wire.index("flagKey(s),") < wire.index("match: isLetter")  # Shift + M before the class search
    assert "flagKey(s)," in read_static("js", "components", "boxes", "box-shortcuts.js")
    assert "image.checked_at = null;" in read_static("js", "components", "label", "label-answer.js")
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="label-flag-badge" role="img" hidden' in page
    css = read_static("css", "flags.css")
    assert ".label-flag-badge {" in css
    phone = (
        "dialog:has(.flag-note) .dialog-foot .btn, .lightbox-flag .btn, .flag-note { min-block-size: 44px; }"
    )
    assert phone in css
