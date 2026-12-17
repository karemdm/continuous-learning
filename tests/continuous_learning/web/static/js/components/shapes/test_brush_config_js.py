import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "brush-config.js")
STORE_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "store.js").as_uri())
PIXELS_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "shapes", "mask-pixels.js").as_uri())


@needs_node
def test_the_timings_and_distances_are_positive_numbers_and_the_reduced_scale_is_a_share():
    script = """
    return {
      pen: Number.isFinite(mod.PEN_MS) && mod.PEN_MS > 0,
      offset: Number.isFinite(mod.OFFSET_PX) && mod.OFFSET_PX > 0,
      scale: mod.REDUCED_SCALE > 0 && mod.REDUCED_SCALE < 1,
    };
    """
    assert dom_run(MODULE, script) == {"pen": True, "offset": True, "scale": True}


@needs_node
def test_every_preset_of_the_pixels_has_a_tooltip_key_and_the_setting_keys_differ():
    script = f"""
    const {{ PRESETS }} = await import({PIXELS_URL});
    const keys = [mod.SIZE_KEY, mod.SMOOTH_KEY, mod.FINGER_KEY];
    return {{
      same: Object.keys(mod.PRESET_TEXTS).sort().join() === Object.keys(PRESETS).sort().join(),
      texts: Object.values(mod.PRESET_TEXTS).every((key) => key.startsWith("ui.brush.preset.")),
      distinct: new Set(keys).size === keys.length && keys.every((key) => typeof key === "string" && key),
    }};
    """
    assert dom_run(MODULE, script) == {"same": True, "texts": True, "distinct": True}


@needs_node
def test_a_setting_that_is_not_set_gives_the_fallback_and_a_stored_one_is_rounded():
    script = f"""
    const {{ writeSetting }} = await import({STORE_URL});
    const fresh = mod.readNumber("never_set", 24, 1, 300);
    writeSetting("brush_probe", "41.6");
    return [fresh, mod.readNumber("brush_probe", 24, 1, 300)];
    """
    assert dom_run(MODULE, script) == [24, 42]


@needs_node
def test_a_stored_number_is_kept_between_the_limits():
    script = f"""
    const {{ writeSetting }} = await import({STORE_URL});
    writeSetting("probe_high", "9999");
    writeSetting("probe_low", "-40");
    return [mod.readNumber("probe_high", 24, 1, 300), mod.readNumber("probe_low", 24, 1, 300)];
    """
    assert dom_run(MODULE, script) == [300, 1]


@needs_node
def test_a_stored_text_that_is_not_a_number_gives_the_fallback():
    script = f"""
    const {{ writeSetting }} = await import({STORE_URL});
    writeSetting("probe_text", "large");
    return [mod.readNumber("probe_text", 7, 0, 10), mod.readNumber("never_set_either", 3, 0, 10)];
    """
    assert dom_run(MODULE, script) == [7, 3]
