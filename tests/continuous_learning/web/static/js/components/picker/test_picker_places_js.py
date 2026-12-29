# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "picker", "picker-places.js")


@needs_node
def test_recent_folders_are_kept_per_kind_of_pick_last_first_without_repeats():
    shown = dom_run(
        MODULE,
        """
        const exportPick = { mode: "folder", create: true };
        const importPick = { mode: "folder", create: false };
        const csvPick = { mode: "csv" };
        for (const folder of ["/a", "/b", "/a", "/c", "/d", "/e", "/f"]) {
          mod.keepRecent(exportPick, folder);
        }
        mod.keepRecent(csvPick, "/labels");
        localStorage.setItem("cl.picker_recent:zip", "not json");
        return { keys: [exportPick, importPick, csvPick].map((s) => mod.recentKey(s)), export: mod.readRecent(exportPick), import: mod.readRecent(importPick), csv: mod.readRecent(csvPick), broken: mod.readRecent({ mode: "zip" }) };
        """,
    )
    assert shown["keys"] == ["picker_recent:export", "picker_recent:import", "picker_recent:csv"]
    assert shown["export"] == ["/f", "/e", "/d", "/c", "/a"]
    assert shown["import"] == [] and shown["csv"] == ["/labels"] and shown["broken"] == []


@needs_node
def test_the_folder_of_a_file_keeps_the_root_whole():
    shown = dom_run(
        MODULE,
        """
        return ["/data/a.csv", "/a.csv", "C:\\\\a.csv", "C:\\\\x\\\\a.csv", "a.csv"].map((path) => mod.folderOf(path));
        """,
    )
    assert shown == ["/data", "/", "C:\\", "C:\\x", ""]


@needs_node
def test_places_drives_and_recent_folders_are_three_sections_and_the_folder_shown_is_marked():
    shown = dom_run(
        MODULE,
        """
        const went = [];
        localStorage.setItem("cl.picker_recent:import", JSON.stringify(["/data/photos"]));
        const s = { mode: "folder", create: false, data: { path: "/home/me" }, places: document.createElement("nav"), go: (path) => went.push(path) };
        mod.showPlaces(s, [{ key: "home", name: "me", path: "/home/me" }, { key: "pictures", name: "Imagens", path: "/home/me/Imagens" }, { key: "volume", name: "USB", path: "/media/me/USB" }, { key: "data", name: "data", path: "/data" }]);
        const sections = [...s.places.querySelectorAll(".path-places-section")].map((section) => [section.querySelector("h3").textContent, [...section.querySelectorAll(".path-place")].map((b) => b.textContent)]);
        const current = [...s.places.querySelectorAll(".path-place[aria-current]")].map((b) => b.title);
        s.places.querySelectorAll(".path-place")[2].click();
        return { sections, current, went };
        """,
    )
    assert shown["sections"] == [
        ["ui.browse.places", ["ui.browse.place.home", "ui.browse.place.pictures", "data"]],
        ["ui.browse.drives", ["USB"]],
        ["ui.browse.recent", ["photos"]],
    ]
    assert shown["current"] == ["/home/me"] and shown["went"] == ["/data"]


@needs_node
def test_the_places_are_asked_once_and_a_failure_is_asked_again():
    shown = dom_run(
        MODULE,
        """
        let calls = 0;
        globalThis.fetch = async () => {
          calls += 1;
          if (calls === 1) {
            return { ok: false, status: 500, json: async () => ({ code: "x", params: {} }), headers: new Headers() };
          }
          return { ok: true, status: 200, json: async () => ({ places: [{ key: "home", name: "me", path: "/home/me" }] }), headers: new Headers() };
        };
        const failed = await mod.quickPlaces();
        const first = await mod.quickPlaces();
        const again = await mod.quickPlaces();
        return { failed, first: first.length, again: again.length, calls };
        """,
    )
    assert shown == {"failed": [], "first": 1, "again": 1, "calls": 2}
