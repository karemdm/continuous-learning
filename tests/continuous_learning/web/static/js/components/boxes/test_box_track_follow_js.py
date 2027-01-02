# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "boxes", "box-track-follow.js")


@needs_node
def test_the_progress_and_the_report_of_a_follow_say_what_it_did():
    shown = dom_run(
        MODULE,
        """
        return [mod.followProgress(null), mod.followProgress({ done: 10, total: 90, unit: "bytes" }), mod.followProgress({ done: 3, total: 20, unit: "items" }),
          mod.followReport({ written: 4, skipped: 0, failed: 0, lost: false }), mod.followReport({ written: 2, skipped: 1, failed: 1, lost: true }),
          mod.followReport({ frames: 20, written: 20, skipped: 0, failed: 0, lost: false }), mod.followReport({ frames: 20, written: 7, skipped: 0, failed: 0, lost: true })];
        """,
    )
    assert shown[:3] == [
        "ui.boxes.track.follow_waiting",
        "ui.boxes.track.follow_download",
        "ui.boxes.track.follow_progress",
    ]
    assert shown[3] == "ui.boxes.track.followed"
    assert (
        shown[4]
        == "ui.boxes.track.followed ui.boxes.track.follow_lost ui.boxes.track.skipped ui.boxes.track.failed"
    )
    # says it stopped at the most frames
    assert shown[5] == "ui.boxes.track.followed ui.boxes.track.follow_limit"
    assert shown[6] == "ui.boxes.track.followed ui.boxes.track.follow_lost"  # lost first: not the limit


@needs_node
def test_a_follow_asks_to_download_the_weights_then_shows_its_progress_and_can_be_cancelled():
    shown = dom_run(
        MODULE,
        """
        const path = "/api/projects/p/types/segmentation/videos/v/tracks/2/propagate";
        let reads = 0;
        mockApi({
          [`POST ${path}`]: ({ body }) => body.consent ? { id: "j", state: "running", progress: { done: 1, total: 5, unit: "items" } }
            : { status: 409, json: { code: "weights_consent_required", params: { component: "sam21", variant: "tiny" } } },
          "GET /api/jobs/j": () => { reads += 1; return { id: "j", state: "cancelled", progress: { done: 2, total: 5, unit: "items" }, result: null }; },
          "POST /api/jobs/j/cancel": { ok: true },
        });
        const region = document.createElement("div");
        region.id = "toasts";
        document.body.append(region);
        const lines = [];
        const asked = [];
        const busy = [];
        let cancel = null;
        const s = {
          project: { id: "p", type: "segmentation" },
          queue: { current: () => ({ id: "f1", video: { id: "v", frame: 0 } }) },
          session: { flush: async () => undefined },
          follow: { consent: async (error, accept) => { asked.push(accept); return error.code === "weights_consent_required"; } },
          tracks: { busy: (on) => busy.push(on), progress: (text, onCancel) => { lines.push(text); cancel = onCancel ?? cancel; } },
        };
        await mod.followTrack(s, 2, "backward");
        cancel();
        await tick();
        const posts = calls.filter((call) => call.method === "POST").map((call) => [call.url, call.body?.consent ?? null, call.body?.direction ?? null]);
        return { posts, asked, reads, lines, busy, toasts: [...document.querySelectorAll(".toast-message")].map((node) => node.textContent) };
        """,
    )
    assert shown["posts"][:2] == [
        ["/api/projects/p/types/segmentation/videos/v/tracks/2/propagate", False, "backward"],
        [
            "/api/projects/p/types/segmentation/videos/v/tracks/2/propagate",
            True,
            "backward",
        ],  # after the person agreed
    ]
    assert shown["posts"][2][0] == "/api/jobs/j/cancel"
    assert shown["asked"] == ["ui.sam.consent_follow"]  # the button says follow, not segment
    assert shown["reads"] == 1
    assert shown["lines"] == ["ui.boxes.track.follow_progress", None]  # the progress, then the line goes
    assert shown["busy"] == [True, False]
    assert any("ui.boxes.track.follow_cancelled" in text for text in shown["toasts"])
