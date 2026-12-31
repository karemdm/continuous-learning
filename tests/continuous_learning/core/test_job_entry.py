import logging

from continuous_learning.core import job_entry
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import (
    Entry,
    JobContext,
    clean_up,
    eta_seconds,
    lane_queue,
    record_end,
    record_step,
)
from continuous_learning.core.restart import Resume


def running(job_id="j0001", started_at=1000.0):
    job = Job(job_id, "demo", "light", None, "running", "2026-01-01T00:00:00+00:00", {})
    return Entry(job, started_at=started_at)


def report(entry, done, total, phase, now):
    """Report progress as the scheduler does: the step first, then the record."""
    record_step(entry, (phase, "items", total), done, now)
    entry.job.phase, entry.job.done, entry.job.total, entry.job.unit = phase, done, total, "items"


def broken():
    raise RuntimeError("cleanup broke")


class Reporter:
    def __init__(self):
        self.reports = []
        self.cancel = False
        self.heavy = False

    def report_progress(self, entry, done, total, unit="items", phase=None, kept=0):
        self.reports.append((entry.job.id, done, total, unit, phase, kept))

    def report_params(self, entry, params):
        entry.job.params.update(params)

    def poll_cancel(self, entry):
        return self.cancel

    def device_busy(self):
        return self.heavy


def test_the_context_passes_progress_and_cancel_to_the_scheduler():
    reporter, entry = Reporter(), running()
    context = JobContext(reporter, entry)
    context.progress(3, 10, "bytes", "download", kept=2)
    assert context.job_id == "j0001" and reporter.reports == [("j0001", 3, 10, "bytes", "download", 2)]
    assert not context.cancelled()
    reporter.cancel = True
    assert context.cancelled()
    assert not context.device_busy()
    reporter.heavy = True
    assert context.device_busy()


def test_the_context_adds_what_the_interface_tells_of_the_job_to_its_params():
    entry = running()
    JobContext(Reporter(), entry).describe(kept_epochs=37, run_epochs=60)
    assert entry.job.params["kept_epochs"] == 37 and entry.job.params["run_epochs"] == 60


def test_only_a_stop_by_the_app_of_a_job_that_can_be_made_again_resumes_later():
    entry = running()
    context = JobContext(Reporter(), entry)
    entry.app_stop = True
    assert not context.resumes_later()
    entry.resume = Resume("demo", {})
    assert context.resumes_later()
    entry.app_stop = False
    assert not context.resumes_later()


def test_a_job_that_can_be_made_again_keeps_its_files_when_a_person_cancels_it_too():
    entry = running()
    context = JobContext(Reporter(), entry)
    entry.cancel_requested = True
    assert not context.keeps_files()
    entry.resume = Resume("demo", {})
    assert context.keeps_files() and not context.resumes_later()
    entry.cancel_requested = False
    assert not context.keeps_files()


def test_no_eta_before_5_seconds_and_5_percent_or_for_a_job_that_does_not_run():
    entry = running()
    report(entry, 50, 100, None, 1000.0)
    assert eta_seconds(entry, 1004.0) is None
    assert eta_seconds(entry, 1010.0) == 10
    entry.job.state = "queued"
    assert eta_seconds(entry, 1010.0) is None


def test_the_eta_of_a_job_that_resumed_leaves_out_the_images_its_earlier_attempt_finished():
    entry = running()
    record_step(entry, ("predict", "items", 100), 60, 1010.0, kept=50)
    entry.job.phase, entry.job.done, entry.job.total = "predict", 60, 100
    assert eta_seconds(entry, 1010.0) == 40  # 10 images in 10 s: not 60 in 10 s


def test_the_eta_counts_from_the_last_kept_image_when_a_worker_passes_them_one_by_one():
    entry = running()
    for done in range(1, 51):  # the 50 kept images, read as done in no time
        record_step(entry, ("predict", "items", 100), done, 1000.0, kept=50)
    record_step(entry, ("predict", "items", 100), 60, 1010.0, kept=50)
    entry.job.phase, entry.job.done, entry.job.total = "predict", 60, 100
    assert eta_seconds(entry, 1010.0) == 40  # 10 new images in 10 s: not 59 in 10 s


def test_the_eta_counts_from_the_start_of_the_current_phase():
    entry = running()
    report(entry, 100, 100, "patches", 1100.0)
    report(entry, 0, 100, "predict", 1100.0)
    report(entry, 10, 100, "predict", 1110.0)
    assert eta_seconds(entry, 1110.0) == 90  # 10 s for 10 units: not 110 s for 10
    report(entry, 0, 100, "predict", 1110.0)  # the same name starts again at 0
    report(entry, 50, 100, "predict", 1112.0)
    assert eta_seconds(entry, 1112.0) is None  # not 5 s into the phase yet


def test_the_eta_stays_steady_when_two_phases_alternate_on_every_image():
    entry, now = running(), 1000.0
    report(entry, 0, 0, None, now)
    for image in range(1, 21):  # masks then matching for each of 20 of 100 images, 1 s each
        now += 0.5
        report(entry, image, 100, "masks", now)
        now += 0.5
        report(entry, image, 100, "matching", now)
    assert eta_seconds(entry, now) == 80  # 20 images in 20 s, 80 left: not None at every swap


def test_the_eta_of_a_training_counts_its_validations_too():
    entry, now = running(), 1000.0
    report(entry, 0, 0, None, now)
    report(entry, 0, 40, "train", now)  # 4 epochs of 10 batches
    for epoch in range(1, 3):
        now += 8.0
        report(entry, epoch * 10, 40, "train", now)
        now += 2.0
        report(entry, 5, 5, "validate", now)
    report(entry, 20, 40, "train", now)  # back to the training: no new start
    assert eta_seconds(entry, now) == 20  # 20 batches with their validations in 20 s


def test_the_lane_queue_puts_the_first_jobs_ahead_and_keeps_the_submission_order():
    entries = [running(f"j000{number}") for number in range(1, 5)]
    for entry in entries:
        entry.job.state = "queued"
    entries[2].first = True
    entries[3].job.lane = "cpu"
    entries[0].job.state = "done"
    assert [entry.job.id for entry in lane_queue(entries, "light")] == ["j0003", "j0002"]
    assert [entry.job.id for entry in lane_queue(entries, "cpu")] == ["j0004"]


def test_the_end_of_a_job_says_failed_cancelled_or_done():
    failed = running()
    failed.job.phase = "train"
    record_end(failed, None, "disk_full", {"path": "x"})
    assert (failed.job.state, failed.job.error_code, failed.job.phase) == ("failed", "disk_full", "train")
    cancelled = running()
    cancelled.cancel_seen = True
    record_end(cancelled, {"stopped_at": 3}, None, {})
    assert cancelled.job.state == "cancelled" and cancelled.job.result == {"stopped_at": 3}
    done = running()
    done.job.phase = "write"
    record_end(done, {}, None, {})
    assert done.job.state == "done" and done.job.phase is None and done.job.finished


def test_a_job_that_fails_with_an_error_that_allows_it_stays_resumable():
    waiting = running()
    waiting.resume = Resume("demo", {})
    record_end(waiting, None, "video_missing", {"name": "walk.mp4"}, resumable=True)
    assert (waiting.job.state, waiting.job.resumable) == ("failed", True)
    plain = running()
    plain.resume = Resume("demo", {})
    record_end(plain, None, "disk_full", {})
    assert plain.job.resumable is False
    once = running()  # nothing can make it again
    record_end(once, None, "video_missing", {}, resumable=True)
    assert once.job.resumable is False


def test_a_failing_cleanup_is_logged_and_goes_no_further(caplog):
    with caplog.at_level(logging.ERROR, logger=job_entry.LOGGER.name):
        clean_up(broken)
        clean_up(None)
    assert "cleanup of a job failed" in caplog.text
