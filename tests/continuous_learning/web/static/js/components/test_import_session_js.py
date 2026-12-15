from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


def test_uploads_follow_the_open_task_close_protocol():
    session = read_static("js", "components", "import-session.js")
    assert "batchFields({ taskId, last: index === batches.length - 1" in session
    assert "body: { open: false }" in session  # a cancelled or failed upload closes the task it opened
    upload = read_static("js", "shell", "upload.js")
    assert "value !== null && value !== undefined" in upload


@needs_node
def test_the_batches_of_an_upload_make_the_task_open_append_to_it_and_close_it():
    expression = (
        '[batchFields({taskId: null, last: false, taskName: "A", jobSize: 20}),'
        ' batchFields({taskId: 3, last: false, taskName: "A", jobSize: 20}),'
        ' batchFields({taskId: 3, last: true, taskName: "A", jobSize: 20}),'
        " batchFields({taskId: null, last: true, taskName: null, jobSize: null})]"
    )
    first, middle, last, single = node_json(("components", "import-session.js"), "batchFields", expression)
    assert first == {"task": None, "task_name": "A", "job_size": 20, "open": True}
    assert middle == {"task": 3, "task_name": None, "job_size": None, "open": True}
    assert last == {"task": 3, "task_name": None, "job_size": None, "open": None}  # no `open` closes the task
    assert single == {"task": None, "task_name": None, "job_size": None, "open": None}


@needs_node
def test_the_report_after_a_reload_adds_up_every_batch_of_the_task():
    expression = """(() => {
  const job = (id, added, images) => ({
    id, state: "done", params: {source: "upload"},
    result: {counts: {added, duplicates: 0, refused: 0, ignored: 0, total: added, masks: 0, masks_unsure: 0},
             task: {id: 4, name: "Upload test", images, open: false}},
  });
  const first = job("a", 200, 200), last = job("b", 10, 210);
  const report = reportOfLast(last, [last, first]);
  const alone = reportOfLast(last, [last]);
  return [report.counts.added, report.task.images, report.task.name, report.jobId, alone.counts.added];
})()"""
    result = node_json(("components", "import-session.js"), "reportOfLast", expression)
    assert result == [210, 210, "Upload test", "b", 10]
