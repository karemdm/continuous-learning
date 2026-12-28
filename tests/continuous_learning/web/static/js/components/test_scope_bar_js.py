from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_scope_of_the_grid_is_a_task_and_a_job_and_never_a_job_alone():
    expression = (
        "[scopeQuery(WHOLE), scopeQuery({task: 2, job: null}), scopeQuery({task: 2, job: 3}),"
        " scopeQuery({task: null, job: 3})]"
    )
    result = node_json(("components", "scope-bar.js"), "scopeQuery, WHOLE", expression)
    assert result == [{}, {"task": "2"}, {"task": "2", "job": "3"}, {}]


@needs_node
def test_new_tasks_read_the_jobs_of_the_task_in_view_again():
    shown = dom_run(
        ("components", "scope-bar.js"),
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          return { ok: true, status: 200, headers: new Headers(),
            json: async () => ({ jobs: [{ n: 1, first: 1, last: 196 }] }) };
        };
        let jobsRead = 0;
        const bar = mod.createScopeBar({ projectId: "p", type: "classification", onChange: () => {},
          onJobs: () => { jobsRead += 1; } });
        const tasks = [{ id: 1, name: "Task 1", images: 200 }];
        bar.setTasks(tasks);
        await bar.set({ task: 1, job: 1 });
        bar.setTasks([{ id: 1, name: "Task 1", images: 196 }]);
        for (let i = 0; i < 4; i++) { await tick(); }
        return { asked: asked.length, jobsRead, job: bar.element.querySelector("#scope-job").value };
        """,
    )
    assert shown["asked"] == 2 and shown["jobsRead"] == 2  # once to show the task, once after the change
    assert shown["job"] == "1"


@needs_node
def test_tasks_read_again_with_the_same_images_and_jobs_do_not_read_the_jobs_again():
    shown = dom_run(
        ("components", "scope-bar.js"),
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          return { ok: true, status: 200, headers: new Headers(),
            json: async () => ({ jobs: [{ n: 1, first: 1, last: 10 }, { n: 2, first: 11, last: 20 }] }) };
        };
        const bar = mod.createScopeBar({ projectId: "p", type: "classification", onChange: () => {} });
        const tasks = () => [{ id: 1, name: "Task 1", images: 20, jobs: 2 },
          { id: 2, name: "Task 2", images: 5, jobs: 1 }];
        await bar.set({ task: 1, job: null });  // read before the tasks are known
        bar.setTasks(tasks());
        bar.setTasks(tasks());  // the same tasks again (the page reads them twice while it opens)
        await tick();
        const same = asked.length;
        const moved = tasks();
        moved[0].images = 19;  // an image left the task: the ranges changed
        bar.setTasks(moved);
        await tick();
        return { same, after: asked.length };
        """,
    )
    assert shown == {"same": 1, "after": 2}


@needs_node
def test_a_project_with_one_task_has_no_task_select_and_lists_its_jobs_at_once():
    shown = dom_run(
        ("components", "scope-bar.js"),
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          return { ok: true, status: 200, headers: new Headers(),
            json: async () => ({ jobs: [{ n: 1, first: 1, last: 10 }, { n: 2, first: 11, last: 20 }] }) };
        };
        const scopes = [];
        const bar = mod.createScopeBar({ projectId: "p", type: "classification",
          onChange: (s) => scopes.push(s) });
        bar.setTasks([{ id: 7, name: "Task 1", images: 20 }]);
        for (let i = 0; i < 4; i++) { await tick(); }
        const fields = bar.element.querySelectorAll(".scope-field");
        const hidden = [fields[0].hidden, fields[1].hidden];
        const job = bar.element.querySelector("#scope-job");
        job.value = "2";
        job.dispatchEvent(new Event("change"));
        job.value = "";
        job.dispatchEvent(new Event("change"));
        bar.setTasks([{ id: 7, name: "Task 1", images: 20 }, { id: 8, name: "Task 2", images: 5 }]);
        return { asked, hidden, scopes, twoTasks: [fields[0].hidden, fields[1].hidden] };
        """,
    )
    assert shown["asked"] == ["/api/projects/p/tasks/7/jobs?type=classification"]
    assert shown["hidden"] == [True, False]
    assert shown["scopes"] == [{"task": 7, "job": 2}, {"task": None, "job": None}]
    assert shown["twoTasks"] == [False, True]


@needs_node
def test_a_task_of_a_single_job_has_no_job_select():
    shown = dom_run(
        ("components", "scope-bar.js"),
        """
        globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => ({ jobs: [{ n: 1, first: 1, last: 200 }] }) });
        const bar = mod.createScopeBar({ projectId: "p", type: "classification", onChange: () => {} });
        bar.setTasks([{ id: 1, name: "Task 1", images: 200 }]);
        for (let i = 0; i < 4; i++) { await tick(); }
        return [...bar.element.querySelectorAll(".scope-field")].map((field) => field.hidden);
        """,
    )
    assert shown == [True, True]  # "All jobs" and "Job 1" would show the same images
