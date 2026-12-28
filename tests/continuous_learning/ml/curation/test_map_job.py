import threading
from types import SimpleNamespace

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.queue_file import QUEUE_FILE, read_queue
from continuous_learning.core.restart import Resume
from continuous_learning.data.groups import save_groups
from continuous_learning.ml.curation import map_job
from continuous_learning.ml.curation.clustering import Choice, write_choice
from continuous_learning.ml.curation.map_job import (
    MAP_JOB,
    UMAP_FOLDER,
    cluster_spec,
    run_map,
    scale_to_box,
    submit_map,
    umap_spec,
)
from continuous_learning.ml.curation.map_store import read_map
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore


def world(tmp_path, count=24):
    root = tmp_path / "ws"
    folder = root / "projects" / "p1"
    folder.mkdir(parents=True)
    ids = [f"i{n:02d}" for n in range(count)]
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(count, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    EmbeddingStore(root, "fp1").add(ids, vectors)
    save_groups(folder, "fp1", 0.95, {item: item for item in ids})
    images = SimpleNamespace(
        projects=SimpleNamespace(
            path_of=lambda _: folder, workspace=SimpleNamespace(root=root), get=lambda _: None
        ),
        active=lambda _: dict.fromkeys(ids),
    )
    return images, folder, ids


class Context:
    job_id = "j0001"


def test_before_the_embed_or_with_too_few_images_there_is_no_map(tmp_path):
    images, folder, _ = world(tmp_path, count=5)
    devices = SimpleNamespace(python="python")
    assert run_map(images, devices, "p1", Context()) == {"status": "too_few", "count": 5}
    (folder / "groups.json").unlink()
    assert run_map(images, devices, "p1", Context()) == {"status": "not_embedded"}


def test_a_umap_run_stores_the_coordinates_the_worker_wrote(tmp_path, monkeypatch):
    images, folder, ids = world(tmp_path)

    def fake_worker(python, spec, run_folder, context):
        np.save(
            run_folder / "coords.npy",
            np.tile(np.array([[3.0, -2.0]]), (len(ids), 1)) + np.arange(len(ids))[:, None],
        )
        return SimpleNamespace(cancelled=False)

    monkeypatch.setattr(map_job, "run_worker", fake_worker)
    result = run_map(images, SimpleNamespace(python="python"), "p1", Context())
    assert result["status"] == "done" and result["method"] == "umap" and result["fallback"] is None
    stored = read_map(folder, "fp1")
    assert stored is not None and stored.method == "umap" and stored.ids == ids
    assert np.abs(stored.xy).max() == 1.0 and len(stored.cluster) == len(ids)


def test_when_umap_is_missing_or_fails_the_pca_layout_is_stored_and_the_reason_kept(tmp_path, monkeypatch):
    images, folder, _ = world(tmp_path)

    def failing(python, spec, run_folder, context):
        raise AppError("worker_error", {})

    monkeypatch.setattr(map_job, "run_worker", failing)
    result = run_map(images, SimpleNamespace(python="python"), "p1", Context())
    assert result["method"] == "pca" and result["fallback"] == "worker_error"
    assert read_map(folder, "fp1").method == "pca"


def test_a_cancelled_worker_stores_nothing(tmp_path, monkeypatch):
    images, folder, _ = world(tmp_path)
    monkeypatch.setattr(map_job, "run_worker", lambda *_a: SimpleNamespace(cancelled=True))
    assert run_map(images, SimpleNamespace(python="python"), "p1", Context()) == {"status": "cancelled"}
    assert read_map(folder, "fp1") is None


def test_the_scale_and_the_spec_of_the_projection(tmp_path):
    scaled = scale_to_box(np.array([[10.0, 0.0], [30.0, 5.0]]))
    assert np.abs(scaled).max() == 1.0 and abs(scaled.mean()) < 1e-6
    spec = umap_spec("j1", tmp_path)
    assert spec["op"] == "project" and spec["inputs"]["coords"].endswith("coords.npy")


def test_two_map_requests_asked_at_once_queue_one_job_that_both_follow(tmp_path, idle_queue, at_once):
    images, _, _ = world(tmp_path)
    jobs = at_once(idle_queue, lambda: submit_map(idle_queue, images, None, "p1"))
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [(job.kind, job.lane) for job in idle_queue.list("p1")] == [(MAP_JOB, "light")]
    assert submit_map(idle_queue, images, None, "p1").id == jobs[0].id


def test_a_chosen_k_is_kept_with_the_map(tmp_path, monkeypatch):
    images, folder, _ = world(tmp_path)
    write_choice(folder, Choice("kmeans", 5))
    monkeypatch.setattr(
        map_job, "run_worker", lambda *_a: (_ for _ in ()).throw(AppError("worker_error", {}))
    )
    result = run_map(images, SimpleNamespace(python="python"), "p1", Context())
    assert result["clusters"] == 5 and result["clustering"] == "kmeans:5"
    assert result["clustering_fallback"] is None and read_map(folder, "fp1").clustering == "kmeans:5"


def test_hdbscan_runs_in_the_worker_and_its_noise_joins_a_cluster(tmp_path, monkeypatch):
    images, folder, ids = world(tmp_path)
    write_choice(folder, Choice("hdbscan"))
    specs = []

    def fake_worker(python, spec, run_folder, context):
        specs.append(spec)
        if spec["op"] == "cluster":
            np.save(run_folder / "labels.npy", np.array([0, 1, -1] * (len(ids) // 3)))
            return SimpleNamespace(cancelled=False)
        raise AppError("worker_error", {})

    monkeypatch.setattr(map_job, "run_worker", fake_worker)
    result = run_map(images, SimpleNamespace(python="python"), "p1", Context())
    clustering = next(spec for spec in specs if spec["op"] == "cluster")
    assert clustering["family"] == "curation-cluster" and clustering["params"]["method"] == "hdbscan"
    assert clustering["params"]["min_cluster_size"] == 5
    assert result["clusters"] == 2 and result["clustering"] == "hdbscan"
    assert set(read_map(folder, "fp1").cluster.tolist()) == {0, 1}


def test_without_scikit_learn_ward_falls_back_to_k_means_and_says_why(tmp_path, monkeypatch):
    images, folder, _ = world(tmp_path)
    write_choice(folder, Choice("ward", 3))

    def failing(python, spec, run_folder, context):
        raise AppError("worker_error", {})

    monkeypatch.setattr(map_job, "run_worker", failing)
    result = run_map(images, SimpleNamespace(python="python"), "p1", Context())
    assert result["clustering"] == "auto" and result["clustering_fallback"] == "worker_error"
    assert cluster_spec("j1", tmp_path, Choice("ward", 3), 40)["inputs"]["labels"].endswith("labels.npy")


def test_a_cancelled_cluster_worker_stores_nothing(tmp_path, monkeypatch):
    images, folder, _ = world(tmp_path)
    write_choice(folder, Choice("hdbscan"))
    monkeypatch.setattr(map_job, "run_worker", lambda *_a: SimpleNamespace(cancelled=True))
    assert run_map(images, SimpleNamespace(python="python"), "p1", Context()) == {"status": "cancelled"}
    assert read_map(folder, "fp1") is None


def test_the_umap_worker_runs_in_its_own_folder_while_the_clusters_are_made(tmp_path, monkeypatch):
    images, folder, ids = world(tmp_path)
    write_choice(folder, Choice("hdbscan"))
    both = threading.Barrier(2, timeout=10)  # each worker waits for the other: they must run at once
    folders = {}

    def fake_worker(python, spec, run_folder, context):
        folders[spec["op"]] = run_folder
        both.wait()
        if spec["op"] == "cluster":
            np.save(run_folder / "labels.npy", np.zeros(len(ids), dtype=np.int64))
        else:
            np.save(run_folder / "coords.npy", np.ones((len(ids), 2)))
        return SimpleNamespace(cancelled=False)

    monkeypatch.setattr(map_job, "run_worker", fake_worker)
    result = run_map(images, SimpleNamespace(python="python"), "p1", Context())
    assert result["method"] == "umap" and result["clustering"] == "hdbscan"
    assert folders["project"] == folders["cluster"] / UMAP_FOLDER


def umap_counting(calls):
    def worker(python, spec, run_folder, context):
        calls.append(spec)
        count = len(np.load(spec["inputs"]["vectors"]))
        np.save(run_folder / "coords.npy", np.arange(count * 2, dtype=np.float64).reshape(count, 2))
        return SimpleNamespace(cancelled=False)

    return worker


def test_a_new_clustering_keeps_the_umap_layout_of_the_same_images(tmp_path, monkeypatch):
    images, folder, ids = world(tmp_path)
    calls = []
    monkeypatch.setattr(map_job, "run_worker", umap_counting(calls))
    devices = SimpleNamespace(python="python")
    run_map(images, devices, "p1", Context())
    first = read_map(folder, "fp1")
    write_choice(folder, Choice("kmeans", 5))
    result = run_map(images, devices, "p1", Context())
    again = read_map(folder, "fp1")
    assert len(calls) == 1 and result["method"] == "umap" and result["fallback"] is None
    assert np.array_equal(first.xy, again.xy) and again.clustering == "kmeans:5"
    EmbeddingStore(tmp_path / "ws", "fp1").drop([ids[0]])  # other images: UMAP runs again
    run_map(images, devices, "p1", Context())
    assert len(calls) == 2


def test_a_job_that_changes_neither_images_nor_clustering_keeps_the_clusters_made(tmp_path, monkeypatch):
    images, folder, _ = world(tmp_path)
    monkeypatch.setattr(map_job, "run_worker", umap_counting([]))
    devices = SimpleNamespace(python="python")
    run_map(images, devices, "p1", Context())  # clusters made here
    made = []
    real = map_job.cluster
    monkeypatch.setattr(map_job, "cluster", lambda *args: made.append(1) or real(*args))
    first = read_map(folder, "fp1")
    run_map(images, devices, "p1", Context())
    assert made == [] and np.array_equal(read_map(folder, "fp1").cluster, first.cluster)
    write_choice(folder, Choice("kmeans", 5))
    run_map(images, devices, "p1", Context())
    assert made == [1]  # another clustering is made again


def test_a_waiting_map_job_is_made_again_after_a_restart(tmp_path, idle_queue):
    images, _, _ = world(tmp_path)
    job = submit_map(idle_queue, images, None, "p1")
    resume = read_queue(idle_queue.workspace.root / QUEUE_FILE)[0][job.id].resume
    assert resume == Resume(map_job.RESUME_MAP, {"project_id": "p1"})
    assert submit_map(idle_queue, images, None, **resume.args).id == job.id
