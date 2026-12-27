import json
import os
import threading
from dataclasses import replace
from functools import partial

import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.labeling.classes import label_index
from continuous_learning.labeling.classes.label_index import (
    BOX_REFERENCE,
    READ_THREADS,
    SAVE_EVERY,
    SAVE_SHARE,
    SEPARATOR,
    LabelEntry,
    LabelIndex,
    decode_row,
    encode_row,
    load_cache,
    save_cache,
    scan,
)

A = "a" * 16
B = "b" * 16


def is_id(text):
    return len(text) == 16 and set(text) <= set("0123456789abcdef")


def reader(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("broken"):
        raise DamagedFile(path)
    return LabelEntry(path.stem, data["rev"], data.get("class"), data.get("source"))


def noting_reader(threads, path):
    threads.add(threading.current_thread().name)
    return reader(path)


def write(folder, image_id, **data):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{image_id}.json").write_text(json.dumps({"rev": 1, **data}), encoding="utf-8")


def test_rows_round_trip_for_a_label_an_empty_label_and_a_damaged_file():
    labeled = LabelEntry(A, 7, "c001", "human")
    empty = LabelEntry(A, 3, None, None)
    assert decode_row(A, encode_row(labeled, (11, 22))) == (labeled, (11, 22))
    assert decode_row(A, encode_row(empty, (1, 2))) == (empty, (1, 2))
    assert decode_row(A, encode_row(None, (5, 6))) == (None, (5, 6))


def test_several_classes_and_none_of_these_round_trip_in_the_class_cell():
    several = LabelEntry(A, 4, "c001", "human", other_classes=("c003", "c002"))
    none = LabelEntry(A, 5, None, None, complete=True)
    assert encode_row(several, (1, 2)) == "1|2|4|c001;c003;c002|human|"
    assert several.class_ids == ("c001", "c003", "c002") and none.class_ids == ()
    for entry in (several, none):
        assert decode_row(A, encode_row(entry, (1, 2))) == (entry, (1, 2))
    assert none.labeled


def test_the_rejected_classes_round_trip_after_every_other_cell():
    only = LabelEntry(A, 2, None, None, rejected=("c002", "c005"))
    full = LabelEntry(
        A, 2, None, None, 0, "c001", False, "c003", "uncertain", (("c001", 2),), True, ("c004",), ("c002",)
    )
    assert encode_row(only, (1, 2)).endswith("|c002;c005")
    for entry in (only, full):
        assert decode_row(A, encode_row(entry, (1, 2))) == (entry, (1, 2))
    assert decode_row(A, "1|2|3|||")[0].rejected == ()  # a row of the released versions


def test_a_bad_row_is_a_value_error():
    with pytest.raises(ValueError):
        decode_row(A, "not|a|row")


@pytest.mark.parametrize(
    "content", ["not json", "[]", '{"format_version": 9, "rows": {}}', '{"format_version": 1}']
)
def test_a_bad_cache_means_no_cache(tmp_path, content):
    cache = tmp_path / "cache.json"
    cache.write_text(content, encoding="utf-8")
    assert load_cache(cache) == {}
    assert load_cache(tmp_path / "missing.json") == {}


@pytest.mark.parametrize("content", [None, '{"format_version": 9, "rows": {}}', "not json"])
def test_a_missing_or_stale_cache_logs_nothing(tmp_path, caplog, content):
    """A cache that is missing or stale is disposable; the log must not read as corruption."""
    cache = tmp_path / "cache.json"
    if content is not None:
        cache.write_text(content, encoding="utf-8")
    with caplog.at_level("WARNING"):
        assert load_cache(cache) == {}
    assert caplog.records == []


def test_cache_with_one_bad_row_is_ignored_whole(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"format_version": 1, "rows": {A: "bad"}}), encoding="utf-8")
    assert load_cache(cache) == {}


def test_a_write_empties_the_summaries_kept():
    index = LabelIndex()
    index.summaries[("classification",)] = (object(), object())
    index.put(LabelEntry(A, 1, "c001", "human"), (1, 1))
    assert index.summaries == {}
    index.summaries[("classification",)] = (object(), object())
    index.drop(A)
    assert index.summaries == {}


def test_put_and_drop_track_unsaved_writes():
    index = LabelIndex()
    index.damaged.add(A)
    index.put(LabelEntry(A, 1, "c001", "human"), (1, 1))
    assert A in index.entries and A not in index.damaged and index.unsaved == 1
    index.drop(A)
    index.drop(B)  # unknown ids are ignored
    assert index.entries == {} and index.stamps == {} and index.unsaved == 3


def test_a_save_is_due_after_save_every_writes_or_a_share_of_the_rows_when_that_is_more():
    index = LabelIndex(unsaved=SAVE_EVERY - 1)
    assert not index.save_due()
    index.unsaved = SAVE_EVERY
    assert index.save_due()
    rows = SAVE_EVERY * SAVE_SHARE * 2  # a large index: saving every SAVE_EVERY writes would rewrite it often
    index.stamps = {f"{n:016x}": (1, 1) for n in range(rows)}
    assert not index.save_due()
    index.unsaved = rows // SAVE_SHARE
    assert index.save_due()


def test_scan_reads_files_skips_strangers_and_lists_damaged_ones(tmp_path):
    folder = tmp_path / "labels"
    write(folder, A, **{"class": "c001", "source": "human"})
    write(folder, B, broken=True)
    (folder / "notes.json").write_text("{}", encoding="utf-8")
    (folder / f"{'c' * 16}.json.1.tmp").write_text("half", encoding="utf-8")
    (folder / "readme.txt").write_text("x", encoding="utf-8")
    index, read = scan(folder, tmp_path / "cache.json", reader, is_id)
    assert read == 2
    assert list(index.entries) == [A] and index.entries[A].class_id == "c001"
    assert index.damaged == {B} and set(index.stamps) == {A, B}


def test_scan_reads_the_files_on_several_threads_and_keeps_the_order_of_the_folder(tmp_path):
    folder = tmp_path / "labels"
    ids = [f"{number:016x}" for number in range(3 * READ_THREADS)]
    for image_id in ids:
        write(folder, image_id, **{"class": "c001"})
    write(folder, ids[5], broken=True)
    threads = set()
    index, read = scan(folder, tmp_path / "cache.json", partial(noting_reader, threads), is_id)
    assert read == len(ids) and index.damaged == {ids[5]}
    listed = [item.name.removesuffix(".json") for item in os.scandir(folder)]
    assert list(index.entries) == [image_id for image_id in listed if image_id != ids[5]]
    assert all(name.startswith("label-index") for name in threads)


def test_scan_without_a_folder_is_empty(tmp_path):
    index, read = scan(tmp_path / "none", tmp_path / "cache.json", reader, is_id)
    assert (index.entries, read) == ({}, 0)


def test_saved_index_makes_the_next_scan_read_only_what_changed(tmp_path):
    folder, cache = tmp_path / "labels", tmp_path / "cache.json"
    write(folder, A, **{"class": "c001", "source": "human"})
    write(folder, B, broken=True)
    first, _ = scan(folder, cache, reader, is_id)
    save_cache(first, cache)
    assert first.unsaved == 0
    again, read = scan(folder, cache, reader, is_id)
    assert read == 0 and again.entries == first.entries and again.damaged == {B}
    write(folder, A, rev=2, **{"class": "c002", "source": "human", "pad": "x" * 10})  # another size
    (folder / f"{B}.json").unlink()
    changed, read = scan(folder, cache, reader, is_id)
    assert read == 1 and changed.entries[A].class_id == "c002" and changed.damaged == set()


def test_a_failed_save_is_ignored_and_keeps_the_writes_unsaved(tmp_path, monkeypatch):
    def refuse(path, data):
        raise OSError("disk")

    monkeypatch.setattr(label_index, "write_json", refuse)
    index = LabelIndex()
    index.put(LabelEntry(A, 1, "c001", "human"), (1, 1))
    save_cache(index, tmp_path / "cache.json")
    assert index.unsaved == 1


def test_the_rows_of_the_released_cache_decode_and_encode_unchanged(released_workspace):
    cache = released_workspace / "projects" / "p0001" / "labels.index.json"
    rows = json.loads(cache.read_text(encoding="utf-8"))["rows"]
    for key, text in rows.items():
        entry, stamp = decode_row(key, text)
        assert entry is not None and entry.objects == 0 and not text.endswith("|0")
        assert encode_row(entry, stamp) == text  # a classification row is the row of the released versions
    assert len(load_cache(cache)) == 4


def test_a_row_with_objects_has_a_seventh_cell():
    entry = LabelEntry(A, 2, None, None, 3)
    text = encode_row(entry, (1, 2))
    assert text == "1|2|2||||3" and decode_row(A, text) == (entry, (1, 2))
    assert entry.started and not entry.labeled  # objects not marked complete are in progress
    assert not LabelEntry(A, 1, None, None).started and LabelEntry(A, 1, "c1", "human").labeled
    assert LabelEntry(A, 1, None, None, complete=True).labeled  # No object: complete with no object


def test_a_row_with_a_reference_has_two_more_cells_and_one_without_is_unchanged():
    entry = LabelEntry(A, 0, None, None, 0, "c002", False)
    text = encode_row(entry, (1, 2))
    assert text == "1|2|0||||0|c002|" and decode_row(A, text) == (entry, (1, 2))
    seen = LabelEntry(A, 1, "c001", "human", 0, "c002", True)
    assert decode_row(A, encode_row(seen, (3, 4))) == (seen, (3, 4))
    assert encode_row(LabelEntry(A, 1, "c001", "human"), (3, 4)) == "3|4|1|c001|human|"


def test_an_entry_is_in_the_evaluation_while_nobody_labelled_its_image():
    assert LabelEntry(A, 0, None, None, 0, "c002", False).in_evaluation
    assert not LabelEntry(A, 1, "c001", "human", 0, "c002", True).in_evaluation
    assert not LabelEntry(A, 1, "c001", "human").in_evaluation


def test_a_row_with_a_suggestion_has_two_more_cells_and_the_older_rows_still_read():
    entry = LabelEntry(A, 0, None, None, 0, None, False, "c002", "likely")
    text = encode_row(entry, (1, 2))
    assert text == "1|2|0||||0|||c002|likely" and decode_row(A, text) == (entry, (1, 2))
    both = LabelEntry(A, 0, None, None, 2, "c001", True, "c003", "dont_know")
    assert decode_row(A, encode_row(both, (5, 6))) == (both, (5, 6))
    legacy = LabelEntry(A, 1, "c001", "human", 0, None, False, "c002", None)  # a guess without a level
    assert decode_row(A, encode_row(legacy, (7, 8))) == (legacy, (7, 8))
    assert decode_row(A, "1|2|0||||0|c002|")[0].level is None  # the nine-cell row of a reference


def test_a_row_with_boxes_complete_or_absent_has_three_more_cells():
    entry = LabelEntry(A, 3, None, None, 3, boxes=(("c002", 2), ("c003", 1)), complete=True, absent=("c004",))
    text = encode_row(entry, (1, 2))
    assert text == "1|2|3||||3|||||c002:2;c003:1|1|c004|||" and decode_row(A, text) == (entry, (1, 2))
    empty_complete = LabelEntry(A, 1, None, None, complete=True)
    assert decode_row(A, encode_row(empty_complete, (5, 6))) == (empty_complete, (5, 6))
    only_absent = LabelEntry(A, 1, None, None, absent=("c001",))
    assert empty_complete.labeled and only_absent.started and not only_absent.labeled
    assert entry.boxes_of("c002") == 2 and entry.boxes_of("c009") == 0
    with pytest.raises(ValueError):
        decode_row(A, "1|2|3||||3|||||c002|1||||")


def test_a_row_with_objects_keeps_the_ones_that_are_not_examples_in_the_last_cell():
    """The support counts leave out the boxes a model made that nobody chose as examples."""
    entry = LabelEntry(A, 2, None, None, 3, boxes=(("c001", 3),), complete=True, held=(("c001", 1),))
    text = encode_row(entry, (1, 2))
    assert text == "1|2|2||||3|||||c001:3|1||||c001:1" and decode_row(A, text) == (entry, (1, 2))
    assert decode_row(A, "1|2|2||||3|||||c001:3|1|") is None  # an older row with objects: read again
    assert decode_row(A, "1|2|2||||0||||||1|") is not None  # no object: nothing to hold back


def test_a_reference_of_objects_keeps_its_classes_in_the_last_cell():
    """The summary counts the classes of a reference of objects without reading the file."""
    entry = LabelEntry(A, 0, None, None, reference=BOX_REFERENCE, reference_classes=("c002", "c004"))
    text = encode_row(entry, (1, 2))
    assert text == "1|2|0||||0|boxes||||||||c002;c004" and decode_row(A, text) == (entry, (1, 2))
    empty = LabelEntry(A, 0, None, None, reference=BOX_REFERENCE)  # a reference that says "no object"
    assert encode_row(empty, (1, 2)).endswith("|") and decode_row(A, encode_row(empty, (1, 2))) == (
        empty,
        (1, 2),
    )
    full = LabelEntry(
        A, 1, None, None, 1, BOX_REFERENCE, True, "c003", "likely", (("c001", 1),), True, (), ("c005",)
    )
    full = replace(full, reference_classes=("c001",))
    assert decode_row(A, encode_row(full, (3, 4))) == (full, (3, 4))
    assert encode_row(LabelEntry(A, 0, None, None, reference="c002"), (1, 2)) == "1|2|0||||0|c002|"


def test_a_row_of_a_reference_of_objects_from_an_older_version_is_read_again(tmp_path):
    older = "1|2|0||||0|boxes||c002|uncertain"  # no cell for the classes of the reference
    assert decode_row(A, older) is None and decode_row(A, older + "||||") is None
    assert decode_row(B, "1|2|0||||0|c002|") is not None  # a reference with a class needs no such cell
    folder, cache = tmp_path / "labels", tmp_path / "cache.json"
    write(folder, A, **{"class": "c001", "source": "human"})
    write(folder, B, **{"class": "c002", "source": "human"})
    index, _ = scan(folder, cache, reader, is_id)
    save_cache(index, cache)
    data = json.loads(cache.read_text(encoding="utf-8"))
    stamp = SEPARATOR.join(data["rows"][A].split(SEPARATOR)[:2])
    data["rows"][A] = f"{stamp}|1||||0|boxes|"
    cache.write_text(json.dumps(data), encoding="utf-8")
    assert set(load_cache(cache)) == {B}
    again, read = scan(folder, cache, reader, is_id)
    assert read == 1 and again.entries[A].class_id == "c001"


def test_a_row_with_rejected_classes_saved_by_format_version_1_is_read_again(tmp_path):
    cache = tmp_path / "cache.json"
    rows = {
        A: encode_row(LabelEntry(A, 2, None, None, rejected=("c001",)), (1, 2)),  # maybe a "none of these"
        B: encode_row(LabelEntry(B, 1, "c002", "human"), (1, 2)),
    }
    for version, kept in ((1, {B}), (2, {A, B})):
        cache.write_text(json.dumps({"format_version": version, "rows": rows}), encoding="utf-8")
        assert set(load_cache(cache)) == kept


def test_a_row_of_a_none_of_these_with_its_answered_suggestion_saved_before_version_3_is_read_again(tmp_path):
    cache = tmp_path / "cache.json"
    rows = {
        A: encode_row(LabelEntry(A, 1, None, None, suggested="c001", level="likely", complete=True), (1, 2)),
        B: encode_row(LabelEntry(B, 1, None, None, complete=True), (1, 2)),  # a "none of these" with no guess
    }
    for version, kept in ((1, {B}), (2, {B}), (3, {A, B})):
        cache.write_text(json.dumps({"format_version": version, "rows": rows}), encoding="utf-8")
        assert set(load_cache(cache)) == kept
