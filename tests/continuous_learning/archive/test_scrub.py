import json

from continuous_learning.archive.scrub import Scrubber, is_path, last_part, user_names


def test_a_whole_path_keeps_only_its_last_part():
    scrubber = Scrubber(users=())
    assert scrubber.text(r"C:\Users\ana\Pictures\1.png") == "1.png"
    assert scrubber.text("C:/Users/ana/Pictures/1.png") == "1.png"
    assert scrubber.text("/home/ana/pictures/2.jpg") == "2.jpg"
    assert scrubber.text(r"\\server\share\3.png") == "3.png"
    assert scrubber.text("~/pictures/4.png") == "4.png"


def test_a_path_inside_a_text_keeps_only_its_last_part():
    scrubber = Scrubber(users=())
    text = scrubber.text(r"cannot read C:\Users\ana\data\x.png now; /home/ana/y.png too")
    assert text == "cannot read x.png now; y.png too"


def test_names_urls_and_plain_words_stay():
    scrubber = Scrubber(users=())
    for value in ("1.png", "Rose", "https://huggingface.co/org/repo/resolve/x.bin", "a/b", "2026-12-14", ""):
        assert scrubber.text(value) == value


def test_groups_become_neutral_names_kept_apart_and_stable():
    scrubber = Scrubber(users=())
    first = scrubber.text(r"C:\Users\ana\photos\good", key="group")
    second = scrubber.text("/home/ana/photos/bad", key="group")
    assert (first, second) == ("folder-1", "folder-2")
    assert scrubber.text(r"C:\Users\ana\photos\good", key="group") == "folder-1"
    assert scrubber.text("near:0123456789abcdef", key="group") == "near:0123456789abcdef"
    assert scrubber.text("near:photos", key="group") == "folder-3"
    assert scrubber.text("video:0123456789abcdef", key="group") == "video:0123456789abcdef"
    assert scrubber.text("video:clips", key="group") == "folder-4"


def test_the_user_name_is_replaced_in_any_case():
    scrubber = Scrubber(users=("Ana-Test",))
    assert scrubber.text("made by ana-test on ANA-TEST's machine") == "made by user on user's machine"


def test_a_hex_like_user_name_leaves_ids_and_longer_words_alone():
    scrubber = Scrubber(users=("dad",))
    data = {"1dad2f00aa11bb22": {"name": "Daddy", "job": "j12", "note": "dad wrote this"}}
    assert scrubber.object(data) == {
        "1dad2f00aa11bb22": {"name": "Daddy", "job": "j12", "note": "user wrote this"}
    }
    assert scrubber.text("dadf00aa11bb2233.png") == "dadf00aa11bb2233.png"


def test_values_inside_objects_lists_and_keys_are_cleaned():
    scrubber = Scrubber(users=())
    data = {
        "images": {"abc": {"source": "/home/ana/a/1.png", "group": "/home/ana/a", "n": 3}},
        "x": [None, True],
    }
    assert scrubber.object(data) == {
        "images": {"abc": {"source": "1.png", "group": "folder-1", "n": 3}},
        "x": [None, True],
    }


def test_json_and_json_lines_bytes_are_rewritten_clean():
    scrubber = Scrubber(users=())
    raw = json.dumps({"source": "/home/ana/a/1.png", "name": "Ação"}).encode()
    assert json.loads(scrubber.json_bytes(raw)) == {"source": "1.png", "name": "Ação"}
    lines = b'{"p": "/tmp/x/y.png"}\n\n{"p": 2}\n'
    assert scrubber.jsonl_bytes(lines) == b'{"p": "y.png"}\n{"p": 2}\n'


def test_a_file_with_nothing_to_clean_keeps_its_bytes_and_texts_are_cleaned_the_same_each_time():
    scrubber = Scrubber(users=("ana",))
    raw = b'{"kind":"box","bbox":[0.1,0.2,0.3,0.4],"at":"2026-12-01T10:00:00+00:00"}'
    assert scrubber.json_bytes(raw) is raw
    for _ in range(2):
        assert scrubber.text("by ana") == "by user"
        assert scrubber.text("/home/ana/a/1.png") == "1.png"
        assert scrubber.text("ana/b", "group") == "folder-1"  # a group is named, never taken as another text


def test_last_part_is_the_last_folder_name():
    assert last_part("C:\\a\\b\\") == "b"
    assert last_part("/") == ""


def test_is_path_needs_a_root():
    assert is_path("D:\\x") and not is_path("x\\y")


def test_user_names_are_long_enough_to_replace():
    assert all(len(name) >= 3 for name in user_names())
