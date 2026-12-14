import pytest

from continuous_learning.ml.workers import _spm


def test_pieces_merge_by_score_pair_by_pair_like_sentencepiece_bpe(bpe_model):
    model = _spm.Bpe(bpe_model)
    assert model.encode("ab") == [11]  # "ab" (-3) merges before "▁a" (-4), then "▁ab"
    assert model.encode("abc") == [11, 8]
    assert model.encode("  a   b ") == [10, 5, 7]  # spaces collapsed, a leading "▁"
    assert model.encode("ａb") == [11]  # NFKC: a full-width letter is the plain one
    assert model.encode("") == []


def test_a_symbol_without_a_piece_becomes_its_bytes_or_the_unknown_id(bpe_model):
    model = _spm.Bpe(bpe_model)
    assert model.encode("c é") == [5, 8, 5, 3, 4]  # "é" is C3 A9, two byte pieces
    assert model.encode("ç") == [5, 2]  # "ç" is C3 A7: no piece for A7


def test_a_model_that_is_not_bpe_is_refused(unigram_model, tmp_path):
    with pytest.raises(ValueError, match="BPE"):
        _spm.Bpe(unigram_model)
    broken = tmp_path / "broken.model"
    broken.write_bytes(bytes([0x0B]))  # field 1 with wire type 3, which this reader does not know
    with pytest.raises(ValueError, match="wire"):
        _spm.Bpe(broken)


def test_varints_and_fields_are_read():
    assert _spm.read_varint(bytes([0xAC, 0x02]), 0) == (300, 2)
    found = _spm.fields(bytes([0x08, 0x96, 0x01, 0x12, 0x02, 0x68, 0x69]))
    assert [(item.number, item.value) for item in found] == [(1, 150), (2, b"hi")]
