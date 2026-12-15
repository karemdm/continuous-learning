from tests.continuous_learning.web.page_helpers import read_static


def test_the_data_page_reads_the_counts_of_the_segments_again_when_an_import_ends():
    imports = read_static("js", "components", "data", "data-import.js")
    ended = imports[imports.index("async function finishImport(") : imports.index("export function follow(")]
    assert "readReview(s);" in ended and "finishImport(s, report, skipped)" in imports
