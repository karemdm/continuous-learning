from continuous_learning.ml.core import bench, bench_defaults


def test_the_benchmarks_read_the_defaults_the_command_line_shows():
    for name in ("DEFAULT_N", "DEFAULT_COMPONENT", "DEFAULT_FAMILY_N"):
        assert getattr(bench, name) == getattr(bench_defaults, name)
    # a detection family segments every image, so it measures fewer by default
    assert bench_defaults.DEFAULT_FAMILY_N < bench_defaults.DEFAULT_N
