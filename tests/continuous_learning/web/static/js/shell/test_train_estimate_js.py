from tests.continuous_learning.web.page_helpers import RUN_ROWS, needs_node, node_json


@needs_node
def test_the_estimate_comes_from_finished_runs_of_the_same_family_variant_and_device():
    expression = (
        f"[pastRate({RUN_ROWS}, {{family: 'f', variant: 'nano', kind: 'cpu', auto: 'cpu'}}),"
        f" pastRate({RUN_ROWS}, {{family: 'f', variant: 'nano', kind: 'cuda', auto: 'cpu'}}),"
        f" pastRate({RUN_ROWS}, {{family: 'f', variant: 'small', kind: 'cpu', auto: 'cpu'}}),"
        " estimateSeconds(15, 12, 20), estimateSeconds(null, 12, 20), estimateSeconds(15, 0, 20),"
        " runRate({started: 'x', finished: 'y', epochs: 1, support: {images: 1}})]"
    )
    names = "pastRate, estimateSeconds, runRate"
    rates = node_json(("shell", "train-estimate.js"), names, expression)
    assert rates == [15, 1, None, 3600, None, None, None]  # the median of 10 and 20 s per image and epoch
