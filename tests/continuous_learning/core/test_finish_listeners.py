import logging

from continuous_learning.core.finish_listeners import FinishListeners


def test_every_listener_hears_the_item_in_order_and_a_failing_one_does_not_stop_the_rest(caplog):
    heard = []
    listeners = FinishListeners()

    def boom(item):
        raise RuntimeError("listener")

    listeners.add(lambda item: heard.append(("first", item)))
    listeners.add(boom)
    listeners.add(lambda item: heard.append(("last", item)))
    with caplog.at_level(logging.ERROR):
        listeners.call("job")
    assert heard == [("first", "job"), ("last", "job")]
    assert "a finish listener failed" in caplog.text
