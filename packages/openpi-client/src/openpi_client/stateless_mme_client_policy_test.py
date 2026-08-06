import numpy as np
import pytest

from openpi_client.stateless_mme_client_policy import build_memory_packet


@pytest.mark.parametrize("history_length", [1, 10, 31, 32, 33, 100, 1107])
def test_build_memory_packet_matches_legacy_frame_selection(history_length: int) -> None:
    images = [np.full((1, 2, 3), index, dtype=np.float32) for index in range(history_length)]
    states = [np.full((8,), index, dtype=np.float32) for index in range(history_length)]
    packet = build_memory_packet(images, states, list(range(history_length)))

    if history_length < 32:
        expected = np.arange(history_length, dtype=np.int32)
    else:
        expected = np.linspace(0, history_length - 1, 32, dtype=np.int32)

    valid = packet["frame_mask"]
    np.testing.assert_array_equal(packet["frame_indices"][valid], expected)
    np.testing.assert_array_equal(packet["image_emb"][valid, 0, 0, 0], expected)
    np.testing.assert_array_equal(packet["state"][valid, 0], expected)
    assert packet["image_emb"].dtype == np.float32
    assert packet["state"].dtype == np.float32
    assert packet["frame_indices"].dtype == np.int32
    assert packet["frame_mask"].dtype == np.bool_
    assert not packet["frame_mask"][len(expected) :].any()


def test_build_memory_packet_rejects_empty_history() -> None:
    with pytest.raises(ValueError, match="without encoded history"):
        build_memory_packet([], [], [])
