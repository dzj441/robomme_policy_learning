import numpy as np
import pytest

from openpi_client.stateless_mme_client_policy import build_memory_packet
from openpi_client.stateless_mme_client_policy import select_history_indices
from openpi_client.stateless_mme_client_policy import StatelessMMEWebsocketClientPolicy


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


def test_memory_packet_only_requires_selected_embeddings() -> None:
    selected = select_history_indices(100, 32)
    images = [None] * 100
    for index in selected:
        images[index] = np.full((1, 2, 3), index, dtype=np.float32)
    states = [np.full((8,), index, dtype=np.float32) for index in range(100)]

    packet = build_memory_packet(images, states, list(range(100)))

    np.testing.assert_array_equal(
        packet["image_emb"][:32, 0, 0, 0], selected
    )


def test_lazy_encode_only_encodes_missing_selected_frames() -> None:
    client = object.__new__(StatelessMMEWebsocketClientPolicy)
    client._max_history_frames = 32
    client._encode_frame_buckets = (1, 16, 32, 64, 128)
    client._history_transport_dtype = np.dtype("float32")
    client._history_image_emb = [None] * 100
    client._history_images = [
        np.full((1, 2, 2, 3), index, dtype=np.uint8)
        for index in range(100)
    ]

    calls = []

    def fake_encode(images: np.ndarray) -> tuple[np.ndarray, float]:
        calls.append(images.copy())
        values = images[:, 0, 0, 0, 0].astype(np.float32)
        encoded = np.broadcast_to(values[:, None, None, None], (len(values), 1, 16, 3)).copy()
        return encoded, 12.5

    client._encode_images = fake_encode

    encoded_count, encode_ms = client._encode_selected_history()
    selected = select_history_indices(100, 32)
    assert encoded_count == 32
    assert encode_ms == 12.5
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][:, 0, 0, 0, 0], selected)
    assert all(client._history_images[index] is None for index in selected)

    assert client._encode_selected_history() == (0, 0.0)
    assert len(calls) == 1


def test_lazy_encode_fills_server_bucket_with_future_candidates() -> None:
    client = object.__new__(StatelessMMEWebsocketClientPolicy)
    client._max_history_frames = 32
    client._encode_frame_buckets = (1, 16, 32, 64, 128)
    client._history_transport_dtype = np.dtype("float32")
    client._history_image_emb = [None] * 100
    client._history_images = [
        np.full((1, 2, 2, 3), index, dtype=np.uint8)
        for index in range(100)
    ]
    selected = select_history_indices(100, 32)
    for index in selected[:22]:
        client._history_image_emb[index] = np.zeros((1, 16, 3), np.float32)
        client._history_images[index] = None

    encoded_counts = []

    def fake_encode(images: np.ndarray) -> tuple[np.ndarray, float]:
        encoded_counts.append(len(images))
        return np.zeros((len(images), 1, 16, 3), np.float32), 1.0

    client._encode_images = fake_encode

    encoded_count, _ = client._encode_selected_history()
    assert encoded_count == 16
    assert encoded_counts == [16]
    assert all(client._history_image_emb[index] is not None for index in selected)
