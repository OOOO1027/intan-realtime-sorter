"""RHX 3.5 Data Output can include auxiliary words even after HIGH Add All."""

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest
from test_rhx_client import _collect_blocks, _FakeRHX, _make_client, _wait_until

from intan_realtime_sorter.io.rhx_client import RHXClient


class _MixedRHX(_FakeRHX):
    def __init__(self, outputs: set[str], disabled: set[int]) -> None:
        super().__init__(
            channels_per_port=(2, 1),
            pre_enable=((0, "high"), (1, "low"), (1, "high"), (2, "high")),
            alternating_counts=20,
        )
        self.outputs = outputs
        self.disabled = disabled

    def _reply_for_get(self, param: str) -> str:
        name, _, item = param.partition(".")
        if name in {"a-000", "a-001", "b-000"} and item == "enabled":
            return f"Return: Enabled {self._channel_index(name) not in self.disabled}"
        if name in {
            "analog-in-00",
            "analog-in-01",
            "digital-in-00",
            "analog-out-1",
            "a-aux1",
            "a-aux2",
            "a-aux3",
            "a-vdd1",
            "b-aux1",
            "analog-in-1",
            "analog-in-2",
            "digital-in-01",
            "digital-in-02",
            "digital-out-01",
            "digital-out-02",
        }:
            if item == "tcpdataoutputenabled":
                return f"Return: TCPDataOutputEnabled {name in self.outputs}"
            if item == "enabled":
                return "Return: Enabled False"
        return super()._reply_for_get(param)

    def _slots(self) -> list[tuple[int, str]]:
        # 用未分配的数值标出辅助字。两条数字输入共享一字，两条输出也共享一字。
        active = self.outputs
        bands = super()._slots()
        words = [word for word in bands if word[0] < 2]
        for i, name in enumerate(("a-aux1", "a-aux2", "a-aux3", "a-vdd1")):
            if name in active:
                words.append((10 + i, "wide"))
        words.extend(word for word in bands if word[0] == 2)
        for i, name in enumerate(("b-aux1", "analog-in-1", "analog-in-2")):
            if name in active:
                words.append((20 + i, "wide"))
        for i, name in enumerate(("analog-in-00", "analog-in-01", "analog-out-1")):
            if name in active:
                words.append((24 + i, "wide"))
        if active & {"digital-in-00", "digital-in-01", "digital-in-02"}:
            words.append((30, "wide"))
        if active & {"digital-out-01", "digital-out-02"}:
            words.append((31, "wide"))
        return words


@contextmanager
def _session(
    outputs: set[str], disabled: set[int], extra: int = 0, controller: str = "ControllerRecordUSB3"
) -> Iterator[tuple[_MixedRHX, RHXClient]]:
    server = _MixedRHX(outputs, disabled)
    server.controller_type = controller
    server.extra_words_per_frame = extra
    server.start()
    client = _make_client(server)
    client.config.layout_poll_interval_s = 0.04
    try:
        client.connect()
        client.start_acquisition()
        yield server, client
    finally:
        client.disconnect()
        server.close()


def _check_samples(client: RHXClient, channels: list[int]) -> None:
    blocks = _collect_blocks(client, count=3, timeout=1.5)
    assert len(blocks) >= 3, client.last_error
    expected = np.repeat(np.array([[2], [10], [18]])[channels], 128, axis=1)
    expected[:, ::2] += 20
    for block in blocks:
        assert block.channel_indices.tolist() == channels
        np.testing.assert_allclose(block.samples_uv, expected * 0.195, atol=1e-5)


def test_add_all_keeps_auxiliary_words_out_of_amplifier_rows() -> None:
    """Count per-port words before B and packed board words after it."""
    outputs = {
        "a-aux1",
        "a-aux2",
        "a-aux3",
        "a-vdd1",
        "analog-in-1",
        "analog-in-2",
        "digital-in-01",
        "digital-in-02",
        "digital-out-01",
        "digital-out-02",
    }
    with _session(outputs, set()) as (_, client):
        _check_samples(client, [0, 1, 2])
        assert client.rx_stats()["waveform_resync_bytes"] == 0


def test_disabled_amplifier_still_occupies_its_low_and_high_words() -> None:
    """Skip a disabled middle amplifier by default without shifting the third row."""
    with _session(set(), {1}) as (_, client):
        _check_samples(client, [0, 2])
        assert client.rx_stats()["waveform_resync_bytes"] == 0


@pytest.mark.parametrize("initial", [set(), {"a-aux1"}])
def test_nonamp_change_rechecks_layout(initial: set[str]) -> None:
    """Detect additions and a same-width move across B while every HIGH stays on."""
    with _session(initial, set()) as (server, client):
        _check_samples(client, [0, 1, 2])
        server.outputs = {"b-aux1"}
        assert _wait_until(lambda: client.rx_stats()["layout_changes"] == 1, 2)
        _check_samples(client, [0, 1, 2])


def test_mismatch_names_output_to_remove() -> None:
    """If the stream still has an unknown word, report the active auxiliary name."""
    with _session({"a-vdd1"}, set(), extra=1) as (_, client):
        assert _wait_until(lambda: client.last_error is not None, 3)
        assert "A-VDD1" in str(client.last_error)
        assert not client.poll_waveform_blocks(4096)


def test_metadata_and_writable_defaults_exclude_disabled_from_selection() -> None:
    """Even a worker's initial list of all indices should not activate a disabled HIGH."""
    server = _MixedRHX({"analog-in-1"}, {0}).start()
    client = _make_client(server)
    client.config.read_only = False
    try:
        meta = client.connect()
        assert [(c.native_name, c.enabled) for c in meta.channels] == [
            ("A-000", False),
            ("A-001", True),
            ("B-000", True),
        ]
        assert client.active_waveform_channels == (1, 2)
        client.set_active_waveform_channels([0, 1, 2])
        client.start_acquisition()
        assert client.active_waveform_channels == (1, 2)
        assert not server.flags[0, "high"]
        assert not server.flags[0, "spike"]
        _check_samples(client, [1, 2])
    finally:
        client.disconnect()
        server.close()


@pytest.mark.parametrize(
    ("controller", "outputs"),
    [
        (
            "ControllerRecordUSB2",
            {"analog-in-00", "analog-in-01", "digital-in-00", "digital-in-01"},
        ),
        ("ControllerStimRecord", {"analog-out-1", "digital-out-02"}),
    ],
)
def test_other_controller_board_words(controller: str, outputs: set[str]) -> None:
    """USB2 uses zero-based padded numbers and RHS can output a DAC word."""
    with _session(outputs, set(), controller=controller) as (_, client):
        _check_samples(client, [0, 1, 2])
        assert client.rx_stats()["waveform_resync_bytes"] == 0
