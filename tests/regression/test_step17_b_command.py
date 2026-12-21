"""Program options must actually reach the window and reject invalid endpoints."""

import pytest

from intan_realtime_sorter import app


def test_cli_delivers_rhx_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check both produced window parameters and the no-auto-connect default."""
    from intan_realtime_sorter.ui import main_window

    options = {}

    def capture(**kwargs) -> int:
        """Stop at the boundary before the event loop."""
        options.update(kwargs)
        return 0

    monkeypatch.setattr(main_window, "launch_gui", capture)
    assert app.main(["--host", "localhost", "--command-port", "6503",
                     "--waveform-port", "6504", "--spike-port", "6505"]) == 0
    assert options["rhx_endpoint"] == {
        "host": "localhost", "command_port": 6503, "waveform_port": 6504, "spike_port": 6505,
    }
    assert not options["auto_connect"]
    for invalid in (["--host", " "], ["--command-port", "0"], ["--waveform-port", "65536"],
                    ["--spike-port", "9000", "--command-port", "9000"]):
        with pytest.raises(SystemExit) as error:
            app.main(invalid)
        assert error.value.code == 2


def test_explicit_loopback_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """A numeric loopback address must be usable even when supplied explicitly."""
    from intan_realtime_sorter.ui import main_window

    options = {}

    def capture(**kwargs) -> int:
        """Inspect the command-line endpoint without opening a socket."""
        options.update(kwargs)
        return 0

    monkeypatch.setattr(main_window, "launch_gui", capture)
    assert app.main(["--host", "127.0.0.1", "--command-port", "6503"]) == 0
    assert options["rhx_endpoint"]["host"] == "127.0.0.1"
