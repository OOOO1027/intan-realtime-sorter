"""Local classifier decisions, without changing the shared waveform contract."""

from dataclasses import dataclass

from ..core.types import SpikeSnippet


@dataclass(slots=True)
class Decision(SpikeSnippet):
    """Include the reason a candidate received no unit label."""

    u0_reason: str = ""


def unassigned(s: SpikeSnippet, reason: str) -> Decision:
    """Keep the detector's original waveform and origin."""
    return Decision(s.timestamp, s.channel_index, s.waveform_uv, 0, s.feature_coords, reason)
