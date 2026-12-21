from io import BytesIO
import struct
import wave

import numpy as np
import pytest

from hcu_adapter.bridges.vllm_audio import _read_wav, _wav_load_audio


def wav_bytes(values, *, channels=1, sample_rate=16000, width=2):
    output = BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(sample_rate)
        if width == 2:
            handle.writeframes(b"".join(struct.pack("<h", value) for value in values))
        else:
            raise AssertionError("test helper only creates 16-bit WAV")
    return output


def test_read_wav_decodes_pcm_and_preserves_channels():
    data, rate = _read_wav(wav_bytes([-32768, 0, 32767]))
    assert rate == 16000
    assert data.shape == (1, 3)
    assert np.isclose(data[0, 0], -1.0)
    assert np.isclose(data[0, 2], 32767 / 32768)


def test_wav_loader_resamples_and_enforces_limits():
    data, rate = _wav_load_audio(wav_bytes([0] * 160), sr=8000)
    assert rate == 8000
    assert data.shape == (80,)
    with pytest.raises(ValueError, match="maximum allowed duration"):
        _wav_load_audio(wav_bytes([0] * 160), sr=16000, max_duration_s=0.001)
