"""WAV decoding bridge for vLLM 0.33 transcription requests."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import wave

import numpy as np


_ORIGINAL = None


def _read_wav(path):
    source = path
    if isinstance(path, BytesIO):
        path.seek(0)
    else:
        source = str(path)
    with wave.open(source, "rb") as handle:
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width == 1:
        values = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        values = values / 127.5 - 1.0
    elif width == 2:
        values = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        packed = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        values = (
            packed[:, 0].astype(np.int32)
            | (packed[:, 1].astype(np.int32) << 8)
            | (packed[:, 2].astype(np.int32) << 16)
        )
        values = np.where(values & 0x800000, values - 0x1000000, values)
        values = values.astype(np.float32) / 8388608.0
    elif width == 4:
        values = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width: {width}")
    return values.reshape(-1, channels).T, sample_rate


def _is_wav(path):
    return isinstance(path, BytesIO) or Path(str(path)).suffix.lower() == ".wav"


def _wav_load_audio(
    path,
    *,
    sr=22050,
    mono=True,
    max_duration_s=None,
    max_decode_bytes=None,
    backend=None,
):
    del backend
    if max_decode_bytes is not None:
        if isinstance(path, BytesIO):
            size = len(path.getbuffer())
        else:
            try:
                size = Path(path).stat().st_size
            except OSError:
                size = None
        if size is not None and size > max_decode_bytes:
            raise ValueError("Audio exceeds maximum decode size")
    data, native_sr = _read_wav(path)
    if max_duration_s is not None and data.shape[-1] / native_sr > max_duration_s:
        raise ValueError("Audio exceeds maximum allowed duration")
    if mono and data.shape[0] > 1:
        data = data.mean(axis=0, keepdims=True)
    if sr is not None and int(sr) != native_sr:
        import torch
        import torchaudio.functional as audio_functional

        tensor = torch.from_numpy(data.astype(np.float32))
        data = audio_functional.resample(tensor, native_sr, int(sr)).numpy()
        native_sr = int(sr)
    return data[0] if mono else data, native_sr


def install():
    global _ORIGINAL
    from vllm.multimodal.media import audio as audio_media

    if _ORIGINAL is not None:
        return
    original = audio_media.load_audio

    def load_audio(path, *, sr=22050, mono=True, max_duration_s=None,
                   max_decode_bytes=None, backend=None):
        if _is_wav(path):
            return _wav_load_audio(
                path,
                sr=sr,
                mono=mono,
                max_duration_s=max_duration_s,
                max_decode_bytes=max_decode_bytes,
                backend=backend,
            )
        return original(
            path,
            sr=sr,
            mono=mono,
            max_duration_s=max_duration_s,
            max_decode_bytes=max_decode_bytes,
            backend=backend,
        )

    audio_media.load_audio = load_audio
    _ORIGINAL = original
