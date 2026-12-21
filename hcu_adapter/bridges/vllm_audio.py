# SPDX-License-Identifier: Apache-2.0
"""Decode PCM WAV only when vLLM's automatic decoders are unavailable."""
from __future__ import annotations

from functools import wraps
from io import BytesIO
from pathlib import Path
import wave

import numpy as np


def _is_wav(path):
    if isinstance(path, BytesIO):
        header = path.getbuffer()[:12].tobytes()
    elif isinstance(path, (Path, str)) and Path(path).suffix.lower() == ".wav":
        with open(path, "rb") as source:
            header = source.read(12)
    else:
        return False
    return header[:4] == b"RIFF" and header[8:12] == b"WAVE"


def _read_wav(path, *, max_duration_s=None, max_decode_bytes=None, sr=None, mono=True):
    if isinstance(path, BytesIO):
        path.seek(0)
        source = path
    else:
        source = str(path)
    try:
        with wave.open(source, "rb") as handle:
            channels = handle.getnchannels()
            rate = handle.getframerate()
            width = handle.getsampwidth()
            count = handle.getnframes()
            if rate <= 0 or count <= 0 or width not in (1, 2, 3, 4):
                raise ValueError("Invalid or unsupported PCM WAV format")
            if max_duration_s is not None and count / rate > max_duration_s:
                raise ValueError("Audio exceeds maximum allowed duration (VLLM_MAX_AUDIO_DECODE_DURATION_S)")
            # Core reserves decoded float32 bytes, independent of container
            # overhead and source sample width. Check before reading any PCM.
            target = rate if sr is None else int(sr)
            if target <= 0:
                raise ValueError("Invalid target sample rate")
            output_frames = (count * target + rate - 1) // rate
            samples = max(count * channels, output_frames * (1 if mono else channels))
            if max_decode_bytes is not None and samples * 4 > max_decode_bytes:
                raise ValueError("Audio exceeds VLLM_MAX_AUDIO_DECODE_BYTES")
            # wave rounds the data chunk down to complete frames. Request
            # one more frame so a partial last sample/channel is not dropped.
            frames = handle.readframes(count + 1)
    except (wave.Error, EOFError, RuntimeError) as exc:
        # wave raises RuntimeError when skipping a chunk past the RIFF boundary.
        raise ValueError("Invalid or unsupported PCM WAV audio") from exc
    if len(frames) != count * channels * width:
        raise ValueError("Truncated PCM WAV audio")
    if width == 1:
        values = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128) / 128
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
    else:
        values = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    return values.reshape(-1, channels).T, rate


def _resample(data, native_sr, target_sr):
    import torch
    from torchaudio.functional import resample

    return resample(torch.from_numpy(data), native_sr, target_sr).numpy()


def _wav_load_audio(path, *, sr=22050, mono=True, max_duration_s=None, max_decode_bytes=None):
    data, native_sr = _read_wav(
        path, max_duration_s=max_duration_s, max_decode_bytes=max_decode_bytes,
        sr=sr, mono=mono,
    )
    if mono and data.shape[0] > 1:
        data = data.mean(axis=0, keepdims=True)
    if sr is not None and int(sr) != native_sr:
        data = _resample(data, native_sr, int(sr))
        native_sr = int(sr)
    return data[0] if mono else data, native_sr


def install():
    try:
        from vllm.multimodal.media import audio as audio_media
    except ModuleNotFoundError as exc:
        if exc.name in ("vllm", "vllm.multimodal", "vllm.multimodal.media"):
            return False
        raise
    original = audio_media.load_audio
    if getattr(original, "_hcu_wav_fallback", False):
        return False

    @wraps(original)
    def load_audio(path, *, sr=22050, mono=True, max_duration_s=None,
                   max_decode_bytes=None, backend=None):
        options = dict(sr=sr, mono=mono, max_duration_s=max_duration_s,
                       max_decode_bytes=max_decode_bytes)
        try:
            return original(path, backend=backend, **options)
        except ImportError:
            # Preserve explicit backend requests and all Core validation
            # failures. A BytesIO alone says nothing about the container.
            if backend not in (None, "auto") or not _is_wav(path):
                raise
        return _wav_load_audio(path, **options)

    load_audio._hcu_wav_fallback = True
    audio_media.load_audio = load_audio
    return True
