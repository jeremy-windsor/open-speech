"""Tests for the audio encoding pipeline."""

import io
import shutil
import struct
import warnings
import wave

import numpy as np
import pytest

from src.tts.pipeline import (
    encode_audio,
    encode_pcm,
    encode_wav,
    encode_with_ffmpeg,
    float32_to_int16,
    get_content_type,
)


class TestFloat32ToInt16:
    def test_silence(self):
        audio = np.zeros(100, dtype=np.float32)
        result = float32_to_int16(audio)
        assert result.dtype == np.int16
        assert np.all(result == 0)

    def test_max_value(self):
        audio = np.array([1.0], dtype=np.float32)
        result = float32_to_int16(audio)
        assert result[0] == 32767

    def test_min_value(self):
        audio = np.array([-1.0], dtype=np.float32)
        result = float32_to_int16(audio)
        assert result[0] == -32767

    def test_clipping(self):
        audio = np.array([2.0, -2.0], dtype=np.float32)
        result = float32_to_int16(audio)
        assert result[0] == 32767
        assert result[1] == -32767

    def test_non_finite_samples_map_to_silence_and_full_scale(self):
        # Casting NaN to int16 is undefined (numpy warns and platforms differ). Map it the
        # way Live Reader does: NaN to silence, inf to full scale.
        audio = np.array([np.nan, np.inf, -np.inf, 0.5], dtype=np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = float32_to_int16(audio)

        assert result.tolist() == [0, 32767, -32767, 16383]


class TestEncodeWav:
    def test_valid_wav_header(self):
        audio = np.zeros(24000, dtype=np.float32)  # 1 second
        wav = encode_wav(audio, sample_rate=24000)
        assert wav[:4] == b"RIFF"
        assert wav[8:12] == b"WAVE"
        assert wav[12:16] == b"fmt "

    def test_sample_rate_in_header(self):
        audio = np.zeros(100, dtype=np.float32)
        wav = encode_wav(audio, sample_rate=24000)
        sr = struct.unpack_from("<I", wav, 24)[0]
        assert sr == 24000

    def test_mono_channel(self):
        audio = np.zeros(100, dtype=np.float32)
        wav = encode_wav(audio)
        channels = struct.unpack_from("<H", wav, 22)[0]
        assert channels == 1

    def test_data_length(self):
        audio = np.zeros(100, dtype=np.float32)
        wav = encode_wav(audio)
        data_size = struct.unpack_from("<I", wav, 40)[0]
        assert data_size == 200  # 100 samples * 2 bytes


class TestEncodePcm:
    def test_correct_length(self):
        audio = np.zeros(100, dtype=np.float32)
        pcm = encode_pcm(audio)
        assert len(pcm) == 200  # 100 samples * 2 bytes

    def test_silence(self):
        audio = np.zeros(100, dtype=np.float32)
        pcm = encode_pcm(audio)
        assert pcm == b"\x00" * 200


class TestEncodeAudio:
    def test_wav_format(self):
        chunks = iter([np.zeros(100, dtype=np.float32)])
        result = encode_audio(chunks, fmt="wav")
        assert result[:4] == b"RIFF"

    def test_pcm_format(self):
        chunks = iter([np.zeros(100, dtype=np.float32)])
        result = encode_audio(chunks, fmt="pcm")
        assert len(result) == 200

    def test_no_chunks_is_a_header_only_wav(self):
        # A response labelled audio/wav must be a WAV file, even with no samples.
        result = encode_audio(iter([]), fmt="wav")

        assert result == encode_wav(np.zeros(0, dtype=np.float32))
        with wave.open(io.BytesIO(result)) as audio:
            assert audio.getnframes() == 0

    def test_no_chunks_is_empty_pcm(self):
        assert encode_audio(iter([]), fmt="pcm") == b""

    def test_multiple_chunks_concatenated(self):
        chunks = iter([
            np.ones(50, dtype=np.float32) * 0.5,
            np.ones(50, dtype=np.float32) * -0.5,
        ])
        result = encode_audio(chunks, fmt="pcm")
        assert len(result) == 200

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_m4a_can_be_written_to_ffmpeg_pipe(self):
        audio = np.zeros(2400, dtype=np.float32)

        result = encode_with_ffmpeg(audio, fmt="m4a", sample_rate=24000)

        assert len(result) > 8
        assert result[4:8] == b"ftyp"


class TestContentType:
    def test_known_formats(self):
        assert get_content_type("mp3") == "audio/mpeg"
        assert get_content_type("wav") == "audio/wav"
        assert get_content_type("opus") == "audio/opus"
        assert get_content_type("flac") == "audio/flac"
        assert get_content_type("aac") == "audio/aac"
        assert get_content_type("pcm") == "audio/pcm"
        assert get_content_type("m4a") == "audio/mp4"

    def test_unknown_format(self):
        assert get_content_type("xyz") == "application/octet-stream"


def test_peak_normalization_does_not_raise_near_silence_to_full_scale():
    import numpy as np

    from src.audio.postprocessing import MAX_NORMALIZE_GAIN, normalize_output

    hiss = np.full(2400, 0.001, dtype=np.float32)
    speech = np.full(2400, 0.4, dtype=np.float32)
    assert float(np.max(np.abs(normalize_output(hiss)))) == pytest.approx(0.001 * MAX_NORMALIZE_GAIN)
    assert float(np.max(np.abs(normalize_output(speech)))) == pytest.approx(0.95)
