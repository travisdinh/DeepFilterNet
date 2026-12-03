import io

import pytest
import torch

from df.audio_file import audio_info, read_audio, write_audio
from df.io import load_audio, save_audio


def _sine(sr: int = 16000, n: int = 8000, channels: int = 1) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float32) / sr
    return (0.5 * torch.sin(2 * torch.pi * 440 * t)).repeat(channels, 1)


def test_wav_int16_roundtrip_is_exact(tmp_path):
    path = str(tmp_path / "a.wav")
    x = (_sine(channels=2) * (1 << 15)).to(torch.int16)
    write_audio(path, x, 16000)
    y, sr = read_audio(path, normalize=False)
    assert sr == 16000 and y.dtype == torch.int16
    assert torch.equal(x, y)


def test_wav_float32_roundtrip_is_exact_and_normalized(tmp_path):
    path = str(tmp_path / "a.wav")
    x = _sine()
    write_audio(path, x, 16000)
    y, _ = read_audio(path)
    assert y.dtype == torch.float32 and torch.equal(x, y)
    assert audio_info(path).bits_per_sample == 32


def test_save_audio_float_input_is_stored_as_pcm16(tmp_path):
    path = str(tmp_path / "a.wav")
    x = _sine()
    save_audio(path, x, 16000)
    meta = audio_info(path)
    assert (meta.sample_rate, meta.num_frames, meta.bits_per_sample) == (16000, 8000, 16)
    y, _ = read_audio(path)
    assert torch.allclose(x, y, atol=1 / (1 << 15))


def test_load_audio_resamples_and_reports_original_rate(tmp_path):
    path = str(tmp_path / "a.wav")
    write_audio(path, _sine(), 16000)
    y, meta = load_audio(path, sr=8000, verbose=False)
    assert meta.sample_rate == 16000
    assert y.shape == (1, 4000) and y.is_contiguous()


def test_read_audio_frame_window(tmp_path):
    path = str(tmp_path / "a.wav")
    x = _sine()
    write_audio(path, x, 16000)
    y, _ = read_audio(path, frame_offset=100, num_frames=50)
    assert torch.equal(y, x[:, 100:150])


@pytest.mark.parametrize("fmt", ["flac", "vorbis"])
def test_in_memory_decode_of_dataset_codecs(fmt):
    # prepare_data.py stores encoded samples as bytes that the dataloader decodes again.
    pytest.importorskip("h5py")  # imported by prepare_data
    from df.scripts.prepare_data import encode

    x = (_sine() * (1 << 15)).to(torch.int16)
    buf = encode(x, 16000, fmt, compression=5).tobytes()
    y, sr = read_audio(io.BytesIO(buf))
    assert sr == 16000 and y.shape[0] == 1
    assert abs(y.shape[1] - x.shape[1]) <= (0 if fmt == "flac" else 1024)
    if fmt == "flac":
        assert torch.allclose(y, x.to(torch.float32) / (1 << 15), atol=1e-6)


def test_vorbis_compression_follows_sox_quality_scale(tmp_path):
    x = _sine(n=16000)
    sizes = {}
    for q in (-1, 10):
        path = str(tmp_path / f"q{q}.ogg")
        write_audio(path, x, 16000, format="vorbis", compression=q)
        sizes[q] = (tmp_path / f"q{q}.ogg").stat().st_size
    assert sizes[10] > sizes[-1]
