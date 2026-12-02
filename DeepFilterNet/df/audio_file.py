"""Audio file I/O on top of soundfile.

torchaudio >= 2.9 dropped `info` and `AudioMetaData` and routes `load`/`save` through torchcodec and
FFmpeg. soundfile reads and writes the formats DeepFilterNet needs (wav, flac, ogg/vorbis) with the
same sample values and no system libraries, so all file and in-memory audio I/O goes through here.
"""

from dataclasses import dataclass
from os import PathLike
from typing import BinaryIO, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
from torch import Tensor

AudioSource = Union[str, PathLike, BinaryIO]


@dataclass
class AudioMetaData:
    sample_rate: int
    num_frames: int
    num_channels: int
    bits_per_sample: int
    encoding: str


_BITS = {"PCM_U8": 8, "PCM_S8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32}


def audio_info(file: AudioSource) -> AudioMetaData:
    info = sf.info(file)
    return AudioMetaData(
        sample_rate=info.samplerate,
        num_frames=info.frames,
        num_channels=info.channels,
        bits_per_sample=_BITS.get(info.subtype, 0),
        encoding=info.subtype,
    )


def read_audio(
    file: AudioSource,
    normalize: bool = True,
    frame_offset: int = 0,
    num_frames: int = -1,
    channels_first: bool = True,
) -> Tuple[Tensor, int]:
    """Reads an audio file or file-like object to a tensor of shape [C, T] and its sampling rate.

    With `normalize=True` the result is float32 in [-1, 1]. Otherwise the integer samples are
    returned as int16 for sources up to 16 bit (including vorbis) and as int32 above.
    """
    dtype = "float32"
    if not normalize:
        dtype = "int16" if audio_info(file).bits_per_sample <= 16 else "int32"
        if hasattr(file, "seek"):
            file.seek(0)  # type: ignore[union-attr]
    x, sr = sf.read(file, frames=num_frames, start=frame_offset, dtype=dtype, always_2d=True)
    x = torch.from_numpy(np.ascontiguousarray(x.T if channels_first else x))
    return x, sr


def write_audio(
    file: str,
    audio: Union[Tensor, np.ndarray],
    sr: int,
    format: Optional[str] = None,
    compression: Optional[int] = None,
    bits_per_sample: Optional[int] = None,
):
    """Writes a [C, T] tensor. Floats are stored as 32-bit float wav, int16 as PCM16.

    `compression` follows the sox convention of the former torchaudio backend: vorbis quality
    -1..10 (higher is better) and flac level 0..8.
    """
    audio = torch.as_tensor(audio)
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    is_float = audio.is_floating_point()
    if is_float:
        audio = audio.to(torch.float32)
    kwargs = {}
    fmt = None if format is None else format.upper()
    if fmt in ("VORBIS", "OGG"):
        fmt, subtype = "OGG", "VORBIS"
        if compression is not None:
            kwargs["compression_level"] = min(1.0, 1 - compression / 10)
    elif fmt == "FLAC":
        subtype = "PCM_24" if bits_per_sample == 24 else "PCM_16"
        if compression is not None:
            kwargs["compression_level"] = min(1.0, compression / 8)
    else:
        subtype = {torch.int32: "PCM_32"}.get(audio.dtype, "FLOAT" if is_float else "PCM_16")
    sf.write(file, audio.numpy().T, sr, subtype=subtype, format=fmt, **kwargs)
