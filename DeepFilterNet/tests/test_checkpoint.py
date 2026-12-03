import pickle

import pytest
import torch
from torch import nn

from df.checkpoint import read_cp, write_cp
from df.config import config


class _Payload:
    """Stands in for a malicious pickled object inside a checkpoint."""


def test_checkpoint_roundtrip(tmp_path):
    config.use_defaults(allow_reload=True)
    src = nn.Linear(3, 2)
    write_cp(src, "model", str(tmp_path), epoch=1)
    dst = nn.Linear(3, 2)
    assert read_cp(dst, "model", str(tmp_path)) == 1
    for a, b in zip(src.state_dict().values(), dst.state_dict().values()):
        assert torch.equal(a, b)


def test_checkpoint_rejects_pickled_objects(tmp_path):
    # Checkpoints come from downloaded model archives, so arbitrary pickles must not be executed.
    torch.save({"weight": _Payload()}, tmp_path / "model_1.ckpt")
    with pytest.raises(pickle.UnpicklingError):
        read_cp(nn.Linear(3, 2), "model", str(tmp_path))
