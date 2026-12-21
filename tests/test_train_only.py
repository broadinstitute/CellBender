"""--train-only: stop after training, then finish from the checkpoint in a second run."""

import os
import tarfile

import pytest

from cellbender.base_cli import get_populated_argparser
from cellbender.remove_background.cli import CLI


def _args(h5_file, out, *extra):
    argv = [
        "remove-background",
        "--input",
        str(h5_file.name),
        "--output",
        str(out),
        "--epochs",
        "5",
        *extra,
    ]
    return CLI.validate_args(args=get_populated_argparser().parse_args(argv))


def test_train_only_rejects_naive_model(tmpdir_factory, h5_v3_file):
    tmp_dir = tmpdir_factory.mktemp("data")
    os.chdir(tmp_dir)
    with pytest.raises(ValueError, match="--train-only"):
        _args(h5_v3_file, tmp_dir.join("out.h5"), "--model", "naive", "--train-only")


def test_train_only_writes_checkpoint_and_no_outputs(tmpdir_factory, h5_v3_file):
    tmp_dir = tmpdir_factory.mktemp("data")
    os.chdir(tmp_dir)
    out = tmp_dir.join("out.h5")

    CLI.run(args=_args(h5_v3_file, out, "--train-only", "--checkpoint", "ckpt.tar.gz"))

    assert os.path.getsize("ckpt.tar.gz") > 0
    with tarfile.open("ckpt.tar.gz") as tar:
        assert any(n.endswith("_model.state_dict.torch") for n in tar.getnames())
    assert not out.exists()
    assert not os.path.exists(str(out)[:-3] + "_filtered.h5")


def test_second_run_resumes_from_train_only_checkpoint(tmpdir_factory, h5_v3_file):
    """Stage 2 (same args, no --train-only) must load the checkpoint, not retrain."""
    tmp_dir = tmpdir_factory.mktemp("data")
    os.chdir(tmp_dir)
    out = tmp_dir.join("out.h5")

    CLI.run(args=_args(h5_v3_file, out, "--train-only", "--checkpoint", "ckpt.tar.gz"))
    # train_only is excluded from the workflow hash, so no --force-use-checkpoint is needed here
    # (it is needed when --cuda differs between the two runs).
    CLI.run(args=_args(h5_v3_file, out, "--checkpoint", "ckpt.tar.gz"))

    assert out.exists()
    assert os.path.exists(str(out)[:-3] + "_filtered.h5")
