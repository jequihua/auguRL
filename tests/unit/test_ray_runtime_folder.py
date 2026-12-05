import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from augurl.rl import train


def _folder(parent, name, mark=True):
    folder = parent / name
    (folder / "logs").mkdir(parents=True)
    (folder / "logs" / "raylet.out").write_bytes(b"raylet log")
    (folder / "keep.log").write_bytes(b"driver log")
    if mark:
        (folder / "augurl-ended").touch()
    return folder


def _contents(folder):
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() if path.is_file() else None for path in folder.rglob("*")
    }


@pytest.fixture
def parent(tmp_path_factory, monkeypatch):
    folder = tmp_path_factory.mktemp("t")
    monkeypatch.setattr(train.tempfile, "gettempdir", lambda: str(folder))
    return folder


def test_only_marked_runtime_folders_are_removed(parent, monkeypatch):
    monkeypatch.setattr(train.sys, "platform", "win32")
    ended = _folder(parent, "ar-aaaaaaaa")
    interrupted = _folder(parent, "ar-abcdefgh.gone")
    held = _folder(parent, "ar-cccccccc")
    directory_mark = _folder(parent, "ar-eeeeeeee", mark=False)
    (directory_mark / "augurl-ended").mkdir()
    kept = [
        held,
        directory_mark,
        _folder(parent, "ar-bbbbbbbb", mark=False),
        _folder(parent, "ar-ijklmnop.gone", mark=False),
        _folder(parent, "ar-Projekt1"),
        _folder(parent, "ar-abcdefghi"),
        _folder(parent, "ar-abcdefgh.gone.gone"),
    ]
    plain_file = parent / "ar-dddddddd"
    plain_file.write_bytes(b"a file")
    before = {folder: _contents(folder) for folder in kept}
    rename = os.rename

    def refuse_one(source, target):
        if Path(source) == held:
            raise PermissionError(13, "held", str(source))
        rename(source, target)

    monkeypatch.setattr(train.os, "rename", refuse_one)
    with train.ray_runtime_directory() as directory:
        assert Path(directory).parent == parent
        assert not ended.exists()
        assert not interrupted.exists()
        assert {folder: _contents(folder) for folder in kept} == before
        assert plain_file.read_bytes() == b"a file"
        assert set(parent.iterdir()) == {Path(directory), plain_file, *kept}


def test_a_deep_ended_folder_does_not_prevent_other_removals(tmp_path, monkeypatch):
    deep = tmp_path / "ar-aaaaaaaa"
    other = tmp_path / "ar-bbbbbbbb"
    for folder in (deep, other):
        folder.mkdir()
        (folder / "augurl-ended").touch()
        (folder / "keep.log").write_bytes(b"driver log")

    gone = deep.with_suffix(".gone")
    remove_tree = train.shutil.rmtree

    def refuse_deep(path, **options):
        if Path(path).parent == gone:
            raise RecursionError
        remove_tree(path, **options)

    monkeypatch.setattr(train.shutil, "rmtree", refuse_deep)
    train._remove_ended_folders(tmp_path)
    assert not deep.exists()
    assert _contents(gone) == {"augurl-ended": b"", "keep.log": b"driver log"}
    assert not other.exists()
    assert not other.with_suffix(".gone").exists()


def test_only_a_successful_runtime_marks_its_remaining_folder(parent, monkeypatch):
    monkeypatch.setattr(train.sys, "platform", "win32")
    monkeypatch.setattr(train.shutil, "rmtree", Mock())
    on_error = Mock()
    with pytest.raises(RuntimeError, match="training failed"), train.ray_runtime_directory(on_error) as failed:
        raise RuntimeError("training failed")
    assert Path(failed).is_dir()
    assert not (Path(failed) / "augurl-ended").exists()
    on_error.assert_called_once_with(failed)

    with train.ray_runtime_directory(on_error) as ended:
        assert not (Path(ended) / "augurl-ended").exists()
    assert (Path(ended) / "augurl-ended").read_bytes() == b""
    on_error.assert_called_once_with(failed)


def test_linux_runtime_neither_clears_earlier_folders_nor_marks_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(train.sys, "platform", "linux")
    monkeypatch.setattr(train.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    monkeypatch.setattr(train.shutil, "rmtree", Mock())
    with patch.object(train, "_remove_ended_folders") as clear:
        with train.ray_runtime_directory() as directory:
            assert Path(directory) == tmp_path
        clear.assert_not_called()
    assert not (tmp_path / "augurl-ended").exists()


if sys.platform == "win32":

    def test_windows_keeps_a_held_log_until_its_process_exits(parent):
        ended = _folder(parent, "ar-aaaaaaaa")
        before = _contents(ended)
        log = ended / "logs" / "raylet.out"
        hold_log = "import sys\nwith open(sys.argv[1], 'rb'):\n    print('ready', flush=True)\n    sys.stdin.read(1)\n"
        with subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", hold_log, str(log)],
            cwd=parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as child:
            assert child.stdout.readline() == "ready\n"
            with train.ray_runtime_directory():
                assert _contents(ended) == before
        assert child.returncode == 0
        with train.ray_runtime_directory():
            assert not ended.exists()
            assert not (parent / "ar-aaaaaaaa.gone").exists()


@pytest.mark.parametrize(
    ("function", "held", "left"),
    [
        ("unlink", "keep.log", {"augurl-ended": b"", "keep.log": b"driver log"}),
        ("unlink", "raylet.out", {"augurl-ended": b"", "logs": None, "logs/raylet.out": b"raylet log"}),
        ("rmdir", "ar-aaaaaaaa.gone", {"augurl-ended": b""}),
    ],
)
def test_a_removal_cut_short_keeps_the_mark_for_a_later_launch(parent, monkeypatch, function, held, left):
    monkeypatch.setattr(train.sys, "platform", "win32")
    _folder(parent, "ar-aaaaaaaa")
    gone = parent / "ar-aaaaaaaa.gone"
    remove = getattr(os, function)

    def refuse_one(path, **options):
        if Path(path).name == held:
            assert (gone / "augurl-ended").is_file() == (function == "unlink")
            raise PermissionError(13, "held", str(path))
        remove(path, **options)

    with monkeypatch.context() as patched:
        patched.setattr(train.os, function, refuse_one)
        with train.ray_runtime_directory():
            assert _contents(gone) == left
    with train.ray_runtime_directory():
        assert not gone.exists()
