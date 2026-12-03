from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from augurl.rl import ray_compat, train


def test_ppo_session_uses_distinct_probed_ports_only_during_windows_init(tmp_path, tmp_path_factory, monkeypatch):
    # A Ray upgrade that removes this hook needs review, even though startup falls back.
    original = ray_compat.ray_port_allocator()
    assert callable(original)
    monkeypatch.setattr(ray_compat, "sys", SimpleNamespace(platform="win32"))
    node = SimpleNamespace(node_ip_address="127.0.0.1")

    def check_start(**kwargs):
        allocate = ray_compat.ray_port_allocator()
        assert allocate is not original
        with patch.object(ray_compat.socket, "socket") as socket_factory:
            bind = socket_factory.return_value.__enter__.return_value.bind
            bind.side_effect = [OSError("port unavailable"), None, None]
            first = allocate(node)
            second = allocate(node)
        rejected, probed_first, probed_second = [call.args[0] for call in bind.call_args_list]
        assert rejected[1] not in (first, second)
        assert probed_first == ("", first)
        assert probed_second == ("", second)
        assert 0 < first < 49152
        assert 0 < second < 49152
        assert first != second

    ray = Mock()
    ray.is_initialized.return_value = False
    ray.init.side_effect = check_start
    monkeypatch.setattr(train, "ray", ray)
    monkeypatch.setattr(train, "PPO", Mock())
    monkeypatch.setattr(train, "ppo_storage", Mock())
    parent = tmp_path_factory.mktemp("t")
    monkeypatch.setattr(train.tempfile, "gettempdir", lambda: str(parent))
    with train.ppo_session(SimpleNamespace(num_env_runners=0), tmp_path):
        ray.init.assert_called_once()
        assert ray_compat.ray_port_allocator() is original


def test_windows_hook_restored_on_exception(monkeypatch):
    monkeypatch.setattr(ray_compat, "sys", SimpleNamespace(platform="win32"))
    original = ray_compat.ray_port_allocator()
    with pytest.raises(RuntimeError, match="scope interrupted"), ray_compat.windows_ray_start_ports():
        assert ray_compat.ray_port_allocator() is not original
        raise RuntimeError("scope interrupted")
    assert ray_compat.ray_port_allocator() is original


@pytest.mark.parametrize(("platform", "hook_present"), [("win32", False), ("linux", True)])
def test_ray_keeps_its_own_port_selection(platform, hook_present, monkeypatch):
    original = ray_compat.ray_port_allocator()
    if not hook_present:
        monkeypatch.setattr(ray_compat, "Node", type("NodeWithoutPortHook", (), {}))
    monkeypatch.setattr(ray_compat, "sys", SimpleNamespace(platform=platform))
    expected = original if hook_present else None
    with ray_compat.windows_ray_start_ports():
        assert ray_compat.ray_port_allocator() is expected
    assert ray_compat.ray_port_allocator() is expected
