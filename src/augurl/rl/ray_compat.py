"""The private Ray interfaces needed by direct training sessions and their smoke test."""

import copy
import secrets
import socket
import sys
from contextlib import contextmanager
from itertools import chain
from threading import RLock
from typing import cast

from ray._private import worker
from ray._private.node import Node
from ray.train._internal.storage import StorageContext

_windows_start_lock = RLock()


def ray_port_allocator():
    """Return Ray's current port hook, or None when the installed version has none."""
    return getattr(Node, "_get_unused_port", None)


@contextmanager
def windows_ray_start_ports():
    """Choose distinct TCP endpoints while Ray starts the local Plasma store and raylet."""
    if sys.platform != "win32":
        yield
        return

    # The hook belongs to the class. Overlapping starts must restore it in order.
    with _windows_start_lock:
        original = ray_port_allocator()
        if original is None:
            yield
            return

        # High user ports avoid common services and stay below Windows' dynamic range.
        ports = range(32000, 49152)
        first = secrets.choice(ports)
        candidates = chain(range(first, ports.stop), range(ports.start, first))

        def choose_port(self, allocated_ports=None):
            family = socket.AF_INET6 if ":" in self.node_ip_address else socket.AF_INET
            for port in candidates:
                if allocated_ports and port in allocated_ports:
                    continue
                with socket.socket(family, socket.SOCK_STREAM) as probe:
                    try:
                        probe.bind(("", port))
                    except OSError:
                        continue
                return port
            raise OSError("No available TCP port for the local Ray endpoints")

        Node._get_unused_port = choose_port
        try:
            yield
        finally:
            Node._get_unused_port = original


# Read against Ray 2.60.0. Keep these accesses here when reviewing a Ray upgrade.
def check_local_node(driver_node_id):
    """Refuse a driver that joined a different node from the one Ray just started."""
    node = worker._global_node
    if node is None:
        raise RuntimeError("Ray started without a local node for training")
    if node.node_id != driver_node_id:
        raise RuntimeError(f"Ray driver joined node {driver_node_id} instead of the local node {node.node_id}")


def training_storage(directory):
    """Keep direct training output in its caller-owned directory.

    Ray 2.60.0's Trainable accepts StorageContext but no logger_creator or
    public storage-path argument. Tune's public RunConfig.storage_path applies
    to Tuner runs, not the direct Algorithm.train loop used here.
    """
    return StorageContext(directory.as_posix(), "training", trial_dir_name="algorithm")


def local_runtime_processes():
    """Snapshot this local runtime's Popen handles for the shutdown assertion.

    Ray's public shutdown(wait_for_processes=True) owns cleanup, but exposes
    no process handles to independently check that the owned children exited.
    Call before shutdown, while training_session owns an initialized local runtime.
    """
    node = cast(Node, worker._global_node)  # Ray sets the node during init and only clears it on shutdown.
    return [info.process for infos in node.all_processes.values() for info in infos]


def discard_failed_episode_metrics(env_runner, failed):
    """Remove unscored episodes from Ray 2.60's separate return-statistics queue."""
    env_runner._done_episodes_for_metrics[:] = [
        episode for episode in env_runner._done_episodes_for_metrics if episode.id_ not in failed
    ]


@contextmanager
def capture_learner_episodes(algorithm, episodes):
    """Observe the actual learner input in the PPO smoke test, restoring on exit."""
    learner = algorithm.learner_group._learner
    original = learner._make_batch_if_necessary

    def capture(training_data):
        episodes.extend(copy.deepcopy(training_data.episodes))
        return original(training_data=training_data)

    learner._make_batch_if_necessary = capture
    try:
        yield
    finally:
        learner._make_batch_if_necessary = original
