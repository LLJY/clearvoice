#!/usr/bin/env python3

import copy
import hashlib
import io
import json
import re
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import Mock, call, patch

import clearvoice


def _config():
    return copy.deepcopy(clearvoice.DEFAULT_CONFIG)


def _bare_tray(manager):
    tray = object.__new__(clearvoice.ClearVoiceTray)
    tray.pipeline = manager
    tray.config = _config()
    tray._pw_monitor = None
    tray._route_probe_pending = False
    tray._route_restart_pending = False
    tray._route_event_pending = False
    tray._mic_event_pending = False
    tray._mic_event_deferred = False
    tray._route_event_deferred = False
    tray._health_restart_pending = False
    tray._quitting = False
    tray._enable_converge_lock = threading.Lock()
    tray._enable_converge_running = False
    tray._enable_replay_mic = False
    tray._enable_converge_thread = None
    tray._mi_enable = Mock()
    tray._update_icon = Mock()
    tray._update_status = Mock()
    tray._sync_speaker_menu = Mock()
    return tray


SPEAKERS_DIR = Path(clearvoice.__file__).parent / "speakers"


def _framework_profile():
    profiles = clearvoice.load_speaker_profiles((SPEAKERS_DIR,))
    return next(profile for profile in profiles if profile.id == "framework-13-pro")


def _load_config_file(saved: dict) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        config_path = Path(directory) / "config.json"
        config_path.write_text(json.dumps(saved))
        with patch.object(clearvoice, "CONFIG_FILE", config_path):
            return clearvoice.load_config()


def _node(name, node_id=1, client_id=7):
    props = {
        "node.name": name,
        "media.class": "Audio/Source",
        "client.id": client_id,
    }
    return {"id": node_id, "type": "PipeWire:Interface:Node", "info": {"props": props}}


def _client(pid, client_id=7):
    return {
        "id": client_id,
        "type": "PipeWire:Interface:Client",
        "info": {"props": {"application.process.id": pid}},
    }


def _output_port(node_id, channel):
    return {
        "type": "PipeWire:Interface:Port",
        "info": {
            "direction": "output",
            "props": {
                "node.id": node_id,
                "port.direction": "out",
                "audio.channel": channel,
            },
        },
    }


def _managed_link_graph(linked=(), include_filter=False, filter_linked=()):
    objects = [_node("mic", 1), _node("clearvoice_ec_capture", 2)]
    for node_id, names, direction, first_id in (
        (1, ("capture_FL", "capture_FR"), "out", 10),
        (2, ("input_FL", "input_FR"), "in", 20),
    ):
        for index, name in enumerate(names):
            channel = name.rsplit("_", 1)[-1]
            objects.append(
                {
                    "id": first_id + index,
                    "type": "PipeWire:Interface:Port",
                    "info": {
                        "direction": direction,
                        "props": {
                            "node.id": node_id,
                            "port.name": name,
                            "port.direction": direction,
                            "audio.channel": channel,
                        },
                    },
                }
            )
    links = []
    for index, channel in enumerate(linked):
        port_index = 0 if channel == "FL" else 1
        links.append((10 + port_index, 20 + port_index))
    if include_filter:
        objects.extend((_node(clearvoice.EC_SOURCE_NAME, 3), _node("clearvoice_capture", 4)))
        objects.extend(
            (
                {
                    "id": 30,
                    "type": "PipeWire:Interface:Port",
                    "info": {
                        "direction": "out",
                        "props": {
                            "node.id": 3,
                            "port.name": "capture_MONO",
                            "port.direction": "out",
                        },
                    },
                },
                {
                    "id": 40,
                    "type": "PipeWire:Interface:Port",
                    "info": {
                        "direction": "in",
                        "props": {
                            "node.id": 4,
                            "port.name": "input_MONO",
                            "port.direction": "in",
                        },
                    },
                },
            )
        )
        if "MONO" in filter_linked:
            links.append((30, 40))
    for index, (output_id, input_id) in enumerate(links):
        objects.append(
            {
                "id": 50 + index,
                "type": "PipeWire:Interface:Link",
                "info": {"output-port-id": output_id, "input-port-id": input_id},
            }
        )
    return objects


def test_repeated_health_failures_queue_one_restart_until_it_finishes():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    tray = _bare_tray(manager)
    release = threading.Event()
    restarts = []

    def restart():
        restarts.append(1)
        assert release.wait(2)
        return True, "restarted"

    with (
        patch.object(manager, "check_health", return_value=False),
        patch.object(manager, "restart", side_effect=restart),
        patch.object(clearvoice.GLib, "idle_add"),
    ):
        for _ in range(4):  # liveness ticks while the first restart is blocked
            tray._on_health_tick()
        time.sleep(0.1)
        assert len(restarts) == 1 and tray._health_restart_pending
        release.set()
        deadline = time.monotonic() + 2
        while tray._health_restart_pending and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not tray._health_restart_pending
        tray._on_health_tick()  # a later failure may restart again
        deadline = time.monotonic() + 2
        while len(restarts) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
    assert len(restarts) == 2


def test_orphan_cleanup_only_matches_our_pipewire_children():
    import re

    pattern = re.compile(clearvoice.ORPHAN_PROCESS_PATTERN)
    assert pattern.search("pipewire -c /run/user/1000/clearvoice/filter-chain.conf")
    assert pattern.search(
        "pipewire -c /home/u/.local/share/clearvoice/speaker-chain.conf"
    )
    # A shell or editor whose command line merely mentions the path must survive.
    assert not pattern.search(
        "/bin/zsh -c pgrep -f '^pipewire -c' /run/user/1000/clearvoice/x.conf"
    )
    assert not pattern.search("nvim /run/user/1000/clearvoice/filter-chain.conf")
    with patch.object(clearvoice.subprocess, "run") as run, patch.object(
        clearvoice.os, "kill"
    ):
        run.return_value = Mock(stdout="")
        clearvoice.PipelineManager._cleanup_orphans()
    command = run.call_args.args[0]
    assert command[:3] == ["pgrep", "-u", str(clearvoice.os.getuid())]
    assert command[-1] == clearvoice.ORPHAN_PROCESS_PATTERN


def test_clamp_percent():
    assert clearvoice._clamp_percent(-1, 70) == 0
    assert clearvoice._clamp_percent(101, 70) == 100
    assert clearvoice._clamp_percent("bad", 70) == 70


def test_mic_spacing_is_clamped_and_pre_1_0_settings_carry_over():
    assert _config()["beamforming"] == {"enabled": False, "mic_spacing_mm": 50}
    for saved, spacing in (
        ({"preset": "laptop-dual-75mm", "custom_geometry": None}, 75),
        ({"preset": "webcam-stereo"}, 100),
        ({"preset": "custom", "custom_geometry": "-0.034,0,0,0.034,0,0"}, 68),
        ({"preset": "custom", "custom_geometry": "garbage"}, 50),
        ({"mic_spacing_mm": 2000}, 500),
        ({"mic_spacing_mm": "nan"}, 50),
    ):
        loaded = _load_config_file({"beamforming": saved})["beamforming"]
        assert loaded == {"enabled": False, "mic_spacing_mm": spacing}, saved
    speakers = _load_config_file(
        {"speaker_enhancement": {"enabled": True, "virtual_bass": True}}
    )["speaker_enhancement"]
    assert speakers == {"enabled": True, "options": {"framework-13-pro": {"virtual-bass": True}}}


def test_echo_cancel_config_uses_modern_aec_and_beamformer_args():
    aec_conf = clearvoice._pw_conf_echo_cancel(monitor_mode=True)
    bf_conf = clearvoice._pw_conf_echo_cancel(beamforming=True, mic_spacing_mm=60)

    for arg in (
        "webrtc.noise_suppression=false",
        "webrtc.high_pass_filter=false",
        "webrtc.gain_control=false",
        "webrtc.voice_detection=false",
        "webrtc.transient_suppression=false",
    ):
        assert arg in aec_conf
        assert arg in bf_conf
    assert "beamforming=0" not in aec_conf
    assert "webrtc.beamforming=true" in bf_conf
    assert "webrtc.mic-geometry=[[-0.03,0.0,0.0],[0.03,0.0,0.0]]" in bf_conf
    assert "webrtc.target-direction=[1.5707963,0,1]" in bf_conf
    for prop in (
        "audio.rate = 48000",
        "audio.channels = 2",
        "audio.position = [ FL FR ]",
        "stream.dont-remix = true",
    ):
        assert prop in bf_conf
    assert bf_conf.count("node.autoconnect = false") == 2


def test_pipewire_monitor_tracks_external_virtual_mic_links():
    callback = Mock()
    monitor = clearvoice.PipeWireMonitor(callback)
    objects = [
        _node("clearvoice_source", node_id=1),
        {
            "id": 2,
            "type": "PipeWire:Interface:Node",
            "info": {"props": {"node.name": "Recorder"}},
        },
        {
            "id": 3,
            "type": "PipeWire:Interface:Port",
            "info": {
                "props": {
                    "node.id": 1,
                    "port.direction": "out",
                    "audio.channel": "FL",
                }
            },
        },
        {
            "id": 4,
            "type": "PipeWire:Interface:Port",
            "info": {"props": {"node.id": 2, "port.direction": "in"}},
        },
        {
            "id": 5,
            "type": "PipeWire:Interface:Link",
            "info": {"output-port-id": 3, "input-port-id": 4},
        },
    ]
    with patch.object(clearvoice.GLib, "idle_add", side_effect=lambda fn, value: fn(value)):
        monitor._check_diff(json.dumps(objects).encode())
        assert monitor.nodes_active
        monitor._check_diff(
            json.dumps([{"id": 5, "type": None, "info": None}]).encode()
        )
        assert not monitor.nodes_active
    assert [item.args[0] for item in callback.call_args_list] == [True, False]


def test_pipewire_monitor_requests_reconcile_for_echo_cancel_link_changes():
    def graph(target_name):
        return [
            _node("clearvoice_source", 1),
            _node(target_name, 2),
            {
                "id": 3,
                "type": "PipeWire:Interface:Port",
                "info": {"props": {"node.id": 1, "port.direction": "out"}},
            },
            {
                "id": 4,
                "type": "PipeWire:Interface:Port",
                "info": {"props": {"node.id": 2, "port.direction": "in"}},
            },
            {
                "id": 5,
                "type": "PipeWire:Interface:Link",
                "info": {"output-port-id": 3, "input-port-id": 4},
            },
        ]

    removed = [{"id": 5, "type": None, "info": None}]
    active_reconcile = Mock()
    active = clearvoice.PipeWireMonitor(
        Mock(), on_links_changed=active_reconcile
    )
    standby_reconcile = Mock()
    standby = clearvoice.PipeWireMonitor(
        Mock(), on_links_changed=standby_reconcile
    )
    relink_reconcile = Mock()
    relinked = clearvoice.PipeWireMonitor(Mock(), on_links_changed=relink_reconcile)
    with patch.object(clearvoice.GLib, "idle_add"):
        active._check_diff(json.dumps(graph("Recorder")).encode())
        assert active.nodes_active
        active._check_diff(json.dumps(removed).encode())

        standby._check_diff(json.dumps(graph("clearvoice_capture")).encode())
        assert not standby.nodes_active
        standby._check_diff(json.dumps(removed).encode())

        # An echo-cancel input linked while idle (e.g. relinked by the session manager).
        relinked._check_diff(json.dumps(graph("clearvoice_ec_sink")).encode())
        assert not relinked.nodes_active

    active_reconcile.assert_called_once_with()
    standby_reconcile.assert_not_called()
    relink_reconcile.assert_called_once_with()


def test_pipewire_monitor_parses_its_stream_and_restarts_after_pw_dump_exits():
    first = [_node("alsa_input.mic", 7)]
    second = [_node("alsa_input.usb", 8)]
    stream = (json.dumps(first, indent=2) + "\n" + json.dumps(second, indent=2) + "\n").encode()
    resync = Mock()
    monitor = clearvoice.PipeWireMonitor(Mock(), on_links_changed=resync)
    monitor._enabled = True
    monitor._resync_links = True  # as after a restart
    monitor._proc = Mock(stdout=io.BytesIO(stream))
    with (
        patch.object(clearvoice.GLib, "idle_add"),
        patch.object(clearvoice.GLib, "timeout_add_seconds") as timeout,
    ):
        monitor._read_loop()
    assert set(monitor._objects) == {7, 8}
    resync.assert_called_once_with()  # links reconciled once, after the first full dump
    timeout.assert_called_once_with(clearvoice.MONITOR_RESTART_SECONDS, monitor._restart)
    with patch.object(monitor, "_spawn_locked") as spawn:
        assert monitor._restart() is False
        monitor.stop()
        assert monitor._restart() is False  # quit won the race: no new pw-dump
    spawn.assert_called_once_with()
    assert monitor._resync_links


def test_deepfilter_worker_detection_and_rtkit_promotion():
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    ps_result = Mock(
        returncode=0,
        stdout="100 pipewire TS\n101 module-rt TS\n102 data-loop.0 RR\n103 pipewire TS\n",
    )
    rtkit_result = Mock(returncode=0, stderr="")
    with patch.object(
        clearvoice.subprocess,
        "run",
        side_effect=[ps_result, rtkit_result, ps_result],
    ) as run, patch.object(
        clearvoice.os,
        "sched_getscheduler",
        # RTKit reports SCHED_RR with SCHED_RESET_ON_FORK set.
        side_effect=[
            clearvoice.os.SCHED_OTHER,
            clearvoice.os.SCHED_RR | clearvoice.os.SCHED_RESET_ON_FORK,
        ],
    ), patch.object(
        clearvoice.os,
        "sched_getparam",
        side_effect=[Mock(sched_priority=0), Mock(sched_priority=10)],
    ), patch.object(
        clearvoice,
        "_deepfilter_worker_runtime_ns",
        side_effect=[0, 1_000_000],
    ), patch.object(
        clearvoice.time, "monotonic", side_effect=lambda: clock[0]
    ), patch.object(
        clearvoice.time, "sleep", side_effect=sleep
    ):
        assert clearvoice.promote_deepfilter_worker(100) == 103
    rtkit_call = next(
        call for call in run.call_args_list if call.args[0][0] == "busctl"
    )
    assert rtkit_call.args[0][-3:] == ["100", "103", "10"]


def test_deepfilter_accepts_verified_rt_worker_without_repromoting():
    ps_result = Mock(
        returncode=0, stdout="100 pipewire TS\n101 pipewire RR\n"
    )
    with (
        patch.object(clearvoice.subprocess, "run", return_value=ps_result) as run,
        patch.object(
            clearvoice.os,
            "sched_getscheduler",
            return_value=clearvoice.os.SCHED_RR | clearvoice.os.SCHED_RESET_ON_FORK,
        ),
        patch.object(
            clearvoice.os, "sched_getparam", return_value=Mock(sched_priority=10)
        ),
        patch.object(clearvoice.log, "debug") as debug,
    ):
        assert clearvoice.promote_deepfilter_worker(100) == 101
    assert run.call_count == 1
    assert run.call_args.args[0][0] == "ps"
    debug.assert_called_once_with(
        "DeepFilter worker %d already uses SCHED_RR %d", 101, 10
    )


def test_deepfilter_retries_worker_discovery_and_excludes_graph_threads():
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    empty = Mock(
        returncode=0,
        stdout="100 pipewire TS\n101 module-rt RR\n102 data-loop.0 TS\n",
    )
    worker = Mock(
        returncode=0,
        stdout=(
            "100 pipewire TS\n101 module-rt RR\n"
            "102 data-loop.0 TS\n103 pipewire TS\n"
        ),
    )
    rtkit_result = Mock(returncode=0, stderr="")
    with (
        patch.object(
            clearvoice.subprocess,
            "run",
            side_effect=[empty, worker, rtkit_result, worker],
        ),
        patch.object(clearvoice.time, "monotonic", side_effect=lambda: clock[0]),
        patch.object(clearvoice.time, "sleep", side_effect=sleep),
        patch.object(
            clearvoice,
            "_deepfilter_worker_runtime_ns",
            side_effect=[0, 1_000_000],
        ),
        patch.object(
            clearvoice.os,
            "sched_getscheduler",
            side_effect=[clearvoice.os.SCHED_OTHER, clearvoice.os.SCHED_RR],
        ),
        patch.object(
            clearvoice.os,
            "sched_getparam",
            side_effect=[Mock(sched_priority=0), Mock(sched_priority=10)],
        ),
    ):
        assert clearvoice.promote_deepfilter_worker(100, timeout=1) == 103


def test_named_clearvoice_worker_is_promoted_without_the_idle_gate():
    worker = Mock(returncode=0, stdout="100 pipewire TS\n104 cv-dsp-worker TS\n")
    rtkit_result = Mock(returncode=0, stderr="")
    with (
        patch.object(
            clearvoice.subprocess, "run", side_effect=[worker, rtkit_result, worker]
        ) as run,
        patch.object(clearvoice, "_deepfilter_worker_runtime_ns") as schedstat,
        patch.object(
            clearvoice.os,
            "sched_getscheduler",
            side_effect=[clearvoice.os.SCHED_OTHER, clearvoice.os.SCHED_RR],
        ),
        patch.object(
            clearvoice.os,
            "sched_getparam",
            side_effect=[Mock(sched_priority=0), Mock(sched_priority=10)],
        ),
    ):
        assert (
            clearvoice.promote_deepfilter_worker(100, worker_name="cv-dsp-worker")
            == 104
        )
    schedstat.assert_not_called()
    assert "MakeThreadRealtimeWithPID" in run.call_args_list[1].args[0]


def test_deepfilter_waits_for_idle_schedstat_window_before_rtkit_promotion():
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    ps_result = Mock(returncode=0, stdout="100 pipewire TS\n101 pipewire TS\n")
    rtkit_result = Mock(returncode=0, stderr="")
    with (
        patch.object(
            clearvoice.subprocess,
            "run",
            side_effect=[ps_result, ps_result, rtkit_result, ps_result],
        ) as run,
        patch.object(
            clearvoice.os,
            "sched_getscheduler",
            side_effect=[
                clearvoice.os.SCHED_OTHER,
                clearvoice.os.SCHED_OTHER,
                clearvoice.os.SCHED_RR,
            ],
        ),
        patch.object(
            clearvoice.os,
            "sched_getparam",
            side_effect=[
                Mock(sched_priority=0),
                Mock(sched_priority=0),
                Mock(sched_priority=10),
            ],
        ),
        patch.object(
            clearvoice,
            "_deepfilter_worker_runtime_ns",
            side_effect=[0, 180_000_000, 180_000_000, 280_000_000],
        ),
        patch.object(clearvoice.time, "monotonic", side_effect=lambda: clock[0]),
        patch.object(clearvoice.time, "sleep", side_effect=sleep),
    ):
        assert clearvoice.promote_deepfilter_worker(100) == 101

    assert sum(call.args[0][0] == "busctl" for call in run.call_args_list) == 1


def test_deepfilter_skips_rt_promotion_when_schedstat_is_unreadable():
    ps_result = Mock(returncode=0, stdout="100 pipewire TS\n101 pipewire TS\n")
    with (
        patch.object(clearvoice.subprocess, "run", return_value=ps_result) as run,
        patch.object(
            clearvoice.os, "sched_getscheduler", return_value=clearvoice.os.SCHED_OTHER
        ),
        patch.object(
            clearvoice.os, "sched_getparam", return_value=Mock(sched_priority=0)
        ),
        patch.object(clearvoice, "_deepfilter_worker_runtime_ns", return_value=None),
        patch.object(clearvoice.log, "debug") as debug,
    ):
        assert clearvoice.promote_deepfilter_worker(100) is None

    assert run.call_count == 1
    assert run.call_args.args[0][0] == "ps"
    debug.assert_called_once()


def test_deepfilter_promotion_covers_speaker_nc_only_and_headphones():
    cases = []
    speaker = _config()
    speaker["beamforming"]["enabled"] = True
    cases.append((speaker, False))
    nc_only = _config()
    nc_only["speaker_enhancement"]["enabled"] = False
    cases.append((nc_only, False))
    headphones = _config()
    cases.append((headphones, True))

    for config, headphone_mode in cases:
        manager = clearvoice.PipelineManager(config)
        manager._running = True
        manager._headphone_mode = headphone_mode
        manager._mic_demand = True
        manager._fc_proc = Mock(pid=42, poll=Mock(return_value=None))
        with patch.object(
            clearvoice, "promote_deepfilter_worker", return_value=73
        ) as promote:
            manager._reconcile_deepfilter(True, 0, 0)
        promote.assert_called_once()
        assert not promote.call_args.kwargs["should_cancel"]()


def test_deepfilter_rechecks_live_worker_and_cancels_stale_generation():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    manager._mic_demand = True
    manager._fc_proc = Mock(pid=42, poll=Mock(return_value=None))
    with patch.object(clearvoice, "promote_deepfilter_worker", return_value=72) as promote:
        manager._reconcile_deepfilter(True, 0, 0)
    promote.assert_called_once()

    def stale_completion(_pid, should_cancel=None):
        manager._generation += 1
        assert should_cancel()
        return 73

    with patch.object(
        clearvoice, "promote_deepfilter_worker", side_effect=stale_completion
    ) as promote:
        manager._reconcile_deepfilter(True, 0, 0)
    promote.assert_called_once()


def test_active_mic_intent_is_reconciled_after_start_and_restart():
    manager = _active_beamforming_manager()
    manager._running = False
    manager._mic_demand = False
    manager._demand_revision = 0
    links = []

    def start_pipeline():
        manager._generation += 1
        manager._running = True
        return True, "started"

    def stop_pipeline(restore_defaults=True):
        manager._generation += 1
        manager._running = False
        return True, "stopped"

    with (
        patch.object(clearvoice, "pw_dump_objects", return_value=_managed_link_graph()),
        patch.object(
            clearvoice,
            "pw_link_ports",
            side_effect=lambda *args: links.append(args) or True,
        ),
    ):
        assert manager.set_mic_demand(True)
        manager._reconcile_thread.join(2)
        with patch.object(manager, "_start_locked", side_effect=start_pipeline):
            assert manager.start()[0]
            manager._reconcile_thread.join(2)

        manager._running = True
        with (
            patch.object(manager, "_stop_locked", side_effect=stop_pipeline),
            patch.object(manager, "_start_locked", side_effect=start_pipeline),
            patch.object(clearvoice, "pw_wait_for_nodes_gone", return_value=True),
        ):
            assert manager.restart()[0]
            manager._reconcile_thread.join(2)

    assert links == [
        ("mic:capture_FL", "clearvoice_ec_capture:input_FL", True),
        ("mic:capture_FR", "clearvoice_ec_capture:input_FR", True),
        ("mic:capture_FL", "clearvoice_ec_capture:input_FL", True),
        ("mic:capture_FR", "clearvoice_ec_capture:input_FR", True),
    ]
    assert manager._mic_demand


def test_disable_returns_while_pipeline_lifecycle_lock_is_busy():
    config = _config()
    config["noise_cancellation"]["enabled"] = False
    config["beamforming"]["enabled"] = True
    manager = clearvoice.PipelineManager(config)
    tray = _bare_tray(manager)
    manager._running = True
    manager._base_mic_node = "mic"
    item = Mock()
    item.get_active.return_value = False
    query_entered = threading.Event()
    release = threading.Event()
    callback_done = threading.Event()
    real_thread = threading.Thread
    spawned = []

    def blocked_dump(**_kwargs):
        query_entered.set()
        assert release.wait(2)
        return _managed_link_graph()

    def worker_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        spawned.append(thread)
        return thread

    with (
        patch.object(clearvoice.threading, "Thread", side_effect=worker_thread),
        patch.object(clearvoice, "save_config"),
        patch.object(clearvoice.GLib, "idle_add") as idle_add,
        patch.object(clearvoice, "pw_dump_objects", side_effect=blocked_dump),
        patch.object(clearvoice, "pw_link_ports", return_value=True),
        patch.object(manager, "_publish_lock_state", return_value=True),
        patch.object(manager, "_publish_output_volume_lock", return_value=True),
        patch.object(manager, "_restore_previous_defaults"),
    ):
        assert manager.set_mic_demand(True)
        assert query_entered.wait(1)
        callback = real_thread(
            target=lambda: (tray._on_enable(item), callback_done.set())
        )
        callback.start()
        assert callback_done.wait(1)
        release.set()
        callback.join(1)
        for thread in spawned:
            thread.join(2)
    idle_add.assert_called_once_with(tray._finish_enabled_converge, False, True, "")
    assert not manager.running


def test_disable_then_enable_converges_to_latest_enabled_intent():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    tray = _bare_tray(manager)
    stopping = threading.Event()
    release_stop = threading.Event()
    calls = []

    def stop():
        calls.append("stop")
        stopping.set()
        assert release_stop.wait(2)
        manager._running = False
        return True, "stopped"

    def start():
        calls.append("start")
        manager._running = True
        return True, "started"

    disabled = Mock()
    disabled.get_active.return_value = False
    enabled = Mock()
    enabled.get_active.return_value = True
    with (
        patch.object(manager, "stop", side_effect=stop),
        patch.object(manager, "start", side_effect=start),
        patch.object(clearvoice, "save_config"),
        patch.object(clearvoice.GLib, "idle_add") as idle_add,
    ):
        tray._on_enable(disabled)
        assert stopping.wait(1)
        worker = tray._enable_converge_thread
        tray._on_enable(enabled)
        assert tray._enable_converge_thread is worker
        release_stop.set()
        worker.join(2)

    assert not worker.is_alive()
    assert calls == ["stop", "start"]
    assert manager.running and tray.config["enabled"]
    idle_add.assert_called_once_with(tray._finish_enabled_converge, True, True, "")


def test_restart_disabled_midway_defers_final_state_to_enable_converger():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    tray = _bare_tray(manager)
    calls = []
    spawned = []
    real_thread = threading.Thread

    def worker_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        spawned.append(thread)
        return thread

    def restart():
        calls.append("restart")
        tray.config["enabled"] = False  # user disables while restart runs
        return True, "restarted"

    def stop():
        calls.append("stop")
        tray.config["enabled"] = True  # user re-enables while stop is pending
        manager._running = False
        return True, "stopped"

    def start():
        calls.append("start")
        manager._running = True
        return True, "started"

    with (
        patch.object(clearvoice.threading, "Thread", side_effect=worker_thread),
        patch.object(manager, "restart", side_effect=restart),
        patch.object(manager, "stop", side_effect=stop),
        patch.object(manager, "start", side_effect=start),
        patch.object(clearvoice.GLib, "idle_add"),
    ):
        tray._async_restart()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and (
            len(spawned) < 2 or any(thread.is_alive() for thread in spawned)
        ):
            time.sleep(0.01)

    assert calls == ["restart", "stop", "start"]
    assert manager.running and tray.config["enabled"]


def test_deferred_launch_replays_mic_demand_when_enable_converges():
    manager = clearvoice.PipelineManager(_config())
    tray = _bare_tray(manager)
    tray._pw_monitor = Mock(nodes_active=True)

    def start():
        manager._running = True
        return True, "started"

    with (
        patch.object(manager, "start", side_effect=start),
        patch.object(manager, "set_mic_demand") as demand,
        patch.object(clearvoice.GLib, "idle_add"),
    ):
        tray._request_enabled_converge(replay_mic=True)
        worker = tray._enable_converge_thread
        worker.join(2)
    assert not worker.is_alive()
    demand.assert_called_once_with(True)


def test_disable_during_deferred_launch_start_stops_and_skips_stale_demand():
    manager = clearvoice.PipelineManager(_config())
    tray = _bare_tray(manager)
    tray._pw_monitor = Mock(nodes_active=True)
    starting = threading.Event()
    release_start = threading.Event()
    calls = []

    def start():
        calls.append("start")
        starting.set()
        assert release_start.wait(2)
        manager._running = True
        return True, "started"

    def stop():
        calls.append("stop")
        manager._running = False
        return True, "stopped"

    disabled = Mock()
    disabled.get_active.return_value = False
    with (
        patch.object(manager, "start", side_effect=start),
        patch.object(manager, "stop", side_effect=stop),
        patch.object(manager, "set_mic_demand") as demand,
        patch.object(clearvoice, "save_config"),
        patch.object(clearvoice.GLib, "idle_add") as idle_add,
    ):
        tray._request_enabled_converge(replay_mic=True)
        assert starting.wait(1)
        worker = tray._enable_converge_thread
        tray._on_enable(disabled)
        release_start.set()
        worker.join(2)

    assert not worker.is_alive()
    assert calls == ["start", "stop"]
    assert not manager.running and not tray.config["enabled"]
    demand.assert_not_called()
    idle_add.assert_called_once_with(tray._finish_enabled_converge, False, True, "")


def test_quit_cleanup_runs_off_gtk_and_suppresses_late_pipeline_start():
    manager = clearvoice.PipelineManager(_config())
    tray = _bare_tray(manager)
    monitor = Mock()
    tray._pw_monitor = monitor
    locked = threading.Event()
    release = threading.Event()
    real_thread = threading.Thread
    spawned = []

    def hold_lifecycle_lock():
        manager._lock.acquire()
        locked.set()
        release.wait(2)
        manager._lock.release()

    def worker_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        spawned.append(thread)
        return thread

    holder = real_thread(target=hold_lifecycle_lock)
    holder.start()
    assert locked.wait(1)
    with (
        patch.object(clearvoice.threading, "Thread", side_effect=worker_thread),
        patch.object(clearvoice, "save_config"),
        patch.object(clearvoice.GLib, "idle_add") as idle_add,
        patch.object(clearvoice.Gtk, "main_quit") as main_quit,
        patch.object(clearvoice.subprocess, "Popen") as popen,
    ):
        tray._on_quit(None)
        assert tray._quitting and manager._shutdown_pending()
        assert manager.start() == (False, "Pipeline shutdown requested")
        assert manager.restart() == (False, "Pipeline shutdown requested")
        popen.assert_not_called()
        main_quit.assert_not_called()
        release.set()
        holder.join(1)
        spawned[0].join(2)
    monitor.stop.assert_called_once()
    idle_add.assert_called_once_with(tray._finish_quit)
    main_quit.assert_not_called()


def test_quit_answers_open_dialogs_so_the_main_loop_can_exit():
    dialog = Mock(spec=clearvoice.Gtk.Dialog)
    window = Mock(spec=clearvoice.Gtk.Window)
    with (
        patch.object(clearvoice.Gtk.Window, "list_toplevels", return_value=[dialog, window]),
        patch.object(clearvoice.Gtk, "main_quit") as main_quit,
    ):
        assert clearvoice.ClearVoiceTray._finish_quit() == clearvoice.GLib.SOURCE_REMOVE
    # A dialog's run() loop ends on a response; otherwise Gtk.main() never returns.
    # (A plain window has no response(); calling it would raise.)
    dialog.response.assert_called_once_with(clearvoice.Gtk.ResponseType.DELETE_EVENT)
    main_quit.assert_called_once_with()


def test_error_dialog_does_not_block_the_main_loop():
    with patch.object(clearvoice.Gtk, "MessageDialog") as message_dialog:
        clearvoice.ClearVoiceTray._show_error("boom")
    dialog = message_dialog.return_value
    dialog.run.assert_not_called()
    dialog.show.assert_called_once_with()
    signal, handler = dialog.connect.call_args.args
    assert signal == "response"
    handler(dialog, clearvoice.Gtk.ResponseType.OK)
    dialog.destroy.assert_called_once_with()


def test_opposing_mic_demand_updates_coalesce_without_blocking_on_link():
    config = _config()
    config["noise_cancellation"]["enabled"] = False
    config["beamforming"]["enabled"] = True
    manager = clearvoice.PipelineManager(config)
    manager._running = True
    manager._base_mic_node = "mic"
    manager._mic_demand = False
    entered = threading.Event()
    resume = threading.Event()
    links = []

    def link(output_port, input_port, connect):
        links.append((output_port, input_port, connect))
        if connect:
            entered.set()
            assert resume.wait(2)
        return True

    with (
        patch.object(clearvoice, "pw_dump_objects", return_value=_managed_link_graph()),
        patch.object(clearvoice, "pw_link_ports", side_effect=link),
    ):
        assert manager.set_mic_demand(True)
        assert entered.wait(2)
        assert manager.set_mic_demand(False)
        resume.set()
        manager._reconcile_thread.join(3)

    assert not manager._reconcile_thread.is_alive()
    assert not manager._mic_demand
    assert links[0] == ("mic:capture_FL", "clearvoice_ec_capture:input_FL", True)
    assert ("mic:capture_FL", "clearvoice_ec_capture:input_FL", False) in links


def test_output_volume_lock_forces_unity_and_can_be_disabled():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    with (
        patch.object(manager, "_publish_output_volume_lock", return_value=True),
        patch.object(manager, "set_output_gain", return_value=True) as set_gain,
    ):
        assert manager.set_output_volume_lock(True)
        set_gain.assert_called_once_with(100)
        set_gain.reset_mock()
        assert manager.set_output_volume_lock(False)
        set_gain.assert_not_called()


def test_echo_child_environment_ignores_parent_spa_path():
    with patch.dict(
        clearvoice.os.environ,
        {"SPA_PLUGIN_DIR": "/contaminated", "PIPEWIRE_MODULE_DIR": "/modules"},
        clear=False,
    ):
        aec_env = clearvoice.PipelineManager._echo_child_env(False)
        bf_env = clearvoice.PipelineManager._echo_child_env(True)

    assert aec_env["SPA_PLUGIN_DIR"] == str(clearvoice.SYSTEM_SPA_ROOT)
    assert bf_env["SPA_PLUGIN_DIR"] == (
        f"{clearvoice.PRIVATE_SPA_ROOT}:{clearvoice.SYSTEM_SPA_ROOT}"
    )
    assert aec_env["PIPEWIRE_MODULE_DIR"] == "/modules"
    assert bf_env["PIPEWIRE_MODULE_DIR"] == "/modules"


def test_private_plugins_prefer_a_user_build_over_the_system_package():
    relative = "spa-0.2/aec/libspa-aec-webrtc.so"
    with tempfile.TemporaryDirectory() as user, tempfile.TemporaryDirectory() as system:
        with (
            patch.object(clearvoice, "USER_LIB_DIR", Path(user)),
            patch.object(clearvoice, "SYSTEM_LIB_DIR", Path(system)),
        ):
            assert clearvoice._lib_path(relative) == Path(system, relative)
            Path(user, relative).parent.mkdir(parents=True)
            Path(user, relative).write_bytes(b"")
            assert clearvoice._lib_path(relative) == Path(user, relative)
    # The beamformer SPA root is the directory that holds aec/.
    assert clearvoice.PRIVATE_SPA_ROOT == clearvoice.PRIVATE_AEC_PLUGIN.parents[1]


def test_beamformer_source_preflight_requires_manager_visible_fl_fr_ports():
    objects = [_node("mic"), _output_port(1, "FL"), _output_port(1, "FR")]
    with patch.object(clearvoice, "pw_dump_objects", return_value=objects) as dump:
        assert clearvoice.pw_source_has_separate_fl_fr("mic")
    dump.assert_called_once_with(manager=True)

    with patch.object(
        clearvoice, "pw_dump_objects", return_value=[_node("mic"), _output_port(1, "FL")]
    ):
        assert not clearvoice.pw_source_has_separate_fl_fr("mic")


def test_beamformer_waits_for_pid_owned_delayed_mono_port():
    client = _client(42)
    node = _node("beamformed")
    with (
        patch.object(
            clearvoice,
            "pw_dump_objects",
            side_effect=[[client, node], [client, node, _output_port(1, "MONO")]],
        ) as dump,
        patch.object(clearvoice.time, "sleep"),
    ):
        assert clearvoice.pw_wait_for_beamformed_source("beamformed", 42) == (True, "")
    assert dump.call_count == 2
    dump.assert_called_with(manager=True)


def test_beamformer_rejects_wrong_pid_stereo_or_multiple_ports():
    with patch.object(
        clearvoice,
        "pw_dump_objects",
        return_value=[_client(42), _node("beamformed", client_id=99)],
    ):
        ok, reason = clearvoice.pw_wait_for_beamformed_source("beamformed", 42)
    assert not ok
    assert "not owned" in reason

    for ports in (
        [_output_port(1, "FL"), _output_port(1, "FR")],
        [_output_port(1, "MONO"), _output_port(1, "AUX0")],
    ):
        with (
            patch.object(
                clearvoice,
                "pw_dump_objects",
                return_value=[_client(42), _node("beamformed"), *ports],
            ),
            patch.object(clearvoice.time, "monotonic", side_effect=[0, 0, 1]),
            patch.object(clearvoice.time, "sleep"),
        ):
            ok, reason = clearvoice.pw_wait_for_beamformed_source(
                "beamformed", 42, timeout=0.5
            )
        assert not ok
        assert "exactly one MONO" in reason


def test_beamformer_rejects_wrong_or_deleted_private_plugin_mapping():
    with tempfile.TemporaryDirectory() as directory:
        private_plugin = Path(directory) / "libspa-aec-webrtc.so"
        wrong_plugin = Path(directory) / "wrong.so"
        private_plugin.write_text("private")
        wrong_plugin.write_text("wrong")

        def map_line(plugin, deleted=False):
            suffix = " (deleted)" if deleted else ""
            return (
                f"7f000000-7f001000 r-xp 00000000 00:00 {plugin.stat().st_ino} "
                f"{plugin.resolve()}{suffix}\n"
            )

        with patch.object(Path, "read_text", return_value=map_line(private_plugin)):
            assert clearvoice.pw_private_aec_plugin_loaded(42, private_plugin)
        with patch.object(Path, "read_text", return_value=map_line(wrong_plugin)):
            assert not clearvoice.pw_private_aec_plugin_loaded(42, private_plugin)
        with patch.object(
            Path, "read_text", return_value=map_line(private_plugin, deleted=True)
        ):
            assert not clearvoice.pw_private_aec_plugin_loaded(42, private_plugin)


def test_beamforming_preflight_failure_fails_open_without_changing_preferences():
    config = _config()
    config["noise_cancellation"]["enabled"] = False
    config["speaker_enhancement"]["enabled"] = False
    config["beamforming"]["enabled"] = True
    config["source_device"] = "mic"
    manager = clearvoice.PipelineManager(config)
    manager._started_once = True

    with tempfile.TemporaryDirectory() as directory:
        missing_plugin = Path(directory) / "missing.so"
        with (
            patch.object(clearvoice, "PRIVATE_AEC_PLUGIN", missing_plugin),
            patch.object(
                clearvoice,
                "pw_list_sources",
                return_value=[{"name": "mic", "id": 1, "description": "Mic"}],
            ),
            patch.object(clearvoice, "pw_get_configured_default_source", return_value=None),
            patch.object(clearvoice, "pactl_list_sinks", return_value=[]),
            patch.object(clearvoice, "pw_get_default_sink", return_value="sink"),
            patch.object(
                clearvoice,
                "pw_get_sink_active_port",
                return_value="analog-output-speaker",
            ),
            patch.object(clearvoice, "wp_set_setting", return_value=True) as setting,
            patch.object(clearvoice, "save_config"),
            patch.object(manager, "_kill_all") as kill_all,
            patch.object(manager, "_restore_previous_defaults") as restore_defaults,
            patch.object(manager, "_start_playback_output") as start_playback,
        ):
            ok, msg = manager.start()

    assert not ok
    assert "Private beamformer plugin not found" in msg
    assert not manager.running
    assert config["enabled"]
    assert config["beamforming"]["enabled"]
    assert ("clearvoice.lock-base-mic-audio", "false") in [
        call.args for call in setting.call_args_list
    ]
    kill_all.assert_called_once()
    restore_defaults.assert_called_once()
    start_playback.assert_not_called()


def test_beamforming_accepts_pipewire_point_releases_only_within_series():
    config = _config()
    config["noise_cancellation"]["enabled"] = False
    config["speaker_enhancement"]["enabled"] = False
    config["beamforming"]["enabled"] = True
    config["source_device"] = "mic"
    cases = {
        ("1.6.9", "1.6.9"): True,
        ("1.6.10", "1.6.12"): True,
        ("1.7.0", "1.7.0"): False,
        ("1.60.1", "1.60.1"): False,
        ("1.6.9", "1.7.0"): False,
        (None, None): False,
    }
    with tempfile.TemporaryDirectory() as directory:
        plugin = Path(directory) / "libspa-aec-webrtc.so"
        plugin.write_bytes(b"")
        for versions, accepted in cases.items():
            manager = clearvoice.PipelineManager(copy.deepcopy(config))
            manager._started_once = True
            with (
                patch.object(clearvoice, "PRIVATE_AEC_PLUGIN", plugin),
                patch.object(clearvoice, "pw_pipewire_versions", return_value=versions),
                # Stop right after the version gate when it passes.
                patch.object(clearvoice, "pw_source_has_separate_fl_fr", return_value=False),
                patch.object(
                    clearvoice,
                    "pw_list_sources",
                    return_value=[{"name": "mic", "id": 1, "description": "Mic"}],
                ),
                patch.object(clearvoice, "pw_get_configured_default_source", return_value=None),
                patch.object(clearvoice, "pactl_list_sinks", return_value=[]),
                patch.object(clearvoice, "pw_get_default_sink", return_value="sink"),
                patch.object(
                    clearvoice,
                    "pw_get_sink_active_port",
                    return_value="analog-output-speaker",
                ),
                patch.object(clearvoice, "wp_set_setting", return_value=True),
                patch.object(clearvoice, "save_config"),
                patch.object(manager, "_kill_all"),
                patch.object(manager, "_restore_previous_defaults"),
                patch.object(manager, "_start_playback_output"),
            ):
                ok, msg = manager.start()
            assert not ok
            expected = "separate FL and FR" if accepted else "requires PipeWire"
            assert expected in msg, (versions, msg)


def test_active_port_detection_handles_missing_and_malformed_data():
    result = Mock(returncode=0, stderr="")
    result.stdout = json.dumps(
        [
            {"name": "other", "active_port": "analog-output-speaker"},
            {
                "name": "physical",
                "active_port": "analog-output-headphones",
            },
        ]
    )
    with patch.object(clearvoice.subprocess, "run", return_value=result):
        assert (
            clearvoice.pw_get_sink_active_port("physical")
            == "analog-output-headphones"
        )
        assert clearvoice.pw_get_sink_active_port("missing") is None

    result.stdout = json.dumps([{"name": "physical", "active_port": None}])
    with patch.object(clearvoice.subprocess, "run", return_value=result):
        assert clearvoice.pw_get_sink_active_port("physical") is None

    result.stdout = "not json"
    with patch.object(clearvoice.subprocess, "run", return_value=result):
        assert clearvoice.pw_get_sink_active_port("physical") is None


def test_headphones_or_bluetooth_headset_run_only_noise_cancellation():
    for route in ("headphones", "bluetooth headset"):
        config = _config()
        config["beamforming"]["enabled"] = True
        config["echo_cancellation"]["enabled"] = True
        config["speaker_enhancement"]["enabled"] = True
        manager = clearvoice.PipelineManager(config)
        if route == "headphones":
            manager._headphone_mode = True
        else:
            manager._bluetooth_headset = "bluez_output.AC_80_0A_7B_40_E3.1"

        assert not manager.bf_enabled, route
        assert not manager.aec_enabled, route
        assert not manager.spk_enabled, route
        assert manager.nc_enabled
        assert manager.studio_enabled
        assert config["beamforming"]["enabled"]
        assert config["echo_cancellation"]["enabled"]
        assert config["speaker_enhancement"]["enabled"]


def _bt_device(address, form_factor, has_mic):
    """A Bluetooth sink and its card as `pactl --format=json` reports them."""
    card_name = f"bluez_card.{address}"
    sink = {
        "name": f"bluez_output.{address}.1",
        "properties": {
            "device.api": "bluez5",
            "device.name": card_name,
            "device.form_factor": form_factor,
        },
    }
    profiles = {
        "off": {"sinks": 0, "sources": 0, "available": True},
        "a2dp-sink": {"sinks": 1, "sources": 0, "available": True},
    }
    if has_mic:
        profiles["headset-head-unit"] = {"sinks": 1, "sources": 1, "available": True}
    return sink, {"name": card_name, "profiles": profiles}


def test_bluetooth_headset_detection_requires_a_mic_and_a_worn_form_factor():
    analog = {"name": "alsa_output.physical", "properties": {"device.api": "alsa", "device.name": "alsa_card.x"}}
    analog_card = {"name": "alsa_card.x", "profiles": {"duplex": {"sinks": 1, "sources": 1, "available": True}}}
    airpods, airpods_card = _bt_device("40_B3_FA_86_16_ED", "headphone", has_mic=True)
    sony, sony_card = _bt_device("AC_80_0A_7B_40_E3", "headset", has_mic=True)
    jbl, jbl_card = _bt_device("D8_37_3B_3C_C4_D9", "headphone", has_mic=False)
    boombox, boombox_card = _bt_device("11_22_33_44_55_66", "portable", has_mic=True)
    manager = clearvoice.PipelineManager(_config())

    def detect(sinks, cards):
        with patch.object(clearvoice, "pactl_list_cards", return_value=cards):
            return manager.detect_bluetooth_headset(sinks)

    assert detect([analog], [analog_card]) is None
    assert detect([analog, jbl, boombox], [analog_card, jbl_card, boombox_card]) is None
    devices = [analog, airpods, sony, jbl]
    cards = [analog_card, airpods_card, sony_card, jbl_card]
    assert detect(devices, cards) == airpods["name"]
    manager._bluetooth_headset = sony["name"]
    assert detect(devices, cards) == sony["name"]
    assert detect(None, cards) == sony["name"]
    assert detect(devices, None) == sony["name"]
    sony_card["profiles"]["headset-head-unit"]["available"] = False
    assert detect(devices, cards) == airpods["name"]
    assert detect([analog], [analog_card]) is None


def test_route_change_gives_bluetooth_headset_precedence_over_headphone_jack():
    manager = clearvoice.PipelineManager(_config())
    bt = "bluez_output.40_B3_FA_86_16_ED.1"

    assert manager.route_changed(False, bt)
    assert not manager.route_changed(None, None)
    assert not manager.route_changed(False, None)
    assert manager.route_changed(True, None)

    manager._bluetooth_headset = bt
    assert not manager.route_changed(True, bt)
    assert not manager.route_changed(None, bt)
    assert manager.route_changed(False, None)
    assert manager.route_changed(False, "bluez_output.AC_80_0A_7B_40_E3.1")


def test_bluetooth_headset_selects_sink_without_volume_or_speaker_chain():
    config = _config()
    config["speaker_enhancement"]["enabled"] = True
    manager = clearvoice.PipelineManager(config)
    manager._physical_sink = "alsa_output.physical"
    manager._bluetooth_headset = "bluez_output.40_B3_FA_86_16_ED.1"

    with (
        patch.object(clearvoice, "pw_set_node_volume") as set_volume,
        patch.object(clearvoice, "pw_find_node_id", return_value=77),
        patch.object(clearvoice, "pw_set_default_sink", return_value=True) as set_default,
        patch.object(clearvoice, "pw_move_playback_streams") as move,
        patch.object(clearvoice.subprocess, "Popen") as popen,
    ):
        manager._start_playback_output()

    assert manager._playback_sink == manager._bluetooth_headset
    set_volume.assert_not_called()
    popen.assert_not_called()
    set_default.assert_called_once_with(77)
    move.assert_called_once_with("alsa_output.physical", manager._bluetooth_headset)


def test_stop_keeps_connected_bluetooth_headset_as_default_sink():
    config = _config()
    config["previous_default_sink"] = "alsa_output.physical"
    for headset, restored in ((None, True), ("bluez_output.40_B3_FA_86_16_ED.1", False)):
        manager = clearvoice.PipelineManager(config)
        with (
            patch.object(clearvoice, "pw_set_default_source", return_value=True),
            patch.object(manager, "detect_bluetooth_headset", return_value=headset),
            patch.object(clearvoice, "pw_find_node_id", return_value=8),
            patch.object(clearvoice, "pw_set_default_sink", return_value=True) as set_default,
        ):
            manager._restore_previous_defaults()
        assert set_default.called == restored, headset


def test_output_route_uses_headphone_or_speaker_gain():
    physical_sink = "alsa_output.physical"

    headphone = clearvoice.PipelineManager(_config())
    headphone._physical_sink = physical_sink
    headphone._headphone_mode = True

    def select_headphone(sink, _gain):
        headphone._playback_sink = sink

    with patch.object(
        headphone, "_set_playback_sink", side_effect=select_headphone
    ) as set_sink:
        headphone._start_playback_output()
    set_sink.assert_called_once_with(physical_sink, 100)

    speaker = clearvoice.PipelineManager(_config())
    speaker._physical_sink = physical_sink
    speaker._speaker_profile = _framework_profile()
    fake_proc = Mock()

    def select_speaker(sink, _gain):
        speaker._playback_sink = sink

    with tempfile.TemporaryDirectory() as runtime:
        with (
            patch.object(clearvoice, "RUNTIME_DIR", Path(runtime)),
            patch.object(clearvoice.subprocess, "Popen", return_value=fake_proc),
            patch.object(clearvoice, "pw_set_node_volume", return_value=True),
            patch.object(clearvoice, "pw_wait_for_node", return_value=True),
            patch.object(
                speaker, "_set_playback_sink", side_effect=select_speaker
            ) as set_sink,
        ):
            speaker._start_playback_output()
    assert set_sink.call_args_list[-1].args == (clearvoice.SPEAKER_SINK_NAME, 80)
    # Echo cancellation references what the speakers play: the chain's output in the
    # physical sink, not the chain sink's monitor of its unprocessed input.
    speaker._base_mic_node = "mic"
    speaker.config["echo_cancellation"]["enabled"] = True
    pairs = speaker._aec_link_pairs()
    assert (f"{physical_sink}:monitor_FL", "clearvoice_ec_sink:input_FL") in pairs
    assert (f"{physical_sink}:monitor_FR", "clearvoice_ec_sink:input_FR") in pairs


def _active_beamforming_manager():
    config = _config()
    config["noise_cancellation"]["enabled"] = False
    config["beamforming"]["enabled"] = True
    manager = clearvoice.PipelineManager(config)
    manager._running = True
    manager._base_mic_node = "mic"
    manager._physical_sink = "alsa_output.physical"
    manager._playback_sink = manager._physical_sink
    manager._mic_demand = True
    manager._demand_revision = 1
    manager._generation = 4
    return manager


def test_aec_link_reconciler_retries_failure_and_repairs_later_loss():
    manager = _active_beamforming_manager()
    graph = _managed_link_graph()
    with (
        patch.object(
            clearvoice,
            "pw_dump_objects",
            side_effect=[graph, graph, _managed_link_graph(("FL",))],
        ),
        patch.object(
            clearvoice,
            "pw_link_ports",
            side_effect=[True, False, True, True, True, True],
        ) as link,
    ):
        manager._reconcile_aec_links(True, 1, 4)
        manager._reconcile_aec_links(True, 1, 4)
        manager._reconcile_aec_links(True, 1, 4)

    calls = [call.args for call in link.call_args_list]
    assert calls == [
        ("mic:capture_FL", "clearvoice_ec_capture:input_FL", True),
        ("mic:capture_FR", "clearvoice_ec_capture:input_FR", True),
        ("mic:capture_FL", "clearvoice_ec_capture:input_FL", False),
        ("mic:capture_FL", "clearvoice_ec_capture:input_FL", True),
        ("mic:capture_FR", "clearvoice_ec_capture:input_FR", True),
        ("mic:capture_FR", "clearvoice_ec_capture:input_FR", True),
    ]


def test_aec_link_unknown_graph_does_not_disconnect_or_clear_state():
    manager = _active_beamforming_manager()
    with (
        patch.object(clearvoice, "pw_dump_objects", return_value=None),
        patch.object(clearvoice, "pw_link_ports") as link,
    ):
        manager._reconcile_aec_links(True, 1, 4)
    link.assert_not_called()
    with patch.object(
        clearvoice.subprocess, "run", return_value=Mock(returncode=1, stderr="offline")
    ):
        assert clearvoice.pw_dump_objects(manager=True) is None


def test_active_reconciliation_repairs_lost_beamformer_to_filter_link():
    config = _config()
    config["beamforming"]["enabled"] = True
    config["speaker_enhancement"]["enabled"] = True
    manager = clearvoice.PipelineManager(config)
    manager._running = True
    manager._mic_demand = True
    manager._demand_revision = 1
    manager._generation = 6
    manager._base_mic_node = "mic"
    manager._playback_sink = clearvoice.SPEAKER_SINK_NAME
    manager._fc_proc = Mock(pid=51, poll=Mock(return_value=None))
    manager._ec_proc = Mock(pid=52, poll=Mock(return_value=None))
    manager._spk_proc = Mock(pid=53, poll=Mock(return_value=None))

    with (
        patch.object(
            clearvoice,
            "pw_dump_objects",
            return_value=_managed_link_graph(
                linked=("FL", "FR"), include_filter=True
            ),
        ),
        patch.object(clearvoice, "pw_link_ports", return_value=True) as link,
    ):
        manager._reconcile_aec_links(True, 1, 6)

    link.assert_called_once_with(
        "clearvoice_beamformed:capture_MONO",
        "clearvoice_capture:input_MONO",
        True,
    )
    assert manager._fc_proc.poll() is None
    assert manager._ec_proc.poll() is None
    assert manager._spk_proc.poll() is None


def test_filter_link_pairs_only_stereo_front_left_to_mono_capture():
    config = _config()
    manager = clearvoice.PipelineManager(config)
    manager._running = True
    manager._mic_demand = True
    manager._demand_revision = 1
    manager._base_mic_node = "alsa_input.stereo"
    graph = [
        _node("alsa_input.stereo", 1),
        _node("clearvoice_capture", 2),
        {
            "id": 10,
            "type": "PipeWire:Interface:Port",
            "info": {
                "direction": "out",
                "props": {"node.id": 1, "port.name": "capture_FL", "port.direction": "out"},
            },
        },
        {
            "id": 11,
            "type": "PipeWire:Interface:Port",
            "info": {
                "direction": "out",
                "props": {"node.id": 1, "port.name": "capture_FR", "port.direction": "out"},
            },
        },
        {
            "id": 20,
            "type": "PipeWire:Interface:Port",
            "info": {
                "direction": "in",
                "props": {"node.id": 2, "port.name": "input_MONO", "port.direction": "in"},
            },
        },
    ]
    with (
        patch.object(clearvoice, "pw_dump_objects", return_value=graph),
        patch.object(clearvoice, "pw_link_ports") as link,
        patch.object(clearvoice.log, "warning") as warning,
    ):
        manager._reconcile_aec_links(True, 1, 0)
    link.assert_called_once_with(
        "alsa_input.stereo:capture_FL",
        "clearvoice_capture:input_MONO",
        True,
    )
    warning.assert_not_called()


def test_failed_standby_disconnect_is_retried_after_a_delay():
    manager = _active_beamforming_manager()
    manager._mic_demand = False
    manager._demand_revision = 2
    manager._ec_proc = Mock(pid=41, poll=Mock(return_value=None))
    graph = _managed_link_graph(("FL", "FR"))
    graph_with_fl = _managed_link_graph(("FL",))
    with (
        patch.object(
            clearvoice,
            "pw_dump_objects",
            side_effect=[graph, graph_with_fl],
        ),
        patch.object(clearvoice, "pw_link_ports", side_effect=[False, True, True]) as link,
        patch.object(clearvoice.GLib, "timeout_add_seconds") as timeout,
    ):
        manager._request_mic_reconcile()
        manager._reconcile_thread.join(2)
        timeout.assert_called_once_with(
            clearvoice.RECONCILE_RETRY_SECONDS, manager._on_reconcile_retry, 4
        )
        assert manager._on_reconcile_retry(4) is False
        manager._reconcile_thread.join(2)
    with patch.object(manager, "_request_mic_reconcile") as request:
        assert manager._on_reconcile_retry(3) is False  # from a replaced pipeline
    request.assert_not_called()
    timeout.assert_called_once()  # the retry succeeded, so nothing more is scheduled
    assert [call.args + (call.kwargs["connect"],) for call in link.call_args_list] == [
        ("mic:capture_FL", "clearvoice_ec_capture:input_FL", False),
        ("mic:capture_FR", "clearvoice_ec_capture:input_FR", False),
        ("mic:capture_FL", "clearvoice_ec_capture:input_FL", False),
    ]


def test_pw_link_reports_failed_disconnect():
    with patch.object(
        clearvoice.subprocess,
        "run",
        return_value=Mock(returncode=1, stderr="link vanished"),
    ):
        assert not clearvoice.pw_link_ports("source:capture_FL", "target:input_FL", False)


def test_aec_reference_uses_physical_sink_when_speaker_chain_falls_back():
    manager = clearvoice.PipelineManager(_config())
    manager._base_mic_node = "mic"
    manager._physical_sink = "alsa_output.physical"
    manager._speaker_profile = _framework_profile()
    with tempfile.TemporaryDirectory() as runtime:
        Path(runtime, "speaker-chain.log").write_text("prior crash output\n")
        with (
            patch.object(clearvoice, "RUNTIME_DIR", Path(runtime)),
            patch.object(clearvoice.subprocess, "Popen", return_value=Mock()) as popen,
            patch.object(clearvoice, "pw_set_node_volume", return_value=True),
            patch.object(clearvoice, "pw_find_node_id", return_value=8),
            patch.object(
                clearvoice, "pw_set_default_sink", return_value=True
            ) as set_default,
            patch.object(clearvoice, "pw_move_playback_streams"),
            patch.object(clearvoice, "pw_wait_for_node", return_value=False),
        ):
            manager._start_playback_output()
        assert popen.call_args.kwargs["stderr"].closed
        assert "prior crash output" in Path(runtime, "speaker-chain.log").read_text()
        assert "speaker-chain start" in Path(runtime, "speaker-chain.log").read_text()
        # The machine-specific playback target is filled in at runtime, not shipped.
        conf = Path(runtime, "speaker-chain.conf")
        assert popen.call_args.args[0] == ["pipewire", "-c", str(conf)]
        assert 'target.object = "alsa_output.physical"' in conf.read_text()
        filenames = re.findall(r'\bfilename\s*=\s*"([^"]*)"', conf.read_text())
        assert filenames
        for filename in filenames:
            assert Path(filename).is_absolute() and Path(filename).is_file()

    assert manager._playback_sink == "alsa_output.physical"
    set_default.assert_called_once_with(8)
    manager.config["echo_cancellation"]["enabled"] = True
    assert (
        "alsa_output.physical:monitor_FL",
        "clearvoice_ec_sink:input_FL",
    ) in manager._aec_link_pairs()


def test_virtual_bass_branch_follows_the_setting():
    profile = _framework_profile()
    assert [option.id for option in profile.options] == ["virtual-bass"]
    off = clearvoice._speaker_chain_conf(profile, "alsa_output.physical", {})
    on = clearvoice._speaker_chain_conf(profile, "alsa_output.physical", {"virtual-bass": True})
    assert "Saturator" not in off and "vb_" not in off
    assert "Saturator" in on
    assert '{ output = "vb_post:Out 1"  input = "mix_l:In 3" }' in on
    for conf in (off, on):
        assert 'target.object = "alsa_output.physical"' in conf
        assert 'inputs  = [ "in_l:In" "in_r:In" ]' in conf


def _write_profile(root: Path, profile_id: str, manifest: str, chain: str):
    directory = root / profile_id
    directory.mkdir(parents=True)
    (directory / "profile.toml").write_text(manifest)
    (directory / "chain.conf").write_text(chain)


def test_speaker_profiles_declare_checkbox_options_and_invalid_ones_are_skipped():
    chain = (
        "nodes = [\n"
        "    { name = eq }\n"
        "    # option loudness: begin\n"
        '    { name = loudness config = { filename = "loud.wav" } }\n'
        "    # option loudness: end\n"
        "]\n"
        'target.object = "placeholder"\n'
    )
    manifest = (
        'name = "{}"\nmatch = ["HDA:10ec0257,17aa"]\n'
        '[[option]]\nid = "loudness"\nlabel = "Loudness"\ndefault = true\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        user, shipped = Path(directory, "user"), Path(directory, "shipped")
        _write_profile(shipped, "laptop", manifest.format("Shipped"), chain)
        _write_profile(user, "laptop", manifest.format("Mine"), chain)  # replaces the shipped one
        _write_profile(shipped, "undeclared", 'name = "X"\nmatch = ["HDA:x"]\n', chain)
        _write_profile(
            shipped, "unclosed", manifest.format("Y"), chain.replace("    # option loudness: end\n", "")
        )
        _write_profile(shipped, "no-match", manifest.format("Z").replace("match", "matches"), chain)
        with patch.object(clearvoice.log, "warning") as warning:
            profiles = clearvoice.load_speaker_profiles((user, shipped))
        assert [(profile.id, profile.name) for profile in profiles] == [("laptop", "Mine")]
        assert warning.call_count == 3
        (profile,) = profiles
        assert profile.options == (clearvoice.SpeakerOption("loudness", "Loudness", True),)
        on = clearvoice._speaker_chain_conf(profile, "alsa_output.sink", {})
        off = clearvoice._speaker_chain_conf(profile, "alsa_output.sink", {"loudness": False})
    assert f'filename = "{user / "laptop" / "loud.wav"}"' in on
    assert "loudness" not in off and "{ name = eq }" in off
    for conf in (on, off):
        assert 'target.object = "alsa_output.sink"' in conf


def test_speaker_chain_needs_a_profile_tuned_for_the_speakers():
    manager = clearvoice.PipelineManager(_config())
    manager._speaker_profiles = [_framework_profile()]
    manager._physical_sink = "alsa_output.physical"
    for components, profile_id in (
        ("HDA:10ec0285,f111000b,00100002", "framework-13-pro"),  # Laptop 13 AMD Ryzen AI 300
        ("HDA:10ec0285,f111000f,00100002", "framework-13-pro"),  # Laptop 13 Pro
        ("HDA:10ec0257,17aa22e8,00100302", None),
        ("", None),  # HDMI, USB and other non-HDA outputs
    ):
        with patch.object(clearvoice, "pw_sink_alsa_components", return_value=components):
            manager._speaker_profile = manager._match_speaker_profile()
        assert (manager.speaker_profile and manager.speaker_profile.id) == profile_id
        assert manager.spk_enabled == (profile_id is not None)


def test_tray_shows_speaker_options_only_for_a_matched_profile():
    manager = clearvoice.PipelineManager(_config())
    tray = _bare_tray(manager)
    tray.config = manager.config
    tray.menu = Mock()
    tray._spk_separator, tray._mi_spk = Mock(), Mock()
    tray.menu.get_children.return_value = [Mock(), tray._spk_separator, tray._mi_spk, Mock()]
    tray._spk_option_items, tray._menu_speaker_profile = [], None

    clearvoice.ClearVoiceTray._sync_speaker_menu(tray)
    tray._mi_spk.set_visible.assert_called_with(False)

    manager._speaker_profile = _framework_profile()
    manager.config["speaker_enhancement"]["options"] = {"framework-13-pro": {"virtual-bass": True}}
    with patch.object(clearvoice.Gtk, "CheckMenuItem") as check_item:
        clearvoice.ClearVoiceTray._sync_speaker_menu(tray)
    tray._mi_spk.set_visible.assert_called_with(True)
    item = check_item.return_value
    item.set_active.assert_called_once_with(True)
    tray.menu.insert.assert_called_once_with(item, 3)

    signal, handler, *args = item.connect.call_args.args
    assert signal == "toggled"
    item.get_active.return_value = False
    with patch.object(clearvoice, "save_config"):
        handler(item, *args)
    assert manager.config["speaker_enhancement"]["options"] == {
        "framework-13-pro": {"virtual-bass": False}
    }


def test_speaker_default_failure_falls_back_to_physical_and_stops_child():
    manager = clearvoice.PipelineManager(_config())
    manager._base_mic_node = "mic"
    manager._physical_sink = "alsa_output.physical"
    manager._speaker_profile = _framework_profile()
    speaker_proc = Mock(pid=77, poll=Mock(return_value=None))
    with tempfile.TemporaryDirectory() as runtime:
        with (
            patch.object(clearvoice, "RUNTIME_DIR", Path(runtime)),
            patch.object(clearvoice.subprocess, "Popen", return_value=speaker_proc),
            patch.object(clearvoice, "pw_set_node_volume", return_value=True),
            patch.object(clearvoice, "pw_wait_for_node", return_value=True),
            patch.object(clearvoice, "pw_find_node_id", side_effect=[9, 8]),
            patch.object(clearvoice, "pw_set_default_sink", side_effect=[False, True]),
            patch.object(clearvoice, "pw_move_playback_streams"),
        ):
            manager._start_playback_output()

    assert manager._playback_sink == "alsa_output.physical"
    assert manager._spk_proc is None
    speaker_proc.terminate.assert_called_once()
    manager.config["echo_cancellation"]["enabled"] = True
    assert (
        "alsa_output.physical:monitor_FL",
        "clearvoice_ec_sink:input_FL",
    ) in manager._aec_link_pairs()


def test_missing_playback_selection_reports_unavailable_aec_reference():
    config = _config()
    config["echo_cancellation"]["enabled"] = True
    manager = clearvoice.PipelineManager(config)
    manager._base_mic_node = "mic"
    with patch.object(clearvoice.log, "warning") as warning:
        pairs = manager._aec_link_pairs()
    assert all("clearvoice_ec_sink" not in target for _source, target in pairs)
    warning.assert_called_once()


def test_dead_failed_speaker_child_does_not_trigger_pipeline_health_restart():
    manager = clearvoice.PipelineManager(_config())
    manager._physical_sink = "alsa_output.physical"
    manager._speaker_profile = _framework_profile()
    failed_speaker = Mock(pid=77, poll=Mock(return_value=1))
    with tempfile.TemporaryDirectory() as runtime:
        with (
            patch.object(clearvoice, "RUNTIME_DIR", Path(runtime)),
            patch.object(clearvoice.subprocess, "Popen", return_value=failed_speaker),
            patch.object(clearvoice, "pw_set_node_volume", return_value=True),
            patch.object(clearvoice, "pw_wait_for_node", return_value=False),
            patch.object(clearvoice, "pw_find_node_id", return_value=8),
            patch.object(clearvoice, "pw_set_default_sink", return_value=True),
            patch.object(clearvoice, "pw_move_playback_streams"),
        ):
            manager._start_playback_output()

    mic_process = Mock(pid=41, poll=Mock(return_value=None))
    manager._fc_proc = mic_process
    manager._running = True
    with patch.object(manager, "_request_mic_reconcile"):
        assert manager.check_health()
    assert manager._spk_proc is None
    assert manager._fc_proc is mic_process


def test_health_failure_logs_retained_pid_signal_and_recent_stderr():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    manager._fc_proc = Mock(pid=4321, poll=Mock(return_value=-9))
    with tempfile.TemporaryDirectory() as runtime:
        Path(runtime, "filter-chain.log").write_text(
            "older stderr\n--- filter-chain start ---\nlate plugin panic\n"
        )
        with (
            patch.object(clearvoice, "RUNTIME_DIR", Path(runtime)),
            patch.object(clearvoice.log, "error") as error,
        ):
            assert not manager.check_health()
    message = error.call_args.args[0] % error.call_args.args[1:]
    assert "pid=4321" in message
    assert "SIGKILL" in message
    assert "late plugin panic" in message


def test_playback_move_excludes_clearvoice_speaker_output():
    physical_sink = "alsa_output.physical"
    sink_inputs = [
        {"index": 1, "sink": 10, "properties": {"node.name": "Firefox"}},
        {
            "index": 2,
            "sink": 10,
            "properties": {"node.name": "clearvoice_speakers_out"},
        },
        {"index": 3, "sink": 20, "properties": {"node.name": "Other"}},
    ]
    moved = []

    def fake_run(command, **_kwargs):
        result = Mock(returncode=0, stderr="")
        if command[-1] == "sink-inputs":
            result.stdout = json.dumps(sink_inputs)
        else:
            result.stdout = ""
            moved.append(command)
        return result

    with (
        patch.object(
            clearvoice,
            "pactl_list_sinks",
            return_value=[
                {"index": 10, "name": physical_sink},
                {"index": 20, "name": clearvoice.SPEAKER_SINK_NAME},
            ],
        ),
        patch.object(clearvoice.subprocess, "run", side_effect=fake_run),
    ):
        assert clearvoice.pw_move_playback_streams(
            physical_sink, clearvoice.SPEAKER_SINK_NAME
        )

    assert moved == [
        ["pactl", "move-sink-input", "1", clearvoice.SPEAKER_SINK_NAME]
    ]


def test_unknown_route_keeps_last_confirmed_mode():
    manager = clearvoice.PipelineManager(_config())
    manager._physical_sink = "alsa_output.physical"
    manager._headphone_mode = True
    manager._route_confirmed = True

    with patch.object(clearvoice, "pw_get_sink_active_port", return_value="unknown-port"):
        manager._refresh_headphone_mode([])

    assert manager.headphone_mode


def test_generated_configs_have_clearvoice_identity_and_restore_settings():
    filter_conf = clearvoice._pw_conf_filter_chain("/tmp/deepfilter.so")
    plain_filter_conf = clearvoice._pw_conf_filter_chain(
        "/tmp/deepfilter.so", studio_voice=False
    )
    echo_conf = clearvoice._pw_conf_echo_cancel(monitor_mode=True)
    intermediate_echo_conf = clearvoice._pw_conf_echo_cancel(is_intermediate=True)

    speaker_conf = _framework_profile().chain
    for conf in (filter_conf, echo_conf, intermediate_echo_conf):
        assert 'application.id = "org.clearvoice.ClearVoice"' in conf
        assert "clearvoice.client = true" in conf
    for conf in (filter_conf, plain_filter_conf, echo_conf, intermediate_echo_conf, speaker_conf):
        assert "cpu.zero.denormals = true" in conf
    assert "session.suspend-timeout-seconds = 0" in filter_conf
    assert "state.restore-props = false" in filter_conf
    assert "monitor.mode = true" in echo_conf
    assert "state.restore-props = false" in echo_conf
    assert "state.restore-props = false" not in intermediate_echo_conf
    for conf in (filter_conf, echo_conf):
        assert "rt.time.soft = 150000" in conf
        assert "rt.time.hard = 200000" in conf
    for conf in (filter_conf, plain_filter_conf):
        assert 'name = pretrim label = linear' in conf
        assert '"Mult" = 0.630957344' in conf
        assert 'name = restore label = linear' in conf
        assert '"Mult" = 1.584893192' in conf
        assert 'name   = agc' in conf
    assert 'name = hpf label = bq_highpass' in filter_conf
    assert 'name   = deesser' in filter_conf
    assert 'name   = limiter' in filter_conf
    assert '"attack"       = 0.5' in filter_conf
    assert 'name = hpf label = bq_highpass' not in plain_filter_conf
    assert 'name   = deesser' not in plain_filter_conf
    assert 'name   = limiter' not in plain_filter_conf


def test_policy_and_gain_setters_propagate_failures():
    manager = clearvoice.PipelineManager(_config())
    manager._base_mic_node = "mic"

    with (
        patch.object(clearvoice, "wp_set_setting", return_value=False),
        patch.object(clearvoice, "pw_set_node_volume", return_value=True),
    ):
        assert not manager._publish_lock_state(True)
        assert not manager._publish_base_mic_node("mic")
        assert not manager._publish_input_gain(70)
        assert not manager.set_input_gain(70)

    with (
        patch.object(clearvoice, "wp_set_setting", return_value=True),
        patch.object(clearvoice, "pw_set_node_volume", return_value=True),
        patch.object(clearvoice, "pw_node_exists", return_value=True),
    ):
        assert manager.set_input_gain(70)
        assert manager.set_output_gain(100)
        manager._running = True
        assert manager.set_lock_base_mic_audio(True)

    with patch.object(clearvoice, "wp_set_setting", return_value=False):
        manager._running = True
        assert not manager.set_lock_base_mic_audio(True)


def test_framework_internal_mic_base_gain_is_capped_on_that_port_only():
    def graph(components, port):
        return [
            {
                "id": 61,
                "type": "PipeWire:Interface:Device",
                "info": {
                    "params": {
                        "Route": [
                            {"name": port, "direction": "Input", "device": 0},
                            {"name": "analog-output-speaker", "direction": "Output", "device": 3},
                        ]
                    }
                },
            },
            {
                "id": 70,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "props": {
                        "node.name": "mic",
                        "device.id": 61,
                        "card.profile.device": 0,
                        "alsa.components": components,
                    }
                },
            },
        ]

    framework = "HDA:10ec0285,f111000b,00100002"
    for components, port, limit in (
        (framework, "analog-input-internal-mic", 30),
        (framework, "analog-input-headset-mic", None),  # a headset on the combo jack
        ("HDA:10ec0257,17aa22e8,00100302", "analog-input-internal-mic", None),
    ):
        with patch.object(clearvoice, "pw_dump_objects", return_value=graph(components, port)):
            assert clearvoice.pw_source_gain_limit("mic") == limit

    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    manager._base_mic_node = "mic"
    manager._input_gain_limit = 30
    with (
        patch.object(clearvoice, "wp_set_setting", return_value=True) as setting,
        patch.object(clearvoice, "pw_set_node_volume", return_value=True) as volume,
    ):
        assert manager.set_input_gain(100)
        setting.assert_called_once_with("clearvoice.base-mic-gain", "0.30")
        volume.assert_called_once_with("mic", 30)
        assert manager.config["input_gain_percent"] == 100  # other mics keep the setting

        # The captured mic's port switches in place (jack headset): the ceiling follows.
        with patch.object(
            clearvoice,
            "pw_dump_objects",
            return_value=graph(framework, "analog-input-headset-mic"),
        ):
            assert manager.refresh_input_gain_limit()
            assert not manager.refresh_input_gain_limit()
        assert manager.input_gain_limit is None
        assert volume.call_args.args == ("mic", 100)

        # Stopped: a mic that is not captured gets its own ceiling and is not claimed.
        manager._running = False
        manager._base_mic_node = None
        manager._input_gain_limit = None
        with (
            patch.object(manager, "_resolve_source", return_value="mic"),
            patch.object(
                clearvoice,
                "pw_dump_objects",
                return_value=graph(framework, "analog-input-internal-mic"),
            ),
        ):
            assert manager.set_input_gain(70)
        assert volume.call_args.args == ("mic", 30)
        assert manager._base_mic_node is None


def test_default_source_failure_unlocks_kills_and_restores():
    events = []

    class FakeProcess:
        def __init__(self):
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            events.append(("kill",))
            self.returncode = 0

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            events.append(("kill",))
            self.returncode = -9

    def fake_setting(key, value):
        events.append(("setting", key, value))
        return True

    def fake_set_default_source(name):
        events.append(("default", name))
        return name != clearvoice.VIRTUAL_MIC_NAME

    config = _config()
    config["speaker_enhancement"]["enabled"] = False
    manager = clearvoice.PipelineManager(config)
    manager._started_once = True

    with tempfile.TemporaryDirectory() as runtime:
        with (
            patch.object(clearvoice, "RUNTIME_DIR", Path(runtime)),
            patch.object(clearvoice, "find_ladspa_plugin", return_value="/tmp/plugin.so"),
            patch.object(
                clearvoice,
                "pw_list_sources",
                return_value=[{"name": "mic", "id": 1, "description": "Mic"}],
            ),
            patch.object(clearvoice, "pw_get_configured_default_source", return_value="mic"),
            patch.object(clearvoice, "pw_source_gain_limit", return_value=None),
            patch.object(clearvoice, "pactl_list_sinks", return_value=[]),
            patch.object(clearvoice, "pw_get_default_sink", return_value="sink"),
            patch.object(
                clearvoice,
                "pw_get_sink_active_port",
                return_value="analog-output-speaker",
            ),
            patch.object(manager, "_start_playback_output"),
            patch.object(clearvoice, "pw_wait_for_node", return_value=True),
            patch.object(clearvoice, "pw_node_exists", return_value=True),
            patch.object(clearvoice, "pw_set_node_volume", return_value=True),
            patch.object(clearvoice, "wp_set_setting", side_effect=fake_setting),
            patch.object(
                clearvoice, "pw_set_default_source", side_effect=fake_set_default_source
            ),
            patch.object(clearvoice, "save_config"),
            patch.object(clearvoice.subprocess, "Popen", side_effect=lambda *args, **kwargs: FakeProcess()),
            patch.object(clearvoice.time, "sleep"),
        ):
            ok, msg = manager.start()

    assert not ok
    assert "Could not set default source" in msg
    assert not manager.running
    assert manager._base_mic_node is None

    failed_default = events.index(("default", clearvoice.VIRTUAL_MIC_NAME))
    unlock = next(
        index
        for index, event in enumerate(events[failed_default + 1 :], failed_default + 1)
        if event == ("setting", "clearvoice.lock-base-mic-audio", "false")
    )
    killed = events.index(("kill",))
    restored = next(
        index
        for index, event in enumerate(events[killed + 1 :], killed + 1)
        if event == ("default", "mic")
    )
    assert failed_default < unlock < killed < restored


def test_noise_model_config_generation_and_stock_remains_unchanged():
    # sha256 of the stock config generated by the pre-plugin release (commit 9a8078d).
    pinned = {
        (): "5dcd316d9c9a1bb2b9cc6c99165907d8c07d0bd49f40dae8f6848cd8d72e0c40",
        (("studio_voice", False), ("target_source", "mic")): (
            "865a03a3619579282bd2cdbb2dea980bfa7ae953915159aa3c1c828ad717a6dc"
        ),
    }
    for kwargs, digest in pinned.items():
        generated = clearvoice._pw_conf_filter_chain(
            "/tmp/deepfilter.so", model="stock", latency_ms=35, **dict(kwargs)
        )
        # Intended changes since 9a8078d: denormal flushing on data loops, and
        # error-level PipeWire logs so a failed start reports why.
        generated = generated.replace("    cpu.zero.denormals = true\n", "", 1)
        generated = generated.replace("    log.level = 1\n", "    log.level = 0\n", 1)
        assert hashlib.sha256(generated.encode()).hexdigest() == digest
    stock = clearvoice._pw_conf_filter_chain("/tmp/deepfilter.so")
    assert "label  = deep_filter_mono" in stock
    assert '"Latency (ms)"' not in stock
    assert "node.latency = 256/48000" not in stock

    dfn3 = clearvoice._pw_conf_filter_chain(
        "/tmp/clearvoice.so", model="dfn3-ll", latency_ms=35
    )
    assert "label  = clearvoice_dfn3_ll_mono" in dfn3
    assert (
        '"Post Filter Beta" = 0.0\n'
        '                            "Latency (ms)" = 35'
    ) in dfn3
    assert dfn3.count("node.latency = 256/48000") == 2

    dfn3_int8 = clearvoice._pw_conf_filter_chain(
        "/tmp/clearvoice.so",
        model="dfn3-ll-int8",
        latency_ms=47,
        attenuation_db=80,
        min_proc_db=-10,
        max_erb_db=30,
        max_df_db=25,
        post_filter_beta=0.02,
    )
    assert "label  = clearvoice_dfn3_ll_int8_mono" in dfn3_int8
    assert (
        '"Attenuation Limit (dB)" = 80\n'
        '                            "Min processing threshold (dB)" = -10\n'
        '                            "Max ERB processing threshold (dB)" = 30\n'
        '                            "Max DF processing threshold (dB)" = 25\n'
        '                            "Post Filter Beta" = 0.02\n'
        '                            "Latency (ms)" = 47'
    ) in dfn3_int8
    assert dfn3_int8.count("node.latency = 256/48000") == 2
    assert list(clearvoice.NOISE_MODELS)[
        list(clearvoice.NOISE_MODELS).index("dfn3-ll") + 1
    ] == "dfn3-ll-int8"

    dfn3_npu = clearvoice._pw_conf_filter_chain(
        "/tmp/clearvoice.so", model="dfn3-ll-npu", latency_ms=47, attenuation_db=80
    )
    assert "label  = clearvoice_dfn3_ll_npu_mono" in dfn3_npu
    assert '"Attenuation Limit (dB)" = 80' in dfn3_npu
    assert '"Latency (ms)" = 47' in dfn3_npu

    fastenhancer = clearvoice._pw_conf_filter_chain(
        "/tmp/clearvoice.so", model="fastenhancer-b", latency_ms=35
    )
    assert "label  = clearvoice_fastenhancer_b_mono" in fastenhancer
    assert (
        'control = {\n                            "Latency (ms)" = 35\n'
        "                        }"
    ) in fastenhancer
    for stock_control in (
        "Attenuation Limit (dB)",
        "Min processing threshold (dB)",
        "Max ERB processing threshold (dB)",
        "Max DF processing threshold (dB)",
        "Post Filter Beta",
    ):
        assert stock_control not in fastenhancer

    fastenhancer_s = clearvoice._pw_conf_filter_chain(
        "/tmp/clearvoice.so", model="fastenhancer-s", latency_ms=80
    )
    assert "label  = clearvoice_fastenhancer_s_mono" in fastenhancer_s
    assert '"Latency (ms)" = 80' in fastenhancer_s

    fastenhancer_m = clearvoice._pw_conf_filter_chain(
        "/tmp/clearvoice.so", model="fastenhancer-m", latency_ms=35
    )
    assert "label  = clearvoice_fastenhancer_m_mono" in fastenhancer_m
    assert '"Latency (ms)" = 35' in fastenhancer_m
    assert fastenhancer_m.count("node.latency = 256/48000") == 2
    assert clearvoice.NOISE_MODELS["fastenhancer-m"] == "FastEnhancer-M"
    assert list(clearvoice.NOISE_MODELS)[-1] == "fastenhancer-m"


def test_noise_model_config_validation_defaults_unknown_and_clamps_latency():
    assert _config()["noise_cancellation"]["model"] == "stock"
    assert _config()["noise_cancellation"]["latency_ms"] == 35
    assert clearvoice._clamp_latency_ms(1) == 10
    assert clearvoice._clamp_latency_ms(250) == 200
    assert clearvoice._clamp_latency_ms("bad") == 35

    with tempfile.TemporaryDirectory() as directory:
        config_path = Path(directory) / "config.json"
        config_path.write_text(
            json.dumps(
                {"noise_cancellation": {"model": "mystery", "latency_ms": 300}}
            )
        )
        with patch.object(clearvoice, "CONFIG_FILE", config_path), patch.object(
            clearvoice.log, "warning"
        ) as warning:
            loaded = clearvoice.load_config()
    assert loaded["noise_cancellation"]["model"] == "stock"
    assert loaded["noise_cancellation"]["latency_ms"] == 200
    warning.assert_called_once()

    with tempfile.TemporaryDirectory() as directory:
        config_path = Path(directory) / "config.json"
        config_path.write_text(
            json.dumps({"noise_cancellation": {"model": "fastenhancer-m"}})
        )
        with patch.object(clearvoice, "CONFIG_FILE", config_path):
            loaded = clearvoice.load_config()
    assert loaded["noise_cancellation"]["model"] == "fastenhancer-m"

    with tempfile.TemporaryDirectory() as directory:
        config_path = Path(directory) / "config.json"
        config_path.write_text(
            json.dumps({"noise_cancellation": {"model": "dfn3-ll-int8"}})
        )
        with patch.object(clearvoice, "CONFIG_FILE", config_path):
            loaded = clearvoice.load_config()
    assert loaded["noise_cancellation"]["model"] == "dfn3-ll-int8"


def test_int8_noise_model_is_immediately_after_fp32_in_tray_order():
    model_order = list(clearvoice.NOISE_MODELS)
    assert model_order[model_order.index("dfn3-ll") + 1] == "dfn3-ll-int8"


def test_missing_optional_plugin_falls_back_without_persisting_preference():
    for model in ("dfn3-ll", "dfn3-ll-int8", "dfn3-ll-npu"):
        config = _config()
        config["noise_cancellation"]["model"] = model
        manager = clearvoice.PipelineManager(config)
        with tempfile.TemporaryDirectory() as directory:
            missing_plugin = Path(directory) / "missing.so"
            with (
                patch.object(clearvoice, "CLEARVOICE_LADSPA_PLUGIN", missing_plugin),
                patch.object(
                    manager, "_launch_filter_chain", return_value=(True, "")
                ) as launch,
                patch.object(clearvoice, "save_config") as save,
            ):
                assert manager._start_filter_chain("mic", "/stock.so")[0]
        assert launch.call_args.args[0:2] == ("stock", "/stock.so")
        assert manager.plugin_fallback_active
        assert manager.noise_model == model
        assert config["noise_cancellation"]["model"] == model
        assert "not found" in manager.take_fallback_notice()
        save.assert_not_called()


def test_custom_filter_chain_start_failure_retries_stock_once():
    config = _config()
    config["noise_cancellation"]["model"] = "fastenhancer-b"
    manager = clearvoice.PipelineManager(config)
    with tempfile.TemporaryDirectory() as directory:
        plugin = Path(directory) / "plugin.so"
        plugin.touch()
        with (
            patch.object(clearvoice, "CLEARVOICE_LADSPA_PLUGIN", plugin),
            patch.object(
                manager,
                "_launch_filter_chain",
                side_effect=[(False, "no filter node"), (True, "")],
            ) as launch,
            patch.object(clearvoice, "save_config") as save,
        ):
            assert manager._start_filter_chain("mic", "/stock.so")[0]
    assert [call.args[0] for call in launch.call_args_list] == [
        "fastenhancer-b",
        "stock",
    ]
    assert manager.plugin_fallback_active
    assert config["noise_cancellation"]["model"] == "fastenhancer-b"
    save.assert_not_called()


def test_native_voice_dynamics_replace_the_calf_plugins_with_one_mono_node():
    for studio, source in ((True, "lowmid:Out"), (False, "restore:Out")):
        conf = clearvoice._pw_conf_filter_chain(
            "/stock.so", studio_voice=studio, dynamics_plugin="/cv.so"
        )
        assert "calf.sourceforge.net" not in conf
        assert f"label  = {clearvoice.VOICE_DYNAMICS_LABEL}" in conf
        assert f'"Studio Voice" = {int(studio)}' in conf
        # One mono input; its two unconnected outputs keep the virtual mic stereo.
        assert re.findall(r'input = "dynamics:[^"]+"', conf) == ['input = "dynamics:Audio In"']
        assert f'{{ output = "{source}" input = "dynamics:Audio In" }}' in conf
        assert "output = \"dynamics:" not in conf


def test_stock_model_retries_with_calf_when_the_native_dynamics_fail():
    manager = clearvoice.PipelineManager(_config())
    with tempfile.TemporaryDirectory() as directory:
        plugin = Path(directory) / "plugin.so"
        plugin.touch()
        with (
            patch.object(clearvoice, "CLEARVOICE_LADSPA_PLUGIN", plugin),
            patch.object(
                manager,
                "_launch_filter_chain",
                side_effect=[(False, "cannot create label clearvoice_voice_dynamics"), (True, "")],
            ) as launch,
        ):
            assert manager._start_filter_chain("mic", "/stock.so")[0]
    first, second = launch.call_args_list
    assert first.args[0] == "stock" and first.args[4] == str(plugin)
    assert second.args[0] == "stock" and len(second.args) == 4  # Calf dynamics
    assert "voice dynamics failed" in manager.take_fallback_notice()


def test_filter_chain_process_exit_is_a_start_failure():
    manager = clearvoice.PipelineManager(_config())
    process = Mock(poll=Mock(return_value=1))
    with patch.object(clearvoice, "pw_node_exists") as node_exists:
        assert not manager._wait_for_filter_chain_node(process)
    node_exists.assert_not_called()


def test_filter_chain_start_failure_reports_this_attempts_stderr_only():
    manager = clearvoice.PipelineManager(_config())
    child = Mock(pid=52, poll=Mock(return_value=254))

    def spawn(argv, stdout, stderr):
        stderr.write(b"cannot create label clearvoice_dfn3_ll_npu_mono\n")
        stderr.flush()
        return child

    with tempfile.TemporaryDirectory() as directory:
        runtime = Path(directory)
        # The previous session's stats must not be mistaken for this failure.
        (runtime / "filter-chain.log").write_text(
            "clearvoice-ladspa stats label=clearvoice_dfn3_ll_int8_mono processed=1\n"
        )
        with (
            patch.object(clearvoice, "RUNTIME_DIR", runtime),
            patch.object(manager, "_spawn_child", side_effect=spawn),
            patch.object(manager, "_wait_for_filter_chain_node", return_value=False),
        ):
            ok, reason = manager._launch_filter_chain("dfn3-ll-npu", "/p.so", "mic", {})
    assert not ok
    assert reason == (
        "Filter-chain failed to start: cannot create label clearvoice_dfn3_ll_npu_mono"
    )
    assert manager._fc_log_reader is None


def test_noise_model_menu_saves_preference_retries_after_fallback_and_restarts():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    manager._activate_stock_fallback("earlier failure")
    tray = _bare_tray(manager)
    tray.config = manager.config
    tray._async_restart = Mock()
    item = Mock()
    item.get_active.return_value = True
    with patch.object(clearvoice, "save_config") as save:
        tray._on_noise_model(item, "dfn3-ll")
    assert manager.config["noise_cancellation"]["model"] == "dfn3-ll"
    save.assert_called_once_with(manager.config)
    tray._async_restart.assert_called_once_with(filter_only=True)
    # The pick is tried again rather than staying on this session's stock fallback.
    assert not manager.plugin_fallback_active
    assert manager.take_fallback_notice() is None

    manager._plugin_fallback = True
    manager._fc_model = "stock"
    tray._mi_status = Mock()
    clearvoice.ClearVoiceTray._update_status(tray)
    status = tray._mi_status.set_label.call_args.args[0]
    assert "Stock DeepFilterNet (fallback)" in status


def test_wait_for_nodes_gone_returns_as_soon_as_pw_dump_matches_nothing():
    present = Mock(returncode=0, stdout=json.dumps([_node("clearvoice_speakers")]))
    gone = Mock(returncode=0, stdout="")  # pw-dump prints nothing when no object matches
    with (
        patch.object(clearvoice.subprocess, "run", side_effect=[present, gone]) as run,
        patch.object(clearvoice.time, "sleep"),
    ):
        assert clearvoice.pw_wait_for_nodes_gone("clearvoice_", timeout=5)
    assert run.call_count == 2
    assert run.call_args.args[0] == ["pw-dump", "clearvoice_*"]

    with (
        patch.object(clearvoice.subprocess, "run", return_value=present),
        patch.object(clearvoice.time, "monotonic", side_effect=[0, 0, 2]),
        patch.object(clearvoice.time, "sleep"),
    ):
        assert not clearvoice.pw_wait_for_nodes_gone("clearvoice_", timeout=1)


def test_restart_restores_defaults_unless_the_new_graph_recreates_the_virtual_mic():
    def run(config, start_result):
        manager = clearvoice.PipelineManager(config)
        events = []

        def start():
            events.append("start")
            manager._running = start_result[0]
            return start_result

        with (
            patch.object(manager, "_kill_all", side_effect=lambda: events.append("kill")),
            patch.object(
                manager, "_restore_previous_defaults", side_effect=lambda: events.append("restore")
            ),
            patch.object(
                clearvoice, "pw_wait_for_nodes_gone", side_effect=lambda *a, **k: events.append("gone")
            ),
            patch.object(manager, "_start_locked", side_effect=start),
            patch.object(manager, "_request_mic_reconcile"),
            patch.object(clearvoice, "wp_set_setting", return_value=True),
        ):
            manager._running = True
            assert manager.restart() == start_result
            if start_result[0]:
                assert manager.stop()[0]
        return events

    # Virtual mic comes back: keep it as the default; a real stop still restores.
    assert run(_config(), (True, "ok")) == ["kill", "gone", "start", "kill", "restore"]
    # Early start exit (no _fail_start): defaults restored.
    assert run(_config(), (False, "No audio source device found")) == [
        "kill", "gone", "start", "restore",
    ]


def test_restart_into_speaker_only_graph_restores_mic_default_even_if_nc_turns_off_mid_restart():
    config = _config()
    config["speaker_enhancement"]["enabled"] = True
    config["previous_default_source"] = "alsa_input.mic"
    manager = clearvoice.PipelineManager(config)
    manager._running = True
    manager._started_once = True
    sources = []

    def nodes_gone(*_args, **_kwargs):
        config["noise_cancellation"]["enabled"] = False  # user toggles NC during the wait
        return True

    with (
        patch.object(manager, "_kill_all"),
        patch.object(clearvoice, "pw_wait_for_nodes_gone", side_effect=nodes_gone),
        patch.object(
            clearvoice,
            "pactl_list_sinks",
            return_value=[
                {
                    "name": "alsa_output.speakers",
                    "properties": {"alsa.components": "HDA:10ec0285,f111000b,00100002"},
                }
            ],
        ),
        patch.object(clearvoice, "pw_get_default_sink", return_value="alsa_output.speakers"),
        patch.object(clearvoice, "pw_get_sink_active_port", return_value="analog-output-speaker"),
        patch.object(manager, "_start_playback_output"),
        patch.object(clearvoice, "wp_set_setting", return_value=True),
        patch.object(clearvoice, "save_config"),
        patch.object(
            clearvoice, "pw_set_default_source", side_effect=lambda name: sources.append(name) or True
        ),
        patch.object(manager, "_request_mic_reconcile"),
    ):
        assert manager.restart()[0]

    assert manager.running and not manager.nc_enabled
    assert sources == ["alsa_input.mic"]


def _running_filter_manager(beamforming: bool):
    config = _config()
    config["beamforming"]["enabled"] = beamforming
    manager = clearvoice.PipelineManager(config)
    manager._running = True
    manager._base_mic_node = "mic"
    manager._fc_proc = Mock(pid=11, poll=Mock(return_value=None))
    manager._ec_proc = Mock(pid=12, poll=Mock(return_value=None)) if beamforming else None
    manager._spk_proc = Mock(pid=13, poll=Mock(return_value=None))
    return manager


def test_filter_only_restart_relaunches_noise_filter_and_keeps_other_stages():
    for beamforming, expected_target in ((True, clearvoice.EC_SOURCE_NAME), (False, "mic")):
        manager = _running_filter_manager(beamforming)
        old_fc, ec, spk = manager._fc_proc, manager._ec_proc, manager._spk_proc
        targets = []

        def start_filter(target, _plugin, manager=manager):
            targets.append(target)
            manager._fc_proc = Mock(pid=21, poll=Mock(return_value=None))
            return True, ""

        with (
            patch.object(clearvoice, "pw_wait_for_nodes_gone", return_value=True),
            patch.object(clearvoice, "find_ladspa_plugin", return_value="/tmp/df.so"),
            patch.object(manager, "_start_filter_chain", side_effect=start_filter),
            patch.object(manager, "set_output_gain", return_value=True),
            patch.object(clearvoice, "pw_set_default_source", return_value=True),
            patch.object(manager, "_request_mic_reconcile") as reconcile,
        ):
            assert manager.restart_filter_chain()[0], beamforming

        old_fc.terminate.assert_called_once()
        spk.terminate.assert_not_called()
        if ec:
            ec.terminate.assert_not_called()
        assert targets == [expected_target]
        assert manager.running and not manager.transitioning
        reconcile.assert_called_once_with()


def test_filter_only_restart_fails_open_or_falls_back_to_full_restart():
    manager = _running_filter_manager(beamforming=True)
    ec, spk = manager._ec_proc, manager._spk_proc
    with (
        patch.object(clearvoice, "pw_wait_for_nodes_gone", return_value=True),
        patch.object(clearvoice, "find_ladspa_plugin", return_value="/tmp/df.so"),
        patch.object(manager, "_start_filter_chain", return_value=(False, "boom")),
        patch.object(manager, "_restore_previous_defaults") as restore,
        patch.object(clearvoice, "wp_set_setting", return_value=True),
    ):
        assert manager.restart_filter_chain() == (False, "boom")
    ec.terminate.assert_called_once()
    spk.terminate.assert_called_once()
    restore.assert_called_once_with()
    assert not manager.running

    manager = _running_filter_manager(beamforming=False)
    spk = manager._spk_proc
    with (
        patch.object(clearvoice, "pw_wait_for_nodes_gone", return_value=True),
        patch.object(clearvoice, "find_ladspa_plugin", return_value="/tmp/df.so"),
        patch.object(manager, "_start_filter_chain", return_value=(True, "")),
        patch.object(manager, "set_output_gain", return_value=False),
        patch.object(clearvoice, "pw_set_default_source", return_value=True),
        patch.object(manager, "_restore_previous_defaults"),
        patch.object(clearvoice, "wp_set_setting", return_value=True),
    ):
        assert not manager.restart_filter_chain()[0]  # lock_base_mic_audio defaults on
    spk.terminate.assert_called_once()
    assert not manager.running

    manager = _running_filter_manager(beamforming=False)
    manager._fc_proc = None  # noise filter not part of the running graph
    with patch.object(manager, "restart", return_value=(True, "restarted")) as restart:
        assert manager.restart_filter_chain() == (True, "restarted")
    restart.assert_called_once_with()


def _alsa_device(route, volume=0.5):
    return {
        "id": 54,
        "type": "PipeWire:Interface:Device",
        "info": {
            "props": {"device.name": "alsa_card.x", "device.api": "alsa"},
            "params": {
                "Route": [{"name": route, "available": "yes", "props": {"volume": volume}}],
                "EnumProfile": [{"name": "output:analog-stereo", "available": "yes"}],
            },
        },
    }


def _sink(name, node_id):
    return {
        "id": node_id,
        "type": "PipeWire:Interface:Node",
        "info": {"props": {"node.name": name, "media.class": "Audio/Sink"}},
    }


def test_monitor_signals_route_changes_but_not_volume_or_clearvoice_nodes():
    on_route = Mock()
    monitor = clearvoice.PipeWireMonitor(Mock(), on_route_change=on_route)

    def diff(objects):
        monitor._check_diff(json.dumps(objects).encode())
        fired = on_route.call_count
        on_route.reset_mock()
        return fired

    with patch.object(clearvoice.GLib, "idle_add", side_effect=lambda fn, *args: fn(*args)):
        assert diff([_alsa_device("analog-output-speaker"), _sink("alsa_output.x", 60)]) == 0
        assert diff([_alsa_device("analog-output-speaker", volume=0.9)]) == 0
        assert diff([_sink(clearvoice.SPEAKER_SINK_NAME, 61)]) == 0
        assert diff([_alsa_device("analog-output-headphones")]) == 1
        assert diff([_sink("bluez_output.40_B3_FA_86_16_ED.1", 62)]) == 1
        assert diff([{"id": 62, "type": None, "info": None}]) == 1
        assert diff([{"id": 61, "type": None, "info": None}]) == 0


def test_route_events_coalesce_into_one_probe():
    tray = _bare_tray(clearvoice.PipelineManager(_config()))
    tray._probe_route = Mock()
    tray._on_mic_event = Mock()
    with patch.object(clearvoice.GLib, "timeout_add") as timeout_add:
        for _ in range(3):
            tray._on_route_event()
        timeout_add.assert_called_once()
        delay, callback = timeout_add.call_args.args
        assert delay == clearvoice.ROUTE_EVENT_DEBOUNCE_MS
        assert callback() is False
        tray._probe_route.assert_called_once_with()
        tray._on_mic_event.assert_called_once_with()  # an input port may have moved
        tray._on_route_event()
        assert timeout_add.call_count == 2


def _source(name, node_id, volume=1.0):
    return {
        "id": node_id,
        "type": "PipeWire:Interface:Node",
        "info": {
            "props": {"node.name": name, "media.class": "Audio/Source"},
            "params": {"Props": [{"volume": volume}]},
        },
    }


def test_monitor_signals_mics_coming_and_going_but_not_volume_or_clearvoice_nodes():
    on_sources = Mock()
    monitor = clearvoice.PipeWireMonitor(Mock(), on_sources_change=on_sources)

    def diff(objects):
        monitor._check_diff(json.dumps(objects).encode())
        fired = on_sources.call_count
        on_sources.reset_mock()
        return fired

    with patch.object(clearvoice.GLib, "idle_add", side_effect=lambda fn, *args: fn(*args)):
        assert diff([_source("alsa_input.mic", 70)]) == 0
        assert diff([_source("alsa_input.mic", 70, volume=0.5)]) == 0
        assert diff([_source(clearvoice.VIRTUAL_MIC_NAME, 71)]) == 0
        assert diff([_source("bluez_input.headset", 72)]) == 1
        assert diff([{"id": 70, "type": None, "info": None}]) == 1
        assert diff([{"id": 71, "type": None, "info": None}]) == 0


def test_selected_mic_falls_back_to_auto_and_is_restored_when_it_returns():
    config = _config()
    config["source_device"] = "usb"
    config["previous_default_source"] = "internal"
    manager = clearvoice.PipelineManager(config)
    manager._running = True
    manager._base_mic_node = "usb"
    usb = {"name": "usb", "priority": 50}
    internal = {"name": "internal", "priority": 100}
    jack = {"name": "jack", "priority": 300}

    def mic_after(*sources):
        """False when the running mic stays; else the mic a restart switches to."""
        with patch.object(clearvoice, "pw_list_sources", return_value=list(sources)):
            if not manager.mic_source_changed():
                return False
            manager._base_mic_node = manager._resolve_source()
            return manager._base_mic_node

    assert mic_after(usb, internal, jack) is False
    assert mic_after(internal, jack) == "internal"  # unplugged: Auto, the user's default first
    assert mic_after(jack) == "jack"  # then the highest-priority mic
    assert mic_after(internal, jack) == "internal"
    assert mic_after(usb, internal, jack) == "usb"  # the selected mic is back
    assert mic_after() is None and manager.mic_waiting  # no mic: wait
    assert mic_after() is False
    with patch.object(clearvoice, "pw_list_sources", return_value=None):
        assert not manager.mic_source_changed()  # PipeWire unreachable: keep the graph


def test_start_without_any_mic_waits_instead_of_failing():
    config = _config()
    config["speaker_enhancement"]["enabled"] = False
    config["beamforming"]["enabled"] = True
    manager = clearvoice.PipelineManager(config)
    manager._started_once = True
    with tempfile.TemporaryDirectory() as runtime:
        with (
            patch.object(clearvoice, "RUNTIME_DIR", Path(runtime)),
            patch.object(clearvoice, "find_ladspa_plugin", return_value="/tmp/plugin.so"),
            patch.object(clearvoice, "pw_list_sources", return_value=[]),
            patch.object(
                clearvoice, "pw_get_configured_default_source", return_value="alsa_input.usb"
            ),
            patch.object(clearvoice, "pactl_list_sinks", return_value=[]),
            patch.object(clearvoice, "pw_get_default_sink", return_value="sink"),
            patch.object(
                clearvoice, "pw_get_sink_active_port", return_value="analog-output-speaker"
            ),
            patch.object(manager, "_start_playback_output"),
            patch.object(clearvoice, "wp_set_setting", return_value=True) as setting,
            patch.object(clearvoice, "pw_set_default_source") as set_default,
            patch.object(clearvoice, "save_config"),
            patch.object(clearvoice.subprocess, "Popen") as popen,
        ):
            assert manager.start()[0]

    assert manager.running and manager.mic_waiting
    popen.assert_not_called()
    set_default.assert_not_called()
    assert config["previous_default_source"] == "alsa_input.usb"
    assert ("clearvoice.lock-base-mic-audio", "false") in [
        call.args for call in setting.call_args_list
    ]
    with patch.object(
        clearvoice, "pw_list_sources", return_value=[{"name": "alsa_input.usb"}]
    ):
        assert manager.mic_source_changed()


def test_mic_event_during_a_restart_or_start_is_rechecked_when_it_finishes():
    manager = clearvoice.PipelineManager(_config())
    tray = _bare_tray(manager)
    tray._async_restart = Mock()
    with (
        patch.object(clearvoice.GLib, "timeout_add", side_effect=lambda _delay, fn: fn()),
        patch.object(clearvoice.GLib, "idle_add", side_effect=lambda fn, *args: fn(*args)),
        patch.object(
            clearvoice.threading, "Thread", side_effect=lambda target, daemon: Mock(start=target)
        ),
        patch.object(manager, "mic_source_changed", return_value=True),
    ):
        # Mid-restart the pipeline is stopped: the event must still be kept.
        manager._running = False
        manager._transitioning = True
        tray._on_mic_event()
        tray._async_restart.assert_not_called()
        manager._running = True
        manager._transitioning = False
        tray._finish_async_restart(True, "ok", False)
        tray._async_restart.assert_called_once_with()

        # Same while ClearVoice is being enabled.
        manager._running = False
        tray._enable_converge_running = True
        tray._on_mic_event()
        manager._running = True
        tray._enable_converge_running = False
        tray._finish_enabled_converge(True, True, "")
    assert tray._async_restart.call_count == 2


def test_route_event_during_a_restart_or_probe_is_rechecked_when_it_finishes():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    tray = _bare_tray(manager)
    with (
        patch.object(clearvoice.GLib, "timeout_add", side_effect=lambda _delay, fn: fn()),
        patch.object(clearvoice.GLib, "idle_add", side_effect=lambda fn, *args: fn(*args)),
        patch.object(
            clearvoice.threading, "Thread", side_effect=lambda target, daemon: Mock(start=target)
        ),
        patch.object(clearvoice, "pactl_list_sinks", return_value=[]) as sinks,
        patch.object(manager, "route_changed", return_value=False),
        patch.object(tray, "_on_mic_event"),
    ):
        # A headphone plug while a restart is in flight: its route snapshot may predate it.
        tray._route_restart_pending = True
        tray._on_route_event()
        sinks.assert_not_called()
        tray._finish_async_restart(True, "ok", True)
        assert sinks.call_count == 1
        # And one arriving while the previous probe is still running.
        tray._route_probe_pending = True
        tray._on_route_event()
        assert sinks.call_count == 1
        tray._on_route_probe_complete(None, None)
        assert sinks.call_count == 2
    assert not tray._route_event_deferred


def _launch_running_filter_chain(manager, runtime: Path, model: str):
    """Run the real launcher with only the child process and node wait mocked."""
    child = Mock(pid=51, poll=Mock(return_value=None))
    with (
        patch.object(clearvoice, "RUNTIME_DIR", runtime),
        patch.object(manager, "_spawn_child", return_value=child),
        patch.object(manager, "_wait_for_filter_chain_node", return_value=True),
    ):
        ok, _ = manager._launch_filter_chain(model, "/tmp/plugin.so", "mic", {})
    assert ok
    manager._running = True
    return runtime / "filter-chain.log"


FATAL_LINE = "clearvoice-ladspa fatal label=clearvoice_dfn3_ll_mono reason=backend\n"


def test_fatal_plugin_log_after_node_exists_triggers_health_restart_fallback():
    config = _config()
    config["noise_cancellation"]["model"] = "dfn3-ll"
    manager = clearvoice.PipelineManager(config)
    with tempfile.TemporaryDirectory() as directory:
        runtime = Path(directory)
        # A fatal line from an earlier attempt must never count for this one.
        (runtime / "filter-chain.log").write_text(FATAL_LINE)
        log_path = _launch_running_filter_chain(manager, runtime, "dfn3-ll")
        with patch.object(clearvoice, "save_config") as save:
            assert manager.check_health()
            assert not manager.plugin_fallback_active
            # The child writes a fatal line after its node already exists.
            with open(log_path, "a") as child_stderr:
                child_stderr.write(FATAL_LINE)
            assert not manager.check_health()
        manager._close_filter_chain_log()
    assert manager.plugin_fallback_active
    assert config["noise_cancellation"]["model"] == "dfn3-ll"
    assert "fatal" in manager.take_fallback_notice()
    save.assert_not_called()


def test_fatal_line_is_read_from_child_stderr_inode_after_log_path_rotation():
    manager = clearvoice.PipelineManager(_config())
    with tempfile.TemporaryDirectory() as directory:
        runtime = Path(directory)
        log_path = _launch_running_filter_chain(manager, runtime, "dfn3-ll")
        rotated = runtime / "filter-chain.log.1"
        log_path.rename(rotated)
        log_path.write_text("")
        with open(rotated, "a") as child_stderr:  # child keeps its original inode
            child_stderr.write(FATAL_LINE)
        assert not manager.check_health()
        manager._close_filter_chain_log()
    assert manager.plugin_fallback_active


def test_fatal_line_is_handled_while_promotion_waits_for_missing_worker():
    config = _config()
    config["noise_cancellation"]["model"] = "dfn3-ll"
    manager = clearvoice.PipelineManager(config)
    waiting = threading.Event()
    release = threading.Event()

    def promotion_waiting_for_worker(*_args, **_kwargs):
        waiting.set()
        release.wait(5)

    with tempfile.TemporaryDirectory() as directory:
        log_path = _launch_running_filter_chain(manager, Path(directory), "dfn3-ll")
        manager._mic_demand = True
        manager._reconcile_requested = True
        manager._reconcile_running = True
        with (
            patch.object(manager, "_reconcile_aec_links"),
            patch.object(
                clearvoice,
                "promote_deepfilter_worker",
                side_effect=promotion_waiting_for_worker,
            ),
        ):
            reconciler = threading.Thread(target=manager._mic_reconcile_loop)
            reconciler.start()
            try:
                assert waiting.wait(5)
                with open(log_path, "a") as child_stderr:
                    child_stderr.write(FATAL_LINE)
                assert not manager.check_health()
            finally:
                release.set()
                reconciler.join(5)
        manager._close_filter_chain_log()
    assert manager.plugin_fallback_active


def test_health_check_skips_while_lifecycle_lock_is_held():
    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    manager._fc_model = "fastenhancer-b"
    manager._fc_proc = Mock(pid=61, poll=Mock(return_value=-15))  # intentional SIGTERM
    with manager._lock:
        assert manager.check_health()
    assert manager._fc_crash_times == []
    assert not manager.plugin_fallback_active


def test_two_crashes_of_the_clearvoice_plugin_in_60_seconds_fall_back_to_stock():
    # A custom noise model, and the stock model whose output dynamics load the plugin.
    for model, native_dynamics in (("fastenhancer-s", False), ("stock", True)):
        config = _config()
        config["noise_cancellation"]["model"] = model
        manager = clearvoice.PipelineManager(config)
        manager._running = True
        manager._fc_model = model
        manager._fc_native_dynamics = native_dynamics
        manager._fc_proc = Mock(pid=81, poll=Mock(return_value=1))
        clock = [10.0]
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(clearvoice, "RUNTIME_DIR", Path(directory)),
                patch.object(
                    clearvoice.time, "monotonic", side_effect=lambda: clock[0]
                ),
                patch.object(clearvoice, "save_config") as save,
            ):
                assert not manager.check_health()
                assert not manager.plugin_fallback_active
                manager._fc_crash_counted = False
                manager._fc_proc = Mock(pid=82, poll=Mock(return_value=-9))
                clock[0] = 50.0
                assert not manager.check_health()
        assert manager.plugin_fallback_active
        assert "twice within 60 seconds" in manager.take_fallback_notice()
        assert config["noise_cancellation"]["model"] == model
        save.assert_not_called()


def test_clearvoice_stats_warn_only_above_five_percent_concealment():
    manager = clearvoice.PipelineManager(_config())
    assert clearvoice._parse_clearvoice_stats(
        "clearvoice-ladspa stats label=clearvoice_dfn3_ll_mono "
        "processed=100 concealed=7 discarded_late=0 input_dropped=0 "
        "output_dropped=0 settling=0 throttled=0 oversized_blocks=0"
    ) == {"label": "clearvoice_dfn3_ll_mono", "processed": 100, "concealed": 7}

    def stats(processed, concealed):
        return (
            "clearvoice-ladspa stats label=clearvoice_dfn3_ll_mono "
            f"processed={processed} concealed={concealed}\n"
        )

    clock = [100.0]
    with tempfile.TemporaryDirectory() as directory:
        log_path = _launch_running_filter_chain(manager, Path(directory), "dfn3-ll")
        with (
            patch.object(clearvoice.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(clearvoice.log, "warning") as warning,
        ):

            def tick(*lines):
                with open(log_path, "a") as child_stderr:
                    child_stderr.writelines(lines)
                assert manager.check_health()

            tick(stats(100, 0), stats(200, 5))  # exactly 5%: no warning
            assert warning.call_count == 0
            tick(stats(300, 11))  # 6%: warns
            assert warning.call_count == 1
            clock[0] = 130.0
            tick(stats(400, 30))  # 19% within 60 s: rate-limited
            assert warning.call_count == 1
            tick(stats(50, 40))  # new plugin instance: counters reset, no delta
            assert warning.call_count == 1
            clock[0] = 161.0
            tick(stats(150, 50))  # 10% after 60 s: warns again
            assert warning.call_count == 2
        manager._close_filter_chain_log()
    assert not manager.plugin_fallback_active


def test_worker_selection_uses_exact_custom_name_and_keeps_stock_layout():
    ps_result = Mock(
        returncode=0,
        stdout=(
            "100 pipewire TS\n101 unrelated-worker TS\n"
            "102 cv-dsp-worker TS\n103 data-loop.0 RR\n"
        ),
    )
    with patch.object(clearvoice.subprocess, "run", return_value=ps_result):
        assert clearvoice._deepfilter_thread(100, worker_name="cv-dsp-worker") == (
            102,
            "",
        )
        stock_worker, reason = clearvoice._deepfilter_thread(100)
    assert stock_worker is None
    assert reason.startswith("ambiguous")

    manager = clearvoice.PipelineManager(_config())
    manager._running = True
    manager._mic_demand = True
    manager._fc_model = "fastenhancer-b"
    manager._fc_proc = Mock(pid=101, poll=Mock(return_value=None))
    with patch.object(clearvoice, "promote_deepfilter_worker") as promote:
        manager._reconcile_deepfilter(True, 0, 0)
    assert promote.call_args.kwargs["worker_name"] == "cv-dsp-worker"


def main():
    for name, test in sorted(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("ClearVoice tests passed")


if __name__ == "__main__":
    main()
