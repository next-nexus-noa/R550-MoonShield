import ast
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as N
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wheeltec_yolo.sound_engine import SoundEngine, SoundRouter, FILES
from generate_demo_sounds import generate


class Process:
    def __init__(self):
        self.returncode = None
        self.stderr = io.BytesIO()
        self.terminated = self.killed = False
    def poll(self): return self.returncode
    def terminate(self): self.terminated = True
    def kill(self): self.killed = True
    def wait(self, timeout): self.returncode = -15; return -15


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.bank = Path(self.temp.name)
        for filename in FILES.values():
            (self.bank/filename).write_bytes(b'fake wav for fake player')
        self.time, self.calls, self.processes, self.logs = 10., [], [], []
        def spawn(command, **kwargs):
            self.calls.append(command)
            proc = Process()
            self.processes.append(proc)
            return proc
        self.engine = SoundEngine(self.bank/'custom', self.bank, clock=lambda: self.time,
                                  spawn=spawn, log=self.logs.append)
    def tearDown(self):
        self.engine.close()
        self.temp.cleanup()

    def test_priority_preempts_without_overlapping_old_process(self):
        self.engine.request('anomaly', 20)
        self.engine.tick()
        self.engine.request('retreat', 80)
        self.assertTrue(self.processes[0].terminated)
        self.engine.tick()
        self.assertEqual(len(self.calls), 1)
        self.processes[0].returncode = -15
        self.engine.tick()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.engine.current['key'], 'retreat')

    def test_stale_notices_do_not_play_later(self):
        self.engine.request('anomaly', ttl=1.)
        self.time += 2.
        self.engine.tick()
        self.assertEqual(self.calls, [])

    def test_queue_is_bounded_and_duplicates_are_coalesced(self):
        for _ in range(4): self.engine.request('anomaly')
        self.assertEqual(len(self.engine.queue), 1)
        for key in FILES: self.engine.request(key)
        self.assertLessEqual(len(self.engine.queue), 8)

    def test_attack_heartbeat_preempts_bgm_and_expires(self):
        self.engine.bgm = True
        self.engine.tick()
        self.assertEqual(self.engine.current['key'], 'bgm')
        self.engine.attack(True)
        self.assertTrue(self.processes[-1].terminated)
        self.processes[-1].returncode = -15
        self.engine.tick()
        self.assertEqual(self.engine.current['key'], 'attack')
        self.time += 1.
        self.engine.tick()
        self.assertTrue(self.processes[-1].terminated)
        self.processes[-1].returncode = -15
        self.engine.tick()
        self.assertEqual(self.engine.current['key'], 'bgm')

    def test_attack_off_cancels_current_audio(self):
        self.engine.attack(True)
        self.engine.tick()
        self.engine.attack(False)
        self.assertTrue(self.processes[0].terminated)

    def test_audio_device_is_passed_as_one_argument_without_shell(self):
        self.engine.device = 'plughw:CARD=Device,DEV=0'
        self.engine.request('complete')
        self.engine.tick()
        self.assertEqual(self.calls[0][2:4], ['-D', 'plughw:CARD=Device,DEV=0'])
        self.assertEqual(self.calls[0][-1], str(self.bank/'complete.wav'))

    def test_backend_failure_is_logged_and_backed_off(self):
        self.engine.request('complete')
        self.engine.tick()
        self.processes[-1].stderr = io.BytesIO(b'audio device busy')
        self.processes[-1].returncode = 1
        self.engine.tick()
        self.assertIn('audio device busy', self.engine.last_error)
        self.engine.request('resume')
        self.engine.tick()
        self.assertEqual(len(self.calls), 1)

    def test_missing_backend_or_muted_does_not_spawn(self):
        self.engine.available = False
        self.engine.request('complete')
        self.engine.tick()
        self.assertEqual(self.calls, [])
        self.engine.available, self.engine.muted = True, True
        self.engine.request('complete')
        self.engine.tick()
        self.assertEqual(self.calls, [])

    def test_missing_file_does_not_crash_or_retry_each_tick(self):
        (self.bank/'complete.wav').unlink()
        self.engine.request('complete')
        self.engine.tick()
        self.assertIn('complete.wav', self.engine.last_error)
        self.assertFalse(self.calls)

    def test_child_is_killed_if_termination_does_not_finish(self):
        self.engine.request('complete')
        self.engine.tick()
        self.engine.stop_all()
        self.time += .4
        self.engine.tick()
        self.assertTrue(self.processes[0].killed)
        self.assertEqual(len(self.calls), 1)

    def test_close_stops_owned_process_and_discards_queue(self):
        self.engine.request('complete')
        self.engine.tick()
        self.engine.close()
        self.assertTrue(self.processes[0].terminated)
        self.assertIsNone(self.engine.proc)
        self.assertEqual(self.engine.queue, [])


class Recorder:
    def __init__(self): self.calls, self.cancels, self.effects = [], [], []
    def request(self, key, priority, group, ttl): self.calls.append(key)
    def cancel(self, groups): self.cancels.append(groups)
    def attack(self, enabled): self.effects.append(enabled)


class RouterTests(unittest.TestCase):
    def test_backup_announces_once_then_resume(self):
        self.router.previous_state = 'NAV'
        self.router.patrol(dict(state='NAV', backup='WAIT'))
        self.router.patrol(dict(state='NAV', backup='FORCED_REVERSE'))
        self.router.patrol(dict(state='NAV', backup=None))
        self.assertEqual(self.engine.calls, ['retreat', 'resume'])

    def test_patrol_done_announces_completion_once(self):
        self.router.previous_state = 'NAV'
        self.router.patrol(dict(state='DONE'))
        self.router.patrol(dict(state='DONE'))
        self.assertEqual(self.engine.calls, ['complete'])

    def setUp(self):
        self.engine, self.time = Recorder(), 10.
        self.router = SoundRouter(self.engine, clock=lambda: self.time)

    def test_inspection_and_attack_start_do_not_double_alarm(self):
        self.router.inspection(dict(label='monster', state='confirmed', object_id=6))
        self.router.event(dict(event='started', object_id=6))
        self.assertEqual(self.engine.calls, ['monster'])

    def test_repeated_retreat_requests_are_deduplicated(self):
        self.router.event(dict(event='retreat_requested', object_id=6))
        self.time += 2.
        self.router.event(dict(event='retreat_requested', object_id=6))
        self.assertEqual(self.engine.calls, ['retreat'])

    def test_complete_and_lost_have_different_feedback_and_then_resume(self):
        self.router.event(dict(event='finished:completed', object_id=6, blocked=False))
        self.assertEqual(self.engine.calls, ['complete', 'resume'])
        self.engine.calls.clear()
        self.router.event(dict(event='finished:target_lost', object_id=7, blocked=False))
        self.assertEqual(self.engine.calls, ['lost', 'resume'])

    def test_blocked_has_no_resume_and_state_update_does_not_double_alert(self):
        self.router.previous_state = 'NAV'
        self.router.event(dict(event='finished:retreat_navigation_failed', object_id=6, blocked=True))
        self.router.patrol(dict(state='BLOCKED', inspect=None))
        self.assertEqual(self.engine.calls, ['blocked'])

    def test_repeated_anomaly_at_same_place_is_quiet(self):
        self.router.anomaly(1., 0.)
        self.time += 6.
        self.router.anomaly(1.1, .1)
        self.assertEqual(self.engine.calls, ['anomaly'])

    def test_entering_attack_does_not_announce_resume_from_inspection(self):
        self.router.previous_state, self.router.previous_inspect = 'NAV', 'WAIT'
        self.router.patrol(dict(state='NAV', inspect=None, attack=dict(active=True)))
        self.assertEqual(self.engine.calls, [])


class AssetTests(unittest.TestCase):
    def test_generated_tones_are_valid_pcm_and_existing_user_files_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            kept = Path(directory)/'complete.wav'
            kept.write_bytes(b'user recording')
            made = generate(directory)
            self.assertNotIn('complete.wav', made)
            self.assertEqual(kept.read_bytes(), b'user recording')
            for name in made:
                with wave.open(str(Path(directory)/name)) as audio:
                    self.assertEqual(audio.getnchannels(), 1)
                    self.assertEqual(audio.getsampwidth(), 2)
                    self.assertGreater(audio.getnframes(), 1000)


class FakeNode:
    def __init__(self, name):
        self.params, self.subscribers = {}, {}
    def declare_parameter(self, name, value): self.params[name] = value
    def get_parameter(self, name): return N(value=self.params[name])
    def create_subscription(self, kind, topic, callback, qos): self.subscribers[topic] = callback
    def create_publisher(self, *args): return N(publish=lambda msg: None)
    def create_timer(self, *args): pass
    def get_logger(self): return N(info=lambda *args: None, warn=lambda *args: None)


class RosAdapterTests(unittest.TestCase):
    def node(self):
        source = Path(__file__).resolve().parents[1]/'wheeltec_yolo/patrol_sound.py'
        original = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef))
        env = dict(Node=FakeNode, Path=Path, shutil=N(which=lambda name: '/usr/bin/aplay'),
            String=lambda **kwargs: N(**kwargs), PoseStamped=object, json=json, math=math,
            get_package_share_directory=lambda package: str(source.parents[1]),
            SoundEngine=SoundEngine, SoundRouter=SoundRouter, FILES=FILES)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[original], type_ignores=[])), str(source), 'exec'), env)
        node = env['PatrolSound']()
        node.ros_now = lambda: 100.
        return node

    def test_actual_node_constructs_and_subscribes_to_current_patrol_interfaces(self):
        node = self.node()
        self.assertIn('/attack_effect', node.subscribers)
        self.assertIn('/inspection_result', node.subscribers)
        self.assertIn('/patrol_state', node.subscribers)
        self.assertTrue(node.engine.available)

    def test_stale_or_malformed_events_do_not_play(self):
        node = self.node()
        accepted = []
        for data in ('invalid', '[]', '{"stamp": 1}', '{"stamp": 101}'):
            node.message(N(data=data), accepted.append)
        self.assertEqual(accepted, [])
        node.message(N(data='{"stamp": 99}'), accepted.append)
        self.assertEqual(len(accepted), 1)

    def test_late_effect_after_finished_event_does_not_restart_attack_audio(self):
        node = self.node()
        node.router.attack_active = False
        node.effect(dict(led=True))
        self.assertEqual(node.engine.attack_until, 0.)

    def test_mute_and_test_commands_do_not_affect_navigation(self):
        node = self.node()
        node.command(N(data='mute'))
        self.assertTrue(node.engine.muted)
        node.command(N(data='unmute'))
        node.command(N(data='test'))
        self.assertEqual(node.engine.queue[0]['key'], 'startup')
        self.assertNotIn('/cmd_vel', node.subscribers)


if __name__ == '__main__':
    unittest.main()
