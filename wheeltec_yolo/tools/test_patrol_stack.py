"""Offline supervisor command, ownership and failure tests; never starts ROS."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import Mock, patch

path = Path(__file__).with_name('patrol_stack.py')
spec = importlib.util.spec_from_file_location('patrol_stack', path)
stack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stack)


class StackTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((path.parents[1]/'config/patrol_stack.json').read_text(encoding='utf-8'))

    def test_all_requested_services_and_dynamic_manager_are_included(self):
        foundation, tasks = stack.commands(self.config)
        self.assertEqual([name for name, _ in foundation], ['navigation', 'camera', 'yolo', 'foxglove', 'video', 'semantic_map'])
        self.assertEqual([name for name, _ in tasks], ['sound', 'dynamic_objects', 'patrol', 'environment'])
        text = repr(foundation+tasks)
        self.assertNotIn('decide_node', text)
        self.assertNotIn('stuck_watchdog', text)

    def test_current_map_semantic_file_and_direct_backup_selection_are_preserved(self):
        _, tasks = stack.commands(self.config)
        patrol = dict(tasks)['patrol']
        self.assertIn('backup_force:=true', patrol)
        self.assertIn('semantic_file:='+self.config['semantic_file'], patrol)
        self.assertIn('dry_run:=false', dict(tasks)['environment'])

    def test_paths_with_spaces_are_single_arguments(self):
        self.config['model'] = '/some path/a model.pt'
        foundation, _ = stack.commands(self.config)
        self.assertIn('model_path:=/some path/a model.pt', dict(foundation)['yolo'])

    def test_optional_web_services_can_be_disabled(self):
        self.config.update(with_video=False, with_foxglove=False)
        foundation, _ = stack.commands(self.config)
        self.assertEqual([name for name, _ in foundation], ['navigation', 'camera', 'yolo', 'semantic_map'])

    def test_processes_have_separate_logs_and_owned_process_groups(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(stack.subprocess, 'Popen') as popen:
            manager = stack.Processes(directory)
            manager.start('camera', ['ros2', 'run', 'camera'])
            self.assertTrue(popen.call_args.kwargs['start_new_session'])
            self.assertTrue((Path(directory)/'camera.log').exists())
            manager.children[0][2].close()

    def test_child_failure_is_reported_with_its_log(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = stack.Processes(directory)
            manager.children = [('yolo', N(poll=lambda: 1, returncode=1), None)]
            with self.assertRaisesRegex(RuntimeError, 'yolo.log'):
                manager.check()

    def test_sound_failure_does_not_stop_navigation(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = stack.Processes(directory)
            manager.children = [('sound', N(poll=lambda: 1, returncode=1), None)]
            manager.check()
            manager.check()
            self.assertEqual(manager.optional_failures, {'sound'})

    def test_audio_options_and_disable_switch(self):
        result = self.merged(['--sound', 'audio_device:=plughw:CARD=Device,DEV=0',
                              '--sound', 'bgm_enabled:=true'])
        command = dict(stack.commands(result)[1])['sound']
        self.assertIn('audio_device:=plughw:CARD=Device,DEV=0', command)
        self.assertIn('bgm_enabled:=true', command)
        result = self.merged(['--no-sound'])
        self.assertNotIn('sound', dict(stack.commands(result)[1]))

    def test_original_no_sound_overrides_saved_audio_setting(self):
        self.config['with_sound'] = True
        self.config['sound'] = dict(enabled=True)
        disabled = self.merged(['--no-sound'])
        self.assertNotIn('sound', dict(stack.commands(disabled)[1]))

    def test_removed_sound_enabled_option_is_not_accepted(self):
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            stack.argument_parser().parse_args(['--sound-enabled', 'false'])

    def test_fast_vision_thresholds_are_forwarded_as_patrol_parameters(self):
        result = self.merged(['-p', 'attack_fast_frames:=2', '-p', 'attack_fast_confidence:=0.5'])
        command = dict(stack.commands(result)[1])['patrol']
        self.assertIn('attack_fast_frames:=2', command)
        self.assertIn('attack_fast_confidence:=0.5', command)

    def test_stop_cancels_goal_owner_then_stops_only_owned_groups(self):
        calls = []
        with tempfile.TemporaryDirectory() as directory, patch.object(stack.os, 'killpg', create=True,
                side_effect=lambda pid, sig: calls.append(('signal', pid))):
            manager = stack.Processes(directory)
            outputs = [Mock(), Mock()]
            manager.children = [('navigation', N(pid=101, wait=lambda timeout: None), outputs[0]),
                                ('patrol', N(pid=102, wait=lambda timeout: None), outputs[1])]
            manager.stop(lambda: calls.append(('stop_motion', 0)))
            self.assertEqual(calls, [('signal', 102), ('stop_motion', 0), ('signal', 101)])
            self.assertTrue(all(output.close.called for output in outputs))

    def test_shell_wrapper_has_linux_line_endings_and_sources_environment(self):
        data = path.with_name('start_patrol.sh').read_bytes()
        self.assertNotIn(b'\r', data)
        self.assertIn(b'/opt/ros/humble/setup.bash', data)
        self.assertIn(b'exec python3', data)

    def merged(self, options):
        return stack.merged_config(self.config, stack.argument_parser().parse_args(options))

    def test_patrol_parameters_repeat_and_do_not_modify_saved_config(self):
        result = self.merged(['-p', 'clearance:=0.35', '-p', 'clearance:=0.40', '-p', 'backup_force:=false'])
        self.assertEqual(result['patrol']['clearance'], .40)
        self.assertIs(result['patrol']['backup_force'], False)
        self.assertEqual(self.config['patrol']['clearance'], .30)
        patrol = dict(stack.commands(result)[1])['patrol']
        self.assertIn('clearance:=0.4', patrol)
        self.assertIn('backup_force:=false', patrol)

    def test_environment_and_yolo_options_reach_only_their_own_nodes(self):
        result = self.merged(['--env', 'margin:=0.35', '--yolo', 'max_fps:=2.0'])
        foundation, tasks = stack.commands(result)
        self.assertIn('margin:=0.35', dict(tasks)['environment'])
        self.assertNotIn('margin:=0.35', dict(tasks)['patrol'])
        self.assertIn('max_fps:=2.0', dict(foundation)['yolo'])

    def test_model_image_semantic_aliases_update_effective_preflight_and_probe_values(self):
        result = self.merged(['--yolo', 'model_path:=/a model.pt', '--yolo', 'image_topic:=/usb/image',
                              '-p', 'semantic_file:=/new objects.json'])
        self.assertEqual(result['model'], '/a model.pt')
        self.assertEqual(result['image_topic'], '/usb/image')
        self.assertEqual(result['semantic_file'], '/new objects.json')
        self.assertIn('semantic_file:=/new objects.json', dict(stack.commands(result)[1])['patrol'])

    def test_camera_nav_and_foxglove_are_launch_arguments(self):
        result = self.merged(['--camera', 'camera_mode:=usb', '--nav', 'map:=/new map.yaml',
                              '--nav', 'params:=/new params.yaml', '--foxglove', 'port:=8766'])
        foundation = dict(stack.commands(result)[0])
        self.assertEqual(result['map'], '/new map.yaml')
        self.assertEqual(result['nav_params'], '/new params.yaml')
        self.assertIn('map:=/new map.yaml', foundation['navigation'])
        self.assertIn('port:=8766', foundation['foxglove'])
        self.assertNotIn('--ros-args', foundation['camera'])

    def test_common_flags_initial_pose_and_component_switches(self):
        result = self.merged(['--map', '/m.yaml', '--nav-params', '/p.yaml', '--model', '/model.pt',
                              '--class-alias', '', '--semantic-file', '/objects.json',
                              '--initial-pose', '1', '-2', '90', '--no-video', '--no-foxglove'])
        self.assertEqual(result['initial_pose'], [1., -2., 90.])
        self.assertEqual(result['class_alias'], '')
        self.assertEqual([key for key, _ in stack.commands(result)[0]], ['navigation', 'camera', 'yolo', 'semantic_map'])

    def test_video_controller_and_dynamic_parameters_keep_types(self):
        result = self.merged(['--video', 'port:=8081', '--controller', 'FollowPath.vx_max:=0.12',
                              '--dynamic', 'object_radius:=0.15'])
        foundation, tasks = stack.commands(result)
        self.assertEqual(result['controller']['FollowPath.vx_max'], .12)
        self.assertIn('port:=8081', dict(foundation)['video'])
        self.assertIn('object_radius:=0.15', dict(tasks)['dynamic_objects'])

    def test_invalid_assignment_and_timeout_are_rejected_before_launch(self):
        with self.assertRaises(ValueError):
            self.merged(['-p', 'clearance=0.3'])
        with self.assertRaises(ValueError):
            self.merged(['--startup-timeout', '-1'])

    def test_print_config_does_not_start_or_require_ros(self):
        with patch.object(stack, 'preflight') as preflight, patch('builtins.print') as printing:
            self.assertEqual(stack.main(['--print-config', '-p', 'spacing:=0.7']), 0)
            preflight.assert_not_called()
            data = json.loads(printing.call_args.args[0])
            self.assertEqual(data['patrol']['spacing'], .7)


if __name__ == '__main__':
    unittest.main()
