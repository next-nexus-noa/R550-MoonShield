#!/usr/bin/env python3
"""Supervise the demonstrated patrol stack in one foreground terminal.

No ROS imports until runtime, so command building can be tested off the robot.
Processes have separate logs and process groups. Only owned groups are stopped.
"""
import argparse
import copy
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def ros_value(value):
    return json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value


def run_node(executable, params=None, package='wheeltec_yolo'):
    command = ['ros2', 'run', package, executable]
    if params:
        command += ['--ros-args']
        for key, value in params.items():
            command += ['-p', key+':='+ros_value(value)]
    return command


def assignments(values, typed=True):
    result = {}
    for assignment in values:
        name, separator, value = assignment.partition(':=')
        if not separator or not name.strip() or not value:
            raise ValueError('参数格式应为 name:=value：'+assignment)
        if typed:
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        result[name] = value
    return result


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'config/patrol_stack.json')
    parser.add_argument('--check', action='store_true', help='check dependencies without starting')
    parser.add_argument('--print-config', action='store_true', help='print merged configuration without ROS checks')
    for option in ('map', 'nav-params', 'semantic-file', 'model', 'class-alias', 'image-topic'):
        parser.add_argument('--'+option)
    parser.add_argument('--initial-pose', nargs=3, type=float, metavar=('X', 'Y', 'YAW_DEG'))
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--no-foxglove', action='store_true')
    parser.add_argument('--no-sound', action='store_true', help='disable patrol audio')
    parser.add_argument('--startup-timeout', type=float)
    parser.add_argument('-p', '--patrol', action='append', default=[], metavar='NAME:=VALUE',
                        help='patrol_planner ROS parameter; repeat for more parameters')
    parser.add_argument('--env', '--environment', dest='environment', action='append', default=[], metavar='NAME:=VALUE')
    parser.add_argument('--yolo', action='append', default=[], metavar='NAME:=VALUE')
    parser.add_argument('--camera', action='append', default=[], metavar='NAME:=VALUE', help='camera launch argument')
    parser.add_argument('--nav', '--navigation', dest='navigation', action='append', default=[], metavar='NAME:=VALUE',
                        help='Nav2 outer launch argument; controller parameters use --controller')
    parser.add_argument('--controller', action='append', default=[], metavar='NAME:=VALUE', help='controller_server ROS parameter')
    parser.add_argument('--foxglove', action='append', default=[], metavar='NAME:=VALUE', help='bridge launch argument')
    parser.add_argument('--video', action='append', default=[], metavar='NAME:=VALUE')
    parser.add_argument('--dynamic', action='append', default=[], metavar='NAME:=VALUE')
    parser.add_argument('--sound', action='append', default=[], metavar='NAME:=VALUE')
    return parser


def merged_config(config, args):
    config = copy.deepcopy(config)
    for key in ('map', 'nav_params', 'semantic_file', 'model', 'class_alias', 'image_topic', 'initial_pose', 'startup_timeout'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.no_video:
        config['with_video'] = False
    if args.no_foxglove:
        config['with_foxglove'] = False
    if args.no_sound:
        config['with_sound'] = False
    for group in ('patrol', 'environment', 'yolo', 'camera', 'navigation', 'controller', 'foxglove', 'video', 'dynamic', 'sound'):
        config.setdefault(group, {}).update(assignments(getattr(args, group), group not in ('camera', 'navigation', 'foxglove')))
    # Resolve these aliases once so preflight, readiness probes and browser URLs
    # use the SAME effective topic/path as the launched process.
    for group, name, key in [('navigation', 'map', 'map'), ('navigation', 'params', 'nav_params'),
                             ('patrol', 'semantic_file', 'semantic_file'), ('yolo', 'model_path', 'model'),
                             ('yolo', 'class_alias', 'class_alias'), ('yolo', 'image_topic', 'image_topic')]:
        if name in config[group]:
            config[key] = config[group][name]
    if not math.isfinite(float(config['startup_timeout'])) or config['startup_timeout'] <= 0:
        raise ValueError('startup_timeout须为正数')
    return config


def launch_arguments(values):
    return [name+':='+ros_value(value) for name, value in values.items()]


def commands(config):
    navigation = dict(config.get('navigation', {}), map=config['map'], params=config['nav_params'])
    camera = {'camera_mode': 'usb'}
    camera.update(config.get('camera', {}))
    yolo = dict(image_topic=config['image_topic'], model_path=config['model'],
                class_alias=config['class_alias'], max_fps=3.0)
    yolo.update(config.get('yolo', {}))
    foundation = [
        ('navigation', ['ros2', 'launch', 'wheeltec_nav2', 'wheeltec_nav2.launch.py',
                        *launch_arguments(navigation)]),
        ('camera', ['ros2', 'launch', 'turn_on_wheeltec_robot', 'wheeltec_camera.launch.py', *launch_arguments(camera)]),
        ('yolo', run_node('detect_node', yolo)),
    ]
    if config['with_foxglove']:
        foundation.append(('foxglove', ['ros2', 'launch', 'foxglove_bridge', 'foxglove_bridge_launch.xml',
                                       *launch_arguments(config.get('foxglove', {}))]))
    if config['with_video']:
        video = dict(address='0.0.0.0', port=8080)
        video.update(config.get('video', {}))
        foundation.append(('video', run_node('web_video_server', video, 'web_video_server')))
    patrol = dict(config['patrol'], semantic_file=config['semantic_file'])
    patrol['publish_semantic_map'] = False  # bridge is the sole map publisher
    patrol.setdefault('reach_radius', .12)
    patrol.setdefault('min_goal_dist', .12)
    patrol.setdefault('nav_goal_tolerance', config.get('controller', {}).get('goal_checker.xy_goal_tolerance', .12))
    foundation.append(('semantic_map', [sys.executable, str(Path(__file__).with_name('semantic_map_bridge.py')),
        '--ros-args', '-p', 'semantic_radius:='+ros_value(patrol.get('semantic_radius', .15))]))
    environment = {'dry_run': False}
    environment.update(config['environment'])
    tasks = [('dynamic_objects', run_node('dynamic_object_monitor', config.get('dynamic', {}))),
             ('patrol', run_node('patrol_planner', patrol)),
             ('environment', run_node('environment_monitor', environment))]
    if config.get('with_sound', True):
        tasks.insert(0, ('sound', run_node('patrol_sound', config.get('sound', {}))))
    return foundation, tasks


def preflight(config):
    for key in ('workspace', 'map', 'model'):
        if not Path(config[key]).exists():
            raise RuntimeError(f'{key} 不存在：{config[key]}')
    packages = ['wheeltec_yolo', 'wheeltec_nav2', 'turn_on_wheeltec_robot']
    packages += ['foxglove_bridge'] if config['with_foxglove'] else []
    packages += ['web_video_server'] if config['with_video'] else []
    prefixes = {}
    for package in packages:
        result = subprocess.run(['ros2', 'pkg', 'prefix', package], capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise RuntimeError('缺少ROS包 '+package+'；网页服务可安装 ros-humble-web-video-server，桥接可安装 ros-humble-foxglove-bridge')
        prefixes[package] = Path(result.stdout.strip())
    if not Path(config['nav_params']).exists():
        from make_patrol_nav_params import patch
        source = prefixes['wheeltec_nav2']/'share/wheeltec_nav2/param/wheeltec_params/param_mini_akm.yaml'
        output = Path(config['nav_params'])
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('xb') as stream:
            stream.write(patch(source.read_bytes()))
        print('已生成持久化导航参数：', output, flush=True)
    from semantic_nav_params import prepare
    prepare(config)
    result = subprocess.run(['ros2', 'node', 'list'], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError('无法检查已有ROS节点：'+result.stderr.strip())
    conflicts = {'controller_server', 'amcl', 'patrol_planner', 'environment_monitor',
                 'safe_explorer', 'assigner', 'robot_picker', 'yolo_detect', 'foxglove_bridge',
                 'web_video_server', 'dynamic_object_monitor', 'semantic_map_bridge', 'patrol_sound'}
    if config.get('with_sound', True):
        conflicts.add('bgm_player')
    found = [name for name in result.stdout.splitlines() if name.rsplit('/', 1)[-1] in conflicts]
    if found:
        raise RuntimeError('已有相关节点运行，请先停止旧任务（本脚本不擅自杀其他会话）：'+', '.join(found))


class Processes:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.children = []
        self.optional_failures = set()

    def start(self, name, command):
        output = (self.directory/(name+'.log')).open('w', encoding='utf-8')
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            env.setdefault(key, '1')
        try:
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=env)
        except Exception:
            output.close()
            raise
        self.children.append((name, process, output))
        print('启动 '+name+' → '+str(self.directory/(name+'.log')), flush=True)

    def check(self):
        for name, process, _ in self.children:
            if process.poll() is not None:
                if name == 'sound':
                    if name not in self.optional_failures:
                        print('音效节点已退出，巡航继续；查看 '+str(self.directory/'sound.log'), flush=True)
                        self.optional_failures.add(name)
                    continue
                raise RuntimeError(f'{name} 已退出（{process.returncode}），查看 {self.directory/(name+".log")}')

    def stop(self, stop_motion=None):
        # Stop the goal owner first, while navigation still exists to acknowledge
        # cancellation. Then stop owned launch groups, including grandchildren.
        ordered = sorted(self.children, key=lambda item: item[0] != 'patrol')
        stopped_motion = False
        for index, (name, process, _) in enumerate(ordered):
            if name != 'patrol' and not stopped_motion and stop_motion is not None:
                try:
                    stop_motion()
                except Exception:
                    pass
                stopped_motion = True
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                continue
            if name == 'patrol':
                try:
                    process.wait(timeout=7.)
                except subprocess.TimeoutExpired:
                    pass
        deadline = time.monotonic()+8.
        for _, process, output in ordered:
            try:
                process.wait(timeout=max(.01, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=2.)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            output.close()


def make_probe(config):
    import rclpy
    import tf2_ros
    from rclpy.node import Node
    from rclpy.action import ActionClient
    from rclpy.parameter import Parameter
    from rcl_interfaces.srv import SetParameters
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import OccupancyGrid
    from sensor_msgs.msg import Image, LaserScan
    from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
    from std_msgs.msg import String
    from nav2_msgs.action import NavigateToPose
    from lifecycle_msgs.srv import GetState

    class Probe(Node):
        def __init__(self):
            super().__init__('patrol_stack_supervisor')
            self.seen = {}
            self.lifecycle = {}
            self.requests = {}
            self.initial_sent = config.get('initial_pose') is None
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, '/map', lambda msg: self.seen.update(map=time.monotonic()), qos)
            for topic, kind, key in [(config['image_topic'], Image, 'image'), ('/scan', LaserScan, 'scan')]:
                self.create_subscription(kind, topic, lambda msg, name=key: self.sensor(msg, name), qos_profile_sensor_data)
            self.create_subscription(String, '/target_detection', self.detection, 10)
            self.buf = tf2_ros.Buffer()
            tf2_ros.TransformListener(self.buf, self)
            self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
            for name in ('amcl', 'controller_server', 'planner_server', 'behavior_server'):
                self.lifecycle[name] = self.create_client(GetState, '/'+name+'/get_state')
            self.states = {}
            self.initial_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
            self.stop_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        def sensor(self, msg, name):
            age = self.get_clock().now().nanoseconds/1e9-(msg.header.stamp.sec+msg.header.stamp.nanosec/1e9)
            if 0 <= age <= 2.:
                self.seen[name] = time.monotonic()

        def detection(self, msg):
            try:
                data = json.loads(msg.data)
                age = self.get_clock().now().nanoseconds/1e9-data['stamp']
                if 0 <= age <= 2. and isinstance(data['detections'], list) and not data.get('error'):
                    self.seen['yolo'] = time.monotonic()
            except (ValueError, TypeError, KeyError):
                pass

        def missing(self):
            now = time.monotonic()
            missing = [name for name in ('map', 'scan', 'image', 'yolo')
                       if name not in self.seen or name != 'map' and now-self.seen[name] > 2.]
            for name, client in self.lifecycle.items():
                future = self.requests.get(name)
                if future is not None and future.done():
                    try:
                        self.states[name] = future.result().current_state.id
                    except Exception:
                        self.states[name] = 0
                    self.requests.pop(name)
                if name not in self.requests and client.service_is_ready():
                    self.requests[name] = client.call_async(GetState.Request())
                if self.states.get(name) != 3:
                    missing.append(name+' active')
            if not self.initial_sent and self.states.get('amcl') == 3 and 'map' in self.seen:
                x, y, degrees = config['initial_pose']
                msg = PoseWithCovarianceStamped()
                msg.header.frame_id = 'map'
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.pose.pose.position.x, msg.pose.pose.position.y = float(x), float(y)
                msg.pose.pose.orientation.z = math.sin(math.radians(degrees)/2)
                msg.pose.pose.orientation.w = math.cos(math.radians(degrees)/2)
                msg.pose.covariance[0] = msg.pose.covariance[7] = .04
                msg.pose.covariance[35] = .03
                self.initial_pub.publish(msg)
                self.initial_sent = True
            if not self.nav.server_is_ready():
                missing.append('navigate_to_pose')
            try:
                tf = self.buf.lookup_transform('map', 'base_footprint', rclpy.time.Time(),
                                               rclpy.duration.Duration(seconds=0.))
                age = self.get_clock().now().nanoseconds/1e9-(tf.header.stamp.sec+tf.header.stamp.nanosec/1e9)
                if not -1.5 <= age <= 2.:  # AMCL can postdate map TF by transform_tolerance
                    missing.append('fresh map TF')
            except tf2_ros.TransformException:
                missing.append('map TF')
            return missing

        def slow_speed(self):
            client = self.create_client(SetParameters, '/controller_server/set_parameters')
            values = {'FollowPath.vx_max': .15, 'FollowPath.vx_min': -.10}
            values.update(config.get('controller', {}))
            try:
                if not client.wait_for_service(timeout_sec=3.):
                    raise RuntimeError('controller_server参数服务不可用，未启动巡航')
                request = SetParameters.Request()
                request.parameters = [Parameter(name, value=value).to_parameter_msg() for name, value in values.items()]
                future = client.call_async(request)
                rclpy.spin_until_future_complete(self, future, timeout_sec=5.)
                if not future.done():
                    future.cancel()
                    raise RuntimeError('controller_server参数设置超时，未启动巡航')
                response = future.result()
                if response is None or len(response.results) != len(values):
                    raise RuntimeError('controller_server参数服务响应无效，未启动巡航')
                failures = [name+': '+item.reason for name, item in zip(values, response.results) if not item.successful]
                if failures:
                    raise RuntimeError('controller_server参数设置失败，未启动巡航：'+'; '.join(failures))
            finally:
                self.destroy_client(client)

        def stop_motion(self):
            for _ in range(5):
                self.stop_pub.publish(Twist())
                rclpy.spin_once(self, timeout_sec=.05)

    return Probe()


def main(argv=None):
    args = argument_parser().parse_args(argv)
    config = merged_config(json.loads(args.config.read_text(encoding='utf-8-sig')), args)
    if config.get('initial_pose') is not None and (len(config['initial_pose']) != 3 or
            not all(math.isfinite(float(v)) for v in config['initial_pose'])):
        raise ValueError('initial_pose须为[x米,y米,车头角度]或null')
    foundation, tasks = commands(config)
    if args.print_config:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0
    preflight(config)
    foundation, tasks = commands(config)  # preflight derives the runtime Nav2 file
    if args.check:
        print(json.dumps(dict(foundation=foundation, after_ready=tasks), ensure_ascii=False, indent=2))
        return 0
    import fcntl
    lock_path = Path(config['workspace'])/'.patrol_stack.lock'
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('统一启动脚本已在运行')
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        directory = Path(config['workspace'])/'logs'/('patrol_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        processes = Processes(directory)
        stopping = [False]
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda number, frame: stopping.__setitem__(0, True))
        probe = None
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        # argparse already consumed the wrapper options. Only child nodes get
        # the ROS parameters assembled by run_node().
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        try:
            for name, command in foundation:
                processes.start(name, command)
            probe = make_probe(config)
            deadline, ready_since, last_print = time.monotonic()+config['startup_timeout'], None, 0.
            while not stopping[0]:
                processes.check()
                rclpy.spin_once(probe, timeout_sec=.1)
                missing = probe.missing()
                now = time.monotonic()
                if not missing:
                    ready_since = ready_since or now
                    if now-ready_since >= 2.:
                        break
                else:
                    ready_since = None
                if now-last_print >= 5.:
                    print('等待就绪：'+', '.join(missing or ['稳定观测2秒']), flush=True)
                    last_print = now
                if now > deadline:
                    raise RuntimeError('启动超时，未启动巡航。缺少：'+', '.join(missing))
            if not stopping[0]:
                probe.slow_speed()
                for name, command in tasks:
                    processes.start(name, command)
                print('整套已启动。日志：'+str(directory), flush=True)
                if config['with_foxglove']:
                    print('Foxglove连接：ws://'+config['robot_ip']+':'+str(config['foxglove'].get('port', 8765)), flush=True)
                if config['with_video']:
                    print('相机：http://'+config['robot_ip']+':'+str(config['video'].get('port', 8080))+
                          '/stream?topic='+config['image_topic']+'&qos_profile=sensor_data', flush=True)
                print('Ctrl+C停止本脚本启动的整套进程。接口就绪不等于定位匹配正确，车辆需放在已标定起点。', flush=True)
            while not stopping[0]:
                processes.check()
                rclpy.spin_once(probe, timeout_sec=.2)
        finally:
            print('正在停止本次任务……', flush=True)
            processes.stop(probe.stop_motion if probe is not None and rclpy.ok() else None)
            if probe is not None and rclpy.ok():
                probe.stop_motion()
                probe.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('启动/运行失败：'+str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
