#!/usr/bin/env python3
"""One foreground mapping session: start_mapping.sh NAME WIDTH HEIGHT.

Enter/s/Ctrl+C saves the current map before stopping SLAM; q discards explicitly.
No inference that exploration is complete from quiet frontiers or low gain.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import select
import shlex
import shutil
import signal
import subprocess
import sys
import time

from patrol_stack import Processes, assignments


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', help='map basename, e.g. bedroom or moon_demo')
    p.add_argument('width', type=float, help='exploration width in map x, metres')
    p.add_argument('height', type=float, help='exploration height in map y, metres')
    p.add_argument('--workspace', type=Path, default=Path('/home/wheeltec/wheeltec_ros2'))
    p.add_argument('--maps-dir', type=Path)
    p.add_argument('--nav-params', type=Path)
    p.add_argument('--center-x', type=float)
    p.add_argument('--center-y', type=float)
    p.add_argument('--duration', type=float, default=0., help='save after N seconds of exploration; 0=manual')
    p.add_argument('--startup-timeout', type=float, default=120.)
    p.add_argument('--settle', type=float, default=6., help='map update settling time after stopping motion')
    p.add_argument('--progress-period', type=float, default=5., help='print mapping progress every N seconds')
    p.add_argument('--robot-ip', default='192.168.0.100')
    p.add_argument('--no-foxglove', action='store_true')
    p.add_argument('--check', action='store_true', help='validate dependencies, do not launch')
    p.add_argument('-p', '--explorer', action='append', default=[], metavar='NAME:=VALUE')
    return p


def validate(args):
    name = args.name
    for suffix in ('.yaml', '.yml', '.pgm', '.png'):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    if not name or name in ('.', '..') or any(c in name for c in '/\\\x00\r\n'):
        raise ValueError('地图名称只能是文件名，不能包含目录或路径跳转')
    for value in (args.width, args.height, args.startup_timeout, args.progress_period):
        if not math.isfinite(value) or value <= 0:
            raise ValueError('范围及启动超时须为正数')
    for value in (args.duration, args.settle):
        if not math.isfinite(value) or value < 0:
            raise ValueError('运行时长和存图等待时间不能为负')
    if any(value is not None and not math.isfinite(value) for value in (args.center_x, args.center_y)):
        raise ValueError('边界中心须为有限数值')
    args.name = name
    args.workspace = args.workspace.resolve()
    args.maps_dir = (args.maps_dir or args.workspace/'maps').resolve()
    args.nav_params = (args.nav_params or args.workspace/'param_mini_akm_patrol.yaml').resolve()
    params = dict(stall_timeout=6.0, failure_cooldown=60.0, blocked_ttl=300.0,
                  low_gain_cooldown=120.0, gain_radius=1.0)
    params.update(assignments(args.explorer))
    if 'record_file' in params:
        raise ValueError('record_file由本次地图会话单独绑定，不手动覆盖')
    args.explorer_params = params
    return args


def boundary(width, height, robot, center_x=None, center_y=None):
    cx = robot[0] if center_x is None else center_x
    cy = robot[1] if center_y is None else center_y
    if not (cx-width/2 <= robot[0] <= cx+width/2 and cy-height/2 <= robot[1] <= cy+height/2):
        raise ValueError('机器人起点必须在探索矩形内')
    return [(cx-width/2, cy-height/2), (cx+width/2, cy-height/2),
            (cx+width/2, cy+height/2), (cx-width/2, cy+height/2), robot[:2]]


def map_progress(grid, points):
    """Known-map fraction inside the fixed exploration rectangle, not reachability.

    Cells outside the current OccupancyGrid count as unknown. Cell-centre
    sampling gives an area estimate even for rotated/non-aligned map origins.
    """
    info = grid.info
    res = info.resolution
    if res <= 0 or len(grid.data) != info.width*info.height or len(points) < 4:
        raise ValueError('无法统计无效地图或探索边界')
    xmin, xmax = min(p[0] for p in points[:4]), max(p[0] for p in points[:4])
    ymin, ymax = min(p[1] for p in points[:4]), max(p[1] for p in points[:4])
    area = (xmax-xmin)*(ymax-ymin)
    if area <= 0:
        raise ValueError('探索范围面积须为正')
    q, origin = info.origin.orientation, info.origin.position
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(c*(x-origin.x)+s*(y-origin.y), -s*(x-origin.x)+c*(y-origin.y))
               for x in (xmin, xmax) for y in (ymin, ymax)]
    col0, col1 = max(0, math.floor(min(p[0] for p in corners)/res)), min(info.width, math.ceil(max(p[0] for p in corners)/res))
    row0, row1 = max(0, math.floor(min(p[1] for p in corners)/res)), min(info.height, math.ceil(max(p[1] for p in corners)/res))
    free = occupied = 0
    for row in range(row0, row1):
        for col in range(col0, col1):
            x, y = (col+.5)*res, (row+.5)*res
            wx, wy = origin.x+c*x-s*y, origin.y+s*x+c*y
            if not xmin <= wx < xmax or not ymin <= wy < ymax:
                continue
            value = grid.data[row*info.width+col]
            free += 0 <= value < 50
            occupied += value >= 50
    cell_area = res*res
    known_area = min(area, (free+occupied)*cell_area)
    # Clamp centre-sampling rounding at non-grid-aligned rectangle edges.
    scale = known_area/((free+occupied)*cell_area) if free+occupied else 1.
    return dict(scope_percent=100.*known_area/area, scope_area=area,
                scope_free_area=free*cell_area*scale, scope_occupied_area=occupied*cell_area*scale,
                scope_unknown_area=max(0., area-known_area),
                global_known_cells=sum(value >= 0 for value in grid.data), cell_area=cell_area)


class ProgressReporter:
    def __init__(self, points, started, period=5.):
        self.points, self.started, self.period = points, started, period
        self.last_print = None
        self.last_known = None
        self.known_peak = 0
        self.last_growth = started

    def update(self, grid, now, phase='等待状态', candidates=None, target=None):
        if self.last_print is not None and now-self.last_print < self.period:
            return None
        stats = map_progress(grid, self.points)
        known = stats['global_known_cells']
        delta = known-self.last_known if self.last_known is not None else 0
        if self.last_known is None or known >= self.known_peak+5:
            self.known_peak, self.last_growth = known, now
        stats.update(elapsed_seconds=max(0., now-self.started), new_known_cells=delta,
                     seconds_without_growth=max(0., now-self.last_growth), phase=phase,
                     candidates=candidates, target=target)
        self.last_known, self.last_print = known, now
        return stats


def progress_text(stats):
    elapsed = int(stats['elapsed_seconds'])
    minutes, seconds = divmod(elapsed, 60)
    target = stats['target']
    goal = '(%.2f, %.2f)' % (target[0], target[1]) if isinstance(target, (list, tuple)) and len(target) >= 2 else '无'
    candidates = stats['candidates'] if stats['candidates'] is not None else '未知'
    return (f"[建图 {minutes:02d}:{seconds:02d}] 范围已知约 {stats['scope_percent']:.1f}%"
            f" | 自由 {stats['scope_free_area']:.2f}m² | 障碍 {stats['scope_occupied_area']:.2f}m²"
            f" | 未知 {stats['scope_unknown_area']:.2f}m²\n"
            f"  本周期全图净增 {stats['new_known_cells']:+d}格"
            f" | 距明显增长 {stats['seconds_without_growth']:.0f}s"
            f" | 状态 {stats['phase']} | 候选 {candidates} | 目标 {goal}")


def package_share(package):
    result = subprocess.run(['ros2', 'pkg', 'prefix', package], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError('缺少ROS包：'+package)
    return Path(result.stdout.strip())/'share'/package


def preflight(args):
    tools = Path(__file__).resolve().parent
    for name in ('safe_explorer.py', 'exploration_safety.py', 'mapping_frontiers.launch.py'):
        if not (tools/name).is_file():
            raise RuntimeError('缺少工具：'+str(tools/name))
    rrt, slam = package_share('wheeltec_robot_rrt'), package_share('wheeltec_slam_toolbox')
    package_share('nav2_map_server')
    if not args.no_foxglove:
        package_share('foxglove_bridge')
    for path in (slam/'launch/online_async_launch.py', rrt/'launch/navigation/nav2_navigation_launch.py',
                 rrt/'config/exploration_params.yaml'):
        if not path.is_file():
            raise RuntimeError('厂家安装文件不存在：'+str(path))
    if not args.nav_params.exists():
        from make_patrol_nav_params import patch
        source = package_share('wheeltec_nav2')/'param/wheeltec_params/param_mini_akm.yaml'
        args.nav_params.parent.mkdir(parents=True, exist_ok=True)
        with args.nav_params.open('xb') as stream:
            stream.write(patch(source.read_bytes()))
    result = subprocess.run(['ros2', 'node', 'list'], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError('无法检查已有ROS节点：'+result.stderr)
    forbidden = {'patrol_planner', 'safe_explorer', 'slam_toolbox', 'map_server', 'amcl',
                 'controller_server', 'robot_state_publisher', 'assigner', 'robot_picker',
                 'global_rrt', 'local_rrt', 'find_robot_action_server', 'find_coloured_box_action_server'}
    existing = {line.strip().rsplit('/', 1)[-1] for line in result.stdout.splitlines()}
    if existing & forbidden:
        raise RuntimeError('请先停止旧建图/巡航/导航：'+', '.join(sorted(existing & forbidden)))
    return rrt, slam, 'foxglove_bridge' in existing


def foundation_commands(args, rrt, slam, existing_bridge):
    # The vendor async SLAM launch already owns robot drivers and lidar. Do not
    # include the old full RRT launch, which also starts competing goal owners.
    result = [
        ('slam', ['ros2', 'launch', str(slam/'launch/online_async_launch.py')]),
        ('navigation', ['ros2', 'launch', str(rrt/'launch/navigation/nav2_navigation_launch.py'),
                        'params_file:='+str(args.nav_params), 'autostart:=true',
                        'use_sim_time:=false', 'use_composition:=False']),
        ('frontiers', ['ros2', 'launch', str(Path(__file__).with_name('mapping_frontiers.launch.py'))]),
    ]
    if not args.no_foxglove and not existing_bridge:
        result.append(('foxglove', ['ros2', 'launch', 'foxglove_bridge', 'foxglove_bridge_launch.xml']))
    return result


def write_snapshot(grid, prefix):
    """Write normal trinary Nav2 PGM/YAML from a received immutable map snapshot."""
    info = grid.info
    if (info.width <= 0 or info.height <= 0 or len(grid.data) != info.width*info.height
            or not math.isfinite(info.resolution) or info.resolution <= 0 or grid.header.frame_id != 'map'):
        raise ValueError('收到的地图尺寸/分辨率/坐标系无效，拒绝存图')
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pixels = bytearray()
    for row in range(info.height-1, -1, -1):
        for value in grid.data[row*info.width:(row+1)*info.width]:
            pixels.append(205 if value < 0 else 0 if value >= 65 else 254 if value <= 25 else 205)
    pgm = prefix.with_name(prefix.name+'.pgm')
    yaml = prefix.with_name(prefix.name+'.yaml')
    pgm.write_bytes(f'P5\n{info.width} {info.height}\n255\n'.encode('ascii')+pixels)
    q, pos = info.origin.orientation, info.origin.position
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    if not all(math.isfinite(v) for v in (pos.x, pos.y, yaw)):
        raise ValueError('地图原点无效')
    yaml.write_text('image: '+json.dumps(pgm.name, ensure_ascii=False)+'\nmode: trinary\n'
        +f'resolution: {info.resolution!r}\norigin: [{pos.x!r}, {pos.y!r}, {yaw!r}]\n'
        +'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n', encoding='utf-8')
    return pgm, yaml


def save_bundle(args, grid, record, session, points):
    stage = session/'saved_map'
    stage.mkdir(exist_ok=True)
    prefix = stage/args.name
    pgm, yaml = write_snapshot(grid, prefix)
    blocked = stage/(args.name+'_blocked.json')
    records = json.loads(record.read_text(encoding='utf-8')) if record.exists() else dict(frame_id='map', regions=[])
    if records.get('frame_id') != 'map' or not isinstance(records.get('regions'), list):
        raise ValueError('本次受阻记录格式无效')
    blocked.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = stage/(args.name+'_mapping.json')
    manifest.write_text(json.dumps(dict(map_name=args.name, frame_id='map', width=args.width, height=args.height,
        boundary=points, saved_at=datetime.now(timezone.utc).isoformat(), session=str(session),
        blocked_file=blocked.name), ensure_ascii=False, indent=2), encoding='utf-8')
    args.maps_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    backup = args.maps_dir/'backups'/(args.name+'_'+stamp)
    files = (pgm, yaml, blocked, manifest)
    # Complete recovery copy is written before touching any existing map.
    for source in files:
        old = args.maps_dir/source.name
        if old.exists():
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old, backup/old.name)
    installed = []
    try:
        for source in files:
            target = args.maps_dir/source.name
            temp = target.with_name(target.name+'.mapping_tmp')
            shutil.copy2(source, temp)
            os.replace(temp, target)
            installed.append(target)
    except Exception:
        for target in installed:
            previous = backup/target.name
            if previous.exists():
                shutil.copy2(previous, target)
            else:
                target.unlink()  # own newly created file, never a directory
        raise
    return [args.maps_dir/source.name for source in files], backup if backup.exists() else None


def stop_named(processes, name):
    for child_name, process, _ in processes.children:
        if child_name != name:
            continue
        try:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=6.)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=2.)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def make_probe():
    import rclpy
    import tf2_ros
    from rclpy.node import Node
    from rclpy.action import ActionClient
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from nav2_msgs.action import NavigateToPose
    from nav_msgs.msg import OccupancyGrid
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String
    from wheeltec_rrt_msg.msg import PointArray
    from geometry_msgs.msg import Twist, PointStamped
    from action_msgs.srv import CancelGoal
    from action_msgs.msg import GoalStatusArray
    from lifecycle_msgs.srv import GetState

    class Probe(Node):
        def __init__(self):
            super().__init__('mapping_stack_supervisor')
            self.grid = None
            self.scan_at = -math.inf
            self.active_goal = False
            self.exploration = {}
            self.exploration_at = -math.inf
            self.frontier_count = None
            self.states, self.requests = {}, {}
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, '/map', self._map, qos)
            self.create_subscription(LaserScan, '/scan', self._scan, qos_profile_sensor_data)
            self.create_subscription(GoalStatusArray, '/navigate_to_pose/_action/status', self._status, qos)
            self.create_subscription(String, '/exploration_state', self._exploration, 10)
            self.create_subscription(PointArray, '/filtered_goal_points', self._frontiers, 10)
            self.points = self.create_publisher(PointStamped, '/clicked_point', 10)
            self.stop_pub = self.create_publisher(Twist, '/cmd_vel', 10)
            self.cancel = self.create_client(CancelGoal, '/navigate_to_pose/_action/cancel_goal')
            self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
            self.state_clients = {name: self.create_client(GetState, '/'+name+'/get_state')
                            for name in ('planner_server', 'controller_server', 'behavior_server')}
            self.buf = tf2_ros.Buffer()
            tf2_ros.TransformListener(self.buf, self)

        def _map(self, msg):
            if msg.header.frame_id == 'map' and msg.info.width*msg.info.height == len(msg.data) and msg.data:
                self.grid = msg

        def _scan(self, msg):
            age = self.get_clock().now().nanoseconds/1e9-(msg.header.stamp.sec+msg.header.stamp.nanosec/1e9)
            if 0 <= age <= 2.:
                self.scan_at = time.monotonic()

        def _status(self, msg):
            self.active_goal = any(s.status in (1, 2, 3) for s in msg.status_list)

        def _exploration(self, msg):
            try:
                data = json.loads(msg.data)
                if isinstance(data, dict):
                    self.exploration, self.exploration_at = data, time.monotonic()
            except (ValueError, TypeError):
                pass

        def _frontiers(self, msg):
            self.frontier_count = len(msg.points)

        def pose(self):
            try:
                tf = self.buf.lookup_transform('map', 'base_footprint', rclpy.time.Time(),
                                               rclpy.duration.Duration(seconds=0.))
                age = self.get_clock().now().nanoseconds/1e9-(tf.header.stamp.sec+tf.header.stamp.nanosec/1e9)
                if not -.2 <= age <= 2.:
                    return None
                p, q = tf.transform.translation, tf.transform.rotation
                return p.x, p.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            except tf2_ros.TransformException:
                return None

        def missing(self):
            missing = []
            if self.grid is None:
                missing.append('/map')
            if time.monotonic()-self.scan_at > 2.:
                missing.append('/scan')
            if self.pose() is None:
                missing.append('map TF')
            if not self.nav.server_is_ready():
                missing.append('navigate_to_pose')
            if self.points.get_subscription_count() < 2:
                missing.append('RRT边界订阅者')
            for name, client in self.state_clients.items():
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
            return missing

        def publish_boundary(self, points):
            for x, y in points:
                msg = PointStamped()
                msg.header.frame_id = 'map'
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.point.x, msg.point.y = float(x), float(y)
                self.points.publish(msg)
                until = time.monotonic()+.35
                while time.monotonic() < until:
                    rclpy.spin_once(self, timeout_sec=.05)

        def cancel_navigation(self):
            if not self.cancel.wait_for_service(timeout_sec=2.):
                return False
            future = self.cancel.call_async(CancelGoal.Request())
            deadline = time.monotonic()+10.
            while time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=.1)
                if future.done() and not self.active_goal:
                    try:
                        return future.result() is not None
                    except Exception:
                        return False
            return False

        def stop_motion(self):
            for _ in range(5):
                self.stop_pub.publish(Twist())
                rclpy.spin_once(self, timeout_sec=.05)
    return Probe()


def keyboard():
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.)[0]:
        return sys.stdin.readline().strip().lower()
    return None


def main(argv=None):
    args = validate(parser().parse_args(argv))
    rrt, slam, existing_bridge = preflight(args)
    foundations = foundation_commands(args, rrt, slam, existing_bridge)
    if args.check:
        print(json.dumps(dict(map_name=args.name, width=args.width, height=args.height,
                              foundations=foundations, explorer=args.explorer_params), ensure_ascii=False, indent=2))
        return 0
    import fcntl
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    with (args.workspace/'.mapping_stack.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有一键建图任务运行')
        session = args.workspace/'logs'/('mapping_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        processes = Processes(session)
        record = session/'exploration_blocked.json'
        signals = [0]
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, lambda number, frame: signals.__setitem__(0, signals[0]+1))
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        probe, points = None, []
        discard, exploring = False, False
        error = None
        try:
            for name, command in foundations:
                processes.start(name, command)
            probe = make_probe()
            deadline, last_print = time.monotonic()+args.startup_timeout, 0.
            while not signals[0]:
                processes.check()
                rclpy.spin_once(probe, timeout_sec=.1)
                missing = probe.missing()
                if not missing:
                    break
                if time.monotonic()-last_print > 5.:
                    print('等待建图就绪：'+', '.join(missing), flush=True)
                    last_print = time.monotonic()
                if time.monotonic() > deadline:
                    raise RuntimeError('建图启动超时：'+', '.join(missing))
            if not signals[0]:
                points = boundary(args.width, args.height, probe.pose(), args.center_x, args.center_y)
                probe.publish_boundary(points)
                params = dict(args.explorer_params, record_file=str(record))
                command = ['python3', str(Path(__file__).with_name('safe_explorer.py')), '--ros-args']
                for key, value in params.items():
                    command += ['-p', key+':='+str(value)]
                processes.start('explorer', command)
                exploring = True
                started = time.monotonic()
                progress = ProgressReporter(points, started, args.progress_period)
                print(f'探索范围 {args.width:g}×{args.height:g} 米；地图名称 {args.name}。日志：{session}', flush=True)
                print('回车 / s / Ctrl+C：停车、存图并结束。q：不存图退出。', flush=True)
                print('进度中的“已知”包含障碍，不等于车辆已走过或已全部可达；100%也不会自动停止。', flush=True)
                if not args.no_foxglove:
                    print('Foxglove：ws://'+args.robot_ip+':8765', flush=True)
                while not signals[0]:
                    processes.check()
                    rclpy.spin_once(probe, timeout_sec=.15)
                    now = time.monotonic()
                    state = probe.exploration
                    phase = state.get('phase', '等待状态') if now-probe.exploration_at <= 5. else '等待/状态过期'
                    if probe.grid is not None:
                        stats = progress.update(probe.grid, now, phase, probe.frontier_count, state.get('target'))
                        if stats is not None:
                            print(progress_text(stats), flush=True)
                            with (session/'progress.jsonl').open('a', encoding='utf-8') as stream:
                                stream.write(json.dumps(stats, ensure_ascii=False)+'\n')
                    key = keyboard()
                    if key in ('', 's', 'save', 'q'):
                        discard = key == 'q'
                        break
                    if args.duration and time.monotonic()-started >= args.duration:
                        print('达到指定运行时长，准备存图（不代表所有区域已探索完）', flush=True)
                        break
        except Exception as exc:
            error = exc
            print('建图运行异常，将尝试保存最后收到的地图：'+str(exc), flush=True)
        finally:
            stop_named(processes, 'explorer')
            if probe is not None and rclpy.ok():
                try:
                    if not probe.cancel_navigation():
                        print('导航取消未确认，先停止本次导航进程；SLAM保持运行以存图', flush=True)
                        stop_named(processes, 'navigation')
                    probe.stop_motion()
                    until = time.monotonic()+args.settle if exploring else time.monotonic()
                    while time.monotonic() < until:
                        rclpy.spin_once(probe, timeout_sec=.1)
                    if not discard and probe.grid is not None:
                        while True:
                            try:
                                files, backup = save_bundle(args, copy.deepcopy(probe.grid), record, session, points)
                                print('地图与受阻记录已保存：\n'+'\n'.join(str(p) for p in files), flush=True)
                                if backup is not None:
                                    print('同名旧地图已备份：'+str(backup), flush=True)
                                semantic = args.maps_dir/(args.name+'_semantic_'+session.name.removeprefix('mapping_')+'.json')
                                patrol = ['bash', str(Path(__file__).with_name('start_patrol.sh')),
                                          '--map', str(args.maps_dir/(args.name+'.yaml')),
                                          '--semantic-file', str(semantic), '-p',
                                          'exploration_blocked_file:='+str(args.maps_dir/(args.name+'_blocked.json'))]
                                print('后续巡航可用下列命令（使用新语义库，不混入旧地图坐标）：\n'+shlex.join(patrol), flush=True)
                                break
                            except Exception as exc:
                                print('存图失败，SLAM暂不关闭：'+str(exc), flush=True)
                                print('回车重试；q或再次Ctrl+C放弃保存。完整暂存图如已写出，保留在 '+str(session/'saved_map'), flush=True)
                                previous_signals = signals[0]
                                while True:
                                    rclpy.spin_once(probe, timeout_sec=.2)
                                    key = keyboard()
                                    if key in ('', 's', 'save', 'q') or signals[0] != previous_signals:
                                        break
                                if key == 'q' or signals[0] != previous_signals:
                                    error = exc
                                    break
                    elif not discard:
                        print('尚未收到有效/map，没有生成地图文件', flush=True)
                finally:
                    processes.stop(probe.stop_motion if rclpy.ok() else None)
                    probe.destroy_node()
            else:
                processes.stop()
            if rclpy.ok():
                rclpy.shutdown()
        if error is not None:
            raise error
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('建图任务结束时有错误：'+str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
