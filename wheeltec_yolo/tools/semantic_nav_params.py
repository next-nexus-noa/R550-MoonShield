"""Derive Nav2 parameters that consume the full semantic occupancy snapshot."""
import ast
import json
import re
from pathlib import Path
from make_patrol_nav_params import set_value


def patch(data):
    data = set_value(data, ['controller_server', 'ros__parameters', 'goal_checker', 'xy_goal_tolerance'], '0.12')
    for scope in ('global_costmap', 'local_costmap'):
        # These vehicle parameters use an inline plugin list. Reject unsupported
        # layouts instead of silently replacing existing sensor plugins.
        lines = data.splitlines()
        start = next(i for i, line in enumerate(lines) if line == (scope+':').encode())
        end = next((i for i in range(start+1, len(lines))
                    if lines[i] and not lines[i].startswith((b' ', b'#'))), len(lines))
        match = next((re.match(rb'      plugins:\s*(\[.*?\])', line)
                      for line in lines[start:end] if re.match(rb'      plugins:', line)), None)
        if match is None:
            raise ValueError(scope+': expected existing inline plugins list')
        plugins = ast.literal_eval(match[1].decode('ascii'))
        if not isinstance(plugins, list) or not all(isinstance(p, str) for p in plugins):
            raise ValueError('Invalid plugins list')
        layer = 'static_layer' if 'static_layer' in plugins else 'semantic_layer'
        if layer not in plugins:
            plugins.insert(0, layer)  # before live obstacle sensors and inflation
        root = [scope, scope, 'ros__parameters']
        data = set_value(data, root+['plugins'], json.dumps(plugins))
        for name, value in dict(plugin='"nav2_costmap_2d::StaticLayer"',
                map_topic='"/semantic_map"', map_subscribe_transient_local='true',
                subscribe_to_updates='false', footprint_clearing_enabled='false').items():
            data = set_value(data, root+[layer, name], value)
    return data


def prepare(config):
    source = Path(config['nav_params'])
    result = patch(source.read_bytes())
    target = source.with_name(source.stem+'_semantic_runtime.yaml')
    temp = target.with_suffix('.tmp')
    temp.write_bytes(result)
    temp.replace(target)
    config['nav_params'] = str(target)
    print('语义占用已接入全局/局部代价地图，运行参数：'+str(target), flush=True)
