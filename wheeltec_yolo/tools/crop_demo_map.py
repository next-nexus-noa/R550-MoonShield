#!/usr/bin/env python3
"""Save a separate Nav2 map cropped to the recorded exploration rectangle."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map_yaml', type=Path)
    parser.add_argument('output_yaml', type=Path)
    args = parser.parse_args()
    source, target = args.map_yaml, args.output_yaml
    target_image = target.with_suffix('.pgm')
    if target.suffix != '.yaml' or target.exists() or target_image.exists():
        parser.error('输出须为新的 .yaml 文件，同名 .pgm 也须不存在')

    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    manifest = source.with_name(source.stem + '_mapping.json')
    record = json.loads(manifest.read_text(encoding='utf-8'))
    if record.get('map_name') != source.stem or record.get('frame_id') != 'map':
        parser.error('建图记录与输入地图不匹配')
    boundary = record.get('boundary') or []
    if len(boundary) < 4:
        parser.error('建图记录中缺少有效探索边界')
    corners = {(float(x), float(y)) for x, y in boundary[:4]}
    xs, ys = sorted({x for x, _ in corners}), sorted({y for _, y in corners})
    if (len(xs) != 2 or len(ys) != 2 or len(corners) != 4
            or not all(math.isfinite(v) for v in xs + ys)):
        parser.error('探索边界须为与地图坐标轴对齐的矩形')

    ox, oy, yaw = map(float, config['origin'])
    resolution = float(config['resolution'])
    if not all(math.isfinite(v) for v in (ox, oy, yaw, resolution)) or resolution <= 0 or abs(yaw) > 1e-8:
        parser.error('只支持原点未旋转且分辨率有效的地图')
    with Image.open(source.parent / config['image']) as image:
        if image.mode != 'L':
            parser.error('输入图像须为建图脚本保存的灰度地图')
        # Keep whole cells inside the rectangle; map rows increase upward.
        left = max(0, math.ceil((xs[0] - ox) / resolution - 1e-8))
        right = min(image.width, math.floor((xs[1] - ox) / resolution + 1e-8))
        bottom = max(0, math.ceil((ys[0] - oy) / resolution - 1e-8))
        top = min(image.height, math.floor((ys[1] - oy) / resolution + 1e-8))
        if left >= right or bottom >= top:
            parser.error('探索边界与输入地图没有可用交集')
        grid = image.crop((left, image.height - top, right, image.height - bottom))

    config['image'] = target_image.name
    config['origin'] = [ox + left * resolution, oy + bottom * resolution, yaw]
    grid.save(target_image)
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    print(f'{target}: {grid.width} x {grid.height} cells, '
          f'{grid.width * resolution:.2f} x {grid.height * resolution:.2f} m')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        raise SystemExit(f'裁图失败：{exc}') from None
