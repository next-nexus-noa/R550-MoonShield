#!/usr/bin/env python3
"""Create persistent patrol Nav2 parameters without changing source encoding.

Usage: python3 make_patrol_nav_params.py INPUT.yaml OUTPUT.yaml
The source stays unchanged; an existing output is never overwritten.
"""
import argparse
from pathlib import Path
import re

from patch_backup_frame import patch as patch_backup_frame


def set_value(data, path, value):
    """Edit a block-style mapping by exact indentation, preserving other bytes."""
    lines = data.splitlines(keepends=True)
    newline = b'\r\n' if b'\r\n' in data else b'\n'
    start, end = 0, len(lines)
    for depth, key in enumerate(path):
        indent = depth * 2
        pattern = re.compile(b' ' * indent + re.escape(key.encode()) + rb':[ \t]*(.*)')
        matches = [i for i in range(start, end) if pattern.fullmatch(lines[i].rstrip(b'\r\n'))]
        if len(matches) > 1:
            raise ValueError('Duplicate parameter mapping: ' + '.'.join(path[:depth + 1]))
        if not matches:
            pos = end
            if pos and not lines[pos - 1].endswith(b'\n'):
                lines[pos - 1] += newline
            lines.insert(pos, b' ' * indent + key.encode() + b':' + newline)
            index = pos
            end += 1
        else:
            index = matches[0]
        if depth == len(path) - 1:
            lines[index] = b' ' * indent + key.encode() + b': ' + value.encode() + newline
            return b''.join(lines)
        remainder = pattern.fullmatch(lines[index].rstrip(b'\r\n')).group(1)
        if remainder and not remainder.startswith(b'#'):
            raise ValueError('Expected block-style mapping: ' + key)
        start = index + 1
        for i in range(start, end):
            content = lines[i].lstrip()
            if not content or content.startswith(b'#'):
                continue
            if len(lines[i]) - len(lines[i].lstrip(b' ')) <= indent:
                end = i
                break
    raise AssertionError('Empty parameter path')


def patch(data):
    data = patch_backup_frame(data)
    for tail, value in [
        (['progress_checker', 'required_movement_radius'], '0.05'),
        (['progress_checker', 'movement_time_allowance'], '15.0'),
        (['FollowPath', 'PreferForwardCritic', 'enabled'], 'false'),
        (['FollowPath', 'PathAngleCritic', 'forward_preference'], 'false'),
    ]:
        data = set_value(data, ['controller_server', 'ros__parameters'] + tail, value)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve() or args.output.exists():
        parser.error('Choose a new output filename; source and existing output are preserved')
    result = patch(args.source.read_bytes())
    with args.output.open('xb') as stream:
        stream.write(result)
    print('Created:', args.output)
    print('Includes backup frame fix and four persistent controller settings.')


if __name__ == '__main__':
    main()
