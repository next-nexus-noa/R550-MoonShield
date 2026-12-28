#!/usr/bin/env python3
"""Create a Nav2 parameter copy with behavior_server using odom_combined.

Usage: python3 patch_backup_frame.py INPUT.yaml OUTPUT.yaml
Preserves original bytes (including GBK comments); never overwrites the input.
"""
import argparse
from pathlib import Path
import re


def patch(data):
    newline = b'\r\n' if b'\r\n' in data else b'\n'
    roots = list(re.finditer(rb'(?m)^behavior_server:[ \t]*(?:#[^\r\n]*)?\r?$', data))
    if len(roots) > 1:
        raise ValueError('Duplicate behavior_server sections; refusing ambiguous edit')
    if not roots:
        return data.rstrip(b'\r\n') + newline * 2 + newline.join([
            b'behavior_server:', b'  ros__parameters:',
            b'    global_frame: odom_combined',
            b'    robot_base_frame: base_footprint', b'    use_sim_time: false', b''])
    start = roots[0].start()
    next_root = re.search(rb'(?m)^[A-Za-z_/][^\r\n]*:', data[roots[0].end():])
    end = roots[0].end() + next_root.start() if next_root else len(data)
    block = data[start:end]
    frame = rb'(?m)^    global_frame:[^\r\n]*'
    if re.search(frame, block):
        block = re.sub(frame, b'    global_frame: odom_combined', block)
    else:
        params = re.search(rb'(?m)^  ros__parameters:[ \t]*(?:#[^\r\n]*)?\r?\n', block)
        if params is None:
            raise ValueError('Expected two-space ros__parameters block')
        block = (block[:params.end()] + b'    global_frame: odom_combined' + newline
                 + block[params.end():])
    return data[:start] + block + data[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error('Output must differ from input')
    if args.output.exists():
        parser.error('Output already exists; choose a new filename')
    result = patch(args.source.read_bytes())
    with args.output.open('xb') as stream:
        stream.write(result)
    print('Created:', args.output)
    print('behavior_server.global_frame = odom_combined; original file unchanged')


if __name__ == '__main__':
    main()
