#!/usr/bin/env python3
"""Create missing original notification tones; preserve existing recordings."""
import argparse
import math
from pathlib import Path
import struct
import wave


NOTES = dict(startup=[660, 880], observe=[520, 660], obstacle=[440, 440],
    retreat=[880, 660, 440], complete=[523, 659, 784, 1047], target_lost=[660, 440],
    blocked=[220, 220, 220], failure=[440, 330, 220], removed=[784, 1047])


def generate(directory, force=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    made = []
    rate = 22050
    for name, notes in NOTES.items():
        path = directory/(name+'.wav')
        if path.exists() and not force:
            continue
        samples = []
        count = int(rate*.14)
        for frequency in notes:
            for i in range(count):
                envelope = min(1., i/(rate*.012), (count-1-i)/(rate*.020))
                samples.append(int(6000*envelope*math.sin(2*math.pi*frequency*i/rate)))
            samples.extend([0]*int(rate*.045))
        with wave.open(str(path), 'wb') as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(rate)
            output.writeframes(struct.pack('<%dh' % len(samples), *samples))
        made.append(path.name)
    return made


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parents[1]/'sounds')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    print('Created:', ', '.join(generate(args.directory, args.force)) or 'none; existing files preserved')
