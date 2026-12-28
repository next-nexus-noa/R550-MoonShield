"""Associate repeated camera detections with one recent lidar semantic object."""
import math


class FastMonsterGate:
    def __init__(self, frames=2, confidence=.5, angle=12., max_gap=2.):
        if (not isinstance(frames, int) or isinstance(frames, bool) or frames < 1
                or not math.isfinite(confidence) or not 0 < confidence <= 1
                or not math.isfinite(angle) or not 0 < angle <= 45.
                or not math.isfinite(max_gap) or max_gap <= 0):
            raise ValueError('快速识别帧数须为正整数，置信度须在(0,1]，角度须在(0,45]')
        self.frames, self.confidence, self.angle = frames, confidence, angle
        self.max_gap = max_gap
        self.last_stamp = -math.inf
        self.ident, self.count, self.last_match = None, 0, -math.inf

    def update(self, payload, now, robot, objects):
        try:
            stamp = float(payload['stamp'])
            if not math.isfinite(stamp) or stamp <= self.last_stamp or not 0 <= now-stamp <= 1.5:
                return None
            previous_stamp, self.last_stamp = self.last_stamp, stamp
            matched = set()
            if not payload.get('error') and robot is not None:
                for detection in payload['detections']:
                    confidence = float(detection.get('conf', 0))
                    if detection.get('name') != 'monster' or not math.isfinite(confidence) or confidence < self.confidence:
                        continue
                    angle = float(detection['angle_deg'])
                    choices = []
                    for obj in objects:
                        if (obj.get('state') == 'removed' or obj.get('source') == 'motion_blocked'
                                or obj.get('attack_cooldown_until', 0.) > now
                                or not 0 <= now-float(obj.get('last_seen', 0.)) <= 2.0):
                            continue
                        distance = math.hypot(obj['x']-robot[0], obj['y']-robot[1])
                        bearing = math.atan2(obj['y']-robot[1], obj['x']-robot[0])-robot[2]
                        expected = -math.degrees(math.atan2(math.sin(bearing), math.cos(bearing)))
                        if .2 <= distance <= 4. and abs(expected-angle) <= self.angle:
                            choices.append(obj['id'])
                    if len(choices) == 1:
                        matched.add(choices[0])
            if len(matched) != 1:
                self.ident, self.count = None, 0
                return None
            ident = next(iter(matched))
            self.count = self.count+1 if ident == self.ident and stamp-previous_stamp <= self.max_gap else 1
            self.ident, self.last_match = ident, stamp
            return ident if self.count >= self.frames else None
        except (ValueError, TypeError, KeyError, OverflowError):
            self.ident, self.count = None, 0
            return None
