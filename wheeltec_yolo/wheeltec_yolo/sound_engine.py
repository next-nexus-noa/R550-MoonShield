"""Bounded, nonblocking WAV playback and event routing without ROS imports."""
from collections import deque
from pathlib import Path
import math
import subprocess
import time


FILES = dict(startup='startup.wav', anomaly='alarm.wav', monster='alarm.wav',
    observe='observe.wav', obstacle='obstacle.wav', friendly='friendly.wav',
    attack='attack.wav', retreat='retreat.wav', complete='complete.wav',
    lost='target_lost.wav', blocked='blocked.wav', failure='failure.wav', resume='resume.wav', removed='removed.wav', bgm='bgm.wav')


class SoundEngine:
    def __init__(self, directory, fallback, device='', available=True, bgm=False,
                 clock=time.monotonic, spawn=subprocess.Popen, log=lambda text: None, files=None):
        self.directory, self.fallback = Path(directory), Path(fallback)
        self.device, self.available, self.bgm = device, available, bgm
        self.clock, self.spawn, self.log = clock, spawn, log
        self.files = dict(FILES, **(files or {}))
        self.queue = []
        self.proc = self.current = None
        self.stopping = False
        self.killed = False
        self.last_error = ''
        self.retry_at = 0.
        self.attack_until = 0.
        self.muted = False
        self.sequence = 0

    def request(self, key, priority=30, group='notice', ttl=4.):
        if key not in FILES or self.muted or not self.available:
            return
        now = self.clock()
        self.queue = [cue for cue in self.queue if cue['expires'] > now]
        if any(cue['key'] == key and cue['group'] == group for cue in self.queue):
            return
        self.sequence += 1
        cue = dict(key=key, priority=priority, group=group, expires=now+ttl, seq=self.sequence)
        self.queue.append(cue)
        self.queue.sort(key=lambda cue: (-cue['priority'], cue['seq']))
        del self.queue[8:]
        if self.current is not None and priority > self.current['priority']:
            self._stop()

    def _stop(self):
        if self.proc is not None and self.proc.poll() is None and not self.stopping:
            try:
                self.proc.terminate()
            except ProcessLookupError:
                pass
            self.stopping, self.killed = True, False
            self.stop_deadline = self.clock()+.3

    def cancel(self, groups):
        self.queue = [cue for cue in self.queue if cue['group'] not in groups]
        if self.current is not None and self.current['group'] in groups:
            self._stop()

    def attack(self, enabled):
        self.attack_until = self.clock()+.9 if enabled else 0.
        if not enabled:
            self.cancel({'attack'})
        elif self.current is not None and self.current['priority'] < 50:
            self._stop()

    def stop_all(self):
        self.queue.clear()
        self.attack_until = 0.
        self._stop()

    def tick(self):
        now = self.clock()
        self.queue = [cue for cue in self.queue if cue['expires'] > now]
        if self.current is not None and self.current['group'] == 'attack' and now >= self.attack_until:
            self._stop()
        if self.proc is not None:
            status = self.proc.poll()
            if status is not None:
                if status != 0 and not self.stopping:
                    stderr = self.proc.stderr.read(600) if self.proc.stderr is not None else b''
                    self.last_error = 'aplay退出%d：%s' % (status, stderr.decode('utf-8', errors='replace').strip())
                    self.log(self.last_error)
                    self.retry_at = now+5.
                if self.proc.stderr is not None:
                    self.proc.stderr.close()
                self.proc = self.current = None
                self.stopping = False
            elif self.stopping:
                if now >= self.stop_deadline and not self.killed:
                    try:
                        self.proc.kill()
                    except ProcessLookupError:
                        pass
                    self.killed = True
                    self.stop_deadline = now+1.
                elif now >= self.stop_deadline and self.killed:
                    self.available = False
                    self.last_error = '音频进程未退出，暂停音效以避免叠音'
                return
            elif self.current['group'] != 'bgm' and now-self.started > 15.:
                self._stop()
                return
            else:
                return
        if self.muted or not self.available or now < self.retry_at:
            return
        if self.queue:
            cue = self.queue.pop(0)
        elif now < self.attack_until:
            cue = dict(key='attack', group='attack', priority=50)
        elif self.bgm:
            cue = dict(key='bgm', group='bgm', priority=0)
        else:
            return
        file = self.directory/self.files[cue['key']]
        if not file.is_file():
            file = self.fallback/self.files[cue['key']]
        if not file.is_file():
            self.last_error = '音效文件不存在：'+str(file)
            self.log(self.last_error)
            self.retry_at = now+5.
            return
        command = ['aplay', '-q']
        if self.device:
            command += ['-D', self.device]
        command.append(str(file))
        try:
            self.proc = self.spawn(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self.current, self.started = cue, now
            self.last_error = ''
            self.log('播放音效：'+cue['key'])
        except OSError as exc:
            self.last_error = str(exc)
            self.log('播放失败：'+str(exc))
            self.proc = self.current = None
            self.retry_at = now+5.

    def close(self):
        self.queue.clear()
        self.attack_until = 0.
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=.5)
            if self.proc.stderr is not None:
                self.proc.stderr.close()
        self.proc = self.current = None


class SoundRouter:
    def __init__(self, engine, clock=time.monotonic):
        self.engine, self.clock = engine, clock
        self.seen = {}
        self.anomalies = deque(maxlen=64)
        self.attack_active = False
        self.previous_state, self.previous_inspect = None, None
        self.previous_backup = None

    def cue(self, key, priority, group, identity=None, cooldown=5., ttl=4.):
        now = self.clock()
        token = (key, identity)
        if now-self.seen.get(token, -math.inf) < cooldown:
            return
        self.seen[token] = now
        if len(self.seen) > 256:
            self.seen = {k: v for k, v in self.seen.items() if now-v < 120.}
        self.engine.request(key, priority, group, ttl)

    def anomaly(self, x, y):
        now = self.clock()
        if not math.isfinite(x) or not math.isfinite(y) or self.attack_active:
            return
        if any(now-t < 20. and math.hypot(x-px, y-py) < .4 for px, py, t in self.anomalies):
            return
        self.anomalies.append((x, y, now))
        self.cue('anomaly', 20, 'notice', cooldown=5., ttl=2.)

    def inspection(self, payload):
        label, ident = payload.get('label'), payload.get('object_id')
        if payload.get('state') != 'confirmed':
            return
        if label == 'monster':
            self.cue('monster', 60, 'encounter', ident, 10.)
        elif label in ('obstacle', 'ultraman'):
            self.cue('friendly' if label == 'ultraman' else 'obstacle', 30, 'notice', ident, 15.)

    def event(self, payload):
        event, ident = payload.get('event', ''), payload.get('object_id')
        if event == 'started':
            self.attack_active = True
            self.engine.cancel({'resume', 'notice', 'bgm'})
            self.cue('monster', 60, 'encounter', ident, 10.)
        elif event == 'retreat_requested':
            self.engine.attack(False)
            self.cue('retreat', 80, 'retreat', ident, 8.)
        elif event.startswith('finished:'):
            self.attack_active = False
            self.engine.attack(False)
            self.engine.cancel({'encounter', 'resume', 'notice', 'retreat'})
            reason = event.split(':', 1)[1]
            blocked = bool(payload.get('blocked'))
            key = ('blocked' if blocked else 'complete' if reason == 'completed'
                   else 'lost' if reason in ('target_lost', 'target_removed') else 'failure')
            self.cue(key,
                     90, 'feedback', None if blocked else (ident, reason), 8. if blocked else 3.)
            if not blocked:
                self.cue('resume', 10, 'resume', (ident, reason), 3., ttl=6.)

    def patrol(self, payload):
        state, inspect = payload.get('state'), payload.get('inspect')
        backup = payload.get('backup')
        if self.previous_state is None:
            self.cue('startup', 15, 'notice', cooldown=30.)
        if state == 'BLOCKED' and state != self.previous_state:
            self.engine.attack(False)
            self.engine.cancel({'resume', 'notice'})
            self.cue('blocked', 90, 'feedback', cooldown=8.)
        if inspect == 'WAIT' and inspect != self.previous_inspect and not self.attack_active:
            self.engine.cancel({'bgm'})
            self.cue('observe', 25, 'notice', cooldown=8.)
        if backup is not None and self.previous_backup is None and backup != 'BLOCKED':
            self.engine.cancel({'bgm'})
            self.cue('retreat', 80, 'retreat', cooldown=8.)
        elif backup is None and self.previous_backup is not None and state == 'NAV':
            self.cue('resume', 10, 'resume', cooldown=3.)
        if state == 'DONE' and state != self.previous_state:
            self.engine.attack(False)
            self.cue('complete', 90, 'feedback', 'patrol_done', 30.)
        mission_attack = bool((payload.get('attack') or {}).get('active')) or self.attack_active
        if self.previous_inspect == 'WAIT' and inspect is None and not mission_attack and state == 'NAV':
            self.cue('resume', 10, 'resume', cooldown=3.)
        self.previous_state, self.previous_inspect = state, inspect
        self.previous_backup = backup

    def object_event(self, payload):
        if payload.get('event') == 'removed' and not self.attack_active:
            self.cue('removed', 15, 'notice', payload.get('object_id'), 20., ttl=2.)
