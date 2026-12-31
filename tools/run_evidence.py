"""Append-only attempt evidence. A screenshot of victory is not attribution."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
from uuid import uuid4

import numpy as np
from PIL import Image, __version__ as pillow_version


SCHEMA = 1
SOURCE_FILES = ('autoplay.py', 'play_session.py', 'board_plan.py', 'game_screen.py',
                'screen_glyphs.json', 'run_evidence.py', 'vision.py', 'winclick.py')


def _convert(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def plain(value):
    return json.loads(json.dumps(value, default=_convert, allow_nan=False))


def _dump_new(path, value):
    with path.open('x', encoding='utf-8') as out:
        json.dump(value, out, default=_convert, ensure_ascii=False, allow_nan=False)
        out.write('\n')


def source_hashes():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


class Journal:
    def __init__(self, root, arguments, mode, clock=time.monotonic):
        stamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
        self.root = Path(root).resolve() / ('attempt_%s_%s' % (stamp, uuid4().hex[:10]))
        self.root.mkdir(parents=True)
        (self.root / 'frames').mkdir()
        (self.root / 'plans').mkdir()
        self.clock, self.start = clock, clock()
        self.seq = 0
        self.saved = set()
        sources = {}
        archived = self.root / 'sources'
        archived.mkdir()
        for name in SOURCE_FILES:
            raw = Path(__file__).with_name(name).read_bytes()
            (archived / (name + '.txt')).write_bytes(raw)
            sources[name] = hashlib.sha256(raw).hexdigest()
        _dump_new(self.root / 'manifest.json', dict(schema=SCHEMA, mode=mode, args=arguments,
                  python=platform.python_version(), numpy=np.__version__, pillow=pillow_version,
                  sources=sources, started_utc=datetime.now(timezone.utc).isoformat()))
        self.log = (self.root / 'events.jsonl').open('x', encoding='utf-8')

    def event(self, kind, **fields):
        self.seq += 1
        row = dict(seq=self.seq, at_ms=round((self.clock() - self.start) * 1000, 1), kind=kind, **fields)
        self.log.write(json.dumps(row, default=_convert, ensure_ascii=False, allow_nan=False) + '\n')
        self.log.flush()
        return self.seq

    def frame(self, frame, reason):
        rel = 'frames/f%05d.png' % frame.number
        if frame.number not in self.saved:
            # Save the actual pixels, without annotating or resizing the evidence.
            Image.fromarray(frame.image).save(self.root / rel, compress_level=1)
            self.saved.add(frame.number)
            self.event('frame', frame=rel, observed_ms=round((frame.when-self.start)*1000, 1),
                       capture_ms=frame.capture_ms, state=frame.screen.state, hearts=frame.screen.hearts,
                       controls=frame.screen.controls, rule=frame.screen.rule, reason=reason,
                       window=frame.binding, shape=list(frame.image.shape),
                       rgb_sha256=hashlib.sha256(frame.image.tobytes()).hexdigest())
        return rel

    def plan(self, frame, board, candidate, rules, analysis_ms, planning_ms, previous=None):
        anchor = self.frame(frame, 'planning_input')
        rel = 'plans/p%05d.json' % (self.seq + 1)
        prior = None if previous is None else dict(grid=previous['grid'], objects=[None] * len(previous['objects']))
        _dump_new(self.root / rel, dict(frame=anchor, model=board, plan=candidate, rules=rules.record(), prior=prior))
        digest = hashlib.sha256((self.root / rel).read_bytes()).hexdigest()
        self.event('plan', file=rel, frame=anchor, sha256=digest, actions=len(candidate['actions']),
                   withheld=len(candidate['withheld']), analysis_ms=analysis_ms, planning_ms=planning_ms)
        return rel

    def finish(self, **fields):
        fields['elapsed_ms'] = round((self.clock() - self.start) * 1000, 1)
        self.event('result', **fields)
        _dump_new(self.root / 'result.json', fields)

    def close(self):
        self.log.close()


def read_events(root):
    with (Path(root) / 'events.jsonl').open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def add_review(root, manual, note):
    """External/user attribution stays separate from machine observations."""
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA or manifest.get('mode') != 'play':
        raise ValueError('review requires a play attempt from the unified runner')
    if not (root / 'result.json').is_file():
        raise ValueError('attempt has no result yet')
    record = dict(utc=datetime.now(timezone.utc).isoformat(), manual_intervention=manual, note=note)
    with (root / 'review.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
    return record
