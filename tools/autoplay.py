"""《一箭又一箭》统一入口：检查、准备、执行、回放和复盘归因。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

import board_plan as board
import game_screen as screen
from play_session import Session, Stop
from run_evidence import Journal, SCHEMA, add_review, plain, read_events, source_hashes


ROOT = Path(__file__).resolve().parents[1]


def read_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


class WindowPort:
    """No focus changes. Require the same live window geometry at every send."""

    def __init__(self):
        if sys.platform != 'win32':
            raise Stop('live_capture_requires_windows')
        import winclick
        self.win = winclick

    def _binding(self):
        expected = self.win.TITLE_KEY
        matches = [entry for entry in self.win._enum_windows()
                   if entry['title'] == expected and entry['cls'] == self.win.WINDOW_CLASS]
        if len(matches) > 1:
            raise Stop('ambiguous_game_window')
        info = self.win.find_game_window() if matches else None
        if (info is None or info['hwnd'] != matches[0]['hwnd']
                or info['title'] != expected or not self.win.user32.IsWindow(info['hwnd'])):
            raise Stop('game_window_not_found')
        if self.win.user32.IsIconic(info['hwnd']):
            raise Stop('game_window_minimized')
        if min(info['client_size']) <= 0 or info['frame'][2] < 450 or info['frame'][3] < 850:
            raise Stop('unsupported_window_geometry')
        return {key: info[key] for key in ('hwnd', 'pid', 'title', 'frame', 'client_origin', 'client_size')}

    def capture(self):
        binding = self._binding()
        image, ok = self.win.capture_printwindow(binding)
        if not ok or image.shape != (binding['frame'][3], binding['frame'][2], 3):
            raise Stop('capture_invalid')
        if binding != self._binding():
            raise Stop('window_changed_during_capture')
        return image, binding

    def locate(self, binding, xy):
        if binding != self._binding():
            raise Stop('window_changed_before_input')
        x, y = xy
        if not (0 <= x < binding['frame'][2] and 0 <= y < binding['frame'][3]):
            raise Stop('target_outside_screenshot')
        cx, cy = self.win.img_to_client(binding, x, y)
        width, height = binding['client_size']
        if not (0 <= cx < width and 0 <= cy < height):
            raise Stop('target_outside_client')
        return dict(binding=binding, client=(cx, cy), route='PostMessageW')

    def click(self, location):
        binding = location['binding']
        if binding != self._binding():
            raise Stop('window_changed_at_send')
        w = self.win
        hwnd, param = binding['hwnd'], w._lparam(*location['client'])
        post = w.user32.PostMessageW
        move = bool(post(hwnd, w.WM_MOUSEMOVE, 0, param))
        down = move and bool(post(hwnd, w.WM_LBUTTONDOWN, w.MK_LBUTTON, param))
        up = False
        if down:
            try:
                time.sleep(.015)
            finally:
                up = bool(post(hwnd, w.WM_LBUTTONUP, 0, param))
        return dict(queued=move and down and up, move=move, down=down, up=up)


class ImagePort:
    def __init__(self, path):
        self.path = path

    def capture(self):
        return read_image(self.path), None

    def locate(self, *_):
        raise Stop('offline_input_disabled')

    click = locate


def point(value):
    try:
        p = tuple(float(x) for x in value.split(','))
        if len(p) == 2 and min(p) >= 0 and all(map(math.isfinite, p)):
            return p
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected observed pixel x,y')


def pair(value):
    p = value.split(':')
    if len(p) != 2:
        raise argparse.ArgumentTypeError('expected x1,y1:x2,y2 for one confirmed portal pair')
    return tuple(map(point, p))


def giant(value):
    try:
        box, name = value.split(':')
        x0, y0, x1, y1 = map(float, box.split(','))
        dr, dc = {'up':(-1,0), 'down':(1,0), 'left':(0,-1), 'right':(0,1)}[name]
        if 0 <= x0 < x1 and 0 <= y0 < y1 and all(map(math.isfinite, (x0,y0,x1,y1))):
            return x0, y0, x1, y1, dr, dc
    except (ValueError, KeyError):
        pass
    raise argparse.ArgumentTypeError('expected left,top,right,bottom:up|down|left|right')


def bounded(low, high, parse=int):
    def convert(text):
        v = parse(text)
        if not low <= v <= high:
            raise argparse.ArgumentTypeError('expected %s..%s' % (low, high))
        return v
    return convert


def make_rules(args):
    return board.Rules(form=args.form, portal=args.portal, portal_pairs=tuple(args.portal_pair),
                       count_blocks=tuple(args.count_block), giants=tuple(args.giant),
                       shark=args.shark or bool(args.shark_box), shark_box=args.shark_box or (),
                       star=args.star, turn=args.turn)


def rule_args(p):
    p.add_argument('--form', choices=('standard', 'combo', 'pacman'), default='standard')
    p.add_argument('--portal', action='store_true', help='confirmed one portal pair; locate both with vision')
    p.add_argument('--portal-pair', action='append', default=[], type=pair)
    p.add_argument('--count-block', action='append', default=[], type=point)
    p.add_argument('--giant', action='append', default=[], type=giant)
    p.add_argument('--shark', action='store_true')
    p.add_argument('--shark-box', type=giant, help='verified shark capsule box and direction, same format as --giant')
    p.add_argument('--star', action='store_true')
    p.add_argument('--turn', action='store_true', help='confirmed L-shaped turn channel rule')
    p.add_argument('--rule-note', default='', help='where the already-read rule or manual anchor was confirmed')


def parse_args(argv):
    top = argparse.ArgumentParser(description=__doc__)
    sub = top.add_subparsers(dest='command', required=True)
    examine = sub.add_parser('inspect', help='capture/inspect only; never sends UI input')
    examine.add_argument('--image', type=Path, help='offline input; no window access')
    examine.add_argument('--reference', type=Path, help='earlier clean frame from the same level and zoom')
    examine.add_argument('--out', type=Path, default=ROOT/'runs'/'autoplay')
    rule_args(examine)
    action = sub.add_parser('play', help='checked background actions; one level per attempt', allow_abbrev=False)
    action.add_argument('--out', type=Path, default=ROOT/'runs'/'autoplay')
    action.add_argument('--label', default='', help='operator-supplied training label, recorded but not trusted as level identity')
    input_mode = action.add_mutually_exclusive_group(required=True)
    input_mode.add_argument('--prepare-only', action='store_true', help='help/zoom/plan only; no arrows, revival or next level')
    input_mode.add_argument('--start', action='store_true', help='authorize arrow inputs; the first arrow starts the game timer')
    action.add_argument('--probe-only', nargs='?', const='straight', choices=('straight', 'turn'),
                        help='verify at most one straight or already-clear turn input; no revival or next level')
    action.add_argument('--resume', action='store_true', help='skip help/zoom on a timed board; record known rules')
    action.add_argument('--reference', type=Path, help='clean earlier frame from this level for sparse resumption')
    action.add_argument('--next', action='store_true', help='enter the next board only after verified victory; never start it')
    action.add_argument('--revives', type=bounded(0, 3), default=0, help='explicit per-attempt revival budget (default: 0)')
    action.add_argument('--ad-seconds', type=bounded(5, 180, float), default=85)
    action.add_argument('--max-seconds', type=bounded(5, 1800, float), default=360)
    action.add_argument('--zoom-steps', type=bounded(0, 5), default=3)
    action.add_argument('--batch', type=bounded(1, 20), default=12)
    action.add_argument('--interval', type=bounded(.12, 1, float), default=.16)
    action.add_argument('--idle-rounds', type=bounded(1, 8), default=3)
    rule_args(action)
    replay = sub.add_parser('replay', help='verify saved input/model links and compare with current planner; no window access')
    replay.add_argument('attempt', type=Path)
    replay.add_argument('--reanalyze', action='store_true', help='re-recognize planning frames with the current vision and recorded grid hints')
    review = sub.add_parser('review', help='append a post-run correction or intervention assessment; no window access')
    review.add_argument('attempt', type=Path)
    review.add_argument('--manual', choices=('yes', 'no', 'unknown'), required=True)
    review.add_argument('--note', required=True)
    args = top.parse_args(argv)
    if args.command == 'play':
        if args.prepare_only and (args.probe_only or args.revives or args.next):
            top.error('--prepare-only cannot probe, revive or enter another level')
        if args.probe_only and (args.revives or args.next):
            top.error('--probe-only cannot revive or enter another level')
        if not args.rule_note.strip() and (args.form != 'standard' or any((
                args.portal, args.portal_pair, args.count_block, args.giant, args.shark, args.shark_box,
                args.star, args.turn, args.resume, args.reference))):
            top.error('explicit game rules need --rule-note with the supporting observation')
    if args.command == 'review' and not args.note.strip():
        top.error('review note is required')
    return args


def inspect(args, port, journal, rules):
    options = dict(max_seconds=30, prepare_only=True)
    session = Session(port, journal, rules, options)
    f = session.grab()
    if f.screen.state != 'board':
        return dict(outcome='observed', reason=f.screen.state, rule=f.screen.rule, controls=f.screen.controls)
    previous = None
    if args.reference is not None:
        previous = session.seed_grid(f, read_image(args.reference))
    model, p, ref = session.analyze(f, previous)
    quality = board.quality(model, p, f.image)
    return dict(outcome='inspected', reason='no_input', state=f.screen.state, hearts=f.screen.hearts,
                controls=f.screen.controls, plan=ref, model_gate_passed=quality[0],
                quality=quality, arrows=len(model['objects']),
                raw_blockers=len(model['raw_blockers']), effective_blockers=len(model['blockers']),
                portal_pairs=model['portal_pairs'], turn_channels=model.get('turn_channels', []),
                actions=len(p['actions']))


def drive(args):
    journal = Journal(args.out, vars(args), args.command)
    session = None
    fields = dict(outcome='stopped', reason='not_started')
    code = 1
    try:
        rules = make_rules(args)
        port = ImagePort(args.image) if args.command == 'inspect' and args.image else WindowPort()
        if args.command == 'inspect':
            fields = inspect(args, port, journal, rules)
        else:
            session = Session(port, journal, rules, vars(args))
            if args.reference is not None:
                session.reference = read_image(args.reference)
            outcome, reason = session.run()
            fields = dict(outcome=outcome, reason=reason)
        code = 0
    except (Stop, board.UncertainBoard) as exc:
        fields['reason'] = str(exc)
    except KeyboardInterrupt:
        fields['reason'] = 'operator_interrupted'
        code = 130
    except Exception as exc:
        fields.update(outcome='error', reason=repr(exc))
        code = 2
        journal.event('exception', type=type(exc).__name__, reason=str(exc))
    finally:
        if session is not None:
            arrow_ms = None if session.first_arrow_at is None else round(
                ((session.victory_at or session.clock()) - session.first_arrow_at) * 1000, 1)
            fields.update(arrow_inputs=session.clicks, verified_absences=session.verified,
                          first_state=session.initial_state, arrow_span_ms=arrow_ms,
                          revivals=session.revive_count, next_entered=session.next_entered,
                          victory_observed=session.victory_observed, manual_intervention='unconfirmed')
            if session.last is not None:
                fields['last_frame'] = journal.frame(session.last, 'attempt_end')
        try:
            journal.finish(**fields)
        finally:
            journal.close()
    print(json.dumps(plain(dict(attempt=journal.root, **fields)), ensure_ascii=False, indent=2))
    return code


def replay(args):
    root = args.attempt.resolve()

    def local(name):
        path = (root/name).resolve()
        if root not in path.parents:
            raise ValueError('invalid attempt-relative path: ' + name)
        return path

    manifest = json.loads(local('manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA:
        raise ValueError('unsupported attempt schema')
    for name, stamp in manifest['sources'].items():
        archived = local('sources/' + name + '.txt')
        if hashlib.sha256(archived.read_bytes()).hexdigest() != stamp:
            raise ValueError('source archive mismatch: ' + name)
    frames, plans, intents, dispatches, diffs = {}, {}, {}, {}, []
    cleared = set()
    result_event = None
    for seq, e in enumerate(read_events(root), 1):
        if e['seq'] != seq:
            raise ValueError('non-contiguous event sequence')
        kind = e['kind']
        if kind == 'frame':
            im = read_image(local(e['frame']))
            if hashlib.sha256(im.tobytes()).hexdigest() != e['rgb_sha256'] or list(im.shape) != e['shape']:
                raise ValueError('frame mismatch: ' + e['frame'])
            frames[e['frame']] = e
            # New screen logic can be compared without changing historical labels.
            current = screen.classify(im)
            if (current.state != e['state'] or current.hearts != e['hearts'] or current.rule != e['rule']
                    or plain(current.controls) != e['controls']):
                diffs.append(dict(frame=e['frame'], difference='screen_classification'))
        if 'frame' in e and e['frame'] not in frames:
            raise ValueError('event references missing frame: %d' % seq)
        if kind == 'plan':
            raw = local(e['file']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != e['sha256']:
                raise ValueError('plan integrity mismatch: ' + e['file'])
            data = json.loads(raw)
            if data['frame'] != e['frame']:
                raise ValueError('plan frame mismatch: ' + e['file'])
            current = plain(board.plan(data['model']))
            if current != data['plan']:
                diffs.append(dict(plan=e['file'], difference='plan_from_saved_model'))
            if args.reanalyze:
                im = read_image(local(data['frame']))
                try:
                    current_raw, current_mode = board.recognize(im, data['prior'])
                    current_model = board.snapshot(im, current_raw, board.Rules.from_record(data['rules']), current_mode)
                except board.UncertainBoard as exc:
                    diffs.append(dict(plan=e['file'], difference='recognition_stopped', reason=str(exc)))
                else:
                    if plain(current_model) != data['model']:
                        diffs.append(dict(plan=e['file'], difference='model_from_saved_pixels'))
                    if plain(board.plan(current_model)) != data['plan']:
                        diffs.append(dict(plan=e['file'], difference='plan_from_saved_pixels'))
            plans[e['file']] = {a['id']: a for a in data['plan']['actions']}
        elif kind == 'input_intent':
            if e['target'] == 'arrow':
                a = plans.get(e.get('plan'), {}).get(e.get('action'))
                if a is None or any(a.get(key) != e.get(key) for key in ('xy', 'ray', 'depends_on', 'turns', 'segments')):
                    raise ValueError('arrow intent does not match saved plan: %d' % seq)
                if frames[e['frame']]['state'] != 'board' or any((e['plan'], dep) not in cleared for dep in a['depends_on']):
                    raise ValueError('arrow intent has no board or observed dependency clearance: %d' % seq)
            elif frames[e['frame']]['controls'].get(e['target']) != e['xy']:
                raise ValueError('control intent does not match recorded frame: %d' % seq)
            intents[seq] = e
        elif kind in ('input_cancelled', 'input_error', 'input_dispatched', 'verification', 'after_input'):
            intent = intents.get(e['intent'])
            if intent is None:
                raise ValueError('action event has no earlier intent: %d' % seq)
            if kind == 'input_dispatched':
                if e['intent'] in dispatches:
                    raise ValueError('duplicate dispatch: %d' % seq)
                dispatches[e['intent']] = bool(e['delivery']['queued'])
            elif kind in ('verification', 'after_input') and not dispatches.get(e['intent']):
                raise ValueError('observation has no successful queue delivery: %d' % seq)
            if kind == 'verification' and e['outcome'] == 'target_absent':
                proof = e['proof_frames']
                if (intent['target'] != 'arrow' or len(proof) != 2 or proof[0] == proof[1] or proof[-1] != e['frame']
                        or any(x not in frames or frames[x]['state'] != 'board' for x in proof)):
                    raise ValueError('incomplete clearance evidence: %d' % seq)
                if not (frames[intent['frame']]['observed_ms'] < frames[proof[0]]['observed_ms'] < frames[proof[1]]['observed_ms']):
                    raise ValueError('clearance timing mismatch: %d' % seq)
                if intent.get('turns'):
                    saved = json.loads(local(intent['plan']).read_text(encoding='utf-8'))
                    guard = board.FrameGuard(read_image(local(saved['frame'])), saved['model'])
                    action = plans[intent['plan']][intent['action']]
                    for path in proof:
                        im = read_image(local(path))
                        if (not guard.cleared(im, action['id']) or guard.ray_busy(im, action) or
                                not guard.turn_clear(im, action) or
                                plain(sorted(guard.turn_states(im).items())) != e.get('turn_states')):
                            raise ValueError('turn channel change is not supported by both proof frames: %d' % seq)
                cleared.add((intent['plan'], intent['action']))
        elif kind == 'result':
            result_event = {key: val for key, val in e.items() if key not in ('seq', 'at_ms', 'kind')}
    path = local('result.json')
    result = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
    if result != result_event:
        raise ValueError('result file and event log disagree')
    review = local('review.jsonl')
    print(json.dumps(dict(frames=len(frames), plans=len(plans), intents=len(intents), dispatches=len(dispatches),
                          source_changed=manifest['sources'] != source_hashes(), differences=diffs, result=result,
                          review=[json.loads(line) for line in review.read_text(encoding='utf-8').splitlines()]
                          if review.is_file() else []), ensure_ascii=False, indent=2))
    return 1 if diffs or result is None else 0


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.command == 'replay':
            return replay(args)
        if args.command == 'review':
            print(json.dumps(add_review(args.attempt, args.manual, args.note), ensure_ascii=False))
            return 0
        return drive(args)
    except (OSError, ValueError, KeyError, Stop, board.UncertainBoard) as exc:
        print('STOP: %s' % exc, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
