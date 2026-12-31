"""Public tests: generated scenes and simulated input, never a live window."""
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
from io import StringIO
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import autoplay
import board_plan as board
import game_screen as screen
from play_session import Session, Stop
from run_evidence import Journal, read_events


BG = (62, 65, 89)
HUD = (33, 35, 49)
HEART = (231, 88, 71)


def glyph(image, name):
    template = screen._templates()[name]
    x, y = template['origin']
    mask = template['mask']
    h, w = mask.shape
    image[y:y+h, x:x+w][mask] = (250, 250, 250)


@lru_cache(maxsize=2)
def synthetic_board(with_paths=False):
    canvas = Image.new('RGB', screen.SIZE, BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 664, 165), fill=HUD)
    draw.rectangle((0, 1139, 664, 1243), fill=HUD)
    for x in (310, 327, 344):  # stable synthetic level marker, not text
        draw.rectangle((x, 76, x+7, 91), fill='white')
    for x in (299, 332, 366):
        draw.rectangle((x-7, 108, x+7, 120), fill=HEART)
    if with_paths:
        colors = ((202, 158, 250), (190, 226, 137), (255, 166, 114), (143, 221, 215))
        for row in range(4):
            for col in range(4):
                x, y = 120+20*(3*col+row%2), 420+40*row
                color = colors[(row+col)%len(colors)]
                draw.line([(x, y), (x+20, y), (x+20, y+20), (x+40, y+20)], fill=color, width=3)
                draw.polygon([(x+44, y+20), (x+33, y+13), (x+33, y+27)], fill=color)
    image = np.array(canvas)
    for name in ('gear', 'clock', 'plus', 'minus'):
        glyph(image, name)
    image.flags.writeable = False
    return image


def arrow(aid, cells, direction=(0, 1), **fields):
    return dict(id=aid, cells=cells, head=cells[-1], dir=direction, ncell=len(cells), **fields)


def model(*objects, blockers=(), portals=(), turns=(), red=()):
    return dict(grid=dict(xs=list(range(150, 290, 20)), ys=list(range(300, 380, 20)), dx=20, dy=20),
                bg=BG, objects=list(objects), blockers=list(blockers), count_blocks=[], lane=[], shark=[],
                portal_pairs=list(portals), turn_channels=list(turns), red_ids=list(red), special_ids=[])


def paint(image, grid, cells, color):
    for cell in cells:
        x, y = map(round, board._xy(grid, cell))
        image[y-2:y+3, x-2:x+3] = color


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakePort:
    def __init__(self, capture):
        self.capture_image = capture
        self.clicks = []

    def capture(self):
        return self.capture_image(self.clicks), None

    def locate(self, _binding, xy):
        return dict(client=xy, route='test')

    def click(self, location):
        self.clicks.append(tuple(location['client']))
        return dict(queued=True)


def session_options(**overrides):
    return dict(dict(max_seconds=12, prepare_only=False, start=True, revives=0,
                     ad_seconds=4, rule_note='', batch=6, interval=.16, zoom_steps=0,
                     idle_rounds=2, next=False), **overrides)


class Planning(unittest.TestCase):
    def test_synthetic_pixels_to_grid_arrows_and_plan(self):
        image = synthetic_board(with_paths=True)
        view = screen.classify(image)
        self.assertEqual((view.state, view.hearts), ('board', 3))
        self.assertEqual(set(view.controls), {'zoom_in', 'zoom_out'})
        raw, mode = board.recognize(image)
        grid = raw['grid']
        np.testing.assert_allclose([grid['dx'], grid['dy']], [20, 20], atol=.1)
        self.assertEqual(len(raw['arrows']), 16)
        self.assertTrue(all(tuple(a['dir']) == (0, 1) for a in raw['arrows']))
        planned = board.snapshot(image, raw, board.Rules(), mode)
        result = board.plan(planned)
        self.assertTrue(board.ready_to_play(planned, result, image))
        self.assertEqual(len(result['actions']), 16)
        cleared = set()
        for action in result['actions']:
            self.assertLessEqual(set(action['depends_on']), cleared)
            cleared.add(action['id'])

    def test_unrecognized_overlay_is_not_a_board(self):
        image = synthetic_board().copy()
        image[545:705, 195:475] = (245, 245, 245)
        self.assertEqual(screen.classify(image), screen.Screen('unknown'))

    def test_portal_exit_and_red_occupancy(self):
        a = arrow(1, [(1, 0), (1, 1)])
        b = arrow(2, [(2, 4), (2, 5)])
        portals = [((1, 2), (2, 3))]
        candidate = board.plan(model(a, b, portals=portals))
        first, last = candidate['actions']
        self.assertEqual((first['id'], last['id'], last['depends_on']), (2, 1, [2]))
        self.assertIn((2, 4), last['ray'])
        for changed in (model(a, b, portals=portals, red=(2,)),
                        model(a, portals=portals, blockers=((2, 4),))):
            self.assertFalse(board.plan(changed)['actions'])

    def test_turn_checks_exit_and_rejects_reverse_and_unknown_count(self):
        tile = dict(corner=(2, 3), entry=(2, 2), exit=(1, 3), cells=[(2, 2), (2, 3), (1, 3)], one=True)
        a = arrow(1, [(2, 0), (2, 1)])
        action, = board.plan(model(a, turns=[tile]))['actions']
        self.assertEqual(action['turns'], [(2, 3)])
        self.assertIn((0, 3), action['ray'])
        self.assertTrue(action['replan'])
        reverse = arrow(1, [(0, 3)], (1, 0))
        for changed, reason in (
            (model(a, turns=[tile], blockers=[(0, 3)]), 'occupied'),
            (model(reverse, turns=[tile]), 'unverified_turn_entrance'),
            (model(a, turns=[dict(tile, one=False)]), 'unverified_turn_count'),
        ):
            with self.subTest(reason=reason):
                candidate = board.plan(changed)
                self.assertFalse(candidate['actions'])
                self.assertEqual(candidate['withheld'][0]['reason'], reason)


class Execution(unittest.TestCase):
    def test_cli_requires_an_explicit_input_mode_before_opening_any_port(self):
        invalid = ([], ['--probe-only'], ['--resume', '--rule-note', 'confirmed'], ['--next'], ['--sta'],
                   ['--start', '--prepare-only'], ['--prepare-only', '--probe-only'],
                   ['--prepare-only', '--revives', '1'], ['--prepare-only', '--next'],
                   ['--start', '--probe-only', '--next'])
        with patch.object(autoplay, 'WindowPort') as live, patch.object(autoplay, 'Journal') as journal:
            for extra in invalid:
                with self.subTest(args=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    autoplay.main(['play', *extra])
                self.assertEqual(error.exception.code, 2)
            live.assert_not_called()
            journal.assert_not_called()
        self.assertTrue(autoplay.parse_args(['play', '--start', '--probe-only']).start)
        self.assertFalse(autoplay.parse_args(['play', '--prepare-only']).start)

    def test_dispatch_gate_blocks_direct_arrow_calls_without_authorization(self):
        for opts, reason in ((session_options(start=False), 'play_requires_explicit_start'),
                             (session_options(prepare_only=True), 'prepare_only_input_not_allowed')):
            with self.subTest(reason=reason):
                port, log = Mock(), Mock()
                session = Session(port, log, board.Rules(), opts)
                if not opts['prepare_only']:
                    with self.assertRaisesRegex(Stop, reason):
                        session.run()
                    port.capture.assert_not_called()
                with self.assertRaisesRegex(Stop, reason):
                    session.send(None, (150, 300), 'arrow')
                port.locate.assert_not_called()
                port.click.assert_not_called()
                log.event.assert_not_called()

    def test_prepare_mode_cannot_use_a_control_name_to_click_elsewhere(self):
        port = FakePort(lambda _: synthetic_board())
        clk = Clock()
        opts = session_options(start=False, prepare_only=True)
        session = Session(port, Mock(), board.Rules(), opts, clk, clk.sleep)
        frame = session.grab()
        self.assertIn('zoom_in', frame.screen.controls)
        with self.assertRaisesRegex(Stop, 'prepare_only_control_mismatch'):
            session.send(frame, (150, 300), 'zoom_in')
        self.assertFalse(port.clicks)

    def test_prepare_only_uses_synthetic_pixels_without_arrow_input(self):
        port = FakePort(lambda _: synthetic_board(with_paths=True))
        clk = Clock()
        with TemporaryDirectory() as root:
            journal = Journal(root, {}, 'play', clock=clk)
            try:
                opts = session_options(start=False, prepare_only=True)
                session = Session(port, journal, board.Rules(), opts, clk, clk.sleep)
                self.assertEqual(session.run(), ('prepared', 'no_board_input'))
            finally:
                journal.close()
            self.assertFalse(port.clicks)
            kinds = {e['kind'] for e in read_events(journal.root)}
            self.assertIn('plan', kinds)
            self.assertNotIn('input_intent', kinds)

    def test_observed_dependency_before_second_input_and_heart_loss_stops(self):
        a = arrow(1, [(1, 3), (1, 4)])
        b = arrow(2, [(1, 0), (1, 1)])
        planned = model(a, b)
        candidate = board.plan(planned)
        image = synthetic_board().copy()
        paint(image, planned['grid'], a['cells'], (170, 220, 195))
        paint(image, planned['grid'], b['cells'], (218, 143, 181))
        for mode in ('chain', 'heart', 'probe'):
            with self.subTest(mode=mode), TemporaryDirectory() as root:
                clk = Clock()

                def capture(clicks):
                    frame = image.copy()
                    if clicks and mode == 'heart':
                        frame[108:121, 292:307] = (126, 131, 145)
                    if clicks and clk() >= .65:
                        paint(frame, planned['grid'], a['cells'], BG)
                    if len(clicks) == 2:
                        paint(frame, planned['grid'], b['cells'], BG)
                    return frame

                port, log = FakePort(capture), Journal(root, {}, 'play', clock=clk)
                opts = session_options(probe_only='straight' if mode == 'probe' else None)
                session = Session(port, log, board.Rules(), opts, clk, clk.sleep)
                try:
                    if mode == 'probe':
                        with patch.object(session, 'analyze', return_value=(planned, candidate, 'simulated')):
                            self.assertEqual(session.run(), ('probe_verified', 'single_arrow_absence_confirmed'))
                    else:
                        f = session.grab()
                        ref = log.plan(f, planned, candidate, session.rules, 0, 0)
                        session.probe_click = False
                        if mode == 'heart':
                            with self.assertRaisesRegex(Stop, 'heart_decrease'):
                                session.batch(f, planned, candidate, ref)
                        else:
                            self.assertEqual(session.batch(f, planned, candidate, ref)[1:], (2, 2))
                    log.finish(outcome='simulated', reason=mode)
                finally:
                    log.close()
                self.assertEqual(len(port.clicks), 2 if mode == 'chain' else 1)
                if mode == 'chain':
                    rows = list(read_events(log.root))
                    clear = next(e for e in rows if e['kind'] == 'verification' and e['action'] == 1)
                    second = next(e for e in rows if e['kind'] == 'input_intent' and e['action'] == 2)
                    self.assertLess(clear['seq'], second['seq'])
                    with redirect_stdout(StringIO()):
                        self.assertEqual(autoplay.main(['replay', str(log.root)]), 0)


class Evidence(unittest.TestCase):
    def test_offline_cli_replay_checks_pixels_without_opening_a_window(self):
        with TemporaryDirectory() as dirname, patch.object(autoplay, 'WindowPort') as live:
            root = Path(dirname)
            source = root / 'synthetic.png'
            logs = root / 'logs'
            Image.fromarray(synthetic_board(with_paths=True)).save(source)
            with redirect_stdout(StringIO()):
                self.assertEqual(autoplay.main(['inspect', '--image', str(source), '--out', str(logs)]), 0)
                attempt, = logs.iterdir()
                self.assertEqual(autoplay.main(['replay', str(attempt), '--reanalyze']), 0)
            result = json.loads((attempt / 'result.json').read_text(encoding='utf-8'))
            self.assertTrue(result['model_gate_passed'])
            rows = list(read_events(attempt))
            self.assertEqual([e['kind'] for e in rows], ['frame', 'plan', 'result'])
            frame = attempt / rows[0]['frame']
            with Image.open(frame) as saved:
                changed = saved.copy()
            changed.putpixel((2, 2), (0, 0, 0))
            changed.save(frame)
            with redirect_stderr(StringIO()) as error:
                self.assertEqual(autoplay.main(['replay', str(attempt)]), 2)
            self.assertIn('frame mismatch', error.getvalue())
            live.assert_not_called()


if __name__ == '__main__':
    unittest.main()
