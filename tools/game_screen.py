"""Recognize supported WeChat screens and locate controls from their glyphs.

These are local signatures, not general OCR. An unrecognized layout or popup
is a stop condition, never a reason to click a historical coordinate.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = (665, 1244)


@dataclass(frozen=True)
class Screen:
    state: str
    hearts: int | None = None
    controls: dict = field(default_factory=dict)
    rule: str | None = None


@lru_cache(maxsize=1)
def _templates():
    path = Path(__file__).with_name('screen_glyphs.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    for t in data.values():
        t['mask'] = np.array([[p == '1' for p in row] for row in t.pop('rows')])
    return data


def ink(im, kind):
    if kind == 'dark':
        return im.max(axis=2) < 125
    if kind == 'continue':
        r, g, b = im.astype(np.int16).transpose(2, 0, 1)
        return (b > 85) & (b < 190) & (b-r > 14) & (r < 155)
    return (im.min(axis=2) > 215) & (np.ptp(im, axis=-1) < 38)


def _match(im, name, tolerance=(8, 9), threshold=.69):
    t = _templates()[name]
    x, y = t['origin']; m = t['mask']; mh, mw = m.shape
    tx, ty = tolerance
    region = im[y-ty:y+mh+ty, x-tx:x+mw+tx]
    a = ink(region, t['ink'])
    # Dice similarity with independent tolerance for small layout shifts.
    # Compare the glyph's empty pixels too, so a solid patch of the same color
    # does not match an icon by covering its ink.
    ps = np.lib.stride_tricks.sliding_window_view(a, m.shape)
    overlap = np.einsum('ijkl,kl->ij', ps, m, dtype=np.int32)
    scores = 2 * overlap / np.maximum(1, ps.sum(axis=(-2, -1)) + m.sum())
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    if scores[i, j] < threshold:
        return None
    return float(x-tx+j+(mw-1)/2), float(y-ty+i+(mh-1)/2)


def canonical(image):
    h, w = image.shape[:2]
    if w < 450 or h < 850 or abs((w / h) / (SIZE[0] / SIZE[1]) - 1) > .055:
        return None
    if w == SIZE[0] and h == SIZE[1]:
        return image
    return np.asarray(Image.fromarray(image).resize(SIZE, Image.Resampling.BILINEAR))


def _rect(im, x0, y0, x1, y1):
    return im[y0:y1, x0:x1].astype(np.int16)


def _card(im, box, white=215):
    return (_rect(im, *box).min(axis=-1) > white).mean() > .65


def _blue(im, box, faint=False):
    r, g, b = _rect(im, *box).transpose(2, 0, 1)
    return ((b > (145 if faint else 175)) & (b-r > 36) & (g-r > 12)).mean() > .44


def _pink(im, point):
    x, y = map(round, point)
    r, g, b = _rect(im, x-25, y-25, x+26, y+26).transpose(2, 0, 1)
    return ((r > 160) & (r-g > 52) & (r-b > 42)).mean() > .32


def _mint(im, point):
    x, y = map(round, point)
    r, g, b = _rect(im, x-55, y-25, x+56, y+26).transpose(2, 0, 1)
    return ((g > 154) & (g-r > 25) & (b-r > 14) & (g >= b)).mean() > .40


def _hearts(im):
    # Check three known icon slots, not arbitrary red segments in the entire HUD.
    # A dimmed or partially recognized non-red slot is unknown, not a lost heart.
    count = 0
    for x in (299, 332, 366):
        reg = _rect(im, x-7, 108, x+8, 121)
        r, g, b = reg.transpose(2, 0, 1)
        if ((r > 165) & (r-g > 75) & (r-b > 75) & (g < 145)).mean() > .52:
            count += 1
        elif ((r >= 90) & (r < 171) & (g >= 94) & (b >= 103) & (b-r < 65) & (np.abs(g-r) <= 28)).mean() <= .52:
            return None
    return count


def classify(image):
    im = canonical(image)
    if im is None:
        return Screen('unknown')
    h, w = image.shape[:2]

    def controls(**items):
        return {key: (round(p[0]*w/SIZE[0], 2), round(p[1]*h/SIZE[1], 2))
                for key, p in items.items() if p is not None}

    # Dialog over an ad takes priority over both the reward label and the game.
    if _card(im, (130, 551, 535, 660), 240):
        title = _match(im, 'ad_dialog', (14, 12), .76)
        cont = _match(im, 'ad_continue', (16, 22), .78) if title else None
        if title:
            return Screen('ad_dialog', controls=controls(continue_ad=cont))
    ad_label = _match(im, 'ad_label', (7, 11), .76)
    if ad_label and _card(im, (130, 551, 535, 660), 240) and _card(im, (130, 684, 535, 754), 240):
        return Screen('unknown')  # undiagnosed confirmation over an ad
    if ad_label:
        reward = _match(im, 'ad_reward', (10, 11), .76)
        close = _match(im, 'ad_close', (14, 11), .77) if reward else None
        return Screen('ad_reward', controls=controls(close_ad=close)) if close else Screen('ad_wait')

    if _blue(im, (170, 298, 496, 355)) and _card(im, (126, 386, 540, 478), 205):
        win = _match(im, 'victory', (12, 22), .72)
        if win:
            nxt = _match(im, 'next', (13, 29), .72)
            return Screen('victory', controls=controls(next_level=nxt if nxt and _mint(im, nxt) else None))
    if _blue(im, (174, 399, 492, 455)) and _card(im, (129, 486, 527, 515), 200):
        matches = [(name, _match(im, name, (12, 24), .88)) for name in ('timeout', 'no_hearts')]
        states = [name for name, v in matches if v]
        if len(states) == 1:
            revive = _match(im, 'revive', (17, 30), .73)
            return Screen(states[0], controls=controls(revive=revive if revive and
                          _blue(im, (242, round(revive[1])-17, 424, round(revive[1])+17), True) else None))

    if _card(im, (197, 550, 471, 700), 221):
        close = _match(im, 'help_close', (20, 29), .69)
        if close and _pink(im, close):
            choices = [name[5:] for name in _templates() if name.startswith('rule_') and
                       _match(im, name, (12, 44), .76)]
            return Screen('help', controls=controls(close_help=close), rule=choices[0] if len(choices) == 1 else None)
        return Screen('unknown')  # a large unrecognized card can leave the HUD visible

    gear = _match(im, 'gear', (9, 13), .72)
    clock = _match(im, 'clock', (9, 14), .69) if gear else None
    hs = _hearts(im) if clock else None
    if hs is not None and hs > 0:
        # An overlay can leave the HUD visible. Require the board zoom controls
        # too, and do not provide any board actions on a doubtful layout.
        plus = _match(im, 'plus', (9, 12), .72)
        minus = _match(im, 'minus', (9, 12), .72) if plus else None
        if minus:
            q = _match(im, 'question', (6, 12), .77)
            return Screen('board', hs, controls(zoom_in=plus, zoom_out=minus, help=q))
    return Screen('unknown')


def timer_patch(image):
    im = canonical(image)
    return im[136:161, 320:387].copy() if im is not None else None


def same_timer(a, b):
    if a is None or b is None or a.shape != b.shape:
        return False
    if min(ink(a, 'light').sum(), ink(b, 'light').sum()) < 80:
        return False
    return float((np.abs(a.astype(np.int16)-b).max(axis=-1) > 50).mean()) < .013


def board_changed(a, b):
    if a.shape != b.shape:
        return True
    h, w = a.shape[:2]
    box = np.s_[int(.18*h):int(.89*h):3, int(.06*w):int(.94*w):3]
    return float((np.abs(a[box].astype(np.int16) - b[box]).max(axis=-1) > 55).mean()) > .004


def same_level(a, b):
    if a.shape != b.shape:
        return False
    # Normalized top label is only compared on confirmed board frames.
    aa = canonical(a); bb = canonical(b)
    if aa is None or bb is None:
        return False
    x, y = (ink(im[69:98, 298:412], 'light') for im in (aa, bb))
    return min(x.sum(), y.sum()) >= 140 and float((x != y).mean()) < .010
