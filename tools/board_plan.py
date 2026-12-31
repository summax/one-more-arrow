"""Unified board model, simulated dependencies, and checks against live pixels.

No window or filesystem access here. Keep vision.py as a recognition baseline;
apply confirmed level rules before planning, not by changing global thresholds.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np

import vision


class UncertainBoard(RuntimeError):
    """The current frame does not justify another click."""


class UnsupportedBoard(UncertainBoard):
    """Changing zoom or waiting will not resolve this recognition limit."""


@dataclass(frozen=True)
class Rules:
    form: str = 'standard'
    portal: bool = False
    # Pixel anchors in the current screenshot, never persisted across zoom/levels.
    portal_pairs: tuple = ()
    count_blocks: tuple = ()
    giants: tuple = ()                  # (left, top, right, bottom, dr, dc)
    shark: bool = False
    shark_box: tuple = ()               # verified capsule footprint and launch direction
    star: bool = False
    turn: bool = False                  # confirmed L-shaped channel rule

    def record(self):
        return asdict(self)

    @classmethod
    def from_record(cls, data):
        return cls(**data)


def _cells(values):
    return {tuple(map(int, p)) for p in values}


def _shape(grid):
    return len(grid['ys']), len(grid['xs'])


def _xy(grid, cell):
    r, c = cell
    return float(grid['xs'][c]), float(grid['ys'][r])


def _at(grid, xy):
    x, y = xy
    c, r = [int(np.argmin(np.abs(np.asarray(grid[k]) - p)))
            for k, p in (('xs', x), ('ys', y))]
    gx, gy = _xy(grid, (r, c))
    if abs(x - gx) > .45 * grid['dx'] or abs(y - gy) > .45 * grid['dy']:
        raise UncertainBoard('rule anchor does not align with current grid: %s' % (xy,))
    return r, c


def _points(grid, cells):
    if not cells:
        return np.empty((0, 2), dtype=int)
    rc = np.asarray(sorted(cells))
    return np.rint(np.column_stack((np.asarray(grid['ys'])[rc[:, 0]],
                                     np.asarray(grid['xs'])[rc[:, 1]]))).astype(int)


def _samples(image, ycxc, radius=2):
    """Stack small, clipped cell-centre windows; output (cells, pixels, RGB)."""
    a = np.asarray(ycxc, dtype=int).reshape(-1, 2)
    d = np.arange(-radius, radius + 1)
    h, w = image.shape[:2]
    y = np.clip(a[:, 0, None, None] + d[None, :, None], 0, h - 1)
    x = np.clip(a[:, 1, None, None] + d[None, None, :], 0, w - 1)
    return image[y, x].reshape(len(a), len(d) ** 2, 3).astype(np.int16)


def _dots_grid(image, previous):
    """Verify a known spacing on this frame's empty-cell dots, fitting phase anew.

    Dots must be small local peaks with evidence spread in both axes. Do not
    infer the phase from sparse arrow lines or blindly reuse the prior origin.
    """
    im = image.astype(np.int16)
    h, w = im.shape[:2]
    bg = np.median(im[h//4:3*h//4, :w//9:3], axis=(0, 1)).astype(int)
    d = np.abs(im - bg).sum(axis=2)
    inner = d[1:-1, 1:-1]
    m = (inner >= 24) & (inner <= 190)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        m &= inner >= d[1+dy:h-1+dy, 1+dx:w-1+dx]
    # A small dot is surrounded by background and is not a line or its shoulder.
    iy, ix = np.where(m)
    iy, ix = iy + 1, ix + 1
    roi = (ix >= .07*w) & (ix < .93*w) & (iy >= .17*h) & (iy < .88*h)
    iy, ix = iy[roi], ix[roi]
    if len(ix) < 35:
        return None
    neighbours = _samples(im, np.column_stack((iy, ix)), 3)
    widths = (np.abs(neighbours - bg).sum(axis=2) >= 24).sum(axis=1)
    iy, ix = iy[(widths >= 3) & (widths <= 26)], ix[(widths >= 3) & (widths <= 26)]
    if len(ix) < 35:
        return None
    axes = []
    for points, key, step_key, lo, hi in ((ix, 'xs', 'dx', 4, w-5),
                                           (iy, 'ys', 'dy', .135*h, .925*h)):
        step, origin = float(previous[step_key]), float(previous[key][0])
        z = np.exp((points-origin) * (2j * math.pi / step)).mean()
        if abs(z) < .74 or np.ptp(points) < 4 * step:
            return None
        origin += np.angle(z) * step / (2 * math.pi)
        indices = np.unique(np.rint((points-origin)/step).astype(int))
        if len(indices) < 5 or np.count_nonzero(np.diff(indices) == 1) < 3:
            return None
        axes.append(origin + step * np.arange(math.ceil((lo-origin)/step), math.floor((hi-origin)/step)+1))
    return tuple(axes)


def recognize(image, previous=None):
    """Prefer the proven free fit; in sparse states re-measure phase from dots."""
    if previous is not None and len(previous['objects']) <= 14:
        fixed = _dots_grid(image, previous['grid'])
        if fixed is not None:
            return vision.analyze_image(image, fixed_grid=fixed), 'dots_phase'
    try:
        model = vision.analyze_image(image)
    except (ValueError, RuntimeError) as exc:
        fixed = _dots_grid(image, previous['grid']) if previous is not None else None
        if fixed is None:
            raise UncertainBoard('grid fit failed and current phase not verified') from exc
        return vision.analyze_image(image, fixed_grid=fixed), 'dots_phase'
    g = model['grid']
    if not np.isfinite([g['dx'], g['dy']]).all() or min(g['dx'], g['dy']) < 6.5:
        raise UncertainBoard('invalid grid spacing')
    if previous is not None:
        old = previous['grid']
        if any(abs(g[k] - old[k]) > max(.5, .04 * old[k]) for k in ('dx', 'dy')):
            fixed = _dots_grid(image, old)
            if fixed is None:
                raise UncertainBoard('spacing changed without a confirmed zoom or dot fit')
            return vision.analyze_image(image, fixed_grid=fixed), 'dots_phase'
    return model, 'free'


def _shark(image, grid):
    """Reuse the white-outline/red-teeth signature, only for a confirmed shark scene."""
    im = image.astype(np.int16)
    h = len(image)
    rgb_min = im.min(axis=2)
    # Some sizes render an antialiased outline below the original bright-white threshold.
    for threshold in (185, 130):
        white = rgb_min > threshold
        white[:int(h*.136)] = False
        white[int(h*.916):] = False
        labels = vision.label_components(white)
        counts = np.bincount(labels.ravel())
        candidates = []
        for k in np.flatnonzero(counts[1:] >= 35) + 1:
            yy, xx = np.where(labels == k)
            y0, y1, x0, x1 = yy.min(), yy.max(), xx.min(), xx.max()
            height, width = y1-y0+1, x1-x0+1
            if not (1.22*min(height,width) <= max(height,width) <= 85 and min(height,width) >= 10):
                continue
            patch = im[y0:y1+1, x0:x1+1]
            if (patch.max(axis=2) < 110).mean() < .22:
                continue
            red_y, red_x = np.where((patch[:, :, 0] > 110) & (patch[:, :, 1:].max(axis=2) < 90)
                                    & (patch[:, :, 0] - patch[:, :, 1] > 50))
            if len(red_x) < 4:
                continue
            axis = 0 if height > width else 1
            tip = (red_y, red_x)[axis].mean()
            extent = (height, width)[axis]
            if abs(tip-(extent-1)/2) < .10 * extent:
                continue
            direction = -1 if tip < (extent-1)/2 else 1
            rs = [int(np.argmin(abs(np.asarray(grid['ys'])-v))) for v in (y0, y1)]
            cs = [int(np.argmin(abs(np.asarray(grid['xs'])-v))) for v in (x0, x1)]
            cells = {(r, c) for r in range(rs[0], rs[1]+1) for c in range(cs[0], cs[1]+1)}
            R, C = _shape(grid)
            rr = range(rs[0]) if direction < 0 else range(rs[1]+1, R)
            cc = range(cs[0]) if direction < 0 else range(cs[1]+1, C)
            lane = ({(r, c) for r in rr for c in range(cs[0], cs[1]+1)} if axis == 0
                    else {(r, c) for r in range(rs[0], rs[1]+1) for c in cc})
            candidates.append((cells, lane))
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise UncertainBoard('ambiguous shark launch lane')
    return set(), set()


def _verified_capsule_box(image, grid, box):
    x0, y0, x1, y1, dr, dc = box
    h, w = image.shape[:2]
    if not (0 <= x0 < x1 <= w and .135*h <= y0 < y1 <= .925*h):
        raise UncertainBoard('shark box does not belong to the current board')
    p = image[math.floor(y0):math.ceil(y1), math.floor(x0):math.ceil(x1)].astype(np.int16)
    white = p.min(axis=2) > 125
    red = (p[:, :, 0] > 110) & (p[:, :, 1:].max(axis=2) < 90) & (p[:, :, 0] - p[:, :, 1] > 50)
    if white.sum() < 12 or red.sum() < 3 or (p.max(axis=2) < 110).mean() < .25:
        raise UncertainBoard('shark capsule no longer verified at the anchor')
    ys, xs = np.asarray(grid['ys']), np.asarray(grid['xs'])
    ri = np.flatnonzero((ys >= y0-.45*grid['dy']) & (ys <= y1+.45*grid['dy']))
    ci = np.flatnonzero((xs >= x0-.45*grid['dx']) & (xs <= x1+.45*grid['dx']))
    if not len(ri) or not len(ci):
        raise UncertainBoard('shark footprint is outside current grid')
    cells = {(int(r), int(c)) for r in ri for c in ci}
    r0,r1,c0,c1 = int(ri[0]),int(ri[-1]),int(ci[0]),int(ci[-1])
    R, C = _shape(grid)
    if dr:
        ray = {(r,c) for r in (range(r0) if dr<0 else range(r1+1,R)) for c in range(c0,c1+1)}
    else:
        ray = {(r,c) for c in (range(c0) if dc<0 else range(c1+1,C)) for r in range(r0,r1+1)}
    return cells, ray


def shark_badge(image):
    h, w = image.shape[:2]
    reg = image[int(.088*h):int(.124*h), int(.757*w):int(.869*w)].astype(np.int16)
    r, g, b = reg.transpose(2, 0, 1)
    return ((r > 145) & (r-g > 68) & (r-b > 55)).mean() > .024 and (reg.min(axis=2) > 160).mean() > .16


def _giants(grid, unclaimed, objects, boxes):
    R, C = _shape(grid)
    results = []
    for x0, y0, x1, y1, dr, dc in boxes:
        cells = {c for c in unclaimed if x0 <= _xy(grid, c)[0] <= x1 and y0 <= _xy(grid, c)[1] <= y1}
        if not cells:
            continue
        inside = lambda p: x0 <= _xy(grid, p)[0] <= x1 and y0 <= _xy(grid, p)[1] <= y1
        if len(cells) < 4 or any(inside(tuple(p)) for a in objects for p in a['cells']):
            raise UncertainBoard('giant footprint overlaps other arrows or is incomplete')
        rs = [p[0] for p in cells]; cs = [p[1] for p in cells]
        if dr:
            row = range(min(rs)) if dr < 0 else range(max(rs)+1, R)
            ray = [(r, c) for r in row for c in range(max(0, min(cs)-1), min(C, max(cs)+2))]
        else:
            col = range(min(cs)) if dc < 0 else range(max(cs)+1, C)
            ray = [(r, c) for c in col for r in range(max(0, min(rs)-1), min(R, max(rs)+2))]
        x, y = (x0+x1)/2, (y0+y1)/2
        centre = min(cells, key=lambda p: (sum((u-v)**2 for u, v in zip(_xy(grid, p), (x, y))), p))
        results.append(dict(id=-1-len(results), cells=sorted(cells), head=centre, dir=(dr, dc),
                            ray=ray, giant=True, ncell=len(cells)))
        unclaimed -= cells
    return results


def _perimeter(image, grid):
    """Locate the confirmed Pac-Man scene's four dotted track edges."""
    h, w = image.shape[:2]
    r, _, b = image.astype(np.int16).transpose(2, 0, 1)
    dots = (r > 95) & (r - b > 25)
    dots[:int(.15*h)] = False
    dots[int(.908*h):] = False
    isolated = dots.copy()
    for axis in (0, 1):
        for shift in (-3, 3):
            isolated &= ~np.roll(dots, shift, axis=axis)

    def edges(profile, minimum, spacing):
        hits = np.flatnonzero(profile >= minimum)
        groups = np.split(hits, np.flatnonzero(np.diff(hits) > 3) + 1)
        if len(groups) != 2 or any(len(group) == 0 for group in groups):
            raise UncertainBoard('Pac-Man track boundary is not verified')
        lo, hi = (float(np.average(group, weights=profile[group])) for group in groups)
        if hi-lo < 8*spacing:
            raise UncertainBoard('Pac-Man track extent is incomplete')
        return lo, hi

    x0, x1 = edges(isolated.sum(axis=0), max(18, .027*h), grid['dx'])
    y0, y1 = edges(isolated.sum(axis=1), max(18, .044*w), grid['dy'])
    return x0, y0, x1, y1


def _track_objects(image, grid, objects, raw):
    track = _perimeter(image, grid)
    x0, y0, x1, y1 = track
    dx, dy = grid['dx'], grid['dy']

    def distances(p):
        x, y = _xy(grid, p)
        return min((x-x0)/dx, (x1-x)/dx, (y-y0)/dy, (y1-y)/dy)

    kept, excluded = [], set()
    for a in objects:
        cells = _cells(a['cells'])
        edge = [distances(p) for p in cells]
        if min(edge) <= .42:
            if max(edge) > 1.2 or min(edge) < -1.2 or len(cells) > 9:
                raise UncertainBoard('shape intersects both the track and the playable board')
            excluded |= cells  # a perimeter prop is never a click target
        else:
            kept.append(a)
    excluded |= {p for p in raw if abs(distances(p)) <= .42}
    return kept, excluded, track


def _turn_blue(pixels):
    # The pale body of the supported channel skin is distinct from portal blue.
    return np.abs(pixels - (162, 188, 239)).max(axis=-1) <= 12


# The white badge masks for '1' from the two observed tile orientations at 11px pitch.
_TURN_ONE = np.array([[[p == '1' for p in row] for row in rows] for rows in (
    ('000111000', '011000100', '010000100', '011100110', '011100110',
     '011100100', '011100100', '000111000', '000000000'),
    ('000111000', '011100100', '011000110', '111100110', '111100110',
     '011100110', '011100100', '000111000', '000000000'),
)])


def _turn_one(image, focus, grid):
    if any(abs(grid[k] - 11) > .25 for k in ('dx', 'dy')):
        return False
    white = _samples(image, [focus], 5)[0].min(axis=-1).reshape(11, 11) >= 224
    windows = np.lib.stride_tricks.sliding_window_view(white, (9, 9))
    return bool(((windows[..., None, :, :] != _TURN_ONE).sum(axis=(-2, -1)) <= 2).any())


def _turn_channels(image, grid, strict=False):
    """Find complete L footprints with a white badge between their four corners."""
    R, C = _shape(grid)
    if min(R, C) < 2:
        return []
    pitch = min(grid['dx'], grid['dy'])
    positions = np.rint(np.stack(np.meshgrid(grid['ys'], grid['xs'], indexing='ij'), axis=-1)).astype(int)
    blue = _turn_blue(_samples(image, positions.reshape(-1, 2), max(1, round(.12*pitch))))
    blue = blue.mean(axis=1).reshape(R, C)
    windows = np.stack((blue[:-1, :-1], blue[:-1, 1:], blue[1:, :-1], blue[1:, 1:]), axis=-1)
    probes = np.argwhere((windows >= .28).sum(axis=-1) >= (2 if strict else 3))
    if not len(probes):
        return []
    centers = (positions[probes[:, 0], probes[:, 1]] + positions[probes[:, 0]+1, probes[:, 1]+1]) * .5
    badges = _samples(image, np.rint(centers), max(2, round(.30*pitch)))
    channels, occupied = [], set()
    for (r, c), focus, badge in zip(probes, np.rint(centers), badges):
        if (badge.min(axis=-1) >= 224).mean() < .23:
            continue
        r, c = int(r), int(c)
        square = ((r, c), (r, c+1), (r+1, c), (r+1, c+1))
        scores = windows[r, c]
        cells = {p for p, score in zip(square, scores) if score >= .28}
        if len(cells) != 3 or scores.min() > .14 or scores.max() < .55 or cells & occupied:
            raise UncertainBoard('turn channel footprint is incomplete or ambiguous at %s' % ((r, c),))
        missing = next(p for p in square if p not in cells)
        corner = (2*r+1-missing[0], 2*c+1-missing[1])
        a, b = sorted(cells - {corner})
        # The help diagram shows a left turn (east to north). Rotate that
        # geometry with the tile; the reverse traversal is not yet evidenced.
        ar, ac = corner[0]-a[0], corner[1]-a[1]
        br, bc = b[0]-corner[0], b[1]-corner[1]
        entry, exit = (a, b) if (br, bc) == (-ac, ar) else (b, a)
        # Keep the raw footprint for any badge value. Only a matched '1'
        # authorizes traversal in this first supported skin/range.
        one = _turn_one(image, focus, grid)
        channels.append(dict(corner=corner, entry=entry, exit=exit, cells=sorted(cells), one=one))
        occupied |= cells
    return sorted(channels, key=lambda ch: ch['corner'])


def snapshot(image, model, rules, mode='free'):
    """Keep raw and effective occupation separate so exclusions are auditable."""
    grid = model['grid']
    raw = {tuple(p) for b in model['blockers'] for p in b['cells']}
    effective = _cells(model['blocker_cells'])
    objects = [dict(a) for a in model['arrows']]
    track, track_props = None, set()
    if rules.form == 'pacman':
        objects, track_props, track = _track_objects(image, grid, objects, raw)
        effective -= track_props
    stroke = image[model['mask']].astype(np.int16)
    stroke = stroke[np.abs(stroke - np.asarray(model['bg'])).sum(axis=1) > 145]
    if len(stroke) >= 200:
        saturation = np.ptp(stroke, axis=1) / np.maximum(stroke.max(axis=1), 1)
        if (saturation >= .20).mean() < .12:
            raise UnsupportedBoard('neutral display is not supported by the current arrow recognizer')
    channels = _turn_channels(image, grid, strict=rules.turn)
    turn_cells = {p for ch in channels for p in ch['cells']}
    if channels and not rules.turn:
        raise UncertainBoard('unconfirmed turn channels: %s' % [ch['corner'] for ch in channels])
    # At small scales the L itself can be mistaken for a short arrow. Only
    # discard objects wholly explained by the verified footprint.
    active = []
    for a in objects:
        cells = _cells(a['cells'])
        if cells & turn_cells:
            if not any(cells <= set(ch['cells']) for ch in channels):
                raise UncertainBoard('turn channel overlaps a recognized arrow')
        else:
            active.append(a)
    objects = active
    effective -= turn_cells
    candidates = _cells(model['portals']) - turn_cells
    portals = {}
    if rules.portal or rules.portal_pairs:
        pairs = [tuple(_at(grid, xy) for xy in pair) for pair in rules.portal_pairs]
        if not pairs and len(candidates) == 2:
            pairs = [tuple(sorted(candidates))]
        if not pairs or set(p for pair in pairs for p in pair) != candidates:
            raise UncertainBoard('portal pair is missing, ambiguous or not visible: %s' % sorted(candidates))
        for a, b in pairs:
            if a == b or a in portals or b in portals:
                raise UncertainBoard('portal pairs must be disjoint')
            portals[a], portals[b] = b, a
        if any(_cells(a['cells']) & portals.keys() for a in objects):
            raise UncertainBoard('portal footprint overlaps a recognized arrow')
    elif candidates:
        raise UncertainBoard('unconfirmed blue/white candidates: %s' % sorted(candidates))
    effective -= portals.keys()

    # Keep locally confirmed numbers even if classified as a gray decoration.
    counts = {_at(grid, xy) for xy in rules.count_blocks}
    if counts & (portals.keys() | turn_cells) or any(_cells(a['cells']) & counts for a in objects):
        raise UncertainBoard('count-blocker anchor overlaps a channel, portal or recognized arrow')
    possible_count_cells = counts & raw
    if counts - raw:
        absent = counts - raw
        patches = _samples(image, _points(grid, absent))
        if np.any((np.abs(patches - np.asarray(model['bg'])).sum(axis=2) > 150).sum(axis=1) >= 4):
            raise UncertainBoard('count-blocker is not confirmed gone')
    effective |= possible_count_cells
    base = set(effective)
    eligible_giants = raw - counts - portals.keys() - track_props - turn_cells
    giants = _giants(grid, eligible_giants, objects, rules.giants)
    for g in giants:
        base -= _cells(g['cells'])
    # Do not reinstate all gray afterimages (572). But a strongly visible,
    # untyped cell filtered by vision is not evidence for an empty cell.
    uncertain = sorted(eligible_giants - base)
    if uncertain:
        patches = _samples(image, _points(grid, uncertain))
        for cell, px in zip(uncertain, patches):
            if (np.abs(px - np.asarray(model['bg'])).sum(axis=1) > 150).sum() >= 6:
                base.add(cell)
    badge = shark_badge(image)
    if badge and not rules.shark:
        raise UnsupportedBoard('unconfirmed shark countdown')
    if rules.shark_box and badge:
        bullet, lane = _verified_capsule_box(image, grid, rules.shark_box)
    else:
        bullet, lane = _shark(image, grid) if rules.shark else (set(), set())
    if badge and not bullet:
        raise UncertainBoard('shark countdown visible but launch corridor is not verified')
    if bullet:
        # Only neutral, connected footprints touching the verified capsule can
        # explain its fuse. They remain occupied, never clickable or discarded.
        for record in model['blockers']:
            cells = _cells(record['cells'])
            if record.get('reason') == 'neutral' and cells & bullet:
                bullet |= cells - counts - portals.keys()
    if turn_cells & (bullet | {p for a in giants for p in _cells(a['cells'])}):
        raise UncertainBoard('turn channel overlaps another confirmed mechanism')
    base |= bullet
    # For a confirmed moving star, raw unknown blobs are not discarded as ghosts.
    if rules.star:
        base |= eligible_giants - portals.keys()
    # Blue/effect hints only shorten a batch; they do not authorize additional actions.
    for a in objects:
        px = _samples(image, _points(grid, {tuple(a['head'])}), 2)[0]
        if np.count_nonzero((px[:, 2] > 185) & (px[:, 2] - px[:, 0] > 100) & (px[:, 0] < 135)) >= 6:
            a['lightning_candidate'] = True
    ids = {a['id'] for a in objects}
    return dict(grid=dict(xs=grid['xs'], ys=grid['ys'], dx=grid['dx'], dy=grid['dy'], stats=grid.get('stats', {})),
                mode=mode, bg=model['bg'], objects=objects+giants, raw_blockers=model['blockers'],
                vision_blockers=model['blocker_cells'],
                blockers=sorted(base), count_blocks=sorted(possible_count_cells),
                portal_pairs=sorted((p, q) for p, q in portals.items() if p < q),
                red_ids=sorted(ids & set(model['red_ids'])), special_ids=sorted(ids & set(model['special_ids'])),
                shark=sorted(bullet), lane=sorted(lane),
                vision_stuck=model['stuck'], observed_extent=vision_bounds(model, image),
                track=track, track_props=sorted(track_props), **({'turn_channels': channels} if channels else {}))


def vision_bounds(model, image):
    ys, xs = np.nonzero(model['mask'])
    h, w = image.shape[:2]
    valid = (ys >= .137*h) & (ys < .917*h)
    if not np.any(valid):
        return None
    return [(int(xs[valid].min()), int(ys[valid].min())), (int(xs[valid].max()), int(ys[valid].max()))]


def _route(a, R, C, portals, turn_cells, entries):
    turns, segments = [], []
    if a.get('giant'):
        ray = _cells(a['ray'])
        invalid = ('giant_turn_unverified' if ray & turn_cells else
                   'giant_portal_unverified' if ray & portals.keys() else None)
        return ray, invalid, turns, segments
    r, c = a['head']; dr, dc = a['dir']
    if (dr, dc) == (0, 0) or max(abs(dr), abs(dc)) != 1:
        return set(), 'invalid_direction', turns, segments
    seen = set(); ray = set()
    used_portal = False
    leg_start = (r, c)
    while True:
        r, c = r+dr, c+dc
        if not (0 <= r < R and 0 <= c < C):
            if turns:
                segments.append((leg_start, (r-dr, c-dc)))
            invalid = 'turn_self_overlap' if turns and ray & _cells(a['cells']) else None
            return ray, invalid, turns, segments
        p = (r, c)
        state = (p, dr, dc)
        if state in seen:
            return ray, 'turn_cycle' if turns else 'portal_cycle', turns, segments
        seen.add(state)
        if p in turn_cells:
            ch = entries.get(state)
            if ch is None:
                return ray, 'unverified_turn_entrance', turns, segments
            if not ch['one']:
                return ray, 'unverified_turn_count', turns, segments
            if turns or used_portal:
                return ray, 'compound_turn_route_unverified', turns, segments
            corner, exit = tuple(ch['corner']), tuple(ch['exit'])
            segments.append((leg_start, p))
            turns.append(corner)
            r, c = leg_start = exit
            dr, dc = r-corner[0], c-corner[1]
        elif p in portals:
            if turns:
                return ray, 'compound_turn_route_unverified', turns, segments
            r, c = portals[p]
            used_portal = True
        else:
            ray.add(p)


def plan(board):
    """Simulate deliberate clicks only. Red arrows stay until a new observation."""
    grid = board['grid']; R, C = _shape(grid)
    portals = {}
    for p, q in board['portal_pairs']:
        portals[tuple(p)], portals[tuple(q)] = tuple(q), tuple(p)
    channels = board.get('turn_channels', ())
    turn_cells = _cells(p for ch in channels for p in ch['cells'])
    entries = {}
    for ch in channels:
        r, c = ch['entry']; r0, c0 = ch['corner']
        entries[((r, c), r0-r, c0-c)] = ch
    effective = _cells(board['blockers'])
    red = set(board['red_ids']); special = set(board['special_ids']); lane = _cells(board['lane'])
    objects = {a['id']: a for a in board['objects']}
    red.update(a['id'] for a in objects.values() if a.get('red'))
    owner = {}
    for aid, a in objects.items():
        for p in _cells(a['cells']):
            owner.setdefault(p, set()).add(aid)
    duplicates = sorted(p for p, os in owner.items() if len(os) > 1)
    if duplicates:
        return dict(actions=[], withheld=[{'reason':'overlapping_models','cells':duplicates}])
    rays = {aid: _route(a, R, C, portals, turn_cells, entries) for aid, a in objects.items()}
    deps = {aid: {other for p in ray for other in owner.get(p, ())} - {aid}
            for aid, (ray, _, _, _) in rays.items()}
    ranked = []
    for aid, a in objects.items():
        ray, invalid, turns, segments = rays[aid]
        cells = _cells(a['cells'])
        if turns and (aid in special or a.get('lightning_candidate')):
            rays[aid] = ray, 'turn_effect_unverified', turns, segments
            continue
        if aid in red or invalid or (cells | ray) & effective:
            continue
        tier = (-1 if lane & cells else 4 if turns else 3 if a.get('giant') else
                2 if aid in special or a.get('lightning_candidate') else 1 if all(a['dir']) else 0)
        ranked.append((tier, len(deps[aid]), aid))
    ranked.sort()
    left, actions = set(objects), []
    while ranked:
        index = next((i for i, (_, _, aid) in enumerate(ranked) if not deps[aid] & left), None)
        if index is None:
            break
        _, _, aid = ranked.pop(index)
        a = objects[aid]
        ray, _, turns, segments = rays[aid]
        action = dict(id=aid, xy=_xy(grid, a['head']), ray=sorted(ray), depends_on=sorted(deps[aid]),
                      replan=bool(turns or a.get('giant') or a.get('lightning_candidate') or aid in special))
        if turns:
            action.update(turns=turns, segments=segments)
        actions.append(action)
        left.remove(aid)
        if turns:
            break  # a channel may disappear; nothing after it uses this model
    withheld = []
    for aid in sorted(left):
        ray, invalid, _, _ = rays[aid]
        blockers = ray & effective
        stays = set().union(*(owner.get(p, set()) for p in ray)) & left - {aid}
        reason = ('red_auto_release' if aid in red else invalid or
                  ('occupied' if blockers or stays else 'replan_after_turn' if actions and actions[-1].get('turns')
                   else 'uncertain_target'))
        withheld.append(dict(id=aid, reason=reason, cells=sorted(blockers), other_ids=sorted(stays)))
    return dict(actions=actions, withheld=withheld)


def quality(model, planned, image):
    objects = model['objects']
    grid = model['grid']; h, w = image.shape[:2]
    pitch = float(min(grid['dx'], grid['dy']))
    cells = ({tuple(c) for a in objects for c in a['cells']} | _cells(model['blockers']) |
             _cells(p for ch in model.get('turn_channels', ()) for p in ch['cells']))
    points = _points(grid, cells)
    inside = bool(len(points) and (points[:, 0] >= .138*h+pitch*.35).all()
                  and (points[:, 0] <= .916*h-pitch*.35).all()
                  and (points[:, 1] >= 6+pitch*.35).all() and (points[:, 1] <= w-7-pitch*.35).all())
    extent = model.get('observed_extent')
    if extent is not None:
        (x0, y0), (x1, y1) = extent
        inside &= (x0 > 6 and x1 < w-7 and y0 > .137*h+2 and y1 < .917*h-2)
    unknown = _cells(model['blockers']) - _cells(model['count_blocks']) - _cells(model['shark'])
    ok = inside and bool(planned['actions']) and not unknown
    return ok, inside, len(objects), -len(unknown), len(planned['actions']), round(pitch, 2)


def ready_to_play(model, planned, image):
    return quality(model, planned, image)[0]


class FrameGuard:
    """Use only small reference patches between full-board analyses."""

    def __init__(self, image, board):
        self.grid = board['grid']
        self.bg = np.asarray(board['bg'], dtype=np.int16)
        self.objects = {a['id']: a for a in board['objects']}
        self.portals = _points(self.grid, _cells(p for pair in board['portal_pairs'] for p in pair))
        self.turn_ref = {}
        pitch = min(self.grid['dx'], self.grid['dy'])
        self.turn_radius = max(2, round(.30*pitch))
        self.turn_body_radius = max(1, round(.12*pitch))
        for ch in board.get('turn_channels', ()):
            body = _points(self.grid, _cells(ch['cells']))
            ax, ay = _xy(self.grid, ch['entry']); bx, by = _xy(self.grid, ch['exit'])
            focus = [(round((ay+by)/2), round((ax+bx)/2))]
            badge = _samples(image, focus, self.turn_radius)[0].min(axis=1) >= 224
            self.turn_ref[tuple(ch['corner'])] = body, focus, badge
        self.ref = {}
        self.ray_points = {}
        self.offsets = np.indices((5, 5)).reshape(2, -1).T - 2
        for aid, a in self.objects.items():
            pts = _points(self.grid, _cells(a['cells']))
            patch = _samples(image, pts)
            fg = np.abs(patch-self.bg).sum(axis=2) > 145
            # Template only from the moving stroke, not the revealed empty-cell dots.
            indices = (pts[:, None, :] + self.offsets)[fg]
            h, w = image.shape[:2]
            v = (indices[:, 0] >= 0) & (indices[:, 0] < h) & (indices[:, 1] >= 0) & (indices[:, 1] < w)
            indices = indices[v]
            y, x = indices.T
            self.ref[aid] = y, x, image[y, x].astype(np.int16)

    def visible_fraction(self, image, aid):
        y, x, rgb = self.ref[aid]
        if len(x) < 8:
            return None
        return float((np.abs(image[y, x].astype(np.int16)-rgb).sum(axis=1) <= 38).mean())

    def turn_states(self, image):
        observed = {}
        for corner, (body, focus, ref) in self.turn_ref.items():
            body_pixels = _samples(image, body, self.turn_body_radius)
            badge_pixels = _samples(image, focus, self.turn_radius)[0]
            blue = _turn_blue(body_pixels).mean(axis=1)
            white = badge_pixels.min(axis=1) >= 224
            if (np.abs(body_pixels-self.bg).sum(axis=-1) < 120).all() and (
                    np.abs(badge_pixels-self.bg).sum(axis=-1) < 120).all():
                state = 'absent'
            elif (blue >= .28).all() and white.mean() >= .23:
                # A different badge is evidence to stop, not a decoded decrement.
                state = 'badge_changed' if (ref != white).mean() >= .08 else 'unchanged'
            else:
                state = 'unconfirmed'
            observed[corner] = state
        return observed

    def turn_clear(self, image, action, states=None):
        current = self.turn_states(image) if states is None else states
        turns = _cells(action.get('turns', ()))
        return (turns <= current.keys() and
                all(state == ('absent' if corner in turns else 'unchanged')
                    for corner, state in current.items()))

    def target(self, image, action, remaining):
        aid = action['id']; x, y = action['xy']
        patch = _samples(image, [(round(y), round(x))])[0]
        if (np.abs(patch-self.bg).sum(axis=1) > 145).sum() < 6:
            return 'head_not_visible'
        if not self.turn_clear(image, {}):
            return 'turn_landmark_changed'
        if len(self.portals):
            p = _samples(image, self.portals, 5)
            r, _, b = p.transpose(2, 0, 1)
            blue = ((b > 150) & (b-r > 60)).mean(axis=1)
            white = (p.min(axis=2) > 180).mean(axis=1)
            if not ((blue >= .17) & (white > .008)).all():
                return 'portal_landmark_changed'
        f = self.visible_fraction(image, aid)
        if f is None or f < .78:
            return 'target_changed'
        # Other stationary arrows are witnesses against a moved/rescaled board.
        witnesses = [self.visible_fraction(image, i) for i in sorted(remaining - {aid})[:5]]
        witnesses = [v for v in witnesses if v is not None]
        if len(witnesses) >= 2 and float(np.median(witnesses)) < .78:
            return 'grid_witness_changed'
        return None

    def ray_busy(self, image, action):
        aid = action['id']
        if aid not in self.ray_points:
            a = self.objects[aid]
            cells = _cells(action['ray']) - _cells(a['cells'])
            points = _points(self.grid, cells).tolist()
            if action.get('segments'):
                # Check both straight legs, including the gaps to the visible
                # faces, without mistaking the channel interior for a blocker.
                pitch = min(self.grid['dx'], self.grid['dy'])
                for start, end in action['segments']:
                    count = max(abs(end[0]-start[0]), abs(end[1]-start[1]))
                    x0, y0 = _xy(self.grid, start); x1, y1 = _xy(self.grid, end)
                    for k in range(1, count*2):
                        if k in (1, count*2-1) and pitch < 15:
                            # The wide tile and head shoulders can reach these
                            # immediately adjacent half-cells at the dense zoom.
                            continue
                        points.append([round(y0+(y1-y0)*k/(2*count)), round(x0+(x1-x0)*k/(2*count))])
            elif not a.get('giant'):
                dr, dc = a['dir']
                # Sample between contiguous ray cells too. Never draw a segment
                # across the teleport jump or through an arrow's own footprint.
                for r, c in cells | {tuple(a['head'])}:
                    q = r+dr, c+dc
                    if q in cells:
                        x0, y0 = _xy(self.grid, (r,c)); x1, y1 = _xy(self.grid, q)
                        points.append([round((y0+y1)/2), round((x0+x1)/2)])
            self.ray_points[aid] = points
        d = np.abs(_samples(image, self.ray_points[aid]) - self.bg).sum(axis=2)
        return bool(((d > 150).sum(axis=1) >= 6).any())

    def new_red(self, image, aid):
        y, x, before = self.ref[aid]
        if len(x) < 8:
            return False
        current = image[y, x].astype(np.int16)
        r, g, b = current.T
        newly_red = ((r > 180) & (g < 110) & (b < 110) & (r-g > 100)
                     & (np.abs(current-before).sum(axis=1) > 55))
        return float(newly_red.mean()) > .25

    def cleared(self, image, aid):
        f = self.visible_fraction(image, aid)
        if f is None or f > .08:
            return False
        cells = _cells(self.objects[aid]['cells'])
        d = np.abs(_samples(image, _points(self.grid, cells)) - self.bg).sum(axis=2)
        return not bool(((d > 150).sum(axis=1) >= 6).any())
