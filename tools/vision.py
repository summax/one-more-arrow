"""《一箭又一箭》截图识别：网格拟合 + 连通域 + 单一路径强校验 + 箭尖/方向。

核心约定：
- grid: xs[c] (columns), ys[r] (rows) 为一维数组（像素坐标）
- arrow: dict(id, cells=[[r,c],...], head=[r,c], dir=[dr,dc], npix, ncell)
- blockers: 未通过单一路径校验的分量（保守占用格），格式同 cells 集合

只依赖 numpy + PIL（本机无 scipy/cv2）。
"""
from collections import Counter, defaultdict, deque
import numpy as np
from PIL import Image, ImageDraw


# ---------------------------------------------------------------- basics

def load_rgb(path):
    return np.array(Image.open(path).convert("RGB")).astype(int)


def foreground_mask(im, thresh=90):
    """前景掩膜：与棋盘背景色差值总和 > thresh。背景色取中心区域众数。"""
    H, W, _ = im.shape
    reg = im[int(H * 0.25):int(H * 0.85), int(W * 0.1):int(W * 0.9)].reshape(-1, 3)
    # 取众数（用字典计数前先量化到 1 精度）
    c = Counter(map(tuple, reg[::7]))
    bg = np.array(c.most_common(1)[0][0])
    mask = np.abs(im - bg).sum(axis=2) > thresh
    return mask, bg


def _runs(arr):
    out = []
    i = 0
    n = len(arr)
    while i < n:
        if arr[i]:
            j = i
            while j < n and arr[j]:
                j += 1
            out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def _clusters(score, offset=0):
    idx = np.where(score > 0)[0]
    g = []
    for v in idx:
        if not g or v > g[-1][-1] + 1:
            g.append([v])
        else:
            g[-1].append(v)
    return [(float(np.mean(x)) + offset, len(x), float(score[x].max())) for x in g]


def clean_board_mask(mask):
    """剔除窗口边框/标题栏/棋盘上下分隔线，只保留中间的棋盘带。

    判据：分隔线/标题栏是横贯整个窗口宽度的（最左侧 2..10px 边距也为前景），
    而棋盘箭头列到不了窗口最左边缘。
    返回 (cleaned_mask, (x0, x1, y0, y1) 棋盘带范围)。
    """
    H, W = mask.shape
    bad_rows = mask[:, 2:10].mean(axis=1) > 0.5
    # 找非 bad 的最长连续行段 = 棋盘带
    best = (0, 0, -1)  # (len, start, end)
    i = 0
    while i < H:
        if not bad_rows[i]:
            j = i
            while j < H and not bad_rows[j]:
                j += 1
            if j - i > best[0]:
                best = (j - i, i, j - 1)
            i = j
        else:
            i += 1
    _, y0, y1 = best
    m = mask.copy()
    m[bad_rows, :] = False
    m[:, :4] = False
    m[:, W - 4:] = False
    m[:y0, :] = False
    m[y1 + 1:, :] = False
    return m, (0, W - 1, y0, y1)


# ---------------------------------------------------------------- grid fit

def _line_candidates(mask, x_region, y_region, min_run=12):
    x0, x1 = x_region
    y0, y1 = y_region
    sub = mask[y0:y1, x0:x1]
    hs = np.zeros(sub.shape[0])
    vs = np.zeros(sub.shape[1])
    for y in range(sub.shape[0]):
        for a, b in _runs(sub[y]):
            if b - a + 1 >= min_run:
                hs[y] += b - a + 1
    for x in range(sub.shape[1]):
        for a, b in _runs(sub[:, x]):
            if b - a + 1 >= min_run:
                vs[x] += b - a + 1
    cy = _clusters(hs, y0)
    cx = _clusters(vs, x0)
    return cx, cy


def _axis_profile(mask, x_region, y_region, axis):
    """轴线强度剖面：x 轴=每列长竖线段总长，y 轴=每行长横线段总长。"""
    x0, x1 = x_region
    y0, y1 = y_region
    sub = mask[y0:y1, x0:x1]
    if axis == 'x':
        prof = np.zeros(sub.shape[1], float)
        for x in range(sub.shape[1]):
            for a, b in _runs(sub[:, x]):
                if b - a + 1 >= 8:
                    prof[x] += b - a + 1
    else:
        prof = np.zeros(sub.shape[0], float)
        for y in range(sub.shape[0]):
            for a, b in _runs(sub[y]):
                if b - a + 1 >= 8:
                    prof[y] += b - a + 1
    return prof


def _period_fourier(prof, lo=6.5, hi=24.0):
    """用 Fourier 强度找网格周期（对半周期/别名更稳）。返回周期估计 d。"""
    if len(prof) < 8 or prof.max() <= 0:
        return None
    p = prof - prof.mean()
    n = len(p)
    t = np.arange(n)
    ds = np.arange(lo, hi, 0.01)
    z = np.array([abs((p * np.exp(2j * np.pi * t / d)).sum()) for d in ds])
    i = int(np.argmax(z))
    d = float(ds[i])
    zm = float(z[i])
    if d / 2 >= lo:
        m = np.abs(ds - d / 2) < 0.15
        zh = float(z[m].max()) if m.any() else 0.0
        if zh >= 0.45 * zm:
            d = d / 2
    return d


def _refine_period(cands, d_approx, tol=1.8):
    """在 Fourier 粗估周期附近用 line 候选做约束 comb 精修 → dict(a, d, n_match, rms)。"""
    if d_approx is None:
        return None
    thick = [c for c in cands if c[1] >= 4]
    # 只有少数“厚”簇时不采用它（582 实测 y 轴仅 2 个厚簇，用 2 点拟合会给出完全错误的格距）
    use = thick if len(thick) >= max(3, int(0.3 * len(cands))) else list(cands)
    if len(use) < 2:
        return None
    pos = np.array([c[0] for c in use])
    wt = np.array([c[2] for c in use])
    dmin, dmax = d_approx * 0.94, d_approx * 1.06
    best = (-1.0, None, None)
    for d in np.arange(dmin, dmax, 0.01):
        offs = np.arange(0.0, d, 0.1)
        rem = (pos[:, None] - offs[None, :]) % d
        near = np.minimum(rem, d - rem) < tol
        sc = (near * wt[:, None]).sum(axis=0)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), float(d), float(offs[j]))
    _, d, o = best
    k = np.round((pos - o) / d).astype(int)
    resid = pos - (o + d * k)
    sel = np.abs(resid) < 2.2
    if sel.sum() < 2:
        return None
    A = np.vstack([np.ones(sel.sum()), k[sel]]).T
    coef, *_ = np.linalg.lstsq(A, pos[sel], rcond=None)
    a, d2 = float(coef[0]), float(coef[1])
    if abs(d2 - d_approx) / d_approx > 0.08:
        return None
    rms = float(np.sqrt(np.mean((pos - (a + d2 * k))[sel] ** 2)))
    return dict(a=a, d=d2, n_match=int(sel.sum()), n_cand=len(pos), rms=rms)


def _comb_fit(cands, dmin=6.8, dmax=23.0, tol=1.4):
    """从候选线簇中拟合等差网格：返回 (a, d, matched, rms)。
    位置 pos_k = a + d*k（k 为整数序号，0 基准任意，稍后归一到区域首格）。"""
    if len(cands) < 2:
        return None
    pos = np.array([c[0] for c in cands])
    wt = np.array([c[2] for c in cands])
    # 只用“厚”簇（真线）参与拟合，厚簇 = 连续行数>=4；若不足则退回全部
    thick = [c for c in cands if c[1] >= 4]
    if len(thick) >= max(3, int(0.3 * len(cands))):
        pos = np.array([c[0] for c in thick])
        wt = np.array([c[2] for c in thick])
    best = (-1.0, None, None)
    ds = np.arange(dmin, dmax, 0.05)
    for d in ds:
        offs = np.arange(0.0, d, 0.2)
        # rem[i,j] = (pos_i - off_j) mod d
        rem = (pos[:, None] - offs[None, :]) % d
        near = np.minimum(rem, d - rem) < tol
        scores = (near * wt[:, None]).sum(axis=0)
        j = int(np.argmax(scores))
        if scores[j] > best[0]:
            best = (float(scores[j]), float(d), float(offs[j]))
    _, d, o = best

    # 半周期别名修复：d 与 2d 的匹配集是子集关系（同权重打平时小 d 先被选中）。
    # 若把周期翻倍后匹配权重不降（>=85%），说明真周期是 2d，取 2d。
    def _score_at(dd, oo):
        rem2 = (pos - oo) % dd
        near2 = np.minimum(rem2, dd - rem2) < tol
        return float((near2 * wt).sum())

    s0 = _score_at(d, o)
    while d * 2 <= dmax + 1e-9:
        d2 = d * 2.0
        # 2d 周期下偏移量有两种可能：o 或 o+d（mod 2d），取匹配更好的那个
        best2 = (-1.0, o % d2)
        for oo in (o % d2, (o + d) % d2):
            ss = _score_at(d2, oo)
            if ss > best2[0]:
                best2 = (ss, oo)
        if best2[0] >= 0.8 * s0:
            d, o, s0 = d2, best2[1], best2[0]
        else:
            break

    # 用最佳 (d, o) 做最小二乘精修：pos ≈ a + d*k
    k = np.round((pos - o) / d).astype(int)
    resid = pos - (o + d * k)
    sel = np.abs(resid) < 2.0
    if sel.sum() < 2:
        return None
    A = np.vstack([np.ones(sel.sum()), k[sel]]).T
    coef, *_ = np.linalg.lstsq(A, pos[sel], rcond=None)
    a, d2 = float(coef[0]), float(coef[1])
    pred = a + d2 * k
    rms = float(np.sqrt(np.mean((pos - pred)[sel] ** 2)))
    return dict(a=a, d=d2, n_match=int(sel.sum()), n_cand=len(pos), rms=rms)


def fit_grid(mask, x_region=None, y_region=None):
    """自动拟合棋盘网格。返回 dict(xs, ys, dx, dy, x0, y0, stats)。"""
    H, W = mask.shape
    if x_region is None:
        x_region = (4, W - 4)
    if y_region is None:
        y_region = (int(H * 0.13), int(H * 0.928))
    cx, cy = _line_candidates(mask, x_region, y_region)

    def _pick(cands, prof):
        """两种独立周期估计取较大者：Fourier+约束精修 与 旧 comb 拟合。
        旧 comb 在 576 新棋盘会落进偏小的别名；Fourier 在 565/566 会偏成半周期 → 取大者实测均等于真值。"""
        fits = []
        try:
            ff = _refine_period(cands, _period_fourier(prof))
            if ff is not None:
                fits.append(ff)
        except Exception:
            pass
        fc = _comb_fit(cands)
        if fc is not None:
            fits.append(fc)
        if not fits:
            return None
        return max(fits, key=lambda f: f["d"])

    fx = _pick(cx, _axis_profile(mask, x_region, y_region, 'x'))
    fy = _pick(cy, _axis_profile(mask, x_region, y_region, 'y'))

    def _fixed_d(cands, d, tol=1.8):
        """固定格距 d，只拟合相位（偏置 o 搜索）+ 最小二乘截距；用于跨轴约束。"""
        use = [c for c in cands if c[1] >= 4]
        if len(use) < max(3, int(0.3 * len(cands))):
            use = list(cands)
        if len(use) < 2:
            return None
        pos = np.array([c[0] for c in use])
        wt = np.array([c[2] for c in use])
        best = (-1.0, 0.0)
        for o in np.arange(0.0, d, 0.1):
            rem = (pos - o) % d
            near = np.minimum(rem, d - rem) < tol
            sc = float((near * wt).sum())
            if sc > best[0]:
                best = (sc, float(o))
        o = best[1]
        k = np.round((pos - o) / d).astype(int)
        resid = pos - (o + d * k)
        sel = np.abs(resid) < 2.5
        if sel.sum() < 2:
            return None
        a = float(np.mean((pos - d * k)[sel]))
        rms = float(np.sqrt(np.mean((pos - (a + d * k))[sel] ** 2)))
        return dict(a=a, d=float(d), n_match=int(sel.sum()), n_cand=len(pos), rms=rms)

    # 两轴格距应相近（棋盘是方格，实测两轴差 <1%）：差 >3% 时用较大值约束较小一轴重新精修
    if fx is not None and fy is not None and abs(fx["d"] - fy["d"]) / max(fx["d"], fy["d"]) > 0.03:
        big = max(fx["d"], fy["d"])

        def _constrain(cands, cur):
            fr = _refine_period(cands, big)
            if fr is not None and abs(fr["d"] - big) / big <= 0.03:
                return fr
            fd = _fixed_d(cands, big)
            return fd if fd is not None else cur

        if fx["d"] < big:
            fx = _constrain(cx, fx)
        if fy["d"] < big:
            fy = _constrain(cy, fy)
    if fx is None or fy is None:
        raise RuntimeError("grid fit failed", len(cx), len(cy))

    def build(fit, lo, hi):
        a, d = fit["a"], fit["d"]
        # 找到覆盖 [lo, hi] 的整数 k 范围
        k0 = int(np.ceil((lo - a) / d))
        k1 = int(np.floor((hi - a) / d))
        vals = a + d * np.arange(k0, k1 + 1)
        return vals

    xs = build(fx, x_region[0], x_region[1])
    ys = build(fy, y_region[0], y_region[1])
    return dict(xs=xs, ys=ys, dx=fx["d"], dy=fy["d"], x0=fx["a"], y0=fy["a"],
                stats=dict(x=fx, y=fy))


# ---------------------------------------------------------------- components

def label_components(mask):
    """8 连通 BFS 标号，返回 int32 label 图（0=背景）。"""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    cur = 0
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        q = deque([(y0, x0)])
        lab[y0, x0] = cur
        while q:
            cy, cx = q.popleft()
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= H:
                    continue
                for dx in (-1, 0, 1):
                    nx = cx + dx
                    if 0 <= nx < W and mask[ny, nx] and lab[ny, nx] == 0:
                        lab[ny, nx] = cur
                        q.append((ny, nx))
    return lab


def assign_cells(lab, xs, ys, win=2, min_count=5):
    """格心采样归属：返回 {(r,c): label}, 以及每个 label 的 cells 集合。"""
    H, W = lab.shape
    cell_lab = {}
    for r in range(len(ys)):
        y = int(round(ys[r]))
        for c in range(len(xs)):
            x = int(round(xs[c]))
            block = lab[max(0, y - win):y + win + 1, max(0, x - win):x + win + 1]
            cnt = Counter(block.ravel())
            l, n = cnt.most_common(1)[0]
            if l and n >= min_count:
                cell_lab[(r, c)] = int(l)
    cells_by = defaultdict(set)
    for p, l in cell_lab.items():
        cells_by[l].add(p)
    return cell_lab, cells_by


def _dist_transform(m):
    """4 连通曼哈顿距离变换（点到分量边界的距离）。"""
    H, W = m.shape
    INF = 30000
    dist = np.full((H, W), INF, np.int32)
    q = deque()
    ys, xs = np.where(m)
    for y, x in zip(ys, xs):
        if y == 0 or x == 0 or y == H - 1 or x == W - 1 or \
           not (m[y - 1, x] and m[y + 1, x] and m[y, x - 1] and m[y, x + 1]):
            dist[y, x] = 1
            q.append((y, x))
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and m[ny, nx] and dist[ny, nx] > d:
                dist[ny, nx] = d
                q.append((ny, nx))
    return dist


def _largest_cluster(mask, conn=2):
    pts = set(zip(*np.where(mask)))
    seen = set()
    best = []
    for p in pts:
        if p in seen:
            continue
        st = [p]
        seen.add(p)
        comp = []
        while st:
            y, x = st.pop()
            comp.append((y, x))
            for dy in range(-conn, conn + 1):
                for dx in range(-conn, conn + 1):
                    n = (y + dy, x + dx)
                    if n in pts and n not in seen:
                        seen.add(n)
                        st.append(n)
        if len(comp) > len(best):
            best = comp
    return best


# ---------------------------------------------------------------- arrows

def extract_arrows(lab, xs, ys, cell_lab, cells_by, spacing=None, im=None, bg=None):
    """验证每个连通域是否为单一路径箭头；返回 (arrows, blockers)。

    blockers: list of dict(id, cells=set) —— 未通过强校验的分量占格（保守障碍）。
    spacing: 格距（像素）；<12.5 视为超密棋盘（如 575 关 9.27px），邻接窗口/阈值相应缩小。
    im: 原始图像（可选）。用于失败分量的「按颜色拆分子组」补救（多条箭头/异物贴在一起的连通域）。
    """
    dense = spacing is not None and float(spacing) < 12.5
    im_i = np.asarray(im)[..., :3].astype(int) if im is not None else None
    ew = 1 if dense else 3          # 中点检测半窗
    thr_o = 3 if dense else 5       # 正交邻接阈
    thr_d = 4 if dense else 6       # 斜向邻接阈
    min_thick = 2 if dense else 4   # 距离变换厚簇阈值
    arrows = []
    blockers = []
    # 预缓存 label 的像素坐标，避免重复扫描整图
    lab_flat = lab.ravel()
    order = np.argsort(lab_flat, kind="stable")
    sorted_lab = lab_flat[order]
    H, W = lab.shape
    next_id = 0

    def label_pixels(l):
        lo = np.searchsorted(sorted_lab, l, side="left")
        hi = np.searchsorted(sorted_lab, l, side="right")
        idx = order[lo:hi]
        return idx // W, idx % W

    def emit_blocker(l, cells, npix, reason):
        nonlocal next_id
        next_id += 1
        blockers.append(dict(id=int(next_id), lab=int(l),
                             cells=sorted([[int(a), int(b)] for a, b in cells]),
                             ncell=len(cells), npix=int(npix), reason=reason))

    dxg = float(xs[1] - xs[0]) if len(xs) > 1 else 1.0
    dyg = float(ys[1] - ys[0]) if len(ys) > 1 else 1.0
    ny_g, nx_g = len(ys), len(xs)

    for l in sorted(cells_by):
        cells = cells_by[l]
        py, px = label_pixels(l)
        if len(py) == 0:
            continue
        E = set()
        for (r, c) in cells:
            # 8 邻接：正交 + 斜向（569 关起有 45° 斜箭头）
            for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                q = (r + dr, c + dc)
                if q in cells:
                    my = int(round((ys[r] + ys[r + dr]) / 2))
                    mx = int(round((xs[c] + xs[c + dc]) / 2))
                    thr = thr_o if (dr == 0 or dc == 0) else thr_d
                    if (lab[my - ew:my + ew + 1, mx - ew:mx + ew + 1] == l).sum() >= thr:
                        E.add(((r, c), q))
        adj = defaultdict(list)
        for a, b in E:
            adj[a].append(b)
            adj[b].append(a)
        # 像素按最近格归属（用于拆分后按子路径取各自像素）
        rr_n = np.clip(np.round((py - float(ys[0])) / dyg).astype(int), 0, ny_g - 1)
        cc_n = np.clip(np.round((px - float(xs[0])) / dxg).astype(int), 0, nx_g - 1)
        # 按 cell 图连通分量拆分：同色箭头像素粘连时一个大 label 会包含多条独立路径
        seen_all = set()
        for start in sorted(cells):
            if start in seen_all:
                continue
            comp = []
            st = [start]
            seen_all.add(start)
            while st:
                u = st.pop()
                comp.append(u)
                for v in adj[u]:
                    if v not in seen_all:
                        seen_all.add(v)
                        st.append(v)
            sub = set(comp)

            def _edges_of(subcells, allow_diag):
                dirs = ((1, 0), (0, 1), (1, 1), (1, -1)) if allow_diag else ((1, 0), (0, 1))
                out = set()
                for (r, c) in subcells:
                    for dr, dc in dirs:
                        q = (r + dr, c + dc)
                        if q in subcells:
                            my = int(round((ys[r] + ys[r + dr]) / 2))
                            mx = int(round((xs[c] + xs[c + dc]) / 2))
                            thr = thr_o if (dr == 0 or dc == 0) else thr_d
                            if (lab[my - ew:my + ew + 1, mx - ew:mx + ew + 1] == l).sum() >= thr:
                                out.add(((r, c), q))
                return out

            def _validate(subcells, E2):
                adj2 = defaultdict(list)
                for (a2, b2) in E2:
                    adj2[a2].append(b2)
                    adj2[b2].append(a2)
                ends2 = [p for p in subcells if len(adj2[p]) == 1]
                ok2 = (len(ends2) == 2 and all(len(adj2[p]) == 2 for p in subcells if p not in ends2)
                       and len(E2) == len(subcells) - 1)
                if ok2:
                    seen2 = {ends2[0]}
                    st2 = [ends2[0]]
                    while st2:
                        u2 = st2.pop()
                        for v2 in adj2[u2]:
                            if v2 not in seen2:
                                seen2.add(v2)
                                st2.append(v2)
                    ok2 = len(seen2) == len(subcells)
                return ok2, adj2, ends2

            # 统一验证：先正交边 → 剪弱格（遮挡残留/抗锯齿弱格）→ 退回带斜边（569 真 45° 斜箭头）
            def _validate_any(subcells):
                Esubx = _edges_of(subcells, allow_diag=False)
                okx, adjx, endsx = _validate(subcells, Esubx)
                if okx:
                    return True, adjx, endsx, subcells
                if len(subcells) >= 4:
                    fg_cnt = {}
                    for (r, c) in subcells:
                        yc0 = int(round(ys[r]))
                        xc0 = int(round(xs[c]))
                        w = lab[yc0 - 1:yc0 + 2, xc0 - 1:xc0 + 2].ravel()
                        fg_cnt[(r, c)] = int((w > 0).sum())
                    orderfg = sorted(subcells, key=lambda p: (fg_cnt[p], p))
                    maxk = min(10, max(1, len(subcells) // 8))
                    for k in range(1, maxk + 1):
                        pr = set(orderfg[k:])
                        if len(pr) < 3:
                            break
                        E3 = _edges_of(pr, allow_diag=False)
                        ok3, adj3, ends3 = _validate(pr, E3)
                        if ok3:
                            return True, adj3, ends3, pr
                E4 = _edges_of(subcells, allow_diag=True)
                ok4, adj4, ends4 = _validate(subcells, E4)
                if ok4:
                    return True, adj4, ends4, subcells
                return False, None, None, subcells

            def _color_groups(subcells):
                """同一连通域按「4 邻接 + 每格颜色相近」拆成颜色子组（多条箭头/异物贴在一起时）。"""
                if im_i is None or len(subcells) < 4:
                    return []
                ccol = {}
                for (r, c) in subcells:
                    yc0 = int(round(ys[r])); xc0 = int(round(xs[c]))
                    win = (slice(yc0 - 2, yc0 + 3), slice(xc0 - 2, xc0 + 3))
                    msk = (lab[win] == l)
                    pxs = im_i[win][msk]
                    ccol[(r, c)] = pxs.mean(axis=0) if len(pxs) else im_i[yc0, xc0].astype(float)
                gseen = set()
                gs = []
                for st0 in sorted(subcells):
                    if st0 in gseen:
                        continue
                    g = [st0]; gseen.add(st0); stack = [st0]
                    while stack:
                        u = stack.pop()
                        for ddr, ddc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            q = (u[0] + ddr, u[1] + ddc)
                            if q in subcells and q not in gseen:
                                if float(np.abs(ccol[u] - ccol[q]).sum()) < 40.0:
                                    gseen.add(q); g.append(q); stack.append(q)
                    gs.append(set(g))
                return gs

            def _head_tiebreak(subcells, adjS2, ends2, cx, cy):
                """头尾难分（如箭尖被异物压住）时：看两端「前方一格」中心像素是否被异色异物占据。"""
                if im_i is not None and bg is not None:
                    blk = []
                    for p in ends2:
                        nb2 = adjS2[p][0]
                        own = im_i[int(round(ys[nb2[0]])), int(round(xs[nb2[1]]))]
                        fr = (p[0] + p[0] - nb2[0], p[1] + p[1] - nb2[1])
                        if not (0 <= fr[0] < ny_g and 0 <= fr[1] < nx_g):
                            continue
                        pf = im_i[int(round(ys[fr[0]])), int(round(xs[fr[1]]))]
                        d_bg = float(np.abs(pf - np.asarray(bg)).sum())
                        d_own = float(np.abs(pf - own).sum())
                        fmax = float(pf.max())
                        fsat = (fmax - float(pf.min())) / fmax if fmax > 0 else 0.0
                        # 只有「中性色异物」（子弹/引信/描边等，非彩色箭头、非背景）才算被压住；
                        # 尾端前方恰好是别的彩色箭头格时不算（否则密铺关卡里会把方向判反）
                        if d_bg > 45.0 and d_own > 45.0 and fsat < 0.15:
                            blk.append(p)
                    if len(blk) == 1:
                        return blk[0]
                return min(ends2, key=lambda p: (xs[p[1]] - cx) ** 2 + (ys[p[0]] - cy) ** 2)

            def _finish_arrow(subcells, adjS2, ends2):
                nonlocal next_id
                comp = sorted(subcells)
                sel = np.array([(int(a), int(b)) in subcells for a, b in zip(rr_n, cc_n)], bool)
                sy, sx = py[sel], px[sel]
                if len(sy) < 6:
                    emit_blocker(l, comp, len(sy), "tiny")
                    return
                if im_i is not None:
                    # 中性灰/白/黑 = 特殊物体（576 鲨鱼子弹的引信/弹体），不是可点的彩色箭头
                    pxm = im_i[sy, sx].mean(axis=0)
                    mxv = float(pxm.max())
                    if mxv > 0 and (mxv - float(pxm.min())) / mxv < 0.12:
                        emit_blocker(l, comp, len(sy), "neutral")
                        return
                # 箭头判定：距离变换 + 最大厚簇 → 最近端点
                y0, y1 = max(0, int(sy.min()) - 2), min(H, int(sy.max()) + 3)
                x0, x1 = max(0, int(sx.min()) - 2), min(W, int(sx.max()) + 3)
                ms = np.zeros((y1 - y0, x1 - x0), bool)
                ms[sy - y0, sx - x0] = True
                dist = _dist_transform(ms)
                mx = int(dist[ms].max())
                thick = (dist >= max(min_thick, mx - 1)) & ms
                cl = _largest_cluster(thick, 2)
                if cl:
                    cy = float(np.mean([p[0] for p in cl])) + y0
                    cx = float(np.mean([p[1] for p in cl])) + x0
                else:
                    cy = cx = None
                if cx is None:
                    emit_blocker(l, comp, len(sy), "nothick")
                    return
                if dense:
                    # 密棋盘：端点附近半径像素数（箭头三角头比线尾粗得多）判定箭头端
                    rad = min(dxg, dyg) * 0.7
                    rad2 = rad * rad
                    def _end_cnt(p):
                        ex, ey = float(xs[p[1]]), float(ys[p[0]])
                        return int(((sx - ex) ** 2 + (sy - ey) ** 2 <= rad2).sum())
                    ec = [(p, _end_cnt(p)) for p in ends2]
                    ec.sort(key=lambda t: -t[1])
                    if ec[0][1] > ec[1][1]:
                        head = ec[0][0]
                    else:
                        head = _head_tiebreak(subcells, adjS2, ends2, cx, cy)
                else:
                    # 端点局部厚度：箭头一端（三角头）比线身粗；比较两个端点附近的最大距离变换值
                    def _end_thick(p):
                        ex, ey = float(xs[p[1]]), float(ys[p[0]])
                        rad = max(3.0, dxg * 1.2)
                        xlo = max(0, int(ex - rad) - x0); xhi = min(ms.shape[1], int(ex + rad) + 1 - x0)
                        ylo = max(0, int(ey - rad) - y0); yhi = min(ms.shape[0], int(ey + rad) + 1 - y0)
                        if xhi <= xlo or yhi <= ylo:
                            return 0
                        reg = dist[ylo:yhi, xlo:xhi][ms[ylo:yhi, xlo:xhi]]
                        return int(reg.max()) if reg.size else 0
                    et = [(p, _end_thick(p)) for p in ends2]
                    et.sort(key=lambda t: -t[1])
                    if et[0][1] > et[1][1]:
                        head = et[0][0]
                    else:
                        head = _head_tiebreak(subcells, adjS2, ends2, cx, cy)
                d2h = ((xs[head[1]] - cx) ** 2 + (ys[head[0]] - cy) ** 2) ** 0.5
                nb = adjS2[head][0]
                dr, dc = head[0] - nb[0], head[1] - nb[1]
                next_id += 1
                arrows.append(dict(
                    id=int(next_id), lab=int(l),
                    cells=sorted([[int(a), int(b)] for a, b in subcells]),
                    head=[int(head[0]), int(head[1])], dir=[int(dr), int(dc)],
                    npix=int(len(sy)), ncell=len(subcells), maxdist=mx,
                    thick_to_head=round(float(d2h), 1),
                ))

            ok, adjS, ends, sub_used = _validate_any(sub)
            if ok:
                _finish_arrow(sub_used, adjS, ends)
                continue
            # 颜色拆分补救：同连通域里贴了多条箭头/异物（如 576 子弹压住蛇）
            groups = _color_groups(sub)
            if len(groups) > 1:
                for g in groups:
                    okg, adjg, endsg, g_used = _validate_any(g)
                    if okg:
                        _finish_arrow(g_used, adjg, endsg)
                    else:
                        emit_blocker(l, sorted(g), len(py), "path")
                continue
            emit_blocker(l, sorted(sub), len(py), "path")
    return arrows, blockers


# ---------------------------------------------------------------- simulate

def ray_cells(arrow, R, C, portals=None):
    """箭尖射出方向经过的格子（不含头格自身）。

    若对象自带预计算的 "ray" 字段（巨型箭头等特殊对象），直接返回该列表。
    """
    if arrow.get("ray") is not None:
        return arrow["ray"]
    r, c = arrow["head"]
    dr, dc = arrow["dir"]
    r += dr
    c += dc
    out = []
    jumps = 0
    while 0 <= r < R and 0 <= c < C:
        if portals and (r, c) in portals:
            r, c = portals[(r, c)]
            jumps += 1
            if jumps > 4:
                break
            r += dr
            c += dc
            continue
        out.append((r, c))
        r += dr
        c += dc
    return out


def simulate(arrows, R, C, blocker_cells=None, portals=None):
    """贪心外圈剥离：返回 (rounds, stuck_ids)。rounds = 每轮可同时安全飞出的箭头 id 列表。

    blocker_cells: 额外障碍格（未通过校验的分量 / 移动特效星星等），射线经过也算被挡。
    portals: 传送门映射 {cell: other_cell}。
    """
    rem = {a["id"]: a for a in arrows}
    owner = {}
    for a in arrows:
        for r, c in a["cells"]:
            owner[(r, c)] = a["id"]
    if blocker_cells:
        for p in blocker_cells:
            owner[tuple(p)] = -1  # 永不消除的障碍
    rounds = []
    while rem:
        safe = []
        for a in rem.values():
            ok = True
            for p in ray_cells(a, R, C, portals):
                if p in owner and owner[p] != a["id"]:
                    ok = False
                    break
            if ok:
                safe.append(a)
        if not safe:
            return rounds, sorted(rem)
        rounds.append([a["id"] for a in safe])
        for a in safe:
            del rem[a["id"]]
            for p in a["cells"]:
                if owner.get(tuple(p)) == a["id"]:
                    owner.pop(tuple(p), None)
    return rounds, []


def peel_order(arrows, R, C, prefer_nondiag=True, portals=None, special_ids=None, blocker_cells=None,
               red_ids=None, priority_ids=None):
    """动态贪心剥离顺序：每步在当前剩余占用表上重新算安全集。

    优先级（越小越先点）：-1=priority_ids（走廊/关键目标，优先）；0=普通箭头；1=斜向箭头；
    2=彩色/特殊箭头（special_ids）；3=巨型箭头；4=红箭头（red_ids，撞墙后的失败标记，最后才考虑）。
    只有当前没有更高优先级的安全箭头时才会点到低优先级；每步所选在当前占用下都安全。
    返回 (order_ids, stuck_ids)。
    """
    rem = {a["id"]: a for a in arrows}
    owner = {}
    for a in arrows:
        for r, c in a["cells"]:
            owner[(r, c)] = a["id"]
    if blocker_cells:
        for p0 in blocker_cells:
            owner[tuple(p0)] = -1
    special_ids = set(special_ids or [])
    red_ids = set(red_ids or [])
    priority_ids = set(priority_ids or [])
    order = []
    while rem:
        safe = []
        for a in rem.values():
            ok = True
            for p in ray_cells(a, R, C, portals):
                if p in owner and owner[p] != a["id"]:
                    ok = False
                    break
            if ok:
                safe.append(a)
        if not safe:
            return order, sorted(rem)

        def _tier(aa):
            if aa["id"] in red_ids or aa.get("red"):
                return 4
            if aa["id"] in priority_ids:
                return -1
            if aa.get("giant"):
                return 3
            if aa["id"] in special_ids:
                return 2
            if prefer_nondiag and aa["dir"][0] != 0 and aa["dir"][1] != 0:
                return 1
            return 0

        m = min(_tier(aa) for aa in safe)
        pick = [aa for aa in safe if _tier(aa) == m]
        for a in pick:
            order.append(a["id"])
            del rem[a["id"]]
            for p in a["cells"]:
                if owner.get(tuple(p)) == a["id"]:
                    owner.pop(tuple(p), None)
    return order, []


# ---------------------------------------------------------------- pipeline

def strip_dot_lattice(mask, lab, im):
    """移除空棋盘格上的装饰点阵 / 灰色残影小点（极小、低饱和、中等亮度）。

    实测：清掉箭头后游戏会在空格中心画点阵（576：npix 13~21、sat≈0.21、bright≈127），
    572 巨型箭头残影（npix 16~21、sat≈0.19、bright≈141）也是同一类。
    这些点会让 fit_grid 出现半周期别名（576 实测 dx 11.47→6.86）并产生大量 1 格假 blocker，
    所以在网格拟合与箭头提取之前就把它们从 mask/lab 里抹掉。
    返回 (mask, lab, n_removed)。
    """
    ids = [int(v) for v in np.unique(lab) if v]
    if not ids:
        return mask, lab, 0
    H, W = lab.shape
    flat = lab.ravel()
    order = np.argsort(flat, kind="stable")
    sorted_lab = flat[order]
    dot_ids = []
    for l in ids:
        lo = int(np.searchsorted(sorted_lab, l, side="left"))
        hi = int(np.searchsorted(sorted_lab, l, side="right"))
        if hi - lo > 32:          # 真箭头最小也远大于此（9.27px 密盘 2 格≈90px）
            continue
        if hi - lo <= 12:
            # 极小装饰点（如 582 外圈虚线框的橙色点 npix≈4、sat≈0.6）→ 直接抹掉；真箭头实测最小 npix=32
            dot_ids.append(l)
            continue
        idx = order[lo:hi]
        yy, xx = idx // W, idx % W
        px = im[yy, xx].astype(float)
        mx = px.max(axis=1)
        mn = px.min(axis=1)
        sat = float(((mx - mn) / np.maximum(mx, 1)).mean())
        br = float(mx.mean())
        if sat < 0.28 and 100 <= br <= 165:
            dot_ids.append(l)
    if not dot_ids:
        return mask, lab, 0
    sel = np.isin(lab, np.array(dot_ids, dtype=lab.dtype))
    lab = np.where(sel, 0, lab).astype(np.int32)
    mask = mask & ~sel
    return mask, lab, len(dot_ids)


def analyze_image(im, fixed_grid=None):
    """端到端：截图 ndarray -> 全部识别结果与模拟结果。

    fixed_grid=(xs, ys): 跳过 fit_grid，直接用给定网格（稀疏残局 / 拟合退化保护用）。
    """
    # 关键：统一转 int，避免 uint8 相减回绕（capture_printwindow 返回 uint8，
    # bg 众数同为 uint8 时 im-bg 会 wrap，导致掩膜错误、分析结果与存盘复现不一致）
    im = np.asarray(im)[..., :3].astype(int)
    mask_raw, bg = foreground_mask(im)
    mask, (bx0, bx1, by0, by1) = clean_board_mask(mask_raw)
    # 去掉紧贴棋盘带顶部的浮动小横幅（如「40连击」金色横幅）：块起点贴近带顶、高度 ≤60px、与下一块隔开 ≥10 行
    _rh = mask.any(axis=1)
    _blocks = []
    _i = 0
    while _i < len(_rh):
        if _rh[_i]:
            _j = _i
            while _j < len(_rh) and _rh[_j]:
                _j += 1
            _blocks.append((_i, _j))
            _i = _j
        else:
            _i += 1
    if _blocks:
        _b0, _b1 = _blocks[0]
        if _b0 <= by0 + 10 and (_b1 - _b0) <= 60 and len(_blocks) > 1 and (_blocks[1][0] - _b1) >= 10:
            mask[_b0:_b1] = False
        if len(_blocks) > 1:
            _lb0, _lb1 = _blocks[-1]
            if _lb1 >= by1 - 10 and (_lb1 - _lb0) <= 60 and (_lb0 - _blocks[-2][1]) >= 10:
                mask[_lb0:_lb1] = False
    lab = label_components(mask)
    mask, lab, n_dots = strip_dot_lattice(mask, lab, im)
    if fixed_grid is not None:
        xs_f, ys_f = np.asarray(fixed_grid[0], float), np.asarray(fixed_grid[1], float)
        grid = dict(xs=xs_f, ys=ys_f, dx=float(xs_f[1] - xs_f[0]), dy=float(ys_f[1] - ys_f[0]),
                    x0=float(xs_f[0]), y0=float(ys_f[0]), stats={})
    else:
        grid = fit_grid(mask, x_region=(bx0 + 4, bx1 - 4), y_region=(by0, by1 + 1))
    spacing = min(float(grid["dx"]), float(grid["dy"]))
    dense = spacing < 12.5
    if dense:
        # 密棋盘（9~12px）：3x3 采样只要窗口里有 >=2 个前景像素就归属多数前景 label，
        # 否则连角点都会被漏采样导致箭头碎片化/假 blockers（575 实测）。
        cell_lab = {}
        cells_by = defaultdict(set)
        for rr in range(len(grid["ys"])):
            ya = int(round(grid["ys"][rr]))
            for cc in range(len(grid["xs"])):
                xa = int(round(grid["xs"][cc]))
                blk = lab[max(0, ya - 1):ya + 2, max(0, xa - 1):xa + 2].ravel()
                nz = blk[blk > 0]
                if len(nz) >= 2:
                    lbl = int(Counter(nz.tolist()).most_common(1)[0][0])
                    cell_lab[(rr, cc)] = lbl
                    cells_by[lbl].add((rr, cc))
    else:
        cell_lab, cells_by = assign_cells(lab, grid["xs"], grid["ys"])
    arrows, blockers = extract_arrows(lab, grid["xs"], grid["ys"], cell_lab, cells_by,
                                      spacing=spacing, im=im, bg=bg)
    xs_g, ys_g = grid["xs"], grid["ys"]
    im_np = np.asarray(im)[..., :3]

    # ---- 传送门检测：1 格 blocker 且格心窗口里蓝色+白色占比达标（蓝色挂锁图标）
    portal_cells = []
    for b in blockers:
        if len(b["cells"]) == 1:
            rr, cc = b["cells"][0]
            x, y = int(round(xs_g[cc])), int(round(ys_g[rr]))
            reg = im_np[max(0, y - 7):y + 8, max(0, x - 7):x + 8].reshape(-1, 3).astype(int)
            if len(reg):
                blue = float(((reg[:, 2] > 150) & ((reg[:, 2] - reg[:, 0]) > 60)).mean())
                white = float((reg.min(axis=1) > 180).mean())
                if blue > 0.35 and white > 0.008:
                    portal_cells.append((int(rr), int(cc)))
    portals = {}
    if len(portal_cells) == 2:
        a0, b0 = portal_cells
        portals[a0] = b0
        portals[b0] = a0
    portal_set = set(portal_cells)
    from collections import Counter as _Counter
    lab_cell_cnt = _Counter(cell_lab.values())
    blocker_cells = set()
    for b in blockers:
        if any(tuple(p) in portal_set for p in b["cells"]):
            continue  # 传送门格本身不是障碍
        if len(b["cells"]) <= 2 and lab_cell_cnt.get(b.get("lab", b["id"]), 0) == len(b["cells"]):
            # 灰色残影（如巨型箭头飞走后的轮廓）不算障碍：低饱和度 + 中亮度
            # 仅当该 blocker 独占自己的 lab（孤立小块）时才做残影过滤；
            # 颜色拆分出来的 blocker 与其它物体共享同一 lab（如 576 子弹描边格），不能按残影滤掉
            px_parts = []
            for (rrb, ccb) in b["cells"]:
                xxb0 = int(round(xs_g[ccb])); yyb0 = int(round(ys_g[rrb]))
                px_parts.append(im_np[max(0, yyb0 - 2):yyb0 + 3, max(0, xxb0 - 2):xxb0 + 3].reshape(-1, 3).astype(float))
            if not px_parts:
                continue
            pxb = np.concatenate(px_parts, axis=0)
            mxb = pxb.max(axis=1)
            mnb = pxb.min(axis=1)
            satb = float(((mxb - mnb) / np.maximum(mxb, 1)).mean())
            brightb = float(mxb.mean())
            # 残影是低饱和灰块（实测 sat≈0.19）；57 阻碍方块图标 sat≈0.297，不能被误杀
            if satb < 0.25 and 90 <= brightb <= 200:
                continue
        for p in b["cells"]:
            blocker_cells.add(tuple(p))

    # ---- 彩色/渐变箭头检测：箭头内部像素色相标准差（渐变箭头出现明显尖峰）
    special_ids = []
    bg_arr = np.asarray(bg)
    im_f = im_np.astype(float)
    for a in arrows:
        msk = (lab == a.get("lab", a["id"]))
        yy, xx = np.where(msk)
        if len(yy) == 0:
            continue
        px = im_f[yy, xx]
        d = np.abs(px - bg_arr).sum(axis=1)
        core = px[d > 230]
        if len(core) < 15:
            core = px
        Rc, Gc, Bc = core[:, 0], core[:, 1], core[:, 2]
        hue = np.degrees(np.arctan2(np.sqrt(3) * (Gc - Bc), 2 * Rc - Gc - Bc)) % 360
        ang = np.radians(hue)
        rbar = np.hypot(np.cos(ang).mean(), np.sin(ang).mean())
        hstd = float(np.degrees(np.sqrt(max(0.0, -2 * np.log(max(rbar, 1e-6))))))
        mx = core.max(axis=1)
        mn = core.min(axis=1)
        sat = float(((mx - mn) / np.maximum(mx, 1)).mean())
        if hstd > 18 and sat > 0.55:  # 彩色渐变箭头：色相跨度大且饱和度高
            special_ids.append(int(a["id"]))

    # ---- 红色箭头（撞墙失败标记）检测：核心像素里高饱和红占比高（实测红箭头 ≈ (220,51,35)）
    red_ids = []
    for a in arrows:
        msk = (lab == a.get("lab", a["id"]))
        yy, xx = np.where(msk)
        if len(yy) == 0:
            continue
        px = im_f[yy, xx]
        d = np.abs(px - bg_arr).sum(axis=1)
        core = px[d > 230]
        if len(core) < 15:
            core = px
        rfrac = float(((core[:, 0] > 180) & (core[:, 1] < 110) & (core[:, 2] < 110)
                       & ((core[:, 0] - core[:, 1]) > 100)).mean())
        if rfrac > 0.3:
            a["red"] = True
            red_ids.append(int(a["id"]))

    # ---- 巨型箭头检测（多格宽异物）：blocker 里 ncell>=8 的细长块
    giants = detect_giants(lab, blockers, xs_g, ys_g, len(ys_g), len(xs_g))
    objects = list(arrows) + list(giants)
    rounds, stuck = simulate(objects, len(ys_g), len(xs_g), blocker_cells, portals)
    return dict(bg=bg, mask=mask, lab=lab, grid=grid, arrows=arrows,
                blockers=blockers, rounds=rounds, stuck=stuck,
                cells_labeled=len(cell_lab), portals=[list(p) for p in portal_cells],
                special_ids=special_ids, red_ids=red_ids, giants=giants,
                blocker_cells=sorted([[int(a), int(c)] for a, c in blocker_cells]))


def quick_grid(im):
    """快速拟合网格（只用于逐击检测画面整体偏移/缩放）：返回与 fit_grid 兼容的 dict。

    只做 mask + 线段候选 + 等差拟合（~0.15s），不解析箭头分量。
    """
    im = np.asarray(im)[..., :3].astype(int)
    mask_raw, bg = foreground_mask(im)
    mask, (bx0, bx1, by0, by1) = clean_board_mask(mask_raw)
    g = fit_grid(mask, x_region=(bx0 + 4, bx1 - 4), y_region=(by0, by1 + 1))
    sx, sy = g["stats"]["x"], g["stats"]["y"]
    return dict(dx=float(g["dx"]), dy=float(g["dy"]),
                xs=np.array([float(g["xs"][0])]), ys=np.array([float(g["ys"][0])]),
                n_match_x=int(sx["n_match"]), n_match_y=int(sy["n_match"]),
                rms_x=float(sx["rms"]), rms_y=float(sy["rms"]))


def grid_ok(g, base, dtol=0.5, ptol=1.5):
    """比较网格是否一致（按相位 mod 间距，允许整数格平移）。base 需含 dx/dy/x0/y0。"""
    if abs(float(g["dx"]) - base["dx"]) >= dtol or abs(float(g["dy"]) - base["dy"]) >= dtol:
        return False
    rx = (float(g["xs"][0]) - base["x0"]) / base["dx"]
    ry = (float(g["ys"][0]) - base["y0"]) / base["dy"]
    return abs(rx - round(rx)) * base["dx"] < ptol and abs(ry - round(ry)) * base["dy"] < ptol


def count_hearts(im):
    """统计顶部红心数量（3 心=3）。区域取顶部中间 (7%~13% 高, 36%~64% 宽)。"""
    H, W, _ = im.shape
    reg = im[int(H * 0.07):int(H * 0.13), int(W * 0.36):int(W * 0.64)].astype(int)
    r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
    red = (r > 150) & (g < 140) & (b < 140) & (r - g > 60) & (r - b > 60)
    colsum = red.sum(axis=0)
    segs = []
    cur = None
    for i, v in enumerate(colsum):
        if v >= 3:
            if cur is None:
                cur = [i, i, int(v)]
            else:
                cur[1] = i
                cur[2] += int(v)
        else:
            if cur is not None:
                segs.append(cur)
                cur = None
    if cur is not None:
        segs.append(cur)
    return sum(1 for s in segs if s[1] - s[0] >= 8 and s[2] >= 60)


def detect_giants(lab, blockers, xs, ys, R, C):
    """从 blockers 中识别巨型箭头（多格宽异物）。

    返回 giant 对象列表（可直接混入 arrows 交给 simulate/peel_order）：
      dict(id=负整数, blocker_id, giant=True, cells=[[r,c]...], dir=[dr,dc],
           head=[r,c]（点击格=身体中心）, ray=[...走廊格...], corridor_cols=[...])
    方向判定：细长块的两端中，端部宽度更窄（更尖）的那端是箭头方向。
    """
    giants = []
    dy = (ys[1] - ys[0]) if len(ys) > 1 else 1
    dx = (xs[1] - xs[0]) if len(xs) > 1 else 1
    for b in blockers:
        if b["ncell"] < 8:
            continue
        m = (lab == b.get("lab", b["id"]))
        yy, xx = np.where(m)
        if len(yy) == 0:
            continue
        h = int(yy.max() - yy.min() + 1)
        w = int(xx.max() - xx.min() + 1)
        if h >= w:
            # 竖向：比较顶端/底端在 ~1.5 格处的宽度
            k = max(3, int(min(0.2 * h, 1.5 * dy)))
            rw = m.sum(axis=1)
            top_w = float(rw[yy.min() + 1:yy.min() + 1 + k].mean())
            bot_w = float(rw[yy.max() - k + 1:yy.max()].mean())
            dr = -1 if top_w < bot_w else 1
            dc = 0
        else:
            k = max(3, int(min(0.2 * w, 1.5 * dx)))
            cw = m.sum(axis=0)
            left_w = float(cw[xx.min() + 1:xx.min() + 1 + k].mean())
            right_w = float(cw[xx.max() - k + 1:xx.max()].mean())
            dc = -1 if left_w < right_w else 1
            dr = 0
        cells = [tuple(p) for p in b["cells"]]
        rows = [p[0] for p in cells]
        cols = [p[1] for p in cells]
        # 走廊：垂直于方向的整排（列/行）各外扩 1 格，从箭头头端到棋盘边缘
        if dr != 0:
            c_lo = max(0, min(cols) - 1)
            c_hi = min(C - 1, max(cols) + 1)
            if dr == -1:
                ray = [(rr, cc) for rr in range(0, min(rows)) for cc in range(c_lo, c_hi + 1)]
            else:
                ray = [(rr, cc) for rr in range(max(rows) + 1, R) for cc in range(c_lo, c_hi + 1)]
            corridor_cols = list(range(c_lo, c_hi + 1))
        else:
            r_lo = max(0, min(rows) - 1)
            r_hi = min(R - 1, max(rows) + 1)
            if dc == -1:
                ray = [(rr, cc) for cc in range(0, min(cols)) for rr in range(r_lo, r_hi + 1)]
            else:
                ray = [(rr, cc) for cc in range(max(cols) + 1, C) for rr in range(r_lo, r_hi + 1)]
            corridor_cols = list(range(r_lo, r_hi + 1))
        # 点击格 = 身体中心格
        head = [int(round(sum(rows) / len(rows))), int(round(sum(cols) / len(cols)))]
        giants.append(dict(
            id=-(len(giants) + 1), blocker_id=int(b["id"]), giant=True,
            cells=sorted([[int(a), int(c)] for a, c in cells]),
            dir=[int(dr), int(dc)], head=head, ray=sorted(set(ray)),
            corridor_cols=corridor_cols, ncell=int(b["ncell"]),
        ))
    return giants


def looks_like_victory(im):
    """胜利弹窗检测：中上部浅蓝紫横幅（胜利！）。返回 bool。"""
    H, W, _ = im.shape
    reg = im[int(H * 0.225):int(H * 0.3), int(W * 0.3):int(W * 0.7)].astype(int)
    r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
    blue = (b > 190) & (r > 110) & (r < 200) & (g > 130) & (g < 215) & ((b - r) > 50)
    return float(blue.mean()) > 0.5


# ---------------------------------------------------------------- annotate

def annotate(im, xs, ys, arrows, out_path, blockers=None, by_id=None):
    img = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    by_id = by_id or {a["id"]: a for a in arrows}
    for a in arrows:
        r, c = a["head"]
        x, y = xs[c], ys[r]
        dr, dc = a["dir"]
        col = (255, 40, 40)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=col, width=1)
        d.line([(x, y), (x + dc * 9, y + dr * 9)], fill=col, width=1)
        d.text((x - 4, y - 16), str(a["id"]), fill=(255, 255, 255))
    if blockers:
        for b in blockers:
            for r, c in b["cells"]:
                x, y = xs[c], ys[r]
                d.rectangle([x - 4, y - 4, x + 4, y + 4], outline=(255, 255, 0))
    img.save(out_path)
