"""Win32 窗口定位、坐标换算与点击通道（SendInput / PostMessage）。

所有坐标约定：
- 截图坐标 (sx, sy)：612x1151 窗口截图里的像素坐标，左上角 (0,0)。
- 屏幕物理坐标：截图对应窗口的 DWM 扩展边框左上角为原点（612x1151 1:1 对齐）。
- 客户区坐标：sx - 2, sy（本窗口实测：客户区从截图 x=2 开始，y 对齐）。
"""
import ctypes
import time
from ctypes import wintypes as wt

user32 = ctypes.windll.user32
dwmapi = ctypes.windll.dwmapi

# 让本进程使用物理像素坐标（2560x1600），避免 150% 缩放的虚拟化
try:
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    pass

WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
MK_LBUTTON = 0x0001

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

TITLE_KEY = "一箭又一箭"
WINDOW_CLASS = "Chrome_WidgetWin_0"


class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


def _enum_windows():
    out = []
    CB = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def cb(hwnd, lp):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n:
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if TITLE_KEY in buf.value:
                cls = ctypes.create_unicode_buffer(128)
                user32.GetClassNameW(hwnd, cls, 128)
                pid = wt.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                out.append(dict(hwnd=int(hwnd), title=buf.value, cls=cls.value, pid=int(pid.value)))
        return True

    user32.EnumWindows(CB(cb), 0)
    return out


def find_game_window():
    """找到游戏窗口，返回几何信息；找不到返回 None。"""
    cands = [w for w in _enum_windows()
             if w["cls"] == WINDOW_CLASS and " - " not in w["title"]]
    if not cands:
        return None
    # 优先 pid 与 WeChatAppEx 进程一致的; 否则取第一个
    w = cands[0]
    hwnd = w["hwnd"]
    frame = RECT()
    dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame))  # DWMWA_EXTENDED_FRAME_BOUNDS
    cr = RECT()
    user32.GetClientRect(hwnd, ctypes.byref(cr))
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return dict(
        hwnd=hwnd, pid=w["pid"], title=w["title"],
        frame=(frame.left, frame.top, frame.right - frame.left, frame.bottom - frame.top),
        client_origin=(pt.x, pt.y),
        client_size=(cr.right - cr.left, cr.bottom - cr.top),
        foreground=user32.GetForegroundWindow() == hwnd,
    )


def img_to_client(info, sx, sy):
    fl, ft = info["frame"][0], info["frame"][1]
    cx, cy = info["client_origin"]
    return int(round(fl + sx - cx)), int(round(ft + sy - cy))


def img_to_screen(info, sx, sy):
    fl, ft = info["frame"][0], info["frame"][1]
    return int(round(fl + sx)), int(round(ft + sy))


def _lparam(x, y):
    return (int(y) << 16) | (int(x) & 0xFFFF)


def click_post(info, sx, sy, target="top", hold=0.02):
    """PostMessage 后台点击（不移动鼠标、不需要窗口置前）。"""
    hwnd = info["hwnd"]
    if target == "child":
        # Chrome_RenderWidgetHostHWND 子窗口，原点与客户区一致
        found = []

        def cb(h, lp):
            cls = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(h, cls, 128)
            if cls.value == "Chrome_RenderWidgetHostHWND":
                found.append(h)
            return True

        CB = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        user32.EnumChildWindows(hwnd, CB(cb), 0)
        if found:
            hwnd = found[0]
    cx, cy = img_to_client(info, sx, sy)
    lp = _lparam(cx, cy)
    user32.PostMessageW(hwnd, WM_MOUSEMOVE, 0, lp)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lp)
    time.sleep(hold)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lp)


def click_sendinput(info, sx, sy, hold=0.02):
    """物理鼠标点击（需要窗口在屏幕上可见、不被遮挡）。"""
    x, y = img_to_screen(info, sx, sy)
    user32.SetCursorPos(x, y)
    time.sleep(0.01)
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(hold)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def bring_to_front(info):
    hwnd = info["hwnd"]
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)
    fg = user32.GetForegroundWindow()
    cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg, None)
    tgt_tid = user32.GetWindowThreadProcessId(hwnd, None)
    user32.AttachThreadInput(cur_tid, fg_tid, True)
    user32.AttachThreadInput(cur_tid, tgt_tid, True)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    user32.AttachThreadInput(cur_tid, fg_tid, False)
    user32.AttachThreadInput(cur_tid, tgt_tid, False)
    time.sleep(0.2)
    return user32.GetForegroundWindow() == hwnd


def capture_printwindow(info, pw_shift_x=9):
    """后台抓窗口（不依赖置前/不被遮挡影响）：PrintWindow + 对齐偏移。

    实测：PW 抓图内容相对 CUA 截图整体右移 9px（pw[y, x+9] ≈ ref[y, x]），
    返回对齐到 CUA 截图坐标系的 (H, W, 3) uint8 ndarray。
    """
    import numpy as np
    hwnd = info["hwnd"]
    fl, ft, fw, fh = info["frame"]
    # 抓图需要窗口矩形的完整宽度（含左侧 9px 透明边），否则右侧内容会被裁掉
    rect = RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    ww, wh = rect.right - rect.left, rect.bottom - rect.top
    hdc = user32.GetWindowDC(hwnd)
    mdc = ctypes.windll.gdi32.CreateCompatibleDC(hdc)
    bmp = ctypes.windll.gdi32.CreateCompatibleBitmap(hdc, ww, wh)
    ctypes.windll.gdi32.SelectObject(mdc, bmp)
    ok = user32.PrintWindow(hwnd, mdc, 2)  # PW_RENDERFULLCONTENT

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                    ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                    ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]

    bi = BITMAPINFOHEADER()
    bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bi.biWidth = ww
    bi.biHeight = -wh
    bi.biPlanes = 1
    bi.biBitCount = 32
    bi.biCompression = 0
    buf = ctypes.create_string_buffer(ww * wh * 4)
    ctypes.windll.gdi32.GetDIBits(mdc, bmp, 0, wh, buf, ctypes.byref(bi), 0)
    arr = np.frombuffer(buf, np.uint8).reshape(wh, ww, 4)[:, :, :3][:, :, ::-1].copy()
    ctypes.windll.gdi32.DeleteObject(bmp)
    ctypes.windll.gdi32.DeleteDC(mdc)
    user32.ReleaseDC(hwnd, hdc)
    # 对齐：窗口矩形(ww) - 9px 左边框 → 取 [shift : shift+fw]
    x0 = pw_shift_x
    out = arr[:, x0:x0 + fw]
    if out.shape[1] < fw:
        pad = np.zeros((out.shape[0], fw - out.shape[1], 3), np.uint8)
        out = np.concatenate([out, pad], axis=1)
    return out[:fh, :fw], ok


if __name__ == "__main__":
    info = find_game_window()
    print(info)
