"""Cross-platform Skydive Desktop Control MCP server (macOS + Windows).

Gives Sasayaku low-latency, voice-driven control over the user's computer
inspired by OpenAI Skydive, Stanford OpenJarvis, Freefall, and Open-Skydive:

- `desktop_see_screen`: instant JPEG screen capture -> Gemma 4 Vision
- `desktop_read_ui`: <200ms native Accessibility / UIAutomation tree reader
- `desktop_open_app`: open or focus native apps (Chrome, Notes, Spotify, etc.)
- `desktop_click_element`: click named UI buttons with voice-approval safety gate
- `desktop_type_and_shortcut`: type text or trigger OS shortcuts (copy/paste/etc.)
- `desktop_system_control`: volume, mute, dark mode, media, battery, system info
- `desktop_files_notes`: search/open user files & create Apple/local Notes

Safety:
- Destructive or irreversible actions (delete, send, pay, submit, quit, shutdown)
  require `confirmed=True` after asking the user to confirm by voice.
- Never receives `SARVAM_API_KEY`; vision calls route through `SARVAM_VOICE_SERVER`.
"""
from __future__ import annotations

import ctypes
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import httpx
import psutil
from fastmcp import FastMCP

from sarvam_voice.ledger import IST, ROOT

IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"

mcp = FastMCP("desktop")

# Shared real-time Skydive runtime state (abort event, cursor speed, visual annotations)
_STATE_LOCK = threading.Lock()
_STOP_EVENT = threading.Event()
_MOUSE_SPEED = "normal"  # "slow" | "normal" | "fast"
_ANNOTATIONS: list[dict] = []
_LAST_CURSOR: dict = {"x": 500, "y": 500, "at": 0.0, "label": ""}


def set_mouse_speed(speed: str) -> str:
    global _MOUSE_SPEED
    s = (speed or "normal").strip().lower()
    if s not in ("slow", "normal", "fast"):
        s = "normal"
    with _STATE_LOCK:
        _MOUSE_SPEED = s
    return s


def get_mouse_speed() -> str:
    with _STATE_LOCK:
        return _MOUSE_SPEED


def request_stop() -> None:
    """Immediately signal any running Skydive loop or cursor glide to stop."""
    _STOP_EVENT.set()


def clear_stop() -> None:
    _STOP_EVENT.clear()


def is_stopped() -> bool:
    return _STOP_EVENT.is_set()


def add_annotation(x: float, y: float, label: str = "", shape: str = "circle",
                   color: str = "#f59e0b", bg_color: str = "#0b1220",
                   text_color: str = "#f8fafc", radius: int = 38) -> dict:
    """Add an on-screen visual overlay annotation (normalized 0..1000 coords)."""
    item = {
        "id": int(time.time() * 1000) % 10_000_000,
        "x": round(max(0.0, min(1000.0, float(x))), 1),
        "y": round(max(0.0, min(1000.0, float(y))), 1),
        "label": (label or "").strip()[:140],
        "shape": shape if shape in ("circle", "box", "arrow", "callout") else "circle",
        "color": (color or "#f59e0b")[:32],
        "bg_color": (bg_color or "#0b1220")[:32],
        "text_color": (text_color or "#f8fafc")[:32],
        "radius": max(14, min(140, int(radius))),
        "at": time.time(),
    }
    with _STATE_LOCK:
        _ANNOTATIONS.append(item)
        if len(_ANNOTATIONS) > 12:
            del _ANNOTATIONS[:-12]
        _LAST_CURSOR.update({"x": item["x"], "y": item["y"], "at": item["at"], "label": item["label"]})
    return item


def get_annotations() -> list[dict]:
    with _STATE_LOCK:
        return list(_ANNOTATIONS)


def clear_annotations() -> None:
    with _STATE_LOCK:
        _ANNOTATIONS.clear()

RISKY_WORDS = (
    "delete", "remove", "erase", "trash", "empty", "format", "wipe",
    "send", "pay", "purchase", "buy", "checkout", "transfer", "submit",
    "confirm order", "place order", "quit", "shutdown", "shut down",
    "restart", "reboot", "log out", "sign out", "uninstall",
)

MAC_APP_ALIASES = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "notes": "Notes",
    "apple notes": "Notes",
    "finder": "Finder",
    "terminal": "Terminal",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "spotify": "Spotify",
    "music": "Music",
    "whatsapp": "WhatsApp",
    "mail": "Mail",
    "calendar": "Calendar",
    "calculator": "Calculator",
    "calc": "Calculator",
    "settings": "System Settings",
    "system settings": "System Settings",
    "preview": "Preview",
    "messages": "Messages",
    "facetime": "FaceTime",
    "slack": "Slack",
}

WIN_APP_ALIASES = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "msedge",
    "notepad": "notepad",
    "notes": "notepad",
    "calculator": "calc",
    "calc": "calc",
    "explorer": "explorer",
    "files": "explorer",
    "vscode": "code",
    "vs code": "code",
    "code": "code",
    "terminal": "wt",
    "cmd": "cmd",
    "settings": "ms-settings:",
    "paint": "mspaint",
    "spotify": "spotify",
}


def _enabled() -> bool:
    return os.environ.get("DESKTOP_CONTROL", "1").strip().lower() not in ("0", "false", "no", "off")


def _is_risky(text: str) -> bool:
    low = (text or "").strip().lower()
    return any(w in low for w in RISKY_WORDS)


def _run(cmd: list[str], timeout: float = 8.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace",
        )
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, "", "Command timed out"
    except Exception as exc:
        return 1, "", str(exc)


def _osascript(script: str, timeout: float = 6.0) -> tuple[int, str, str]:
    return _run(["osascript", "-e", script], timeout=timeout)


def _powershell(script: str, timeout: float = 8.0) -> tuple[int, str, str]:
    return _run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        timeout=timeout,
    )


def _as_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def capture_screen_jpeg(max_side: int = 1280, quality: int = 80,
                        with_grid: bool = False) -> bytes:
    """Capture the current desktop screen into a compact JPEG (<150 KB).
    When `with_grid=True`, overlays a crisp 0..1000 normalized coordinate grid
    (SeeClick / open-skydive visual grounding pattern) so Gemma 4 Vision can
    return exact normalized (x, y) click coordinates for ANY UI element."""
    from PIL import Image, ImageDraw

    if IS_MAC:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            rc, _, err = _run(["screencapture", "-x", "-t", "jpg", str(tmp_path)], timeout=8.0)
            if rc != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
                raise RuntimeError(
                    f"Screen capture failed ({err or 'grant Screen Recording permission in macOS System Settings'})."
                )
            raw = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)
        img = Image.open(io.BytesIO(raw))
    elif IS_WIN:
        from PIL import ImageGrab
        img = ImageGrab.grab(all_screens=False)
    else:
        raise RuntimeError("Live screen capture is supported on macOS and Windows.")

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    if with_grid:
        draw = ImageDraw.Draw(img, "RGBA")
        w, h = img.size
        for frac in range(1, 10):
            gx = int(w * frac / 10)
            gy = int(h * frac / 10)
            draw.line([(gx, 0), (gx, h)], fill=(56, 189, 248, 90), width=1)
            draw.line([(0, gy), (w, gy)], fill=(56, 189, 248, 90), width=1)
            draw.rectangle([(gx + 2, 2), (gx + 34, 16)], fill=(10, 14, 22, 170))
            draw.text((gx + 5, 3), str(frac * 100), fill=(250, 204, 21, 255))
            draw.rectangle([(2, gy + 2), (34, gy + 16)], fill=(10, 14, 22, 170))
            draw.text((5, gy + 3), str(frac * 100), fill=(250, 204, 21, 255))

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality, optimize=True)
    return out.getvalue()


def _screen_size() -> tuple[int, int]:
    """Return logical desktop screen (width, height) on macOS or Windows."""
    if IS_MAC:
        try:
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cg.CGMainDisplayID.restype = ctypes.c_uint32
            cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
            cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
            cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
            cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t
            did = cg.CGMainDisplayID()
            return int(cg.CGDisplayPixelsWide(did)), int(cg.CGDisplayPixelsHigh(did))
        except Exception:
            return 1440, 900
    if IS_WIN:
        try:
            u32 = ctypes.windll.user32
            return int(u32.GetSystemMetrics(0)), int(u32.GetSystemMetrics(1))
        except Exception:
            return 1920, 1080
    return 1440, 900


def _get_cursor_pos() -> tuple[float, float] | None:
    """Read current native OS cursor pixel position (for smooth glide & user-takeover detection)."""
    if IS_MAC:
        try:
            class CGPoint(ctypes.Structure):
                _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cg.CGEventCreate.argtypes = [ctypes.c_void_p]
            cg.CGEventCreate.restype = ctypes.c_void_p
            cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
            cg.CGEventGetLocation.restype = CGPoint
            cg.CFRelease.argtypes = [ctypes.c_void_p]
            ev = cg.CGEventCreate(None)
            if not ev:
                return None
            pt = cg.CGEventGetLocation(ev)
            cg.CFRelease(ev)
            return float(pt.x), float(pt.y)
        except Exception:
            return None
    if IS_WIN:
        try:
            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
            pt = POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return float(pt.x), float(pt.y)
        except Exception:
            return None
    return None


def native_mouse(action: str, x_norm: float, y_norm: float, scroll_delta: int = 0,
                 speed: str | None = None, detect_takeover: bool = True) -> str:
    """Zero-dependency native OS mouse control using normalized 0..1000 coordinates
    (macOS CoreGraphics CGEvent / Windows user32 SetCursorPos + mouse_event).
    Supports Skydive mouse speeds ('slow', 'normal', 'fast') and instant user-takeover yield."""
    sw, sh = _screen_size()
    x_clamped = max(0.0, min(1000.0, float(x_norm)))
    y_clamped = max(0.0, min(1000.0, float(y_norm)))
    px = max(0, min(sw - 1, int(round(x_clamped / 1000.0 * sw))))
    py = max(0, min(sh - 1, int(round(y_clamped / 1000.0 * sh))))
    act = (action or "click").strip().lower()
    spd = (speed or get_mouse_speed()).strip().lower()
    if spd not in ("slow", "normal", "fast"):
        spd = "normal"

    with _STATE_LOCK:
        _LAST_CURSOR.update({"x": round(x_clamped, 1), "y": round(y_clamped, 1), "at": time.time(), "label": act})

    def _glide(move_fn) -> str | None:
        if spd == "fast":
            move_fn(px, py)
            return None
        start = _get_cursor_pos()
        if not start:
            move_fn(px, py)
            return None
        sx, sy = start
        steps = 20 if spd == "slow" else 9
        dt = 0.017 if spd == "slow" else 0.013
        expected_x, expected_y = sx, sy
        for i in range(1, steps + 1):
            if is_stopped():
                return "STOPPED: Skydive was stopped by the user."
            if detect_takeover and i > 1:
                cur = _get_cursor_pos()
                if cur and math.hypot(cur[0] - expected_x, cur[1] - expected_y) > 48.0:
                    request_stop()
                    return "USER_TAKEOVER: You moved the mouse — Skydive yielded control immediately."
            t = i / steps
            eased = 1.0 - (1.0 - t) ** 3  # cubic ease-out
            nx = sx + (px - sx) * eased
            ny = sy + (py - sy) * eased
            move_fn(int(round(nx)), int(round(ny)))
            expected_x, expected_y = nx, ny
            time.sleep(dt)
        return None

    if IS_MAC:
        class CGPoint(ctypes.Structure):
            _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGEventCreateMouseEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, CGPoint, ctypes.c_uint32]
        cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
        cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        cg.CGEventSetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64]
        cg.CFRelease.argtypes = [ctypes.c_void_p]

        def _post_at(mx: float, my: float, ev_type: int, btn: int = 0, clicks: int = 0) -> None:
            ev = cg.CGEventCreateMouseEvent(None, ev_type, CGPoint(float(mx), float(my)), btn)
            if ev:
                if clicks > 1:
                    cg.CGEventSetIntegerValueField(ev, 1, clicks)
                cg.CGEventPost(0, ev)
                cg.CFRelease(ev)

        interrupted = _glide(lambda mx, my: _post_at(mx, my, 5, 0))
        if interrupted:
            return interrupted
        if act == "move":
            return f"Moved cursor to ({px}, {py}) [{spd}]."
        if act == "click":
            _post_at(px, py, 1, 0); time.sleep(0.03); _post_at(px, py, 2, 0)
            return f"Clicked at ({px}, {py}) [norm {int(x_clamped)}, {int(y_clamped)}, {spd}]."
        if act == "double_click":
            _post_at(px, py, 1, 0, 1); _post_at(px, py, 2, 0, 1); time.sleep(0.04)
            _post_at(px, py, 1, 0, 2); _post_at(px, py, 2, 0, 2)
            return f"Double-clicked at ({px}, {py}) [{spd}]."
        if act == "right_click":
            _post_at(px, py, 3, 1); time.sleep(0.03); _post_at(px, py, 4, 1)
            return f"Right-clicked at ({px}, {py}) [{spd}]."
        if act == "scroll":
            cg.CGEventCreateScrollWheelEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32]
            cg.CGEventCreateScrollWheelEvent.restype = ctypes.c_void_p
            ev = cg.CGEventCreateScrollWheelEvent(None, 0, 1, int(scroll_delta or -4))
            if ev:
                cg.CGEventPost(0, ev)
                cg.CFRelease(ev)
            return f"Scrolled {scroll_delta or -4} at ({px}, {py})."
        return f"Unsupported mouse action '{action}'."

    if IS_WIN:
        u32 = ctypes.windll.user32
        interrupted = _glide(lambda mx, my: u32.SetCursorPos(int(mx), int(my)))
        if interrupted:
            return interrupted
        if act == "move":
            return f"Moved cursor to ({px}, {py}) [{spd}]."
        if act == "click":
            u32.mouse_event(0x0002, 0, 0, 0, 0); time.sleep(0.03); u32.mouse_event(0x0004, 0, 0, 0, 0)
            return f"Clicked at ({px}, {py}) [norm {int(x_clamped)}, {int(y_clamped)}, {spd}]."
        if act == "double_click":
            for _ in range(2):
                u32.mouse_event(0x0002, 0, 0, 0, 0); u32.mouse_event(0x0004, 0, 0, 0, 0); time.sleep(0.05)
            return f"Double-clicked at ({px}, {py}) [{spd}]."
        if act == "right_click":
            u32.mouse_event(0x0008, 0, 0, 0, 0); time.sleep(0.03); u32.mouse_event(0x0010, 0, 0, 0, 0)
            return f"Right-clicked at ({px}, {py}) [{spd}]."
        if act == "scroll":
            u32.mouse_event(0x0800, 0, 0, int((scroll_delta or -4) * 120), 0)
            return f"Scrolled {scroll_delta or -4} at ({px}, {py})."
        return f"Unsupported mouse action '{action}'."

    return "Mouse control is supported on macOS and Windows."


def get_system_snapshot() -> dict:
    """Fast cross-platform hardware & desktop summary (<80ms)."""
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(Path.home()))
    batt = None
    try:
        b = psutil.sensors_battery()
        if b is not None:
            batt = {
                "percent": round(b.percent, 1),
                "plugged": bool(b.power_plugged),
            }
    except Exception:
        pass
    front_app = ""
    front_title = ""
    if IS_MAC:
        rc, out, _ = _osascript(
            'tell application "System Events" to get name of first application process whose frontmost is true',
            timeout=2.5,
        )
        if rc == 0:
            front_app = out
        rc2, out2, _ = _osascript(
            'tell application "System Events" to tell (first application process whose frontmost is true) '
            'to try\nget name of front window\non error\nreturn ""\nend try',
            timeout=2.5,
        )
        if rc2 == 0:
            front_title = out2
    elif IS_WIN:
        rc, out, _ = _powershell(
            "Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; using System.Text; "
            "public class W { [DllImport(\"user32.dll\")] public static extern IntPtr GetForegroundWindow(); "
            "[DllImport(\"user32.dll\")] public static extern int GetWindowText(IntPtr h, StringBuilder s, int c); "
            "[DllImport(\"user32.dll\")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint p); }'; "
            "$h=[W]::GetForegroundWindow(); $sb=New-Object System.Text.StringBuilder 256; [void][W]::GetWindowText($h,$sb,256); "
            "$pid=0; [void][W]::GetWindowThreadProcessId($h,[ref]$pid); "
            "$proc=(Get-Process -Id $pid -ErrorAction SilentlyContinue).ProcessName; "
            "Write-Output \"$proc|||$($sb.ToString())\"",
            timeout=3.5,
        )
        if rc == 0 and "|||" in out:
            front_app, front_title = out.split("|||", 1)

    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "desktop_control_enabled": _enabled(),
        "front_app": front_app.strip(),
        "front_window": front_title.strip(),
        "cpu_percent": round(psutil.cpu_percent(interval=0.05), 1),
        "ram_used_gb": round(vm.used / 1e9, 1),
        "ram_total_gb": round(vm.total / 1e9, 1),
        "ram_percent": round(vm.percent, 1),
        "disk_free_gb": round(disk.free / 1e9, 1),
        "battery": batt,
        "time_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
    }


def list_running_apps() -> list[str]:
    if IS_MAC:
        rc, out, _ = _osascript(
            'tell application "System Events" to get name of every application process whose background only is false',
            timeout=3.0,
        )
        if rc == 0 and out:
            return [x.strip() for x in out.split(",") if x.strip()]
        return []
    if IS_WIN:
        rc, out, _ = _powershell(
            "Get-Process | Where-Object {$_.MainWindowTitle -ne ''} | "
            "Select-Object -First 20 -ExpandProperty ProcessName -Unique",
            timeout=4.0,
        )
        if rc == 0 and out:
            return [line.strip() for line in out.splitlines() if line.strip()]
        return []
    return []


def run_system_action(action: str, value: str = "") -> str:
    """Execute a safe OS-level action on macOS or Windows."""
    act = (action or "").strip().lower().replace(" ", "_").replace("-", "_")
    if act in ("system_info", "status"):
        return json.dumps(get_system_snapshot(), ensure_ascii=False)
    if act in ("battery", "battery_status"):
        snap = get_system_snapshot()
        b = snap.get("battery")
        if not b:
            return "No battery detected (desktop/plugged power)."
        return f"Battery is at {b['percent']}% ({'charging/plugged in' if b['plugged'] else 'on battery'})."
    if act in ("list_open_apps", "list_apps", "open_apps"):
        apps = list_running_apps()
        return "Open apps: " + (", ".join(apps) if apps else "none detected")

    if not _enabled():
        return "Desktop control is disabled on this server (DESKTOP_CONTROL=0)."

    if IS_MAC:
        if act == "volume_up":
            _osascript("set volume output volume ((output volume of (get volume settings)) + 15)")
            return "Increased volume."
        if act == "volume_down":
            _osascript("set volume output volume ((output volume of (get volume settings)) - 15)")
            return "Decreased volume."
        if act == "volume_set":
            try:
                v = max(0, min(100, int(float(value))))
            except ValueError:
                return "Give a volume number between 0 and 100."
            _osascript(f"set volume output volume {v}")
            return f"Volume set to {v}%."
        if act == "mute":
            _osascript("set volume with output muted")
            return "Audio muted."
        if act == "unmute":
            _osascript("set volume without output muted")
            return "Audio unmuted."
        if act == "dark_mode_on":
            _osascript('tell application "System Events" to tell appearance preferences to set dark mode to true')
            return "Dark mode enabled."
        if act == "dark_mode_off":
            _osascript('tell application "System Events" to tell appearance preferences to set dark mode to false')
            return "Light mode enabled."
        if act == "play_pause":
            rc, _, _ = _osascript('tell application "Spotify" to playpause', timeout=2.0)
            if rc != 0:
                _osascript('tell application "Music" to playpause', timeout=2.0)
            return "Toggled media play/pause."
        if act == "next_track":
            rc, _, _ = _osascript('tell application "Spotify" to next track', timeout=2.0)
            if rc != 0:
                _osascript('tell application "Music" to next track', timeout=2.0)
            return "Skipped to next track."
        if act == "prev_track":
            rc, _, _ = _osascript('tell application "Spotify" to previous track', timeout=2.0)
            if rc != 0:
                _osascript('tell application "Music" to previous track', timeout=2.0)
            return "Went to previous track."
        if act == "clipboard_read":
            rc, out, _ = _run(["pbpaste"], timeout=2.0)
            return (out[:1500] or "(Clipboard is empty)") if rc == 0 else "Could not read clipboard."
        if act == "clipboard_write":
            p = subprocess.run(["pbcopy"], input=value, text=True, timeout=2.0)
            return "Copied text to clipboard." if p.returncode == 0 else "Could not write clipboard."
        if act == "screenshot":
            dest = Path.home() / "Downloads" / f"sasayaku_screen_{datetime.now(IST).strftime('%H%M%S')}.jpg"
            dest.write_bytes(capture_screen_jpeg())
            return f"Saved screenshot to {dest}"
    elif IS_WIN:
        if act in ("volume_up", "volume_down", "mute", "unmute", "play_pause", "next_track", "prev_track"):
            vk_map = {
                "volume_up": 0xAF, "volume_down": 0xAE, "mute": 0xAD, "unmute": 0xAD,
                "play_pause": 0xB3, "next_track": 0xB0, "prev_track": 0xB1,
            }
            vk = vk_map[act]
            reps = 4 if act in ("volume_up", "volume_down") else 1
            _powershell(
                "Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; "
                "public class K { [DllImport(\"user32.dll\")] public static extern void keybd_event(byte v, byte s, uint f, UIntPtr e); }'; "
                f"1..{reps} | ForEach-Object {{ [K]::keybd_event({vk},0,0,[UIntPtr]::Zero); [K]::keybd_event({vk},0,2,[UIntPtr]::Zero) }}"
            )
            return f"Executed {act.replace('_', ' ')}."
        if act in ("dark_mode_on", "dark_mode_off"):
            val = 0 if act == "dark_mode_on" else 1
            _powershell(
                f"Set-ItemProperty -Path HKCU:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize "
                f"-Name AppsUseLightTheme -Value {val}"
            )
            return "Dark mode enabled." if val == 0 else "Light mode enabled."
        if act == "clipboard_read":
            rc, out, _ = _powershell("Get-Clipboard", timeout=3.0)
            return (out[:1500] or "(Clipboard is empty)") if rc == 0 else "Could not read clipboard."
        if act == "clipboard_write":
            _powershell(f"Set-Clipboard -Value @'\n{value}\n'@", timeout=3.0)
            return "Copied text to clipboard."
        if act == "screenshot":
            dest = Path.home() / "Downloads" / f"sasayaku_screen_{datetime.now(IST).strftime('%H%M%S')}.jpg"
            dest.write_bytes(capture_screen_jpeg())
            return f"Saved screenshot to {dest}"

    return (
        f"Unknown action '{action}'. Supported: volume_up, volume_down, volume_set, mute, unmute, "
        f"dark_mode_on, dark_mode_off, play_pause, next_track, prev_track, battery_status, "
        f"system_info, list_open_apps, clipboard_read, clipboard_write, screenshot."
    )


@mcp.tool
def desktop_see_screen(question: str = "Describe what is currently on my screen and highlight anything important.") -> str:
    """Capture the live desktop screen and explain it using Gemma 4 Vision.
    Use whenever the user asks 'what is on my screen', 'explain this error',
    'read this slide/email/window', or needs live screen help (Skydive mode)."""
    if not _enabled():
        return "Desktop screen capture is disabled on this server."
    try:
        jpg = capture_screen_jpeg()
    except Exception as exc:
        return f"Error capturing screen: {exc}"
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    snap = get_system_snapshot()
    citation = f"Live Screen ({snap.get('front_app') or platform.system()})"
    try:
        r = httpx.post(
            f"{server}/api/vision",
            content=jpg,
            headers={
                "X-Voice-Agent": "1",
                "X-Vision-Question": quote(question, safe=""),
                "X-Vision-Citation": quote(citation, safe=""),
                "Content-Type": "image/jpeg",
            },
            timeout=90,
        )
    except httpx.HTTPError as exc:
        return f"Error: vision server unreachable ({type(exc).__name__})."
    if r.status_code != 200:
        return f"Vision error ({r.status_code}): {r.text[:200]}"
    return f"[{citation}]\n{r.json().get('answer', '')}"


@mcp.tool
def desktop_read_ui() -> str:
    """Read the frontmost app's live native Accessibility / UI elements in <0.2s
    (window title, clickable buttons, text fields) without needing a screenshot."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    if IS_MAC:
        script = '''
        tell application "System Events"
            set p to first application process whose frontmost is true
            set appName to name of p
            set winTitle to ""
            set btns to {}
            set fields to {}
            try
                set w to front window of p
                set winTitle to name of w
                repeat with b in (every button of w)
                    try
                        set n to name of b
                        if n is not missing value and n is not "" then set end of btns to n
                    end try
                    if (count of btns) > 25 then exit repeat
                end repeat
                repeat with f in (every text field of w)
                    try
                        set d to description of f
                        set v to value of f
                        set end of fields to (d & ": " & (v as text))
                    end try
                    if (count of fields) > 12 then exit repeat
                end repeat
            end try
            set AppleScript's text item delimiters to " | "
            return "App: " & appName & linefeed & "Window: " & winTitle & linefeed & "Buttons: " & (btns as text) & linefeed & "Fields: " & (fields as text)
        end tell
        '''
        rc, out, err = _osascript(script, timeout=5.0)
        if rc == 0 and out:
            return out[:2500]
        return f"Could not read Accessibility tree ({err or 'grant Accessibility permission in macOS System Settings'}). Use desktop_see_screen instead."
    if IS_WIN:
        ps = r"""
        Add-Type -AssemblyName UIAutomationClient
        Add-Type -AssemblyName UIAutomationTypes
        $focused = [System.Windows.Automation.AutomationElement]::FocusedElement
        $root = $focused
        $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
        while ($root -ne $null -and $root.Current.ControlType -ne [System.Windows.Automation.ControlType]::Window) {
            $parent = $walker.GetParent($root)
            if ($parent -eq $null -or $parent -eq [System.Windows.Automation.AutomationElement]::RootElement) { break }
            $root = $parent
        }
        if ($root -eq $null) { Write-Output "No active window"; exit 0 }
        Write-Output ("Window: " + $root.Current.Name)
        $cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Button)
        $btns = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond) | Select-Object -First 25 | ForEach-Object { $_.Current.Name } | Where-Object { $_ }
        Write-Output ("Buttons: " + ($btns -join " | "))
        """
        rc, out, err = _powershell(ps, timeout=6.0)
        return (out[:2500] or f"Could not inspect window: {err}") if rc == 0 else f"UIAutomation error: {err}"
    return "desktop_read_ui is supported on macOS and Windows."


@mcp.tool
def desktop_open_app(app_name: str) -> str:
    """Open or focus a native desktop application (e.g. Chrome, Notes, Spotify,
    VS Code, WhatsApp, Calculator, Finder/Explorer, Terminal, Settings)."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    raw = (app_name or "").strip()
    if not raw:
        return "Specify an app name to open."
    key = raw.lower()
    if IS_MAC:
        target = MAC_APP_ALIASES.get(key, raw)
        rc, _, err = _run(["open", "-a", target], timeout=5.0)
        return f"Opened {target}." if rc == 0 else f"Could not open '{target}': {err}"
    if IS_WIN:
        target = WIN_APP_ALIASES.get(key, raw)
        rc, _, err = _run(["cmd", "/c", "start", "", target], timeout=5.0)
        return f"Opened {target}." if rc == 0 else f"Could not open '{target}': {err}"
    return "desktop_open_app is supported on macOS and Windows."


@mcp.tool
def desktop_click_element(element_name: str, app_name: str = "", confirmed: bool = False) -> str:
    """Click a named UI button in the active window (or specified app) via native
    Accessibility / UIAutomation. Automatically requires voice confirmation
    (`confirmed=True`) before clicking Delete, Send, Pay, Submit, or Quit."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    target = (element_name or "").strip()
    if not target:
        return "Specify the button or element name to click."
    if _is_risky(target) and not confirmed:
        return (
            f"APPROVAL_REQUIRED: '{target}' looks irreversible/sensitive. "
            f"Ask the user to confirm by voice, then call desktop_click_element again with confirmed=True."
        )
    if IS_MAC:
        t_esc = _as_escape(target)
        app_clause = f'application process "{_as_escape(app_name)}"' if app_name.strip() else "first application process whose frontmost is true"
        script = f'''
        tell application "System Events"
            tell ({app_clause})
                set w to front window
                repeat with b in (every button of w)
                    try
                        if (name of b) contains "{t_esc}" or (description of b) contains "{t_esc}" then
                            click b
                            return "Clicked button: " & (name of b)
                        end if
                    end try
                end repeat
            end tell
        end tell
        return "NOT_FOUND"
        '''
        rc, out, err = _osascript(script, timeout=5.0)
        if rc == 0 and out != "NOT_FOUND":
            return out
        return f"Button '{target}' not found in front window ({err or 'call desktop_read_ui to see exact button names'})."
    if IS_WIN:
        t_esc = target.replace("'", "''")
        ps = f"""
        Add-Type -AssemblyName UIAutomationClient
        Add-Type -AssemblyName UIAutomationTypes
        $root = [System.Windows.Automation.AutomationElement]::FocusedElement
        $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
        while ($root -ne $null -and $root.Current.ControlType -ne [System.Windows.Automation.ControlType]::Window) {{
            $p = $walker.GetParent($root)
            if ($p -eq $null -or $p -eq [System.Windows.Automation.AutomationElement]::RootElement) {{ break }}
            $root = $p
        }}
        if ($root -eq $null) {{ Write-Output "NO_WINDOW"; exit 0 }}
        $cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::NameProperty, '{t_esc}')
        $el = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $cond)
        if ($el -eq $null) {{ Write-Output "NOT_FOUND"; exit 0 }}
        $pat = $el.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
        $pat.Invoke()
        Write-Output ("Clicked: " + $el.Current.Name)
        """
        rc, out, err = _powershell(ps, timeout=6.0)
        if rc == 0 and out not in ("NOT_FOUND", "NO_WINDOW", ""):
            return out
        return f"Element '{target}' not found or not clickable ({err or out})."
    return "desktop_click_element is supported on macOS and Windows."


@mcp.tool
def desktop_type_and_shortcut(text: str = "", shortcut: str = "",
                              press_enter: bool = False, confirmed: bool = False) -> str:
    """Type text into the currently focused desktop field or trigger a keyboard
    shortcut (e.g. 'cmd+c', 'cmd+v', 'cmd+s', 'cmd+t', 'cmd+space', 'escape')."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    sc = (shortcut or "").strip().lower()
    if sc in ("cmd+q", "alt+f4", "cmd+backspace") and not confirmed:
        return (
            f"APPROVAL_REQUIRED: shortcut '{sc}' closes/deletes items. "
            f"Ask the user to confirm by voice, then call with confirmed=True."
        )
    if IS_MAC:
        parts = []
        if text:
            _osascript(f'tell application "System Events" to keystroke "{_as_escape(text)}"', timeout=4.0)
            parts.append(f"typed {len(text)} chars")
        if sc:
            tokens = [t.strip() for t in sc.split("+") if t.strip()]
            key = tokens[-1]
            mods = []
            for m in tokens[:-1]:
                if m in ("cmd", "command", "meta"):
                    mods.append("command down")
                elif m in ("ctrl", "control"):
                    mods.append("control down")
                elif m in ("alt", "opt", "option"):
                    mods.append("option down")
                elif m == "shift":
                    mods.append("shift down")
            keycodes = {"enter": 36, "return": 36, "escape": 53, "esc": 53, "tab": 48,
                        "space": 49, "up": 126, "down": 125, "left": 123, "right": 124, "backspace": 51}
            using_clause = f" using {{{', '.join(mods)}}}" if mods else ""
            if key in keycodes:
                _osascript(f'tell application "System Events" to key code {keycodes[key]}{using_clause}', timeout=4.0)
            else:
                _osascript(f'tell application "System Events" to keystroke "{_as_escape(key)}"{using_clause}', timeout=4.0)
            parts.append(f"pressed {sc}")
        if press_enter:
            _osascript('tell application "System Events" to key code 36', timeout=4.0)
            parts.append("pressed Enter")
        return "Done: " + ", ".join(parts) if parts else "Nothing to type or press."
    if IS_WIN:
        parts = []
        if text:
            safe_txt = text.replace("{", "{{").replace("}", "}}").replace("+", "{+}").replace("^", "{^}").replace("%", "{%}").replace("~", "{~}")
            _powershell(f"Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait('{safe_txt.replace(chr(39), chr(39)*2)}')", timeout=4.0)
            parts.append(f"typed {len(text)} chars")
        if sc:
            s_map = {"ctrl+c": "^c", "cmd+c": "^c", "ctrl+v": "^v", "cmd+v": "^v",
                     "ctrl+s": "^s", "cmd+s": "^s", "ctrl+t": "^t", "cmd+t": "^t",
                     "ctrl+w": "^w", "cmd+w": "^w", "ctrl+l": "^l", "cmd+l": "^l",
                     "escape": "{ESC}", "esc": "{ESC}", "enter": "{ENTER}", "tab": "{TAB}",
                     "up": "{UP}", "down": "{DOWN}", "left": "{LEFT}", "right": "{RIGHT}"}
            seq = s_map.get(sc, sc)
            _powershell(f"Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait('{seq}')", timeout=4.0)
            parts.append(f"pressed {sc}")
        if press_enter:
            _powershell("Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait('{ENTER}')", timeout=4.0)
            parts.append("pressed Enter")
        return "Done: " + ", ".join(parts) if parts else "Nothing to type or press."
    return "desktop_type_and_shortcut is supported on macOS and Windows."


@mcp.tool
def desktop_mouse(action: str, x: float = 500, y: float = 500,
                  scroll_delta: int = 0, target_label: str = "",
                  confirmed: bool = False) -> str:
    """Native pixel-level OS mouse control (click, double_click, right_click,
    move, scroll) using normalized 0..1000 coordinates (x=0 left..1000 right,
    y=0 top..1000 bottom). Works on ANY app including Electron/Chrome/canvas."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    if target_label and _is_risky(target_label) and not confirmed:
        return (
            f"APPROVAL_REQUIRED: clicking '{target_label}' looks irreversible/sensitive. "
            f"Ask the user to confirm by voice, then call desktop_mouse with confirmed=True."
        )
    return native_mouse(action, x, y, scroll_delta=scroll_delta)


@mcp.tool
def desktop_visual_click(target_description: str, double_click: bool = False,
                         confirmed: bool = False) -> str:
    """Skydive visual grounding: captures live screen with a 0..1000 coordinate
    grid overlay, asks Gemma 4 Vision for the exact (x, y) center of
    `target_description`, and clicks it natively on macOS or Windows."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    if _is_risky(target_description) and not confirmed:
        return (
            f"APPROVAL_REQUIRED: '{target_description}' looks irreversible/sensitive. "
            f"Ask the user to confirm by voice, then call desktop_visual_click with confirmed=True."
        )
    try:
        jpg = capture_screen_jpeg(max_side=1280, quality=80, with_grid=True)
    except Exception as exc:
        return f"Error capturing screen: {exc}"
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    q = (
        f"Locate the UI element '{target_description}' using the yellow 0-1000 coordinate grid "
        f"(x=0 left to 1000 right, y=0 top to 1000 bottom). Reply ONLY with JSON: "
        f"{{\"found\": true, \"x\": <0-1000>, \"y\": <0-1000>, \"label\": \"...\"}} or {{\"found\": false}}."
    )
    try:
        r = httpx.post(
            f"{server}/api/vision",
            content=jpg,
            headers={
                "X-Voice-Agent": "1",
                "X-Vision-Question": quote(q, safe=""),
                "X-Vision-Citation": "Skydive Grid Grounding",
                "Content-Type": "image/jpeg",
            },
            timeout=90,
        )
    except httpx.HTTPError as exc:
        return f"Error: vision server unreachable ({type(exc).__name__})."
    if r.status_code != 200:
        return f"Vision error ({r.status_code}): {r.text[:200]}"
    ans = r.json().get("answer", "")
    m = re.search(r"\{[^{}]*\}", ans)
    if not m:
        return f"Could not parse coordinates for '{target_description}': {ans[:200]}"
    try:
        loc = json.loads(m.group(0))
    except Exception:
        return f"Invalid coordinate JSON for '{target_description}': {ans[:200]}"
    if not loc.get("found") or "x" not in loc or "y" not in loc:
        return f"Element '{target_description}' was not found on screen."
    act = "double_click" if double_click else "click"
    add_annotation(float(loc["x"]), float(loc["y"]), label=loc.get("label", target_description), shape="circle", color="#f59e0b")
    res = native_mouse(act, float(loc["x"]), float(loc["y"]))
    return f"Grounded '{loc.get('label', target_description)}' -> {res}"


@mcp.tool
def desktop_annotate(x: float, y: float, label: str = "", shape: str = "circle",
                     color: str = "#f59e0b", bg_color: str = "#0b1220",
                     text_color: str = "#f8fafc", radius: int = 38) -> str:
    """Draw a Skydive visual overlay annotation (circle, box, arrow, or callout)
    at normalized 0..1000 coordinates on the live screen preview to highlight
    where to click or teach the user a workflow without clicking for them."""
    item = add_annotation(x, y, label=label, shape=shape, color=color,
                          bg_color=bg_color, text_color=text_color, radius=radius)
    return f"Annotated screen at ({item['x']}, {item['y']}) with {item['shape']} '{item['label']}'."


@mcp.tool
def desktop_system_control(action: str, value: str = "") -> str:
    """Control OS settings instantly by voice: volume_up, volume_down, volume_set,
    mute, unmute, dark_mode_on, dark_mode_off, play_pause, next_track, prev_track,
    battery_status, system_info, list_open_apps, clipboard_read, clipboard_write, screenshot."""
    return run_system_action(action, value)


@mcp.tool
def desktop_files_notes(action: str, query: str = "", title: str = "", body: str = "") -> str:
    """Search/open files in Downloads/Desktop/Documents or create a quick Note.
    Actions: 'find_files' (with query), 'open_file' (with query=path), 'create_note' (with title & body)."""
    act = (action or "").strip().lower()
    if act == "find_files":
        q = (query or "").strip().lower()
        hits = []
        for folder in (Path.home() / "Downloads", Path.home() / "Desktop", Path.home() / "Documents"):
            if not folder.is_dir():
                continue
            try:
                for p in sorted(folder.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                    if p.name.startswith("."):
                        continue
                    if not q or q in p.name.lower():
                        hits.append(f"{p.name} ({p.parent.name}) -> {p}")
                        if len(hits) >= 15:
                            break
            except OSError:
                continue
        return "\n".join(hits) if hits else f"No files matching '{query}' in Downloads, Desktop, or Documents."

    if act == "open_file":
        if not _enabled():
            return "Desktop control is disabled on this server."
        p = Path(query).expanduser().resolve()
        home = Path.home().resolve()
        if not p.exists() or (home not in p.parents and p != home):
            return "File must exist inside your user home directory."
        if IS_MAC:
            _run(["open", str(p)], timeout=5.0)
        elif IS_WIN:
            os.startfile(str(p))  # type: ignore[attr-defined]
        return f"Opened {p.name}."

    if act == "create_note":
        if not _enabled():
            return "Desktop control is disabled on this server."
        t = (title or "Sasayaku Note").strip()
        b = (body or query or "").strip()
        if not b:
            return "Note body cannot be empty."
        if IS_MAC:
            rc, _, err = _osascript(
                f'tell application "Notes" to make new note at folder "Notes" '
                f'with properties {{name:"{_as_escape(t)}", body:"<h1>{_as_escape(t)}</h1><p>{_as_escape(b)}</p>"}}',
                timeout=6.0,
            )
            if rc == 0:
                return f"Created Apple Note '{t}'."
        notes_dir = Path.home() / "Documents" / "Sasayaku Notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in t).strip()[:60] or "note"
        dest = notes_dir / f"{safe}_{datetime.now(IST).strftime('%Y%m%d_%H%M')}.md"
        dest.write_text(f"# {t}\n\n{b}\n", encoding="utf-8")
        return f"Saved note to {dest}"

    return "Unknown action. Use: find_files, open_file, or create_note."


if __name__ == "__main__":
    mcp.run(show_banner=False)
