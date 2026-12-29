"""Native Android Skydive Driver (DroidRun-style ADB + UIAutomator Set-of-Mark).

Controls any Android phone or tablet over USB or Wireless Debugging (Android 11+)
with zero root required:
- Live screen capture via `adb exec-out screencap -p` -> JPEG
- Exact UI element bounding boxes via `uiautomator dump` XML -> 0..1000 Set-of-Mark
- Native `input tap`, `input swipe`, `input text`, `input keyevent`, and app launcher
- Safe FastMCP tools so both Skydive Voice and OVAT Terminal can operate Android
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from fastmcp import FastMCP
from PIL import Image

mcp = FastMCP("sasayaku-android")

_LAST_GOOD_SCREEN: bytes | None = None
_SCREEN_SIZE_CACHE: dict[str, tuple[int, int, float]] = {}

ANDROID_APP_PACKAGES: dict[str, str] = {
    "whatsapp": "com.whatsapp",
    "chrome": "com.android.chrome",
    "browser": "com.android.chrome",
    "youtube": "com.google.android.youtube",
    "instagram": "com.instagram.android",
    "insta": "com.instagram.android",
    "settings": "com.android.settings",
    "camera": "com.android.camera2",
    "spotify": "com.spotify.music",
    "maps": "com.google.android.apps.maps",
    "google maps": "com.google.android.apps.maps",
    "gmail": "com.google.android.gm",
    "mail": "com.google.android.gm",
    "phone": "com.google.android.dialer",
    "dialer": "com.google.android.dialer",
    "messages": "com.google.android.apps.messaging",
    "sms": "com.google.android.apps.messaging",
    "contacts": "com.google.android.contacts",
    "clock": "com.google.android.deskclock",
    "alarm": "com.google.android.deskclock",
    "calendar": "com.google.android.calendar",
    "calculator": "com.google.android.calculator",
    "photos": "com.google.android.apps.photos",
    "gallery": "com.google.android.apps.photos",
    "files": "com.google.android.documentsui",
    "play store": "com.android.vending",
    "telegram": "org.telegram.messenger",
    "twitter": "com.twitter.android",
    "x": "com.twitter.android",
    "phonepe": "com.phonepe.app",
    "gpay": "com.google.android.apps.nbu.paisa.user",
    "google pay": "com.google.android.apps.nbu.paisa.user",
    "paytm": "net.one97.paytm",
    "zomato": "com.application.zomato",
    "swiggy": "in.swiggy.android",
    "uber": "com.ubercab",
    "ola": "com.olacabs.customer",
    "flipkart": "com.flipkart.android",
    "amazon": "in.amazon.mShop.android.shopping",
    "notes": "com.google.android.keep",
    "keep": "com.google.android.keep",
    "chatgpt": "com.openai.chatgpt",
}

ANDROID_KEYEVENTS: dict[str, int] = {
    "home": 3,
    "back": 4,
    "call": 5,
    "end_call": 6,
    "volume_up": 24,
    "volume_down": 25,
    "power": 26,
    "camera": 27,
    "clear": 28,
    "enter": 66,
    "return": 66,
    "backspace": 67,
    "delete": 67,
    "tab": 61,
    "space": 62,
    "play_pause": 85,
    "next_track": 87,
    "prev_track": 88,
    "mute": 164,
    "recents": 187,
    "app_switch": 187,
    "recent": 187,
    "escape": 111,
}

_BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


def _find_adb() -> str | None:
    env_adb = os.environ.get("ADB_PATH", "").strip()
    if env_adb and Path(env_adb).is_file():
        return env_adb
    found = shutil.which("adb")
    if found:
        return found
    candidates = [
        Path.home() / "Library/Android/sdk/platform-tools/adb",
        Path("/opt/homebrew/bin/adb"),
        Path("/usr/local/bin/adb"),
        Path.home() / "Android/Sdk/platform-tools/adb",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Android/Sdk/platform-tools/adb.exe",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def _run_adb(args: list[str], serial: str = "", timeout: float = 8.0,
             binary: bool = False) -> subprocess.CompletedProcess:
    adb = _find_adb()
    if not adb:
        raise RuntimeError(
            "Android ADB is not installed on this host. "
            "Install Android Platform Tools (`brew install android-platform-tools` on macOS "
            "or `winget install Google.PlatformTools` on Windows) and connect your Android phone via USB or Wireless Debugging."
        )
    cmd = [adb]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=not binary,
        timeout=timeout,
    )


def _list_devices() -> list[dict]:
    if not _find_adb():
        return []
    try:
        proc = _run_adb(["devices", "-l"], timeout=4.0)
    except Exception:
        return []
    devices: list[dict] = []
    for line in (proc.stdout or "").splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        meta: dict[str, str] = {}
        for tok in parts[2:]:
            if ":" in tok:
                k, v = tok.split(":", 1)
                meta[k] = v
        devices.append({
            "serial": serial,
            "state": state,
            "ready": state == "device",
            "model": meta.get("model", serial).replace("_", " "),
            "product": meta.get("product", ""),
            "wireless": ":" in serial,
        })
    return devices


def _resolve_serial(serial: str = "") -> str:
    if serial:
        return serial
    ready = [d["serial"] for d in _list_devices() if d.get("ready")]
    if not ready:
        raise RuntimeError(
            "No Android device connected. Enable USB Debugging or Wireless Debugging on your Android phone, "
            "then tap Connect Device to pair."
        )
    return ready[0]


def _get_screen_size(serial: str = "") -> tuple[int, int]:
    ser = _resolve_serial(serial)
    cached = _SCREEN_SIZE_CACHE.get(ser)
    if cached and (time.monotonic() - cached[2]) < 60.0:
        return cached[0], cached[1]
    w, h = 1080, 2400
    try:
        proc = _run_adb(["shell", "wm", "size"], serial=ser, timeout=3.0)
        # Prefer Override size if present, else Physical size
        matches = re.findall(r"(\d+)x(\d+)", proc.stdout or "")
        if matches:
            w, h = int(matches[-1][0]), int(matches[-1][1])
    except Exception:
        pass
    _SCREEN_SIZE_CACHE[ser] = (w, h, time.monotonic())
    return w, h


def android_status() -> dict:
    """Return ADB availability, connected Android devices, and active target info."""
    adb_bin = _find_adb()
    devices = _list_devices() if adb_bin else []
    ready = [d for d in devices if d.get("ready")]
    active = ready[0] if ready else None
    front_app = ""
    size = None
    if active:
        ser = active["serial"]
        try:
            w, h = _get_screen_size(ser)
            size = [w, h]
        except Exception:
            pass
        try:
            proc = _run_adb(["shell", "dumpsys", "activity", "activities"], serial=ser, timeout=3.0)
            m = re.search(r"mResumedActivity:.*?\s([a-zA-Z0-9_.]+)/", proc.stdout or "")
            if not m:
                m = re.search(r"topResumedActivity=.*?\s([a-zA-Z0-9_.]+)/", proc.stdout or "")
            if m:
                front_app = m.group(1)
        except Exception:
            pass
    return {
        "adb_installed": bool(adb_bin),
        "adb_path": adb_bin or "",
        "connected": bool(active),
        "devices": devices,
        "active_device": active,
        "front_app": front_app,
        "screen_size": size,
        "setup_hint": (
            "" if active else
            "Install Android Platform Tools (brew install android-platform-tools on macOS, or winget install Google.PlatformTools on Windows)."
            if not adb_bin else
            "Enable Developer Options → Wireless Debugging on Android, then enter IP:port to pair — or plug in via USB."
        ),
    }


def forget_devices() -> None:
    """Let go of the last person's phone, and of its last picture."""
    global _LAST_GOOD_SCREEN
    _LAST_GOOD_SCREEN = None
    try:
        _run_adb(["disconnect"], timeout=5.0)
    except Exception:
        pass            # no adb here: nothing is connected


def android_connect(host_port: str, pair_code: str = "") -> dict:
    """Pair (if pair_code given) and connect to an Android device over Wireless ADB."""
    hp = (host_port or "").strip()
    if not hp or ":" not in hp:
        return {"ok": False, "message": "Enter Android Wireless Debugging IP:port (e.g. 192.168.1.42:37845)."}
    if not re.fullmatch(r"[0-9a-zA-Z.\-:\[\]]{3,64}", hp):
        return {"ok": False, "message": "Invalid host:port format."}
    try:
        if pair_code and pair_code.strip():
            code = re.sub(r"\D+", "", pair_code.strip())[:10]
            p_res = _run_adb(["pair", hp, code], timeout=10.0)
            out = ((p_res.stdout or "") + " " + (p_res.stderr or "")).strip()
            ok = p_res.returncode == 0 and "successfully paired" in out.lower()
            return {"ok": ok, "message": out or ("Paired!" if ok else "Pairing failed."), "status": android_status()}
        c_res = _run_adb(["connect", hp], timeout=8.0)
        out = ((c_res.stdout or "") + " " + (c_res.stderr or "")).strip()
        ok = c_res.returncode == 0 and ("connected to" in out.lower() or "already connected" in out.lower())
        return {"ok": ok, "message": out or ("Connected!" if ok else "Connection failed."), "status": android_status()}
    except Exception as exc:
        return {"ok": False, "message": str(exc), "status": android_status()}


def android_capture_jpeg(serial: str = "", max_side: int = 1024, quality: int = 72) -> bytes:
    """Capture the Android screen cleanly over ADB and return a compressed JPEG."""
    global _LAST_GOOD_SCREEN
    ser = _resolve_serial(serial)
    try:
        proc = _run_adb(["exec-out", "screencap", "-p"], serial=ser, timeout=7.0, binary=True)
        if proc.returncode != 0 or not proc.stdout or len(proc.stdout) < 512:
            raise RuntimeError((proc.stderr or b"").decode("utf-8", errors="ignore") or "screencap failed")
        im = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
        w, h = im.size
        _SCREEN_SIZE_CACHE[ser] = (w, h, time.monotonic())
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        out = buf.getvalue()
        _LAST_GOOD_SCREEN = out
        return out
    except Exception as exc:
        if _LAST_GOOD_SCREEN:
            return _LAST_GOOD_SCREEN
        raise RuntimeError(f"Could not capture Android screen: {exc}") from exc


def parse_uiautomator_xml(xml_text: str, screen_w: int = 1080, screen_h: int = 2400) -> list[dict]:
    """Parse Android `uiautomator dump` XML into clean 0..1000 Set-of-Mark elements."""
    if not xml_text or "<hierarchy" not in xml_text:
        return []
    start_idx = xml_text.find("<")
    if start_idx > 0:
        xml_text = xml_text[start_idx:]
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    sw = max(1, int(screen_w))
    sh = max(1, int(screen_h))
    raw_items: list[dict] = []
    seen_pos: set[tuple[int, int, str]] = set()

    for node in root.iter("node"):
        attrib = node.attrib
        if attrib.get("enabled", "true") == "false":
            continue
        bounds = attrib.get("bounds", "")
        m = _BOUNDS_RE.match(bounds)
        if not m:
            continue
        x1, y1, x2, y2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            continue
        # Skip huge full-screen background containers unless they carry explicit text
        text = (attrib.get("text") or "").strip()
        desc = (attrib.get("content-desc") or "").strip()
        res_id = (attrib.get("resource-id") or "").split("/")[-1].strip()
        clickable = attrib.get("clickable") == "true"
        cls = (attrib.get("class") or "View").split(".")[-1]

        label = text or desc or (res_id.replace("_", " ") if clickable and res_id else "")
        if not label:
            continue
        if bw > sw * 0.94 and bh > sh * 0.80:
            continue

        nx1 = max(0, min(1000, round(x1 / sw * 1000)))
        ny1 = max(0, min(1000, round(y1 / sh * 1000)))
        nx2 = max(0, min(1000, round(x2 / sw * 1000)))
        ny2 = max(0, min(1000, round(y2 / sh * 1000)))
        cx = round((nx1 + nx2) / 2)
        cy = round((ny1 + ny2) / 2)

        dedup_key = (round(cx, -1), round(cy, -1), label.lower()[:32])
        if dedup_key in seen_pos:
            continue
        seen_pos.add(dedup_key)

        role = "button" if clickable else cls.lower()
        raw_items.append({
            "role": role,
            "text": label[:72],
            "x": cx,
            "y": cy,
            "x1": nx1,
            "y1": ny1,
            "x2": nx2,
            "y2": ny2,
            "clickable": clickable,
            "resource_id": res_id,
        })

    # Prioritize clickable elements first, then top-to-bottom reading order
    raw_items.sort(key=lambda e: (0 if e["clickable"] else 1, e["y"], e["x"]))
    elements = raw_items[:60]
    for idx, el in enumerate(elements, start=1):
        el["id"] = idx
    return elements


def android_extract_elements(serial: str = "") -> list[dict]:
    """Dump the live Android UI hierarchy via UIAutomator and return Set-of-Mark badges."""
    ser = _resolve_serial(serial)
    w, h = _get_screen_size(ser)
    try:
        _run_adb(["shell", "uiautomator", "dump", "/sdcard/sasayaku_ui.xml"], serial=ser, timeout=5.0)
        proc = _run_adb(["exec-out", "cat", "/sdcard/sasayaku_ui.xml"], serial=ser, timeout=4.0)
        if proc.returncode == 0 and proc.stdout:
            return parse_uiautomator_xml(proc.stdout, w, h)
    except Exception:
        pass
    return []


def android_find_element(elements: list[dict], query: str) -> dict | None:
    q = (query or "").strip().lower()
    if not q or not elements:
        return None
    for el in elements:
        if el["text"].lower() == q:
            return el
    for el in elements:
        if q in el["text"].lower():
            return el
    q_words = [w for w in re.split(r"\W+", q) if len(w) >= 2]
    if q_words:
        for el in elements:
            tl = el["text"].lower()
            if all(w in tl for w in q_words):
                return el
    return None


def android_tap(x_norm: float, y_norm: float, serial: str = "") -> str:
    ser = _resolve_serial(serial)
    w, h = _get_screen_size(ser)
    px = max(0, min(w - 1, round(float(x_norm) / 1000.0 * w)))
    py = max(0, min(h - 1, round(float(y_norm) / 1000.0 * h)))
    _run_adb(["shell", "input", "tap", str(px), str(py)], serial=ser, timeout=4.0)
    return f"Tapped Android screen at ({px}, {py})."


def android_swipe(x1: float, y1: float, x2: float, y2: float,
                  duration_ms: int = 240, serial: str = "") -> str:
    ser = _resolve_serial(serial)
    w, h = _get_screen_size(ser)
    px1 = max(0, min(w - 1, round(float(x1) / 1000.0 * w)))
    py1 = max(0, min(h - 1, round(float(y1) / 1000.0 * h)))
    px2 = max(0, min(w - 1, round(float(x2) / 1000.0 * w)))
    py2 = max(0, min(h - 1, round(float(y2) / 1000.0 * h)))
    dur = max(80, min(1500, int(duration_ms)))
    _run_adb(["shell", "input", "swipe", str(px1), str(py1), str(px2), str(py2), str(dur)], serial=ser, timeout=5.0)
    return f"Swiped Android screen from ({px1},{py1}) to ({px2},{py2})."


def android_type(text: str, press_enter: bool = False, serial: str = "") -> str:
    ser = _resolve_serial(serial)
    txt = str(text or "")
    if txt:
        # Encode spaces as %s and escape Android shell metacharacters safely
        escaped = re.sub(r"([\\&|;<>()$'`\"*?\[\]#~!{}])", r"\\\1", txt).replace(" ", "%s")
        _run_adb(["shell", "input", "text", escaped], serial=ser, timeout=5.0)
    if press_enter:
        _run_adb(["shell", "input", "keyevent", "66"], serial=ser, timeout=3.0)
    return f"Typed '{txt[:40]}' on Android."


def android_key(key: str, serial: str = "") -> str:
    ser = _resolve_serial(serial)
    k = (key or "").strip().lower().replace(" ", "_")
    if k in ("notifications", "notification_shade", "status_bar"):
        _run_adb(["shell", "cmd", "statusbar", "expand-notifications"], serial=ser, timeout=3.0)
        return "Opened Android notifications."
    code = ANDROID_KEYEVENTS.get(k)
    if code is None:
        return f"Unknown Android key '{key}'."
    _run_adb(["shell", "input", "keyevent", str(code)], serial=ser, timeout=3.0)
    return f"Pressed Android {k}."


def android_open_app(app_name: str, serial: str = "") -> str:
    ser = _resolve_serial(serial)
    clean = (app_name or "").strip().lower()
    pkg = ANDROID_APP_PACKAGES.get(clean)
    if not pkg:
        # Dynamic match against installed packages on device
        try:
            proc = _run_adb(["shell", "pm", "list", "packages"], serial=ser, timeout=5.0)
            token = re.sub(r"[^a-z0-9]", "", clean)
            for line in (proc.stdout or "").splitlines():
                p = line.replace("package:", "").strip()
                if token and token in p.lower():
                    pkg = p
                    break
        except Exception:
            pass
    if not pkg:
        return f"Could not find Android app '{app_name}'."
    _run_adb(["shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1"], serial=ser, timeout=6.0)
    return f"Opened {app_name} ({pkg}) on Android."


def android_long_press(x_norm: float, y_norm: float, duration_ms: int = 650, serial: str = "") -> str:
    """Long-press at normalized 0..1000 Android coordinates via zero-delta swipe."""
    return android_swipe(x_norm, y_norm, x_norm, y_norm, duration_ms=duration_ms, serial=serial)


def android_open_url(url: str, serial: str = "") -> str:
    """Open any URL directly on Android via ACTION_VIEW intent."""
    ser = _resolve_serial(serial)
    u = (url or "").strip()
    if not u:
        return "Empty URL."
    if not u.startswith(("http://", "https://")):
        u = "https://" + u
    _run_adb(["shell", "am", "start", "-a", "android.intent.action.VIEW", "-d", u], serial=ser, timeout=5.0)
    return f"Opened {u} on Android."


def android_clear_field(count: int = 36, serial: str = "") -> str:
    """Select all and clear the currently focused Android input field."""
    ser = _resolve_serial(serial)
    _run_adb(["shell", "input", "keyevent", "123"], serial=ser, timeout=2.0)  # MOVE_END
    _run_adb(["shell", "input", "keyevent", "--longpress", "67"], serial=ser, timeout=3.0)
    return "Cleared Android input field."


# --- FastMCP tools for OVAT Terminal / Cowork integration ---

@mcp.tool()
def android_device_status() -> str:
    """Check if an Android phone is connected over USB or Wireless ADB."""
    import json
    return json.dumps(android_status(), indent=2)


@mcp.tool()
def android_launch_app(app_name: str) -> str:
    """Open an Android app by name (e.g. WhatsApp, Chrome, YouTube, Settings, PhonePe)."""
    return android_open_app(app_name)


@mcp.tool()
def android_tap_element(name_or_x: str, y: float = -1) -> str:
    """Tap an Android UI element by visible text/label OR normalized 0..1000 coordinates."""
    if y >= 0:
        return android_tap(float(name_or_x), y)
    els = android_extract_elements()
    hit = android_find_element(els, name_or_x)
    if not hit:
        return f"Could not find '{name_or_x}' on Android screen."
    return android_tap(hit["x"], hit["y"])


@mcp.tool()
def android_input_text(text: str, press_enter: bool = False) -> str:
    """Type text on the connected Android phone."""
    return android_type(text, press_enter=press_enter)


@mcp.tool()
def android_press_key(key: str) -> str:
    """Press an Android navigation or media key: home, back, recents, enter, volume_up, volume_down, notifications."""
    return android_key(key)


if __name__ == "__main__":
    mcp.run()
