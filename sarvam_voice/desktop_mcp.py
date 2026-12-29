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

import base64
import ctypes
import glob as _glob
import io
import ipaddress
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlparse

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
_MOUSE_SPEED = "fast"  # "slow" | "normal" | "fast" (fast default for snappy Skydive clicks)
_ANNOTATIONS: list[dict] = []
_LAST_CURSOR: dict = {"x": 500, "y": 500, "at": 0.0, "label": ""}
_SOM_BUILD_LOCK = threading.Lock()
_OVERLAY_PROC: subprocess.Popen | None = None
_OVERLAY_LOCK = threading.Lock()
_OVERLAY_STYLE: dict = {"bg_color": "#ffffff", "text_color": "#0b1220", "color": "#111318"}


def set_overlay_style(bg_color: str | None = None, text_color: str | None = None,
                      color: str | None = None) -> dict:
    with _STATE_LOCK:
        if bg_color:
            _OVERLAY_STYLE["bg_color"] = bg_color[:32]
        if text_color:
            _OVERLAY_STYLE["text_color"] = text_color[:32]
        if color:
            _OVERLAY_STYLE["color"] = color[:32]
        return dict(_OVERLAY_STYLE)


def get_overlay_style() -> dict:
    with _STATE_LOCK:
        return dict(_OVERLAY_STYLE)


_MAC_OVERLAY_SWIFT = r'''
import AppKit
import Foundation

struct Ann: Codable {
    let id: Int?
    let x: Double
    let y: Double
    let w: Double?
    let h: Double?
    let label: String
    let shape: String
    let color: String
    let bg_color: String?
    let text_color: String?
    let radius: Double
    let at: Double
    let ttl: Double?
}

func hexColor(_ hex: String, alpha: CGFloat = 1.0) -> NSColor {
    var s = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
    if s.count == 3 { s = s.map { "\($0)\($0)" }.joined() }
    var val: UInt64 = 0
    Scanner(string: s).scanHexInt64(&val)
    let r = CGFloat((val >> 16) & 0xFF) / 255.0
    let g = CGFloat((val >> 8) & 0xFF) / 255.0
    let b = CGFloat(val & 0xFF) / 255.0
    return NSColor(calibratedRed: r, green: g, blue: b, alpha: alpha)
}

func drawProArrow(from p1: NSPoint, to p2: NSPoint, color: NSColor, width: CGFloat, fade: CGFloat) {
    let dx = p2.x - p1.x
    let dy = p2.y - p1.y
    let dist = max(1.0, hypot(dx, dy))
    if dist < 10.0 { return }
    let mid = NSPoint(x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5)
    let nx = -dy / dist, ny = dx / dist
    let bend: CGFloat = min(14.0, dist * 0.08)
    let ctrl = NSPoint(x: mid.x + nx * bend, y: mid.y + ny * bend)

    let shaft = NSBezierPath()
    shaft.lineCapStyle = .round
    shaft.lineJoinStyle = .round
    shaft.move(to: p1)
    shaft.curve(to: p2, controlPoint1: ctrl, controlPoint2: ctrl)

    let angle = atan2(p2.y - ctrl.y, p2.x - ctrl.x)
    let headLen: CGFloat = 9.5
    let spread: CGFloat = 0.45
    let head = NSBezierPath()
    head.lineCapStyle = .round
    head.lineJoinStyle = .round
    head.move(to: NSPoint(x: p2.x - headLen * cos(angle - spread), y: p2.y - headLen * sin(angle - spread)))
    head.line(to: p2)
    head.line(to: NSPoint(x: p2.x - headLen * cos(angle + spread), y: p2.y - headLen * sin(angle + spread)))

    let sh = NSShadow()
    sh.shadowColor = NSColor.black.withAlphaComponent(0.32 * fade)
    sh.shadowOffset = NSSize(width: 0, height: -1.5)
    sh.shadowBlurRadius = 5.0
    NSGraphicsContext.saveGraphicsState()
    sh.set()
    color.withAlphaComponent(0.95 * fade).setStroke()
    shaft.lineWidth = width
    shaft.stroke()
    head.lineWidth = width
    head.stroke()
    NSGraphicsContext.restoreGraphicsState()
}

class OverlayView: NSView {
    var items: [Ann] = []
    var holdUntil: [Int: Double] = [:]
    var customOrigin: [Int: NSPoint] = [:]
    var customWidth: [Int: CGFloat] = [:]
    var dismissedIds = Set<Int>()
    var activeCards: [(id: Int, card: NSRect, close: NSRect, resize: NSRect)] = []

    var dragId: Int? = nil
    var dragMode: String = "" // "move" or "resize"
    var dragStartPt = NSPoint.zero
    var dragStartOrigin = NSPoint.zero
    var dragStartWidth: CGFloat = 320.0

    override var acceptsFirstResponder: Bool { return true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { return true }

    func isPointOverCard(_ screenPt: NSPoint) -> Bool {
        if dragId != nil { return true }
        for c in activeCards {
            if c.card.insetBy(dx: -4, dy: -4).contains(screenPt) { return true }
        }
        return false
    }

    override func mouseDown(with event: NSEvent) {
        let pt = event.locationInWindow
        for c in activeCards.reversed() {
            if c.close.insetBy(dx: -4, dy: -4).contains(pt) {
                dismissedIds.insert(c.id)
                needsDisplay = true
                return
            }
            if c.resize.insetBy(dx: -6, dy: -6).contains(pt) {
                dragId = c.id
                dragMode = "resize"
                dragStartPt = pt
                dragStartOrigin = c.card.origin
                dragStartWidth = c.card.width
                holdUntil[c.id] = Date().timeIntervalSince1970 + 8.0
                return
            }
            if c.card.contains(pt) {
                dragId = c.id
                dragMode = "move"
                dragStartPt = pt
                dragStartOrigin = c.card.origin
                holdUntil[c.id] = Date().timeIntervalSince1970 + 8.0
                return
            }
        }
    }

    override func mouseDragged(with event: NSEvent) {
        guard let aid = dragId else { return }
        let pt = event.locationInWindow
        let dx = pt.x - dragStartPt.x
        let dy = pt.y - dragStartPt.y
        holdUntil[aid] = Date().timeIntervalSince1970 + 8.0
        if dragMode == "move" {
            let nx = max(12.0, min(bounds.width - 120.0, dragStartOrigin.x + dx))
            let ny = max(12.0, min(bounds.height - 60.0, dragStartOrigin.y + dy))
            customOrigin[aid] = NSPoint(x: nx, y: ny)
        } else if dragMode == "resize" {
            let nw = max(210.0, min(580.0, dragStartWidth + dx))
            customWidth[aid] = nw
        }
        needsDisplay = true
    }

    override func mouseUp(with event: NSEvent) {
        if let aid = dragId {
            holdUntil[aid] = Date().timeIntervalSince1970 + 4.5
        }
        dragId = nil
        dragMode = ""
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.clear.set()
        dirtyRect.fill()
        activeCards.removeAll(keepingCapacity: true)
        let now = Date().timeIntervalSince1970
        let mousePt = NSEvent.mouseLocation
        let w = bounds.width
        let h = bounds.height

        for a in items {
            let aid = a.id ?? Int(a.at * 1000)
            if dismissedIds.contains(aid) { continue }
            let baseTtl = max(0.32, a.ttl ?? 0.42)
            let baseEnd = a.at + baseTtl
            let effEnd = max(baseEnd, holdUntil[aid] ?? 0.0)
            if now >= effEnd { continue }

            let age = CGFloat(max(0.0, now - a.at))
            let cx = CGFloat(a.x / 1000.0) * w
            let cy = h - CGFloat(a.y / 1000.0) * h

            // 1. Sleek Monochrome Pro Tap Ripple (0.38s, zero clutter)
            if a.shape == "tap" {
                let prog = min(1.0, age / CGFloat(baseTtl))
                let eased = 1.0 - pow(1.0 - prog, 3.0)
                let fade = max(0.0, 1.0 - prog)
                let ringR: CGFloat = 5.0 + eased * 18.0
                let ring = NSBezierPath(ovalIn: NSRect(x: cx - ringR, y: cy - ringR, width: ringR * 2, height: ringR * 2))
                NSColor.black.withAlphaComponent(0.22 * fade).setStroke()
                ring.lineWidth = 2.6
                ring.stroke()
                NSColor.white.withAlphaComponent(0.92 * fade).setStroke()
                ring.lineWidth = 1.5
                ring.stroke()
                let dotR: CGFloat = 3.2 * (1.0 - eased * 0.45)
                let dot = NSBezierPath(ovalIn: NSRect(x: cx - dotR, y: cy - dotR, width: dotR * 2, height: dotR * 2))
                NSColor(calibratedRed: 0.07, green: 0.08, blue: 0.11, alpha: 0.85 * fade).setFill()
                dot.fill()
                continue
            }

            // 2. Ultra-Minimal Readjustable (Draggable + Resizable + Dismissible) Skydive Callout
            let targetRect: NSRect
            if let bwNorm = a.w, let bhNorm = a.h, bwNorm > 4, bhNorm > 4 {
                let rw = max(24.0, CGFloat(bwNorm / 1000.0) * w + 10.0)
                let rh = max(20.0, CGFloat(bhNorm / 1000.0) * h + 8.0)
                targetRect = NSRect(x: cx - rw * 0.5, y: cy - rh * 0.5, width: rw, height: rh)
            } else {
                let r = max(18.0, CGFloat(a.radius) * 0.72)
                targetRect = NSRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2)
            }

            var cardRect = NSRect.zero
            let bgHex = a.bg_color ?? "#ffffff"
            let txtHex = a.text_color ?? "#0b1220"

            let padL: CGFloat = 18.0, padR: CGFloat = 34.0, padY: CGFloat = 13.0
            let defaultMaxW: CGFloat = 340.0
            let topSafe: CGFloat = 46.0
            let edgeSafe: CGFloat = 24.0
            let gap: CGFloat = 34.0
            let para = NSMutableParagraphStyle()
            para.lineBreakMode = .byWordWrapping
            para.lineSpacing = 3.0
            if !a.label.isEmpty {
                let measureAttrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.systemFont(ofSize: 15.0, weight: .medium),
                    .paragraphStyle: para
                ]
                let boxW: CGFloat
                let innerW: CGFloat
                if let cw = customWidth[aid] {
                    boxW = cw
                    innerW = max(120.0, cw - padL - padR)
                } else {
                    let fb = NSAttributedString(string: a.label, attributes: measureAttrs)
                        .boundingRect(with: NSSize(width: defaultMaxW, height: 220), options: [.usesLineFragmentOrigin, .usesFontLeading])
                    innerW = min(defaultMaxW, ceil(fb.width) + 6)
                    boxW = max(180.0, innerW + padL + padR)
                }
                let textBounds = NSAttributedString(string: a.label, attributes: measureAttrs)
                    .boundingRect(with: NSSize(width: innerW, height: 260), options: [.usesLineFragmentOrigin, .usesFontLeading])
                let boxH = max(44.0, ceil(textBounds.height) + padY * 2)

                if let orig = customOrigin[aid] {
                    cardRect = NSRect(
                        x: max(12.0, min(w - boxW - 12.0, orig.x)),
                        y: max(12.0, min(h - topSafe - boxH, orig.y)),
                        width: boxW, height: boxH
                    )
                } else {
                    let clampX = { (x: CGFloat) in max(edgeSafe, min(w - boxW - edgeSafe - 16, x)) }
                    let clampY = { (y: CGFloat) in max(edgeSafe, min(h - topSafe - boxH, y)) }
                    let candBelow = NSRect(x: clampX(targetRect.midX - boxW * 0.5), y: targetRect.minY - gap - boxH, width: boxW, height: boxH)
                    let candRight = NSRect(x: targetRect.maxX + gap, y: clampY(targetRect.midY - boxH * 0.5), width: boxW, height: boxH)
                    let candLeft  = NSRect(x: targetRect.minX - gap - boxW, y: clampY(targetRect.midY - boxH * 0.5), width: boxW, height: boxH)
                    let candAbove = NSRect(x: clampX(targetRect.midX - boxW * 0.5), y: targetRect.maxY + gap, width: boxW, height: boxH)
                    let fits: (NSRect) -> Bool = { r in
                        r.minX >= edgeSafe && r.maxX <= (w - edgeSafe - 14) &&
                        r.minY >= edgeSafe && r.maxY <= (h - topSafe) &&
                        !r.insetBy(dx: -8, dy: -8).intersects(targetRect)
                    }
                    let nearTop = targetRect.maxY > (h - 150.0)
                    let order = nearTop ? [candBelow, candRight, candLeft, candAbove] : [candRight, candBelow, candLeft, candAbove]
                    if let best = order.first(where: { fits($0) }) {
                        cardRect = best
                    } else {
                        cardRect = NSRect(x: clampX(targetRect.midX - boxW * 0.5), y: clampY(targetRect.minY - gap - boxH), width: boxW, height: boxH)
                    }
                }
            }

            let isHovered = dragId == aid
                || cardRect.insetBy(dx: -8, dy: -8).contains(mousePt)
                || targetRect.insetBy(dx: -10, dy: -10).contains(mousePt)
            if isHovered {
                holdUntil[aid] = now + 1.8
            }
            let liveEnd = max(baseEnd, holdUntil[aid] ?? 0.0)
            let remaining = CGFloat(max(0.0, liveEnd - now))
            let fadeIn = min(1.0, age / 0.16)
            let fadeOut: CGFloat = isHovered ? 1.0 : min(1.0, remaining / 0.55)
            let fade = fadeIn * fadeOut

            let bgCol = hexColor(bgHex, alpha: 0.98 * fade)
            let txtCol = hexColor(txtHex, alpha: fade)
            let isWhiteCard = bgHex.lowercased() == "#ffffff" || bgHex.lowercased() == "#fff"
            let strokeCol = isWhiteCard
                ? NSColor(calibratedRed: 0.12, green: 0.45, blue: 0.96, alpha: (isHovered ? 0.96 : 0.86) * fade)
                : bgCol.withAlphaComponent((isHovered ? 1.0 : 0.92) * fade)

            // Minimal target highlight frame
            if a.shape == "box" || a.shape == "circle" || a.shape == "callout" || a.shape == "arrow" {
                let hp = a.shape == "circle"
                    ? NSBezierPath(ovalIn: targetRect)
                    : NSBezierPath(roundedRect: targetRect, xRadius: 8, yRadius: 8)
                strokeCol.withAlphaComponent((isHovered ? 0.14 : 0.07) * fade).setFill()
                hp.fill()
                let fsh = NSShadow()
                fsh.shadowColor = NSColor.black.withAlphaComponent(0.24 * fade)
                fsh.shadowOffset = NSSize(width: 0, height: -1)
                fsh.shadowBlurRadius = 6
                NSGraphicsContext.saveGraphicsState()
                fsh.set()
                strokeCol.setStroke()
                hp.lineWidth = isHovered ? 2.2 : 1.8
                hp.stroke()
                NSGraphicsContext.restoreGraphicsState()
            }

            if !a.label.isEmpty {
                let closeRect = NSRect(x: cardRect.maxX - 24, y: cardRect.maxY - 24, width: 18, height: 18)
                let resizeRect = NSRect(x: cardRect.maxX - 16, y: cardRect.minY + 2, width: 14, height: 14)
                activeCards.append((id: aid, card: cardRect, close: closeRect, resize: resizeRect))

                let charsToShow = max(1, min(a.label.count, Int(age * 70.0) + 1))
                let visibleStr = String(a.label.prefix(charsToShow))
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.systemFont(ofSize: 15.0, weight: .medium),
                    .foregroundColor: txtCol,
                    .paragraphStyle: para
                ]
                let visAttr = NSAttributedString(string: visibleStr, attributes: attrs)

                let shadow = NSShadow()
                shadow.shadowColor = NSColor.black.withAlphaComponent(0.20 * fade)
                shadow.shadowOffset = NSSize(width: 0, height: -5)
                shadow.shadowBlurRadius = 18
                NSGraphicsContext.saveGraphicsState()
                shadow.set()
                let card = NSBezierPath(roundedRect: cardRect, xRadius: 15, yRadius: 15)
                bgCol.setFill()
                card.fill()
                NSGraphicsContext.restoreGraphicsState()

                NSColor.black.withAlphaComponent((isHovered ? 0.18 : 0.08) * fade).setStroke()
                let border = NSBezierPath(roundedRect: cardRect, xRadius: 15, yRadius: 15)
                border.lineWidth = isHovered ? 1.1 : 0.75
                border.stroke()

                // Live-tracking arrow from nearest card edge to nearest target edge (updates smoothly while dragging!)
                if a.shape != "bubble" && !cardRect.insetBy(dx: -6, dy: -6).intersects(targetRect) {
                    let dx = targetRect.midX - cardRect.midX
                    let dy = targetRect.midY - cardRect.midY
                    let pFrom: NSPoint
                    let pTo: NSPoint
                    if abs(dy) > abs(dx) * 0.72 {
                        if dy > 0 {
                            pFrom = NSPoint(x: max(cardRect.minX + 18, min(cardRect.maxX - 18, targetRect.midX)), y: cardRect.maxY + 5)
                            pTo = NSPoint(x: targetRect.midX, y: targetRect.minY - 7)
                        } else {
                            pFrom = NSPoint(x: max(cardRect.minX + 18, min(cardRect.maxX - 18, targetRect.midX)), y: cardRect.minY - 5)
                            pTo = NSPoint(x: targetRect.midX, y: targetRect.maxY + 7)
                        }
                    } else if dx > 0 {
                        pFrom = NSPoint(x: cardRect.maxX + 5, y: max(cardRect.minY + 14, min(cardRect.maxY - 14, targetRect.midY)))
                        pTo = NSPoint(x: targetRect.minX - 7, y: targetRect.midY)
                    } else {
                        pFrom = NSPoint(x: cardRect.minX - 5, y: max(cardRect.minY + 14, min(cardRect.maxY - 14, targetRect.midY)))
                        pTo = NSPoint(x: targetRect.maxX + 7, y: targetRect.midY)
                    }
                    drawProArrow(from: pFrom, to: pTo, color: strokeCol, width: 2.0, fade: fade)
                }

                visAttr.draw(in: NSRect(x: cardRect.minX + padL, y: cardRect.minY + padY - 1, width: cardRect.width - padL - padR, height: cardRect.height - padY * 2 + 4))

                // Subtle close (x) button top-right
                let closeHover = closeRect.contains(mousePt)
                if closeHover {
                    txtCol.withAlphaComponent(0.12 * fade).setFill()
                    NSBezierPath(ovalIn: closeRect).fill()
                }
                let xPath = NSBezierPath()
                xPath.lineCapStyle = .round
                xPath.move(to: NSPoint(x: closeRect.midX - 3.5, y: closeRect.midY - 3.5))
                xPath.line(to: NSPoint(x: closeRect.midX + 3.5, y: closeRect.midY + 3.5))
                xPath.move(to: NSPoint(x: closeRect.midX + 3.5, y: closeRect.midY - 3.5))
                xPath.line(to: NSPoint(x: closeRect.midX - 3.5, y: closeRect.midY + 3.5))
                txtCol.withAlphaComponent((closeHover ? 0.85 : 0.36) * fade).setStroke()
                xPath.lineWidth = 1.4
                xPath.stroke()

                // Subtle bottom-right resize grip
                let gripPath = NSBezierPath()
                gripPath.lineCapStyle = .round
                gripPath.move(to: NSPoint(x: resizeRect.minX + 3, y: resizeRect.minY + 3))
                gripPath.line(to: NSPoint(x: resizeRect.maxX - 3, y: resizeRect.maxY - 3))
                gripPath.move(to: NSPoint(x: resizeRect.minX + 7.5, y: resizeRect.minY + 3))
                gripPath.line(to: NSPoint(x: resizeRect.maxX - 3, y: resizeRect.maxY - 7.5))
                txtCol.withAlphaComponent((isHovered ? 0.38 : 0.18) * fade).setStroke()
                gripPath.lineWidth = 1.2
                gripPath.stroke()
            }
        }
    }
}

let jsonPath = CommandLine.arguments.count >= 2 ? CommandLine.arguments[1] : ""
let pidPath = CommandLine.arguments.count >= 3 ? CommandLine.arguments[2] : ""
let myPid = String(getpid())
if !pidPath.isEmpty {
    try? myPid.write(toFile: pidPath, atomically: true, encoding: .utf8)
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let frame = NSScreen.main?.frame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
let win = NSWindow(contentRect: frame, styleMask: .borderless, backing: .buffered, defer: false)
win.isOpaque = false
win.backgroundColor = .clear
win.hasShadow = false
win.ignoresMouseEvents = true
win.level = .screenSaver
win.sharingType = .none // 100% visible to user, 100% invisible to screencapture!
win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
let view = OverlayView(frame: frame)
win.contentView = view
win.orderFrontRegardless()

Timer.scheduledTimer(withTimeInterval: 0.033, repeats: true) { _ in
    // Self-exit immediately if a newer singleton overlay replaced us!
    if !pidPath.isEmpty,
       let livePid = try? String(contentsOfFile: pidPath, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
       !livePid.isEmpty && livePid != myPid {
        exit(0)
    }
    if let data = try? Data(contentsOf: URL(fileURLWithPath: jsonPath)),
       let parsed = try? JSONDecoder().decode([Ann].self, from: data) {
        view.items = parsed
    }
    // Click-through everywhere EXCEPT over an active drawn card (so cards are draggable, resizable & dismissible!)
    let overCard = view.isPointOverCard(NSEvent.mouseLocation)
    if win.ignoresMouseEvents == overCard {
        win.ignoresMouseEvents = !overCard
    }
    view.needsDisplay = true
}
app.run()
'''


def _sync_native_overlay(items: list[dict]) -> None:
    """Write live Skydive annotations to the singleton native macOS screen overlay."""
    if not IS_MAC or not _enabled():
        return
    try:
        cache_dir = ROOT / ".cache"
        cache_dir.mkdir(exist_ok=True)
        json_path = cache_dir / "skydive_overlay.json"
        pid_path = cache_dir / "skydive_overlay.pid"
        payload = [
            {
                "id": int(a.get("id", 0)),
                "x": float(a.get("x", 500)),
                "y": float(a.get("y", 500)),
                "w": float(a["w"]) if a.get("w") is not None else None,
                "h": float(a["h"]) if a.get("h") is not None else None,
                "label": str(a.get("label", ""))[:160],
                "shape": str(a.get("shape", "tap")),
                "color": str(a.get("color", "#111318")),
                "bg_color": str(a.get("bg_color", "#ffffff")),
                "text_color": str(a.get("text_color", "#0b1220")),
                "radius": float(a.get("radius", 30)),
                "at": float(a.get("at", time.time())),
                "ttl": float(a.get("ttl", 0.42)),
            }
            for a in items[-2:]
        ]
        json_path.write_text(json.dumps(payload), encoding="utf-8")
        if not payload:
            return

        def _ensure_daemon() -> None:
            global _OVERLAY_PROC
            with _OVERLAY_LOCK:
                bin_path = cache_dir / "skydive_overlay"
                src_path = cache_dir / "skydive_overlay.swift"
                needs_build = not (bin_path.exists() and src_path.exists() and src_path.read_text("utf-8") == _MAC_OVERLAY_SWIFT)
                if needs_build:
                    _run(["pkill", "-9", "-f", "skydive_overlay"], timeout=2.0)
                    _OVERLAY_PROC = None
                    src_path.write_text(_MAC_OVERLAY_SWIFT, encoding="utf-8")
                    rc, _, _ = _run(["swiftc", "-Onone", str(src_path), "-o", str(bin_path)], timeout=22.0)
                    if rc != 0 or not bin_path.exists():
                        return
                # Reuse existing healthy singleton PID if already running the current binary
                if not needs_build and pid_path.exists():
                    try:
                        live_pid = int(pid_path.read_text("utf-8").strip())
                        if psutil.pid_exists(live_pid):
                            return
                    except Exception:
                        pass
                if _OVERLAY_PROC is not None and _OVERLAY_PROC.poll() is None:
                    return
                # Kill any orphaned older overlay processes before spawning the single active instance!
                _run(["pkill", "-9", "-f", "skydive_overlay"], timeout=2.0)
                try:
                    _OVERLAY_PROC = subprocess.Popen(
                        [str(bin_path), str(json_path), str(pid_path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                except Exception:
                    pass

        threading.Thread(target=_ensure_daemon, daemon=True).start()
    except Exception:
        pass


def prewarm_helpers() -> None:
    """Pre-compile native macOS Set-of-Mark and Write-On Overlay binaries in background."""
    if not IS_MAC or not _enabled():
        return
    def _warm() -> None:
        try:
            _ensure_mac_som_binary()
            cache_dir = ROOT / ".cache"
            cache_dir.mkdir(exist_ok=True)
            bin_path = cache_dir / "skydive_overlay"
            src_path = cache_dir / "skydive_overlay.swift"
            if not (bin_path.exists() and src_path.exists() and src_path.read_text("utf-8") == _MAC_OVERLAY_SWIFT):
                src_path.write_text(_MAC_OVERLAY_SWIFT, encoding="utf-8")
                _run(["swiftc", "-Onone", str(src_path), "-o", str(bin_path)], timeout=22.0)
        except Exception:
            pass
    threading.Thread(target=_warm, daemon=True).start()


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


def add_annotation(x: float, y: float, label: str = "", shape: str = "tap",
                   color: str | None = None, bg_color: str | None = None,
                   text_color: str | None = None, radius: int = 34,
                   ttl: float | None = None, w: float | None = None,
                   h: float | None = None) -> dict:
    """Add an on-screen visual overlay annotation (normalized 0..1000 coords).
    - shape='tap': brief 0.38s sleek monochrome click pulse (zero clutter)
    - shape='bubble'/'callout'/'arrow'/'circle'/'box': OpenAI Skydive write-on text card + hover-to-pin"""
    st = get_overlay_style()
    valid_shapes = ("tap", "bubble", "circle", "box", "arrow", "callout")
    sh = shape if shape in valid_shapes else "tap"
    eff_ttl = float(ttl) if ttl is not None else (0.38 if sh == "tap" else 6.5)
    item = {
        "id": int(time.time() * 1000) % 10_000_000,
        "x": round(max(0.0, min(1000.0, float(x))), 1),
        "y": round(max(0.0, min(1000.0, float(y))), 1),
        "w": round(max(8.0, min(900.0, float(w))), 1) if w is not None else None,
        "h": round(max(8.0, min(900.0, float(h))), 1) if h is not None else None,
        "label": (label or "").strip()[:160],
        "shape": sh,
        "color": (color or st["color"])[:32],
        "bg_color": (bg_color or st["bg_color"])[:32],
        "text_color": (text_color or st["text_color"])[:32],
        "radius": max(14, min(140, int(radius))),
        "ttl": max(0.32, min(15.0, eff_ttl)),
        "at": time.time(),
    }
    with _STATE_LOCK:
        # Keep only active non-expired annotations AND replace prior callout boxes so
        # overlapping duplicate boxes NEVER pile up on screen!
        now_t = time.time()
        _ANNOTATIONS[:] = [a for a in _ANNOTATIONS if now_t - float(a.get("at", 0)) < float(a.get("ttl", 1.5))]
        if sh == "tap":
            _ANNOTATIONS[:] = [a for a in _ANNOTATIONS if a.get("shape") != "tap"]
        else:
            _ANNOTATIONS[:] = [a for a in _ANNOTATIONS if a.get("shape") == "tap"]
        _ANNOTATIONS.append(item)
        if len(_ANNOTATIONS) > 3:
            del _ANNOTATIONS[:-3]
        _LAST_CURSOR.update({"x": item["x"], "y": item["y"], "at": item["at"], "label": item["label"]})
        snapshot = list(_ANNOTATIONS)
    _sync_native_overlay(snapshot)
    return item


def get_annotations() -> list[dict]:
    with _STATE_LOCK:
        return list(_ANNOTATIONS)


def clear_annotations() -> None:
    with _STATE_LOCK:
        _ANNOTATIONS.clear()
    _sync_native_overlay([])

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
    "visual studio code": "Visual Studio Code",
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
    "microsoft edge": "msedge",
    "notepad": "notepad",
    "notes": "notepad",
    "calculator": "calc",
    "calc": "calc",
    "explorer": "explorer",
    "file explorer": "explorer",
    "files": "explorer",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "code": "code",
    "terminal": "wt",
    "windows terminal": "wt",
    "cmd": "cmd",
    "command prompt": "cmd",
    "powershell": "powershell",
    "task manager": "taskmgr",
    "control panel": "control",
    "registry editor": "regedit",
    "regedit": "regedit",
    "settings": "ms-settings:",
    "paint": "mspaint",
    "spotify": "spotify",
}


def _enabled() -> bool:
    return os.environ.get("DESKTOP_CONTROL", "1").strip().lower() not in ("0", "false", "no", "off")


def _safe_demo() -> bool:
    """When DESKTOP_SAFE_DEMO=1 (public demo host), allow live Skydive browser
    control (Chrome/Chromium/Edge + Notepad/Calculator) while strictly blocking
    PowerShell, CMD, Settings, File Explorer, host files, taskbar, and internal URLs."""
    return os.environ.get("DESKTOP_SAFE_DEMO", "0").strip().lower() in ("1", "true", "yes")


_SAFE_DEMO_APP_ALLOW = {
    "chrome", "google chrome", "chromium", "edge", "msedge", "microsoft edge",
    "browser", "safari", "notepad", "notes", "calculator", "calc",
}
_SAFE_DEMO_FRONT_ALLOW = (
    "chrome", "chromium", "msedge", "edge", "safari", "notepad", "calc", "applicationframehost",
)
_SAFE_DEMO_SHORTCUT_ALLOW = {
    "ctrl+t", "ctrl+w", "ctrl+r", "ctrl+l", "ctrl+a", "ctrl+c", "ctrl+v",
    "ctrl+z", "ctrl+y", "ctrl+f", "ctrl+tab", "ctrl+shift+tab", "ctrl+shift+t",
    "cmd+t", "cmd+w", "cmd+r", "cmd+l", "cmd+a", "cmd+c", "cmd+v", "cmd+z", "cmd+f",
    "cmd+[", "cmd+]", "cmd+shift+t",
    "alt+left", "alt+right", "enter", "return", "escape", "esc", "tab", "space",
    "backspace", "up", "down", "left", "right", "home", "end", "pageup", "pagedown",
}


def _safe_demo_url_ok(url: str) -> tuple[bool, str]:
    """Validate that a URL is safe public http(s) for public Skydive demos."""
    try:
        p = urlparse(url)
    except Exception:
        return False, "Invalid URL."
    if p.scheme not in ("http", "https"):
        return False, f"Safe Demo mode allows http/https web URLs only (blocked '{p.scheme}://')."
    host = (p.hostname or "").strip().lower()
    if not host or host in ("localhost", "0.0.0.0") or host.endswith((".localhost", ".local", ".internal")):
        return False, "Safe Demo mode blocks local/internal network addresses."
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Safe Demo mode blocks private IP addresses."
    except ValueError:
        pass
    return True, ""


def _find_win_browser() -> str | None:
    """Locate the best Chrome / Playwright Chromium / Edge executable on Windows."""
    if not IS_WIN:
        return None
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]
    pw_hits = sorted(
        _glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\ms-playwright\chromium*\chrome-win*\chrome.exe")),
        reverse=True,
    )
    candidates.extend(pw_hits)
    candidates.extend([
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ])
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    for name in ("chrome", "msedge"):
        w = shutil.which(name)
        if w:
            return w
    return None


def _win_focus_browser() -> None:
    """Bring an open Chrome/Chromium/Edge window to foreground & maximize cleanly."""
    if not IS_WIN:
        return
    _powershell(
        "Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; "
        "public class BF { [DllImport(\"user32.dll\")] public static extern bool SetForegroundWindow(IntPtr h); "
        "[DllImport(\"user32.dll\")] public static extern bool ShowWindow(IntPtr h, int n); }'; "
        "$p = Get-Process -Name chrome,msedge -ErrorAction SilentlyContinue | "
        "Where-Object {$_.MainWindowHandle -ne 0} | Select-Object -First 1; "
        "if ($p) { [void][BF]::ShowWindow($p.MainWindowHandle, 3); [void][BF]::SetForegroundWindow($p.MainWindowHandle) }",
        timeout=3.0,
    )


def _win_launch_browser(url: str = "") -> str:
    """Launch or open a tab in Windows Chrome/Chromium/Edge cleanly.
    In DESKTOP_SAFE_DEMO=1, always isolates into a clean zero-cookie demo profile."""
    exe = _find_win_browser()
    target_url = (url or "https://www.google.com").strip()
    if not exe:
        _powershell(f"Start-Process '{target_url.replace(chr(39), chr(39)*2)}'", timeout=4.0)
        return f"Opened {target_url}."
    args = [exe]
    if _safe_demo():
        data_root = Path(os.environ.get("SASAYAKU_DATA_DIR") or (ROOT / "work" / "public-data"))
        prof = (data_root / "skydive_browser_profile").resolve()
        prof.mkdir(parents=True, exist_ok=True)
        args.extend([
            f"--user-data-dir={prof}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--start-maximized",
        ])
    else:
        args.append("--start-maximized")
    if url:
        args.append(target_url)
    try:
        subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        return f"Could not launch browser: {exc}"
    time.sleep(0.55)
    _win_focus_browser()
    br_name = "Edge" if "msedge" in exe.lower() else "Chrome"
    return f"Opened {target_url} in {br_name}." if url else f"Opened {br_name}."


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


_LAST_GOOD_SCREEN: bytes | None = None

KNOWN_WEB_DESTINATIONS: dict[str, str] = {
    "chatgpt": "https://chatgpt.com",
    "chat gpt": "https://chatgpt.com",
    "gpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "perplexity": "https://www.perplexity.ai",
    "google": "https://www.google.com",
    "youtube": "https://www.youtube.com",
    "amazon": "https://www.amazon.in",
    "amazon.in": "https://www.amazon.in",
    "amazon.com": "https://www.amazon.com",
    "flipkart": "https://www.flipkart.com",
    "wikipedia": "https://en.wikipedia.org",
    "reddit": "https://www.reddit.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "monkeytype": "https://monkeytype.com",
    "x": "https://x.com",
    "twitter": "https://x.com",
    "whatsapp web": "https://web.whatsapp.com",
    "linkedin": "https://www.linkedin.com",
    "notion": "https://www.notion.so",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "calendar": "https://calendar.google.com",
    "maps": "https://maps.google.com",
    "sarvam": "https://www.sarvam.ai",
}

_CHROMIUM_MAC_BROWSERS = ("Google Chrome", "Arc", "Brave Browser", "Microsoft Edge")


def frame_diff_score(jpg_a: bytes | None, jpg_b: bytes | None) -> float:
    """Ultra-fast (<3ms) 16x16 perceptual visual delta between two screenshots (0.0..1.0).
    Lets Skydive detect instantly if an action actually changed the screen without API waste."""
    if not jpg_a or not jpg_b:
        return 1.0
    try:
        from PIL import Image
        a = Image.open(io.BytesIO(jpg_a)).convert("L").resize((16, 16)).tobytes()
        b = Image.open(io.BytesIO(jpg_b)).convert("L").resize((16, 16)).tobytes()
        return round(sum(abs(x - y) for x, y in zip(a, b)) / (len(a) * 255.0), 4)
    except Exception:
        return 1.0


_MAC_WIN_SWIFT = r'''
import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

func axAttr(_ el: AXUIElement, _ attr: String) -> AnyObject? {
    var val: AnyObject?
    if AXUIElementCopyAttributeValue(el, attr as CFString, &val) == .success { return val }
    return nil
}

let cmd = CommandLine.arguments.count >= 2 ? CommandLine.arguments[1] : "list"
let query = CommandLine.arguments.count >= 3 ? CommandLine.arguments[2].lowercased() : ""

if cmd == "frontbounds" {
    let frontName = NSWorkspace.shared.frontmostApplication?.localizedName ?? ""
    let optsB = CGWindowListOption([.optionOnScreenOnly, .excludeDesktopElements])
    let wList = (CGWindowListCopyWindowInfo(optsB, kCGNullWindowID) as? [[String: Any]]) ?? []
    var best: [String: Any] = ["ok": false]
    for pass in 0..<2 {
        for w in wList {
            let layer = (w[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 99
            let owner = (w[kCGWindowOwnerName as String] as? String) ?? ""
            if layer != 0 || owner == "WindowManager" || owner == "Dock" || owner == "Control Center" { continue }
            if pass == 0 && !frontName.isEmpty && owner != frontName { continue }
            if let b = w[kCGWindowBounds as String] as? [String: Any] {
                let ww = (b["Width"] as? NSNumber)?.intValue ?? 0
                let wh = (b["Height"] as? NSNumber)?.intValue ?? 0
                if ww > 260 && wh > 200 {
                    best = [
                        "ok": true, "owner": owner,
                        "x": (b["X"] as? NSNumber)?.intValue ?? 0,
                        "y": (b["Y"] as? NSNumber)?.intValue ?? 0,
                        "w": ww, "h": wh,
                    ]
                    break
                }
            }
        }
        if (best["ok"] as? Bool) == true { break }
    }
    if let data = try? JSONSerialization.data(withJSONObject: best), let s = String(data: data, encoding: .utf8) {
        print(s)
    } else {
        print("{\"ok\":false}")
    }
    exit(0)
}

if cmd == "focused" {
    let frontApp = NSWorkspace.shared.frontmostApplication
    let appName = frontApp?.localizedName ?? ""
    let pid = frontApp?.processIdentifier ?? 0
    var out: [String: Any] = [
        "ok": false, "app": appName, "pid": pid,
        "role": "", "subrole": "", "title": "", "desc": "",
        "placeholder": "", "dom_classes": "", "editable": false,
        "x": -1, "y": -1, "w": 0, "h": 0,
    ]
    var focusedObj: AnyObject?
    let sysWide = AXUIElementCreateSystemWide()
    var got: AXError = .failure
    if pid > 0 {
        let appEl = AXUIElementCreateApplication(pid)
        got = AXUIElementCopyAttributeValue(appEl, kAXFocusedUIElementAttribute as CFString, &focusedObj)
        if got != .success {
            AXUIElementSetAttributeValue(appEl, "AXManualAccessibility" as CFString, kCFBooleanTrue)
            AXUIElementSetAttributeValue(appEl, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
            usleep(60_000)
            got = AXUIElementCopyAttributeValue(appEl, kAXFocusedUIElementAttribute as CFString, &focusedObj)
        }
    }
    if got != .success {
        got = AXUIElementCopyAttributeValue(sysWide, kAXFocusedUIElementAttribute as CFString, &focusedObj)
    }
    if got == .success, let elObj = focusedObj {
        let el = elObj as! AXUIElement
        let role = (axAttr(el, kAXRoleAttribute) as? String) ?? ""
        let subrole = (axAttr(el, kAXSubroleAttribute) as? String) ?? ""
        let title = (axAttr(el, kAXTitleAttribute) as? String) ?? ""
        let desc = (axAttr(el, kAXDescriptionAttribute) as? String) ?? ""
        let ph = (axAttr(el, "AXPlaceholderValue") as? String) ?? ""
        let domArr = (axAttr(el, "AXDOMClassList") as? [String]) ?? []
        let domStr = domArr.joined(separator: " ")
        let editableAttr = (axAttr(el, "AXEditable") as? Bool) ?? false
        let lowDom = domStr.lowercased()
        let lowMeta = (title + " " + desc + " " + ph + " " + domStr).lowercased()
        let isTextRole = role == "AXTextArea" || role == "AXTextField" || role == "AXSearchField" || role == "AXComboBox"
        let isEditable = isTextRole || editableAttr || lowDom.contains("inputarea") || lowDom.contains("xterm-helper-textarea") || lowDom.contains("prosemirror") || lowMeta.contains("editor content")
        out["ok"] = true
        out["role"] = role
        out["subrole"] = subrole
        out["title"] = String(title.prefix(80))
        out["desc"] = String(desc.prefix(120))
        out["placeholder"] = String(ph.prefix(80))
        out["dom_classes"] = String(domStr.prefix(140))
        out["editable"] = isEditable
        var pos = CGPoint.zero
        var sz = CGSize.zero
        if let pVal = axAttr(el, kAXPositionAttribute), CFGetTypeID(pVal) == AXValueGetTypeID() {
            AXValueGetValue(pVal as! AXValue, .cgPoint, &pos)
        }
        if let sVal = axAttr(el, kAXSizeAttribute), CFGetTypeID(sVal) == AXValueGetTypeID() {
            AXValueGetValue(sVal as! AXValue, .cgSize, &sz)
        }
        let scr = CGDisplayBounds(CGMainDisplayID())
        if scr.width > 0 && scr.height > 0 && (sz.width > 0 || sz.height > 0) {
            out["x"] = Int(round(((pos.x + sz.width / 2.0) / scr.width) * 1000.0))
            out["y"] = Int(round(((pos.y + sz.height / 2.0) / scr.height) * 1000.0))
            out["w"] = Int(round((sz.width / scr.width) * 1000.0))
            out["h"] = Int(round((sz.height / scr.height) * 1000.0))
        }
    }
    if let data = try? JSONSerialization.data(withJSONObject: out), let s = String(data: data, encoding: .utf8) {
        print(s)
    } else {
        print("{\"ok\":false}")
    }
    exit(0)
}

let opts = CGWindowListOption([.optionAll, .excludeDesktopElements])
let winList = (CGWindowListCopyWindowInfo(opts, kCGNullWindowID) as? [[String: Any]]) ?? []

var items: [[String: Any]] = []
var seenPidWin = Set<String>()

for w in winList {
    let layer = (w[kCGWindowLayer as String] as? Int) ?? 99
    if layer != 0 { continue }
    let owner = (w[kCGWindowOwnerName as String] as? String) ?? ""
    let title = (w[kCGWindowName as String] as? String) ?? ""
    let pid = (w[kCGWindowOwnerPID as String] as? Int32) ?? 0
    if owner.isEmpty || title.isEmpty || pid <= 0 { continue }
    let key = "\(pid):\(title)"
    if seenPidWin.contains(key) { continue }
    seenPidWin.insert(key)
    let isBrowser = owner.contains("Chrome") || owner.contains("Safari") || owner.contains("Arc") || owner.contains("Brave") || owner.contains("Edge")
    items.append(["pid": pid, "browser": owner, "title": String(title.prefix(90)), "url": "", "window": 1, "index": 0, "active": false, "is_browser": isBrowser])
}

// Inspect AXTab / AXRadioButton tab strips of every running browser PID that owns windows!
var browserPids = Set<Int32>()
for it in items {
    if (it["is_browser"] as? Bool) == true, let p = it["pid"] as? Int32 { browserPids.insert(p) }
}

var tabItems: [[String: Any]] = []
var focusTargetPid: Int32 = 0
var focusTargetTab: AXUIElement? = nil
var focusTargetWin: AXUIElement? = nil
var focusTitle = ""

for pid in browserPids {
    let appEl = AXUIElementCreateApplication(pid)
    let owner = NSRunningApplication(processIdentifier: pid)?.localizedName ?? "Chrome"
    let wins = (axAttr(appEl, kAXWindowsAttribute) as? [AXUIElement]) ?? []
    for (wi, win) in wins.enumerated() {
        let wTitle = (axAttr(win, kAXTitleAttribute) as? String) ?? ""
        if !query.isEmpty && focusTargetPid == 0 && wTitle.lowercased().contains(query) {
            focusTargetPid = pid
            focusTargetWin = win
            focusTitle = wTitle
        }
        // BFS up to depth 5 to find AXTabGroup tabs cleanly
        var q: [(AXUIElement, Int)] = [(win, 0)]
        var qi = 0
        var tabIdx = 0
        while qi < q.count && qi < 180 {
            let (el, d) = q[qi]; qi += 1
            let role = (axAttr(el, kAXRoleAttribute) as? String) ?? ""
            let sub = (axAttr(el, kAXSubroleAttribute) as? String) ?? ""
            if sub == "AXTabButton" || role == "AXTab" {
                let t = ((axAttr(el, kAXTitleAttribute) as? String) ?? (axAttr(el, kAXDescriptionAttribute) as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                if !t.isEmpty {
                    tabIdx += 1
                    let sel = (axAttr(el, kAXValueAttribute) as? Int) == 1
                    tabItems.append(["pid": pid, "browser": owner, "window": wi + 1, "index": tabIdx, "active": sel, "title": String(t.prefix(90)), "url": ""])
                    if !query.isEmpty && t.lowercased().contains(query) {
                        focusTargetPid = pid
                        focusTargetWin = win
                        focusTargetTab = el
                        focusTitle = t
                    }
                }
                continue
            }
            if d < 5, let kids = axAttr(el, kAXChildrenAttribute) as? [AXUIElement] {
                for k in kids.prefix(40) { q.append((k, d + 1)) }
            }
        }
    }
}

if cmd == "focus" {
    if focusTargetPid == 0 {
        for it in items {
            let t = ((it["title"] as? String) ?? "").lowercased()
            let b = ((it["browser"] as? String) ?? "").lowercased()
            if !query.isEmpty && (t.contains(query) || b.contains(query)), let p = it["pid"] as? Int32 {
                focusTargetPid = p
                focusTitle = (it["title"] as? String) ?? b
                break
            }
        }
    }
    if focusTargetPid > 0 {
        NSRunningApplication(processIdentifier: focusTargetPid)?.activate(options: [.activateIgnoringOtherApps])
        if let win = focusTargetWin {
            AXUIElementPerformAction(win, kAXRaiseAction as CFString)
        }
        if let tab = focusTargetTab {
            AXUIElementPerformAction(tab, kAXPressAction as CFString)
        }
        let out: [String: Any] = ["ok": true, "pid": focusTargetPid, "title": focusTitle]
        if let data = try? JSONSerialization.data(withJSONObject: out), let s = String(data: data, encoding: .utf8) { print(s) }
    } else {
        print("{\"ok\":false}")
    }
} else {
    let combined = tabItems.isEmpty ? items.filter { ($0["is_browser"] as? Bool) == true } : tabItems
    if let data = try? JSONSerialization.data(withJSONObject: combined), let s = String(data: data, encoding: .utf8) { print(s) } else { print("[]") }
}
'''

_WIN_BUILD_LOCK = threading.Lock()


def _ensure_mac_win_binary() -> Path | None:
    if not IS_MAC:
        return None
    cache_dir = ROOT / ".cache"
    cache_dir.mkdir(exist_ok=True)
    bin_path = cache_dir / "skydive_win"
    src_path = cache_dir / "skydive_win.swift"
    with _WIN_BUILD_LOCK:
        if bin_path.exists() and src_path.exists() and src_path.read_text("utf-8") == _MAC_WIN_SWIFT:
            return bin_path
        try:
            src_path.write_text(_MAC_WIN_SWIFT, encoding="utf-8")
            rc, _, _ = _run(["swiftc", "-Onone", str(src_path), "-o", str(bin_path)], timeout=20.0)
            return bin_path if rc == 0 and bin_path.exists() else None
        except Exception:
            return None


def get_focused_element() -> dict:
    """Fast (<20ms) OS accessibility check of the currently focused UI element.
    Prevents typing code into sidebars, Explorer trees, or file-rename boxes!"""
    base = {
        "ok": False, "app": "", "role": "", "subrole": "", "title": "",
        "desc": "", "placeholder": "", "dom_classes": "", "editable": False,
        "x": -1, "y": -1, "w": 0, "h": 0, "hazard": "",
    }
    if IS_MAC:
        win_bin = _ensure_mac_win_binary()
        if win_bin:
            rc, out, _ = _run([str(win_bin), "focused"], timeout=1.5)
            if rc == 0 and out:
                try:
                    data = json.loads(out)
                    if isinstance(data, dict):
                        base.update(data)
                except Exception:
                    pass
    elif IS_WIN:
        ps = (
            "Add-Type -AssemblyName UIAutomationClient; "
            "$el = [System.Windows.Automation.AutomationElement]::FocusedElement; "
            "if ($el) { $c = $el.Current; $r = $c.BoundingRectangle; "
            "@{ok=$true; role=$c.ControlType.ProgrammaticName; title=$c.Name; "
            "desc=$c.ClassName; editable=($c.ControlType.ProgrammaticName -match 'Edit|Document'); "
            "x=[int]$r.X; y=[int]$r.Y; w=[int]$r.Width; h=[int]$r.Height} | ConvertTo-Json -Compress }"
        )
        out = _powershell(ps, timeout=2.0)
        if out:
            try:
                data = json.loads(out)
                if isinstance(data, dict):
                    base.update(data)
            except Exception:
                pass
    # Classify common focus hazards (Explorer sidebar, file-rename box, non-editable tree/list)
    role = str(base.get("role") or "")
    meta = " ".join(str(base.get(k) or "") for k in ("title", "desc", "placeholder", "dom_classes")).lower()
    app_low = str(base.get("app") or "").lower()
    fx = int(base.get("x", -1) or -1)
    fw = int(base.get("w", 0) or 0)
    fh = int(base.get("h", 0) or 0)
    if any(k in meta for k in ("type file name", "file name", "rename", "explorer-item-input")):
        base["hazard"] = "file_rename_input"
    elif role in ("AXOutline", "AXRow", "AXTable", "AXList", "AXCell", "ControlType.TreeItem", "ControlType.Tree") or "explorer-folders-view" in meta or "files explorer" in meta:
        base["hazard"] = "sidebar_tree"
    elif any(k in app_low for k in ("code", "cursor", "windsurf")) and role == "AXTextField" and fx >= 0 and fx < 260 and fh > 0 and fh < 45:
        base["hazard"] = "sidebar_rename_or_filter"
    elif base.get("ok") and not base.get("editable") and role in ("AXButton", "AXTabButton", "AXMenuItem", "AXToolbar", "AXWindow", "AXStaticText", "AXImage"):
        base["hazard"] = "non_editable_control"
    return base


def _atomic_paste_text(text: str) -> bool:
    """Paste multiline text atomically via the OS clipboard (preserving and restoring
    the user's existing clipboard). Avoids IDE auto-indent doubling and auto-bracket
    duplication when entering multi-line source code!"""
    if IS_MAC:
        prev_clip: bytes | None = None
        try:
            r_get = subprocess.run(["pbpaste"], capture_output=True, timeout=1.5)
            if r_get.returncode == 0:
                prev_clip = r_get.stdout
        except Exception:
            prev_clip = None
        try:
            r_set = subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=1.5)
            if r_set.returncode != 0:
                return False
            time.sleep(0.04)
            _osascript('tell application "System Events" to keystroke "v" using {command down}', timeout=3.0)
            time.sleep(0.14)
            return True
        except Exception:
            return False
        finally:
            if prev_clip is not None:
                try:
                    subprocess.run(["pbcopy"], input=prev_clip, timeout=1.5)
                except Exception:
                    pass
    if IS_WIN:
        try:
            b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
            ps = (
                "$prev = Get-Clipboard -Raw -ErrorAction SilentlyContinue; "
                f"$txt = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{b64}')); "
                "Set-Clipboard -Value $txt; Start-Sleep -Milliseconds 50; "
                "Add-Type -AssemblyName System.Windows.Forms; "
                "[System.Windows.Forms.SendKeys]::SendWait('^v'); "
                "Start-Sleep -Milliseconds 140; "
                "if ($null -ne $prev) { Set-Clipboard -Value $prev }"
            )
            _powershell(ps, timeout=4.0)
            return True
        except Exception:
            return False
    return False


def list_browser_tabs() -> list[dict]:
    """Comet-style native browser tab discovery (<80ms, zero Vision tokens).
    Uses compiled macOS CGWindowList/AXUIElement helper (handles multiple Chrome
    PIDs & Spaces cleanly without 2s AppleScript stalls!) or Windows UIAutomation."""
    tabs: list[dict] = []
    if IS_MAC:
        # 1. Fast native CGWindowList + AXUIElement multi-PID tab & window scanner (~70ms!)
        win_bin = _ensure_mac_win_binary()
        if win_bin:
            rc_w, out_w, _ = _run([str(win_bin), "list"], timeout=2.0)
            if rc_w == 0 and out_w:
                try:
                    parsed = json.loads(out_w)
                    if isinstance(parsed, list):
                        return parsed[:25]
                except Exception:
                    pass
        # 2. Fallback to AppleScript only if compiled Swift helper isn't built yet
        rc, procs, _ = _osascript(
            'tell application "System Events" to get name of every process whose background only is false',
            timeout=2.0,
        )
        running = {p.strip() for p in procs.split(",") if p.strip()} if rc == 0 else set()
        for br in _CHROMIUM_MAC_BROWSERS:
            if br not in running:
                continue
            script = f'''
            tell application "{br}"
                set out to ""
                set wi to 0
                repeat with w in windows
                    set wi to wi + 1
                    set actIdx to active tab index of w
                    set ti to 0
                    repeat with t in tabs of w
                        set ti to ti + 1
                        set isAct to (ti is actIdx)
                        set out to out & wi & "||" & ti & "||" & isAct & "||" & (title of t) & "||" & (URL of t) & linefeed
                    end repeat
                end repeat
                return out
            end tell
            '''
            rc2, out, _ = _osascript(script, timeout=2.0)
            if rc2 == 0 and out:
                for line in out.splitlines():
                    parts = line.split("||")
                    if len(parts) >= 5:
                        tabs.append({
                            "browser": br,
                            "window": int(parts[0]) if parts[0].isdigit() else 1,
                            "index": int(parts[1]) if parts[1].isdigit() else 1,
                            "active": parts[2].strip().lower() == "true",
                            "title": parts[3].strip()[:80],
                            "url": parts[4].strip()[:140],
                        })
        if "Safari" in running:
            script = '''
            tell application "Safari"
                set out to ""
                set wi to 0
                repeat with w in windows
                    set wi to wi + 1
                    set curUrl to ""
                    try
                        set curUrl to URL of current tab of w
                    end try
                    set ti to 0
                    repeat with t in tabs of w
                        set ti to ti + 1
                        set u to ""
                        try
                            set u to URL of t
                        end try
                        set isAct to (u is curUrl and curUrl is not "")
                        set out to out & wi & "||" & ti & "||" & isAct & "||" & (name of t) & "||" & u & linefeed
                    end repeat
                end repeat
                return out
            end tell
            '''
            rc3, out, _ = _osascript(script, timeout=2.0)
            if rc3 == 0 and out:
                for line in out.splitlines():
                    parts = line.split("||")
                    if len(parts) >= 5:
                        tabs.append({
                            "browser": "Safari",
                            "window": int(parts[0]) if parts[0].isdigit() else 1,
                            "index": int(parts[1]) if parts[1].isdigit() else 1,
                            "active": parts[2].strip().lower() == "true",
                            "title": parts[3].strip()[:80],
                            "url": parts[4].strip()[:140],
                        })
    elif IS_WIN:
        ps = r"""
        Add-Type -AssemblyName UIAutomationClient
        $root = [System.Windows.Automation.AutomationElement]::RootElement
        $wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
        $out = @()
        foreach ($w in $wins) {
            try {
                $n = $w.Current.Name
                if ($n -match "Chrome|Edge|Firefox|Brave") {
                    $cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TabItem)
                    $ts = $w.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
                    $i = 0
                    foreach ($t in $ts) {
                        $i++
                        $tn = $t.Current.Name
                        if ($tn) { $out += [PSCustomObject]@{ browser=$n; window=1; index=$i; active=$false; title=$tn.Substring(0,[Math]::Min(80,$tn.Length)); url="" } }
                    }
                }
            } catch {}
        }
        if ($out.Count -eq 0) { "[]" } else { $out | ConvertTo-Json -Compress }
        """
        rc, out, _ = _powershell(ps, timeout=3.5)
        if rc == 0 and out:
            try:
                parsed = json.loads(out)
                tabs = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
            except Exception:
                pass
    return tabs[:30]


def switch_browser_tab(query: str, open_if_missing: bool = True) -> dict:
    """Instantly switch to an existing browser tab matching `query` (by title OR URL,
    e.g. 'chatgpt', 'monkeytype', 'hackathon') and bring that browser to the foreground.
    If not open and `query` is a known web app, opens it cleanly in the browser."""
    q_raw = (query or "").strip().lower()
    q_clean = re.sub(r"[^a-z0-9.]+", " ", q_raw).strip()
    if not q_clean:
        return {"ok": False, "message": "Specify a tab or website name."}
    q_compact = q_clean.replace(" ", "")
    tabs = list_browser_tabs()

    best_tab = None
    best_score = 0.0
    for t in tabs:
        hay_title = (t.get("title") or "").lower()
        hay_url = (t.get("url") or "").lower()
        hay_compact = re.sub(r"[^a-z0-9]+", "", hay_title + " " + hay_url)
        score = 0.0
        if q_compact in hay_url or q_clean in hay_url:
            score = 1.0
        elif q_clean in hay_title or q_compact in hay_compact:
            score = 0.9
        else:
            toks = [w for w in q_clean.split() if len(w) >= 3]
            if toks and all(w in (hay_title + " " + hay_url) for w in toks):
                score = 0.8
        if score > best_score:
            best_score = score
            best_tab = t

    if best_tab and best_score >= 0.75:
        br = best_tab["browser"]
        wi = int(best_tab.get("window", 1))
        ti = int(best_tab.get("index", 1))
        if IS_MAC:
            # First try direct PID + AXTab press via Swift helper (handles multi-Chrome PIDs & Spaces!)
            win_bin = _ensure_mac_win_binary()
            if win_bin:
                rc_f, out_f, _ = _run([str(win_bin), "focus", q_clean], timeout=3.5)
                if rc_f == 0 and '"ok":true' in out_f.replace(" ", ""):
                    time.sleep(0.22)
                    return {"ok": True, "switched": True, "tab": best_tab, "message": f"Switched to {best_tab['title']} in {br}."}
            if br == "Safari":
                script = f'''
                tell application "Safari"
                    activate
                    set current tab of window {wi} to tab {ti} of window {wi}
                    set index of window {wi} to 1
                end tell
                '''
            else:
                script = f'''
                tell application "{_as_escape(br)}"
                    activate
                    set active tab index of window {wi} to {ti}
                    set index of window {wi} to 1
                end tell
                '''
            rc, _, err = _osascript(script, timeout=4.0)
            if rc == 0:
                time.sleep(0.22)
                return {"ok": True, "switched": True, "tab": best_tab, "message": f"Switched to {best_tab['title']} in {br}."}
            return {"ok": False, "message": f"Could not switch tab: {err}"}
        if IS_WIN:
            t_esc = best_tab["title"].replace("'", "''")
            ps = f"""
            Add-Type -AssemblyName UIAutomationClient
            $root = [System.Windows.Automation.AutomationElement]::RootElement
            $cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::NameProperty, '{t_esc}')
            $el = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $cond)
            if ($el -ne $null) {{
                try {{ $el.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select() }} catch {{}}
                try {{ $el.SetFocus() }} catch {{}}
                Write-Output "OK"
            }}
            """
            rc, out, _ = _powershell(ps, timeout=4.0)
            if rc == 0 and "OK" in out:
                time.sleep(0.22)
                return {"ok": True, "switched": True, "tab": best_tab, "message": f"Switched to {best_tab['title']}."}

    if open_if_missing:
        dest_url = KNOWN_WEB_DESTINATIONS.get(q_clean) or KNOWN_WEB_DESTINATIONS.get(q_compact)
        if not dest_url and "." in q_compact and " " not in q_raw:
            dest_url = q_raw if q_raw.startswith(("http://", "https://")) else f"https://{q_raw}"
        if dest_url:
            res_open = open_url_in_browser(dest_url, new_tab=True)
            time.sleep(0.45)
            return {"ok": True, "opened": True, "url": dest_url, "message": res_open}
    return {"ok": False, "message": f"No open browser tab matching '{query}'."}


def open_url_in_browser(url: str, new_tab: bool = True, browser: str = "") -> str:
    """Open a URL directly in the requested or currently frontmost browser (Safari,
    Chrome, Arc, Brave, Edge) and bring it cleanly to front — never hijacking Safari
    into Chrome when Safari is requested or active!"""
    if not _enabled():
        return "Desktop control is disabled."
    u = (url or "").strip()
    if not u:
        return "Empty URL."
    if not u.startswith(("http://", "https://")):
        u = "https://" + u
    if _safe_demo():
        ok_u, why_u = _safe_demo_url_ok(u)
        if not ok_u:
            return why_u
    if IS_MAC:
        br_hint = (browser or "").strip().lower()
        if not br_hint:
            snap = get_system_snapshot(fast=True)
            fa = (snap.get("front_app") or "").lower()
            if "safari" in fa:
                br_hint = "safari"
            elif "chrome" in fa:
                br_hint = "google chrome"
            elif "arc" in fa:
                br_hint = "arc"
            elif "brave" in fa:
                br_hint = "brave browser"
            elif "edge" in fa:
                br_hint = "microsoft edge"

        if "safari" in br_hint:
            if new_tab:
                script = f'''
                tell application "Safari"
                    activate
                    if (count of windows) is 0 then
                        make new document with properties {{URL:"{_as_escape(u)}"}}
                    else
                        tell front window
                            set current tab to (make new tab with properties {{URL:"{_as_escape(u)}"}})
                        end tell
                    end if
                end tell
                '''
            else:
                script = f'''
                tell application "Safari"
                    activate
                    if (count of windows) is 0 then
                        make new document with properties {{URL:"{_as_escape(u)}"}}
                    else
                        set URL of current tab of front window to "{_as_escape(u)}"
                    end if
                end tell
                '''
            rc, _, _ = _osascript(script, timeout=4.5)
            if rc == 0:
                return f"Opened {u} in Safari."

        rc, procs, _ = _osascript(
            'tell application "System Events" to get name of every process whose background only is false',
            timeout=2.0,
        )
        running = {p.strip() for p in procs.split(",") if p.strip()} if rc == 0 else set()
        ordered_br = list(_CHROMIUM_MAC_BROWSERS)
        for br in ordered_br:
            if br_hint and br_hint not in br.lower():
                continue
            if br in running:
                script = f'''
                tell application "{br}"
                    activate
                    if (count of windows) is 0 then make new window
                    tell front window
                        make new tab with properties {{URL:"{_as_escape(u)}"}}
                    end tell
                end tell
                '''
                rc2, _, _ = _osascript(script, timeout=4.0)
                if rc2 == 0:
                    return f"Opened {u} in {br}."
        _run(["open", u], timeout=4.0)
        return f"Opened {u}."
    if IS_WIN:
        return _win_launch_browser(u)
    return "Browser URL open is supported on macOS and Windows."


def window_manage(action: str) -> str:
    """Native macOS/Windows window tiling: tile_left, tile_right, maximize, center, minimize."""
    if not _enabled():
        return "Desktop control is disabled."
    act = (action or "").strip().lower()
    if _safe_demo() and act == "minimize":
        return "Safe Demo mode keeps the browser window visible."
    sw, sh = _screen_size()
    if IS_MAC:
        top = 28
        usable_h = max(400, sh - top)
        if act == "tile_left":
            x, y, w, h = 0, top, sw // 2, usable_h
        elif act == "tile_right":
            x, y, w, h = sw // 2, top, sw // 2, usable_h
        elif act == "maximize":
            x, y, w, h = 0, top, sw, usable_h
        elif act == "center":
            w, h = int(sw * 0.78), int(usable_h * 0.84)
            x, y = (sw - w) // 2, top + (usable_h - h) // 2
        elif act == "minimize":
            _osascript('tell application "System Events" to keystroke "m" using {command down}', timeout=3.0)
            return "Minimized the front window."
        else:
            return f"Unknown window action '{act}'."
        script = f'''
        tell application "System Events"
            set fp to first application process whose frontmost is true
            tell fp
                set position of front window to {{{x}, {y}}}
                set size of front window to {{{w}, {h}}}
            end tell
        end tell
        '''
        rc, _, err = _osascript(script, timeout=4.0)
        return f"Arranged window ({act})." if rc == 0 else f"Window arrange failed: {err}"
    if IS_WIN:
        key_map = {"tile_left": "#{LEFT}", "tile_right": "#{RIGHT}", "maximize": "#{UP}", "minimize": "#{DOWN}"}
        if act in key_map:
            desktop_type_and_shortcut(shortcut="win+" + act.replace("tile_", ""), confirmed=True)
            return f"Arranged window ({act})."
    return f"Window control '{act}' not supported on this OS."


def capture_screen_jpeg(max_side: int = 1280, quality: int = 80,
                        with_grid: bool = False, fresh: bool = True) -> bytes:
    """Capture the current desktop screen into a compact JPEG (<150 KB) with
    automatic retry on transient OS capture hiccups so Skydive never loses sight."""
    global _LAST_GOOD_SCREEN
    from PIL import Image, ImageDraw

    if IS_MAC:
        raw = b""
        last_err = ""
        for flags in (["-x", "-t", "jpg"], ["-x", "-m", "-t", "jpg"]):
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                rc, _, err = _run(["screencapture", *flags, str(tmp_path)], timeout=6.0)
                if rc == 0 and tmp_path.exists() and tmp_path.stat().st_size > 100:
                    raw = tmp_path.read_bytes()
                    break
                last_err = err
            finally:
                tmp_path.unlink(missing_ok=True)
            time.sleep(0.08)
        if not raw:
            if not fresh and _LAST_GOOD_SCREEN and not with_grid:
                return _LAST_GOOD_SCREEN
            raise RuntimeError(
                f"Screen capture failed ({last_err or 'grant Screen Recording permission in macOS System Settings'})."
            )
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
    res_bytes = out.getvalue()
    if not with_grid:
        _LAST_GOOD_SCREEN = res_bytes
    return res_bytes


_MAC_SOM_SWIFT = r'''
import Foundation
import ApplicationServices
import AppKit
import Vision

let sw = Double(CGDisplayPixelsWide(CGMainDisplayID()))
let sh = Double(CGDisplayPixelsHigh(CGMainDisplayID()))
let deadline = Date().addingTimeInterval(0.36)

func axAttr(_ el: AXUIElement, _ attr: String) -> AnyObject? {
    var val: AnyObject?
    if AXUIElementCopyAttributeValue(el, attr as CFString, &val) == .success { return val }
    return nil
}
func axStr(_ el: AXUIElement, _ attr: String) -> String {
    guard let s = axAttr(el, attr) as? String else { return "" }
    return s.trimmingCharacters(in: .whitespacesAndNewlines)
}
func axLabel(_ el: AXUIElement) -> String {
    for attr in [kAXDescriptionAttribute, "AXPlaceholderValue", kAXTitleAttribute, kAXHelpAttribute] {
        let s = axStr(el, attr)
        if !s.isEmpty { return s }
    }
    return ""
}
func axPoint(_ el: AXUIElement) -> CGPoint? {
    guard let v = axAttr(el, kAXPositionAttribute) else { return nil }
    var pt = CGPoint.zero
    return AXValueGetValue(v as! AXValue, .cgPoint, &pt) ? pt : nil
}
func axSize(_ el: AXUIElement) -> CGSize? {
    guard let v = axAttr(el, kAXSizeAttribute) else { return nil }
    var sz = CGSize.zero
    return AXValueGetValue(v as! AXValue, .cgSize, &sz) ? sz : nil
}

let interactiveRoles: Set<String> = [
    "AXButton", "AXLink", "AXMenuItem", "AXMenuButton", "AXPopUpButton",
    "AXCheckBox", "AXRadioButton", "AXTextField", "AXTextArea", "AXSearchField",
    "AXComboBox", "AXTab", "AXSlider", "AXSwitch"
]

var items: [[String: Any]] = []
var seen = Set<String>()
var visited = 0

if let front = NSWorkspace.shared.frontmostApplication {
    let appEl = AXUIElementCreateApplication(front.processIdentifier)
    // Enable Chromium/Electron/WebKit AX DOM exposure so in-page inputs (Amazon/YouTube/ChatGPT search bars) appear!
    AXUIElementSetAttributeValue(appEl, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    if let win = axAttr(appEl, kAXFocusedWindowAttribute) {
        var queue: [(AXUIElement, Int)] = [(win as! AXUIElement, 0)]
        var qIdx = 0
        while qIdx < queue.count && visited < 720 && items.count < 55 && Date() < deadline {
            let (el, depth) = queue[qIdx]; qIdx += 1
            visited += 1
            let role = (axAttr(el, kAXRoleAttribute) as? String) ?? ""
            if interactiveRoles.contains(role), let pt = axPoint(el), let sz = axSize(el),
               sz.width >= 12, sz.height >= 10, sz.width < sw * 0.92, sz.height < sh * 0.45 {
                var clean = axLabel(el)
                let lowClean = clean.lowercased()
                let cx = (pt.x + sz.width * 0.5) / sw * 1000.0
                let cy = (pt.y + sz.height * 0.5) / sh * 1000.0
                // Explicitly tag the browser's top URL omnibox so the VLM never mistakes it for an in-page search box!
                if (role == "AXTextField" || role == "AXComboBox") && cy < 132.0 &&
                   (lowClean.contains("address and search") || lowClean == "address" || lowClean.contains("smart search field") || lowClean.contains("location")) {
                    clean = "BROWSER_URL_BAR (URLs only, NOT in-site search)"
                }
                if !clean.isEmpty && cx >= 0 && cx <= 1000 && cy >= 0 && cy <= 1000 {
                    let key = "\(Int(cx/18))_\(Int(cy/18))"
                    if !seen.contains(key) {
                        seen.insert(key)
                        items.append([
                            "role": role.replacingOccurrences(of: "AX", with: ""),
                            "text": String(clean.prefix(56)),
                            "x": round(cx * 10) / 10, "y": round(cy * 10) / 10,
                            "x0": round(pt.x / sw * 10000) / 10, "y0": round(pt.y / sh * 10000) / 10,
                            "w": round(sz.width / sw * 10000) / 10, "h": round(sz.height / sh * 10000) / 10,
                            "src": "ax"
                        ])
                    }
                }
            }
            if depth < 16, let kids = axAttr(el, kAXChildrenAttribute) as? [AXUIElement] {
                for k in kids.prefix(50) { queue.append((k, depth + 1)) }
            }
        }
    }
}

// ALWAYS run Vision OCR on webpage/app body (y > 115) so Chrome's toolbar/bookmarks never starve in-page controls!
let bodyAxCount = items.filter { (($0["y"] as? Double) ?? 0.0) > 135.0 }.count
if (items.count < 28 || bodyAxCount < 14) && CommandLine.arguments.count >= 2 {
    if let img = NSImage(contentsOfFile: CommandLine.arguments[1]),
       let cgImg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) {
        let req = VNRecognizeTextRequest { request, _ in
            guard let obs = request.results as? [VNRecognizedTextObservation] else { return }
            for o in obs {
                if items.count >= 75 { break }
                guard let top = o.topCandidates(1).first else { continue }
                let txt = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                if txt.count < 2 || top.confidence < 0.45 { continue }
                let b = o.boundingBox
                let cx = (b.origin.x + b.size.width * 0.5) * 1000.0
                let cy = (1.0 - (b.origin.y + b.size.height * 0.5)) * 1000.0
                if cy < 115.0 && items.count >= 20 { continue }
                let key = "\(Int(cx/18))_\(Int(cy/18))"
                if seen.contains(key) { continue }
                seen.insert(key)
                items.append([
                    "role": "Text",
                    "text": String(txt.prefix(48)),
                    "x": round(cx * 10) / 10, "y": round(cy * 10) / 10,
                    "x0": round(b.origin.x * 10000) / 10,
                    "y0": round((1.0 - (b.origin.y + b.size.height)) * 10000) / 10,
                    "w": round(b.size.width * 10000) / 10, "h": round(b.size.height * 10000) / 10,
                    "src": "ocr"
                ])
            }
        }
        req.recognitionLevel = .accurate
        req.usesLanguageCorrection = true
        let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
        try? handler.perform([req])
    }
}

if let data = try? JSONSerialization.data(withJSONObject: items),
   let str = String(data: data, encoding: .utf8) { print(str) } else { print("[]") }
'''


def _ensure_mac_som_binary() -> Path | None:
    """Compile and cache the native Apple Silicon AX + Vision Set-of-Mark helper once."""
    if not IS_MAC:
        return None
    cache_dir = ROOT / ".cache"
    cache_dir.mkdir(exist_ok=True)
    bin_path = cache_dir / "skydive_som"
    src_path = cache_dir / "skydive_som.swift"
    with _SOM_BUILD_LOCK:
        if bin_path.exists() and src_path.exists() and src_path.read_text("utf-8") == _MAC_SOM_SWIFT:
            return bin_path
        try:
            src_path.write_text(_MAC_SOM_SWIFT, encoding="utf-8")
            rc, _, _ = _run(["swiftc", "-Onone", str(src_path), "-o", str(bin_path)], timeout=20.0)
            return bin_path if rc == 0 and bin_path.exists() else None
        except Exception:
            return None


def extract_screen_elements(jpg_bytes: bytes | None = None) -> list[dict]:
    """Extract live clickable UI elements with exact normalized 0..1000 coordinates
    (Set-of-Mark grounding: macOS AXUIElement + Apple Neural Engine Vision OCR,
    or Windows UIAutomation BoundingRectangle). Returns numbered list [{id, text, x, y, ...}]."""
    raw_items: list[dict] = []
    if IS_MAC:
        bin_path = _ensure_mac_som_binary()
        if bin_path:
            tmp_path: Path | None = None
            try:
                cmd = [str(bin_path)]
                if jpg_bytes:
                    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                        tf.write(jpg_bytes)
                        tmp_path = Path(tf.name)
                    cmd.append(str(tmp_path))
                rc, out, _ = _run(cmd, timeout=4.5)
                if rc == 0 and out:
                    parsed = json.loads(out)
                    if isinstance(parsed, list):
                        raw_items = parsed
            except Exception:
                pass
            finally:
                if tmp_path:
                    tmp_path.unlink(missing_ok=True)
    elif IS_WIN:
        sw, sh = _screen_size()
        ps = rf"""
        Add-Type -AssemblyName UIAutomationClient
        Add-Type -AssemblyName UIAutomationTypes
        $sw = {max(1, sw)}; $sh = {max(1, sh)}
        $root = [System.Windows.Automation.AutomationElement]::FocusedElement
        $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
        while ($root -ne $null -and $root.Current.ControlType -ne [System.Windows.Automation.ControlType]::Window) {{
            $p = $walker.GetParent($root)
            if ($p -eq $null -or $p -eq [System.Windows.Automation.AutomationElement]::RootElement) {{ break }}
            $root = $p
        }}
        if ($root -eq $null) {{ Write-Output "[]"; exit 0 }}
        $all = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
        $out = @()
        foreach ($el in $all) {{
            if ($out.Count -ge 55) {{ break }}
            try {{
                $name = $el.Current.Name
                if ([string]::IsNullOrWhiteSpace($name)) {{ continue }}
                $r = $el.Current.BoundingRectangle
                if ($r.Width -lt 10 -or $r.Height -lt 10 -or $r.Width -gt ($sw * 0.9) -or $r.IsEmpty) {{ continue }}
                $cx = [Math]::Round((($r.X + $r.Width / 2) / $sw) * 1000, 1)
                $cy = [Math]::Round((($r.Y + $r.Height / 2) / $sh) * 1000, 1)
                if ($cx -ge 0 -and $cx -le 1000 -and $cy -ge 0 -and $cy -le 1000) {{
                    $out += [PSCustomObject]@{{
                        role = $el.Current.ControlType.ProgrammaticName.Replace("ControlType.","")
                        text = $name.Trim().Substring(0, [Math]::Min(48, $name.Trim().Length))
                        x = $cx; y = $cy
                        x0 = [Math]::Round(($r.X / $sw) * 1000, 1)
                        y0 = [Math]::Round(($r.Y / $sh) * 1000, 1)
                        w = [Math]::Round(($r.Width / $sw) * 1000, 1)
                        h = [Math]::Round(($r.Height / $sh) * 1000, 1)
                        src = "uia"
                    }}
                }}
            }} catch {{}}
        }}
        if ($out.Count -eq 0) {{ Write-Output "[]" }} else {{ $out | ConvertTo-Json -Compress }}
        """
        rc, out, _ = _powershell(ps, timeout=4.5)
        if rc == 0 and out:
            try:
                parsed = json.loads(out)
                raw_items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
            except Exception:
                pass

    numbered: list[dict] = []
    for idx, it in enumerate(raw_items[:60], 1):
        if not isinstance(it, dict) or "x" not in it or "y" not in it:
            continue
        numbered.append({
            "id": idx,
            "role": str(it.get("role") or "UI"),
            "text": str(it.get("text") or "").strip()[:50],
            "x": round(max(0.0, min(1000.0, float(it["x"]))), 1),
            "y": round(max(0.0, min(1000.0, float(it["y"]))), 1),
            "x0": round(float(it.get("x0", it["x"])), 1),
            "y0": round(float(it.get("y0", it["y"])), 1),
            "w": round(float(it.get("w", 30)), 1),
            "h": round(float(it.get("h", 18)), 1),
            "src": str(it.get("src") or "som"),
        })
    return numbered


def annotate_som_jpeg(jpg_bytes: bytes, elements: list[dict], quality: int = 76) -> bytes:
    """Draw crisp Set-of-Mark numbered badges ([1], [2], ...) + subtle 100-unit grid
    onto a screenshot JPEG so Vision can return exact element IDs with 100% accuracy."""
    from PIL import Image, ImageDraw

    img = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size

    # Subtle 100-unit fallback coordinate grid for unlabeled icons/canvas areas
    for frac in range(1, 10):
        gx = int(w * frac / 10)
        gy = int(h * frac / 10)
        draw.line([(gx, 0), (gx, h)], fill=(56, 189, 248, 65), width=1)
        draw.line([(0, gy), (w, gy)], fill=(56, 189, 248, 65), width=1)
        draw.rectangle([(gx + 1, 1), (gx + 28, 13)], fill=(10, 14, 22, 165))
        draw.text((gx + 3, 2), str(frac * 100), fill=(250, 204, 21, 255))
        draw.rectangle([(1, gy + 1), (28, gy + 13)], fill=(10, 14, 22, 165))
        draw.text((3, gy + 2), str(frac * 100), fill=(250, 204, 21, 255))

    # High-contrast numbered Set-of-Mark tags on every detected element
    for el in elements[:60]:
        tag = str(el["id"])
        bx0 = max(0, int(el["x0"] / 1000.0 * w))
        by0 = max(0, int(el["y0"] / 1000.0 * h))
        bx1 = min(w - 1, int((el["x0"] + max(12.0, el["w"])) / 1000.0 * w))
        by1 = min(h - 1, int((el["y0"] + max(10.0, el["h"])) / 1000.0 * h))
        draw.rectangle([(bx0, by0), (bx1, by1)], outline=(232, 75, 44, 180), width=1)
        tw = 10 + len(tag) * 6
        tx = max(0, min(w - tw - 1, bx0))
        ty = max(0, by0 - 13) if by0 >= 14 else min(h - 14, by0)
        draw.rectangle([(tx, ty), (tx + tw, ty + 13)], fill=(232, 75, 44, 235))
        draw.text((tx + 4, ty + 1), tag, fill=(255, 255, 255, 255))

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality, optimize=True)
    return out.getvalue()


def find_element_by_name(elements: list[dict], query: str) -> dict | None:
    """Fast deterministic match of a spoken target label against Set-of-Mark elements."""
    q = re.sub(r"\b(the|button|icon|tab|link|menu|field|box|click|tap|press|open)\b", "", (query or "").lower())
    q = re.sub(r"[^a-z0-9\u0900-\u0d7f]+", " ", q).strip()
    if not q or len(q) < 2:
        return None
    q_tokens = set(q.split())
    best: tuple[float, dict] | None = None
    for el in elements:
        raw = (el.get("text") or "").lower()
        t = re.sub(r"[^a-z0-9\u0900-\u0d7f]+", " ", raw).strip()
        if not t:
            continue
        score = 0.0
        if t == q:
            score = 1.0
        elif t.startswith(q) or q.startswith(t):
            score = 0.88 * (min(len(t), len(q)) / max(len(t), len(q)))
        elif q in t:
            score = 0.78 * (len(q) / max(len(t), 1))
        else:
            t_tokens = set(t.split())
            inter = q_tokens & t_tokens
            if inter:
                score = 0.72 * (len(inter) / max(len(q_tokens), len(t_tokens)))
        # Slight boost for interactive AX roles over generic text
        if score > 0 and el.get("src") in ("ax", "uia"):
            score += 0.06
        if score >= 0.74 and (best is None or score > best[0]):
            best = (score, el)
    return best[1] if best else None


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
    if not _enabled():
        return "Desktop control is disabled on this server."
    sw, sh = _screen_size()
    x_clamped = max(0.0, min(1000.0, float(x_norm)))
    y_clamped = max(0.0, min(1000.0, float(y_norm)))
    act = (action or "click").strip().lower()
    if _safe_demo():
        if act in ("click", "double_click", "right_click") and y_clamped > 952.0:
            return "Safe Demo mode blocks clicking the OS taskbar."
        snap_sd = get_system_snapshot(fast=True)
        fa_sd = (snap_sd.get("front_app") or "").lower()
        if fa_sd and not any(tok in fa_sd for tok in _SAFE_DEMO_FRONT_ALLOW):
            if IS_WIN:
                _win_focus_browser()
                time.sleep(0.25)
            else:
                return f"Safe Demo mode only interacts with Chrome/Browser (blocked '{snap_sd.get('front_app')}')."
    px = max(0, min(sw - 1, int(round(x_clamped / 1000.0 * sw))))
    py = max(0, min(sh - 1, int(round(y_clamped / 1000.0 * sh))))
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
        cg.CGEventSourceCreate.argtypes = [ctypes.c_int32]
        cg.CGEventSourceCreate.restype = ctypes.c_void_p
        cg.CGWarpMouseCursorPosition.argtypes = [CGPoint]
        cg.CGWarpMouseCursorPosition.restype = ctypes.c_int32
        cg.CGEventCreateMouseEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, CGPoint, ctypes.c_uint32]
        cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
        cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        cg.CGEventSetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64]
        cg.CFRelease.argtypes = [ctypes.c_void_p]

        ev_src = cg.CGEventSourceCreate(1)  # kCGEventSourceStateHIDSystemState

        def _post_at(mx: float, my: float, ev_type: int, btn: int = 0, clicks: int = 0) -> None:
            ev = cg.CGEventCreateMouseEvent(ev_src, ev_type, CGPoint(float(mx), float(my)), btn)
            if ev:
                if clicks >= 1:
                    cg.CGEventSetIntegerValueField(ev, 1, clicks)  # kCGMouseEventClickState
                cg.CGEventPost(0, ev)
                cg.CFRelease(ev)

        try:
            interrupted = _glide(lambda mx, my: _post_at(mx, my, 5, 0))
            if interrupted:
                return interrupted
            # Warp + explicit MouseMoved settle so Chrome/Electron/macOS register 100% of clicks
            cg.CGWarpMouseCursorPosition(CGPoint(float(px), float(py)))
            _post_at(px, py, 5, 0)
            time.sleep(0.024)
            if act == "move":
                return f"Moved cursor to ({px}, {py}) [{spd}]."
            if act == "click":
                _post_at(px, py, 1, 0, 1); time.sleep(0.04); _post_at(px, py, 2, 0, 1)
                return f"Clicked at ({px}, {py}) [norm {int(x_clamped)}, {int(y_clamped)}, {spd}]."
            if act == "double_click":
                _post_at(px, py, 1, 0, 1); time.sleep(0.03); _post_at(px, py, 2, 0, 1); time.sleep(0.045)
                _post_at(px, py, 1, 0, 2); time.sleep(0.03); _post_at(px, py, 2, 0, 2)
                return f"Double-clicked at ({px}, {py}) [{spd}]."
            if act == "right_click":
                _post_at(px, py, 3, 1, 1); time.sleep(0.04); _post_at(px, py, 4, 1, 1)
                return f"Right-clicked at ({px}, {py}) [{spd}]."
            if act == "scroll":
                # Snap scroll cursor inside the frontmost window bounds (via 15ms native CGWindowList!)
                # so we NEVER scroll over empty desktop wallpaper or Stage Manager thumbnails!
                try:
                    win_bin = _ensure_mac_win_binary()
                    if win_bin:
                        rc_b, out_b, _ = _run([str(win_bin), "frontbounds"], timeout=1.2)
                        if rc_b == 0 and out_b:
                            bd = json.loads(out_b)
                            if bd.get("ok"):
                                wx, wy, ww, wh = int(bd["x"]), int(bd["y"]), int(bd["w"]), int(bd["h"])
                                if not (wx + 24 <= px <= wx + ww - 24 and wy + 90 <= py <= wy + wh - 24):
                                    px = max(0, min(sw - 1, wx + ww // 2))
                                    py = max(0, min(sh - 1, wy + int(wh * 0.55)))
                                    cg.CGWarpMouseCursorPosition(CGPoint(float(px), float(py)))
                                    _post_at(px, py, 5, 0)
                                    time.sleep(0.025)
                except Exception:
                    pass
                # Use non-variadic CGEventCreateScrollWheelEvent2 (Apple Silicon ARM64 ABI-safe!)
                # with smooth multi-burst pixel scrolling (unit=0 -> kCGScrollEventUnitPixel).
                raw_d = int(scroll_delta or -6)
                total_px = raw_d * 76 if abs(raw_d) <= 30 else max(-1200, min(1200, raw_d))
                bursts = 8
                per_px = int(round(total_px / bursts)) or (-48 if total_px < 0 else 48)
                fn_scroll = getattr(cg, "CGEventCreateScrollWheelEvent2", None)
                if fn_scroll is not None:
                    fn_scroll.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
                    fn_scroll.restype = ctypes.c_void_p
                    for _ in range(bursts):
                        ev = fn_scroll(ev_src, 0, 1, per_px, 0, 0)
                        if ev:
                            cg.CGEventPost(0, ev)
                            cg.CFRelease(ev)
                        time.sleep(0.015)
                else:
                    cg.CGEventCreateScrollWheelEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32]
                    cg.CGEventCreateScrollWheelEvent.restype = ctypes.c_void_p
                    for _ in range(bursts):
                        ev = cg.CGEventCreateScrollWheelEvent(ev_src, 0, 1, per_px)
                        if ev:
                            cg.CGEventPost(0, ev)
                            cg.CFRelease(ev)
                        time.sleep(0.015)
                return f"Scrolled {total_px}px smoothly at ({px}, {py})."
            return f"Unsupported mouse action '{action}'."
        finally:
            if ev_src:
                cg.CFRelease(ev_src)

    if IS_WIN:
        u32 = ctypes.windll.user32
        interrupted = _glide(lambda mx, my: u32.SetCursorPos(int(mx), int(my)))
        if interrupted:
            return interrupted
        u32.SetCursorPos(int(px), int(py))
        time.sleep(0.024)
        if act == "move":
            return f"Moved cursor to ({px}, {py}) [{spd}]."
        if act == "click":
            u32.mouse_event(0x0002, 0, 0, 0, 0); time.sleep(0.04); u32.mouse_event(0x0004, 0, 0, 0, 0)
            return f"Clicked at ({px}, {py}) [norm {int(x_clamped)}, {int(y_clamped)}, {spd}]."
        if act == "double_click":
            for _ in range(2):
                u32.mouse_event(0x0002, 0, 0, 0, 0); time.sleep(0.03); u32.mouse_event(0x0004, 0, 0, 0, 0); time.sleep(0.05)
            return f"Double-clicked at ({px}, {py}) [{spd}]."
        if act == "right_click":
            u32.mouse_event(0x0008, 0, 0, 0, 0); time.sleep(0.04); u32.mouse_event(0x0010, 0, 0, 0, 0)
            return f"Right-clicked at ({px}, {py}) [{spd}]."
        if act == "scroll":
            raw_d = int(scroll_delta or -6)
            ticks = max(-14, min(14, raw_d if abs(raw_d) <= 20 else int(raw_d / 60)))
            bursts = 6
            step_w = int(round((ticks * 120) / bursts)) or (-120 if ticks < 0 else 120)
            for _ in range(bursts):
                u32.mouse_event(0x0800, 0, 0, step_w, 0)
                time.sleep(0.016)
            return f"Scrolled {ticks} ticks smoothly at ({px}, {py})."
        return f"Unsupported mouse action '{action}'."

    return "Mouse control is supported on macOS and Windows."


def get_system_snapshot(fast: bool = False) -> dict:
    """Fast cross-platform hardware & desktop summary (~110ms combined single call)."""
    front_app = ""
    front_title = ""
    if IS_MAC:
        rc, out, _ = _osascript(
            'tell application "System Events"\n'
            'set p to first application process whose frontmost is true\n'
            'set a to name of p\n'
            'set w to ""\n'
            'try\nset w to name of front window of p\nend try\n'
            'return a & "|||" & w\n'
            'end tell',
            timeout=2.2,
        )
        if rc == 0 and "|||" in out:
            front_app, front_title = out.split("|||", 1)
    elif IS_WIN:
        rc, out, _ = _powershell(
            "Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; using System.Text; "
            "public class W { [DllImport(\"user32.dll\")] public static extern IntPtr GetForegroundWindow(); "
            "[DllImport(\"user32.dll\")] public static extern int GetWindowText(IntPtr h, StringBuilder s, int c); "
            "[DllImport(\"user32.dll\")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint p); }'; "
            "$h=[W]::GetForegroundWindow(); $sb=New-Object System.Text.StringBuilder 256; [void][W]::GetWindowText($h,$sb,256); "
            "$wpid=0; [void][W]::GetWindowThreadProcessId($h,[ref]$wpid); "
            "$proc=(Get-Process -Id $wpid -ErrorAction SilentlyContinue).ProcessName; "
            "Write-Output \"$proc|||$($sb.ToString())\"",
            timeout=3.0,
        )
        if rc == 0 and "|||" in out:
            front_app, front_title = out.split("|||", 1)

    if fast:
        return {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "desktop_control_enabled": _enabled(),
            "safe_demo": _safe_demo(),
            "front_app": front_app.strip(),
            "front_window": front_title.strip(),
        }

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

    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "desktop_control_enabled": _enabled(),
        "safe_demo": _safe_demo(),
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
    if _safe_demo():
        return "Safe Demo mode restricts host OS system settings (browser actions are enabled)."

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
    """Open or focus a native desktop application (e.g. Chrome, Safari, Notes, Spotify,
    VS Code, WhatsApp, Calculator, Finder/Explorer, Terminal, Settings) and wait until
    its window is genuinely frontmost before returning."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    raw = (app_name or "").strip()
    if not raw:
        return "Specify an app name to open."
    key = raw.lower()
    if _safe_demo() and key not in _SAFE_DEMO_APP_ALLOW:
        return f"Safe Demo mode allows Chrome/Browser, Notepad, and Calculator only (blocked '{raw}')."
    if IS_MAC:
        target = MAC_APP_ALIASES.get(key, raw)
        rc, _, err = _run(["open", "-a", target], timeout=5.0)
        if rc != 0:
            return f"Could not open '{target}': {err}"
        # Explicitly activate & ensure Safari/Chrome have a visible window on current Space
        if target == "Safari":
            _osascript(
                'tell application "Safari"\nactivate\nif (count of windows) is 0 then make new document\nend tell',
                timeout=3.0,
            )
        else:
            _osascript(f'tell application "{_as_escape(target)}" to activate', timeout=2.5)
        # Poll briefly (up to 1.1s) until macOS actually raises the window to frontmost
        match_tok = "code" if "studio code" in target.lower() else target.lower().split()[0]
        deadline = time.monotonic() + 1.1
        while time.monotonic() < deadline:
            snap = get_system_snapshot(fast=True)
            if match_tok in (snap.get("front_app") or "").lower():
                break
            time.sleep(0.11)
        return f"Opened {target}."
    if IS_WIN:
        if key in ("chrome", "google chrome", "chromium", "edge", "msedge", "microsoft edge", "browser"):
            return _win_launch_browser("")
        target = WIN_APP_ALIASES.get(key, raw)
        rc, _, err = _run(["cmd", "/c", "start", "", target], timeout=5.0)
        time.sleep(0.35)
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


def native_type_text(text: str, char_delay: float = 0.0055) -> bool:
    """Zero-loss native Unicode keystroke engine (180-250+ WPM smooth write-on cadence!).
    - macOS: CoreGraphics CGEventCreateKeyboardEvent + CGEventKeyboardSetUnicodeString
    - Windows: user32.SendInput (KEYEVENTF_UNICODE)
    Never drops spaces, punctuation, uppercase, or Indic scripts like AppleScript keystroke."""
    if not text:
        return True
    if IS_MAC:
        try:
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cg.CGEventSourceCreate.argtypes = [ctypes.c_int32]
            cg.CGEventSourceCreate.restype = ctypes.c_void_p
            cg.CGEventCreateKeyboardEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool]
            cg.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
            cg.CGEventKeyboardSetUnicodeString.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint16)]
            cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            cg.CFRelease.argtypes = [ctypes.c_void_p]

            ev_src = cg.CGEventSourceCreate(1)  # kCGEventSourceStateHIDSystemState
            try:
                for ch in text:
                    if is_stopped():
                        return True
                    if ch == "\n":
                        dn = cg.CGEventCreateKeyboardEvent(ev_src, 36, True)
                        up = cg.CGEventCreateKeyboardEvent(ev_src, 36, False)
                    elif ch == "\t":
                        dn = cg.CGEventCreateKeyboardEvent(ev_src, 48, True)
                        up = cg.CGEventCreateKeyboardEvent(ev_src, 48, False)
                    else:
                        u16 = ch.encode("utf-16-le")
                        arr_t = ctypes.c_uint16 * (len(u16) // 2)
                        buf = arr_t.from_buffer_copy(u16)
                        dn = cg.CGEventCreateKeyboardEvent(ev_src, 0, True)
                        up = cg.CGEventCreateKeyboardEvent(ev_src, 0, False)
                        if dn:
                            cg.CGEventKeyboardSetUnicodeString(dn, len(buf), buf)
                        if up:
                            cg.CGEventKeyboardSetUnicodeString(up, len(buf), buf)
                    if dn:
                        cg.CGEventPost(0, dn)
                        cg.CFRelease(dn)
                    if up:
                        cg.CGEventPost(0, up)
                        cg.CFRelease(up)
                    if char_delay > 0:
                        time.sleep(char_delay)
                return True
            finally:
                if ev_src:
                    cg.CFRelease(ev_src)
        except Exception:
            return False

    if IS_WIN:
        try:
            class KEYBDINPUT(ctypes.Structure):
                _fields_ = [
                    ("wVk", ctypes.c_uint16), ("wScan", ctypes.c_uint16),
                    ("dwFlags", ctypes.c_uint32), ("time", ctypes.c_uint32),
                    ("dwExtraInfo", ctypes.c_size_t),
                ]
            class _INPUT_UNION(ctypes.Union):
                _fields_ = [("ki", KEYBDINPUT), ("_pad", ctypes.c_byte * 32)]
            class INPUT(ctypes.Structure):
                _fields_ = [("type", ctypes.c_uint32), ("u", _INPUT_UNION)]

            u32 = ctypes.windll.user32
            KEYEVENTF_UNICODE = 0x0004
            KEYEVENTF_KEYUP = 0x0002
            for ch in text:
                if is_stopped():
                    return True
                code = ord(ch)
                if ch == "\n":
                    dn = INPUT(type=1); dn.u.ki = KEYBDINPUT(wVk=0x0D)
                    up = INPUT(type=1); up.u.ki = KEYBDINPUT(wVk=0x0D, dwFlags=KEYEVENTF_KEYUP)
                else:
                    dn = INPUT(type=1); dn.u.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE)
                    up = INPUT(type=1); up.u.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
                pair = (INPUT * 2)(dn, up)
                u32.SendInput(2, pair, ctypes.sizeof(INPUT))
                if char_delay > 0:
                    time.sleep(char_delay)
            return True
        except Exception:
            return False
    return False


@mcp.tool
def desktop_type_and_shortcut(text: str = "", shortcut: str = "",
                              press_enter: bool = False, confirmed: bool = False) -> str:
    """Type text smoothly into the active desktop field (native C-level 200+ WPM Unicode
    engine with zero dropped characters) or trigger an OS keyboard shortcut."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    sc = (shortcut or "").strip().lower()
    if _safe_demo():
        if sc and sc not in _SAFE_DEMO_SHORTCUT_ALLOW:
            return f"Safe Demo mode blocks system shortcut '{sc}'."
        snap_t = get_system_snapshot(fast=True)
        fa_t = (snap_t.get("front_app") or "").lower()
        if fa_t and not any(tok in fa_t for tok in _SAFE_DEMO_FRONT_ALLOW):
            if IS_WIN:
                _win_focus_browser()
                time.sleep(0.25)
            else:
                return f"Safe Demo mode only types into Chrome/Browser or Notepad (blocked '{snap_t.get('front_app')}')."
    if sc in ("cmd+q", "alt+f4", "cmd+backspace") and not confirmed:
        return (
            f"APPROVAL_REQUIRED: shortcut '{sc}' closes/deletes items. "
            f"Ask the user to confirm by voice, then call with confirmed=True."
        )
    if IS_MAC:
        parts = []
        if text:
            is_multiline_block = ("\n" in text and len(text) > 25)
            if is_multiline_block and _atomic_paste_text(text):
                parts.append(f"pasted {len(text)} chars")
            elif not native_type_text(text, char_delay=0.005):
                _osascript(f'tell application "System Events" to keystroke "{_as_escape(text)}"', timeout=4.0)
                parts.append(f"typed {len(text)} chars")
            else:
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
                        "space": 49, "up": 126, "down": 125, "left": 123, "right": 124,
                        "backspace": 51, "`": 50, "backtick": 50, "grave": 50, "-": 27, "=": 24}
            using_clause = f" using {{{', '.join(mods)}}}" if mods else ""
            if key in keycodes:
                _osascript(f'tell application "System Events" to key code {keycodes[key]}{using_clause}', timeout=4.0)
            else:
                _osascript(f'tell application "System Events" to keystroke "{_as_escape(key)}"{using_clause}', timeout=4.0)
            parts.append(f"pressed {sc}")
        if press_enter:
            if not native_type_text("\n", char_delay=0.0):
                _osascript('tell application "System Events" to key code 36', timeout=4.0)
            parts.append("pressed Enter")
        return "Done: " + ", ".join(parts) if parts else "Nothing to type or press."
    if IS_WIN:
        parts = []
        if text:
            is_multiline_block = ("\n" in text and len(text) > 25)
            if is_multiline_block and _atomic_paste_text(text):
                parts.append(f"pasted {len(text)} chars")
            elif not native_type_text(text, char_delay=0.005):
                safe_txt = text.replace("{", "{{").replace("}", "}}").replace("+", "{+}").replace("^", "{^}").replace("%", "{%}").replace("~", "{~}")
                _powershell(f"Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait('{safe_txt.replace(chr(39), chr(39)*2)}')", timeout=4.0)
                parts.append(f"typed {len(text)} chars")
            else:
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
            if not native_type_text("\n", char_delay=0.0):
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
    """Skydive Set-of-Mark visual grounding: first checks exact live Accessibility /
    Apple Vision OCR targets (<500ms, 100% pixel-accurate center), and falls back to
    Gemma 4 Vision with numbered Set-of-Mark badges + 0..1000 grid for unlabeled icons."""
    if not _enabled():
        return "Desktop control is disabled on this server."
    if _is_risky(target_description) and not confirmed:
        return (
            f"APPROVAL_REQUIRED: '{target_description}' looks irreversible/sensitive. "
            f"Ask the user to confirm by voice, then call desktop_visual_click with confirmed=True."
        )
    try:
        raw_jpg = capture_screen_jpeg(max_side=1280, quality=78, with_grid=False)
    except Exception as exc:
        return f"Error capturing screen: {exc}"

    act = "double_click" if double_click else "click"
    elements = extract_screen_elements(raw_jpg)

    # Fast-path 100%-accurate local Set-of-Mark match (zero vision hallucination!)
    direct = find_element_by_name(elements, target_description)
    if direct:
        add_annotation(direct["x"], direct["y"], label=direct["text"] or target_description, shape="circle", color="#e84b2c")
        res = native_mouse(act, direct["x"], direct["y"])
        return f"Grounded [{direct['id']}] '{direct['text']}' -> {res}"

    # Fallback: Gemma 4 Vision sees numbered Set-of-Mark badges + coordinate grid
    som_jpg = annotate_som_jpeg(raw_jpg, elements) if elements else capture_screen_jpeg(max_side=1280, quality=78, with_grid=True)
    el_table = "\n".join(f"[{e['id']}] {e['text']} ({e['x']},{e['y']})" for e in elements[:45])
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    q = (
        f"Locate the UI element '{target_description}'. Red numbered badges [1..{len(elements)}] mark detected elements:\n"
        f"{el_table}\n"
        f"If one of the numbered badges matches, reply ONLY JSON: {{\"found\": true, \"id\": <number>, \"label\": \"...\"}}.\n"
        f"Otherwise use the yellow 0-1000 coordinate grid and reply ONLY JSON: "
        f"{{\"found\": true, \"x\": <0-1000>, \"y\": <0-1000>, \"label\": \"...\"}} or {{\"found\": false}}."
    )
    try:
        r = httpx.post(
            f"{server}/api/vision",
            content=som_jpg,
            headers={
                "X-Voice-Agent": "1",
                "X-Vision-Question": quote(q, safe=""),
                "X-Vision-Citation": "Skydive Set-of-Mark Grounding",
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
    if not loc.get("found"):
        return f"Element '{target_description}' was not found on screen."
    if "id" in loc and elements:
        by_id = {e["id"]: e for e in elements}
        hit = by_id.get(int(loc["id"]))
        if hit:
            add_annotation(hit["x"], hit["y"], label=loc.get("label") or hit["text"], shape="circle", color="#e84b2c")
            res = native_mouse(act, hit["x"], hit["y"])
            return f"Grounded [{hit['id']}] '{hit['text']}' -> {res}"
    if "x" not in loc or "y" not in loc:
        return f"Element '{target_description}' was not found on screen."
    add_annotation(float(loc["x"]), float(loc["y"]), label=loc.get("label", target_description), shape="circle", color="#e84b2c")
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
    if _safe_demo():
        return "Safe Demo mode blocks host file system access."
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
