"""Whisper's face.

Island   grows out of the notch while you dictate (on a screen without a notch: a small capsule
         under the menu bar). When something needs saying, it opens downward and says it in words.
MenuBar  the microphone in the menu bar. Its menu holds the recent dictations (type again, copy),
         the microphone, the language, the dictionary, a few switches and how Whisper is doing.

Every AppKit call happens on the main thread. Other threads call Island.set / Island.flash, which
only store what is wanted and ask the main thread to look.
"""
from __future__ import annotations

import math
import threading
import time

import AppKit
import objc
from AppKit import (
    NSAttributedString,
    NSBezierPath,
    NSColor,
    NSEvent,
    NSFont,
    NSImage,
    NSMakeRect,
    NSPanel,
    NSScreen,
    NSView,
)
from PyObjCTools import AppHelper

WING = 88.0      # how far the island reaches out on each side of the notch
ROW2 = 34.0      # the extra row that opens downward for a message
FILLET = 9.0     # the small inward curves where the island meets the top of the screen
RADIUS = 15.0
BARS = 9
CAPSULE_H = 30.0  # screens without a notch
CAPSULE_GAP = 14.0
CAPSULE_WIDER = 164.0

RED = (1.0, 0.271, 0.227)
AMBER = (1.0, 0.624, 0.039)
GREEN = (0.188, 0.820, 0.345)


# --------------------------------------------------------------------------- #
# the app and its main thread
# --------------------------------------------------------------------------- #

def ensure_app():
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    try:  # Whisper's own windows and menu are dark, whatever the system is set to
        app.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        if app.mainMenu() is None:
            app.setMainMenu_(_edit_menu())
    except Exception:  # noqa: BLE001
        pass
    return app


def _edit_menu():
    """Cut, copy, paste and undo work in Whisper's own window (the dictionary) only when the app
    has an Edit menu; it is never shown, the app has no menu bar of its own."""
    main = AppKit.NSMenu.alloc().init()
    holder = AppKit.NSMenuItem.alloc().init()
    main.addItem_(holder)
    edit = AppKit.NSMenu.alloc().initWithTitle_("Edit")
    for title, action, key in (("Undo", "undo:", "z"), ("Redo", "redo:", "Z"), ("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
                               ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a"), ("Close", "performClose:", "w")):
        edit.addItemWithTitle_action_keyEquivalent_(title, action, key)
    holder.setSubmenu_(edit)
    return main


def on_main(fn, *args) -> None:
    """Run fn on the main thread soon (any thread may call this)."""
    AppHelper.callAfter(fn, *args)


class _AppDelegate(AppKit.NSObject):
    def initWithCallback_(self, callback):
        self = objc.super(_AppDelegate, self).init()
        if self is None:
            return None
        self.callback = callback
        return self

    def applicationShouldTerminate_(self, sender):
        # Logging out or "Quit" from outside ends the app here, without going back to Python:
        # clean up now, or the grammar fixer's server would be left running.
        try:
            self.callback()
        except Exception:  # noqa: BLE001
            pass
        return AppKit.NSTerminateNow


_delegate = None


def run(app, on_terminate=None) -> None:
    """The main loop. Returns after stop()."""
    global _delegate
    if on_terminate is not None:
        _delegate = _AppDelegate.alloc().initWithCallback_(on_terminate)
        app.setDelegate_(_delegate)
    app.run()


def stop(app) -> None:
    """End run() (any thread)."""
    def now() -> None:
        app.stop_(None)  # takes effect after the next event, so send one
        event = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            AppKit.NSEventTypeApplicationDefined, (0, 0), 0, 0, 0, None, 0, 0, 0)
        if event is not None:
            app.postEvent_atStart_(event, True)
    on_main(now)


class _Target(AppKit.NSObject):
    """An Objective-C object that calls a Python function (for timers, menu items, buttons)."""

    def initWithCallback_(self, callback):
        self = objc.super(_Target, self).init()
        if self is None:
            return None
        self.callback = callback
        return self

    def fire_(self, sender):
        self.callback(sender)


# --------------------------------------------------------------------------- #
# drawing helpers (flipped views: y runs downward from the top)
# --------------------------------------------------------------------------- #

def _rgb(color, alpha=1.0):
    return NSColor.colorWithSRGBRed_green_blue_alpha_(color[0], color[1], color[2], alpha)


def _white(alpha=1.0):
    return NSColor.colorWithSRGBRed_green_blue_alpha_(1.0, 1.0, 1.0, alpha)


_WEIGHTS = {"regular": AppKit.NSFontWeightRegular, "medium": AppKit.NSFontWeightMedium,
            "semibold": AppKit.NSFontWeightSemibold, "bold": AppKit.NSFontWeightBold}


def _font(size, weight="regular", digits=False):
    if digits:
        return NSFont.monospacedDigitSystemFontOfSize_weight_(size, _WEIGHTS[weight])
    return NSFont.systemFontOfSize_weight_(size, _WEIGHTS[weight])


def _text(string, size, color, weight="regular", digits=False, kern=None, truncate=False):
    attrs = {AppKit.NSFontAttributeName: _font(size, weight, digits), AppKit.NSForegroundColorAttributeName: color}
    if kern is not None:
        attrs[AppKit.NSKernAttributeName] = kern
    if truncate:
        style = AppKit.NSMutableParagraphStyle.alloc().init()
        style.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        attrs[AppKit.NSParagraphStyleAttributeName] = style
    return NSAttributedString.alloc().initWithString_attributes_(str(string), attrs)


def _oval(cx, cy, r, color):
    color.setFill()
    NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - r, cy - r, 2 * r, 2 * r)).fill()


def _round_rect(x, y, w, h, r, color):
    color.setFill()
    NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h), r, r).fill()


_symbols: dict = {}


def _symbol(name, size, color, weight="medium"):
    """An SF Symbol in one colour, or None when this macOS doesn't have it."""
    key = (name, size, weight, color.description() if color is not None else None)
    if key not in _symbols:
        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, None)
        if image is not None:
            try:
                config = AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(size, _WEIGHTS[weight])
                if color is not None:
                    config = config.configurationByApplyingConfiguration_(
                        AppKit.NSImageSymbolConfiguration.configurationWithHierarchicalColor_(color))
                image = image.imageWithSymbolConfiguration_(config) or image
            except Exception:  # noqa: BLE001
                pass
        _symbols[key] = image
    return _symbols[key]


def _draw_symbol(name, size, color, cx, cy, alpha=1.0, weight="medium"):
    """Draw a symbol centred on (cx, cy). Returns its width (0 when missing)."""
    image = _symbol(name, size, color, weight)
    if image is None:
        return 0.0
    w, h = image.size().width, image.size().height
    image.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(
        NSMakeRect(cx - w / 2, cy - h / 2, w, h), AppKit.NSZeroRect, AppKit.NSCompositingOperationSourceOver, alpha, True, None)
    return w


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


# --------------------------------------------------------------------------- #
# the island
# --------------------------------------------------------------------------- #

def notch_of(screen):
    """(width, height) of the screen's notch, or None. It sits in the middle of the top edge."""
    try:
        height = screen.safeAreaInsets().top
        if height <= 0:
            return None
        width = screen.frame().size.width - screen.auxiliaryTopLeftArea().size.width - screen.auxiliaryTopRightArea().size.width
        return (width, height) if width >= 40 else None
    except Exception:  # noqa: BLE001 - older macOS, or a screen that doesn't say
        return None


def draw_island(bounds, s: dict) -> None:
    """Draw the island for state `s` into a flipped view of size `bounds`. No AppKit state is kept
    here, so the same function draws the real thing and the pictures the tests look at."""
    width = bounds.size.width
    capsule = s.get("capsule", False)
    opened, row2 = s.get("open", 1.0), s.get("row2", 0.0)
    gap = CAPSULE_GAP + CAPSULE_WIDER * row2 if capsule else s["notch_w"]  # wider while it speaks
    h = CAPSULE_H if capsule else s["notch_h"]
    mode = s.get("mode")
    cx = width / 2
    half = gap / 2 + WING * opened
    x0, x1 = cx - half, cx + half
    height = h + ROW2 * row2
    radius = min(RADIUS, height / 2)

    black = NSColor.blackColor()
    black.setFill()
    if capsule:
        if opened <= 0.02:
            return
        NSColor.colorWithSRGBRed_green_blue_alpha_(0.0, 0.0, 0.0, min(1.0, opened * 1.4)).setFill()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x0, 0, x1 - x0, height), radius, radius).fill()
    else:
        k = 0.5523  # a quarter circle as a curve
        f = FILLET * min(1.0, opened * 3)
        path = NSBezierPath.bezierPath()
        path.moveToPoint_((x0 - f, 0))
        path.curveToPoint_controlPoint1_controlPoint2_((x0, f), (x0 - f + k * f, 0), (x0, f - k * f))
        path.lineToPoint_((x0, height - radius))
        path.curveToPoint_controlPoint1_controlPoint2_((x0 + radius, height), (x0, height - radius + k * radius), (x0 + radius - k * radius, height))
        path.lineToPoint_((x1 - radius, height))
        path.curveToPoint_controlPoint1_controlPoint2_((x1, height - radius), (x1 - radius + k * radius, height), (x1, height - radius + k * radius))
        path.lineToPoint_((x1, f))
        path.curveToPoint_controlPoint1_controlPoint2_((x1 + f, 0), (x1, f - k * f), (x1 + f - k * f, 0))
        path.closePath()
        path.fill()

    a = max(0.0, min(1.0, (opened - 0.55) / 0.45))  # what's inside fades in once there is room
    if a <= 0.0 or mode is None:
        return
    cy = h / 2
    phase = s.get("phase", 0.0)
    lx = x0 + 15  # left wing
    levels = s.get("levels") or [0.0] * BARS

    def bars(x, kind):
        for i in range(BARS):
            if kind == "live":
                level, tint = levels[i], _white(0.96 * a)
            elif kind == "wave":
                level, tint = 0.15 + 0.35 * (1 + math.sin(phase * 7 - i * 0.8)) / 2, _white(0.78 * a)
            else:
                level, tint = 0.0, _white(0.34 * a)
            bar = 4 + max(0.0, min(1.0, level)) * 15
            _round_rect(x + i * 5.5, cy - bar / 2, 3, bar, 1.5, tint)

    def dot(color, alpha):
        _oval(lx + 4, cy, 7.5, _rgb(color, 0.22 * alpha * a))
        _oval(lx + 4, cy, 4, _rgb(color, alpha * a))

    def right(parts):
        """Draw attributed strings right-aligned in the right wing; `parts` from right to left."""
        x = x1 - 14
        for part, pad in parts:
            size = part.size()
            x -= size.width
            part.drawAtPoint_((x, cy - size.height / 2))
            x -= pad

    tag = s.get("tag", "")

    def tag_box(alpha):
        if not tag:
            return 0.0
        label = _text(tag, 9.5, _white(0.62 * alpha * a), "bold", kern=0.3)
        size = label.size()
        w = size.width + 8
        bx, by = x1 - 14 - w, cy - 7.5
        box = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(bx + 0.5, by + 0.5, w - 1, 14), 4.5, 4.5)
        _white(0.3 * alpha * a).setStroke()
        box.setLineWidth_(1.0)
        box.stroke()
        label.drawAtPoint_((bx + 4, cy - size.height / 2))
        return w + 6

    if mode == "starting":
        dot(RED, 0.35)
        bars(lx + 16, "flat")
        tag_box(0.6)
    elif mode == "listening":
        dot(RED, 0.65 + 0.35 * math.sin(phase * 3) ** 2)
        bars(lx + 16, "live")
        used = tag_box(1.0)
        timer = _text(_clock(s.get("elapsed", 0.0)), 12.5, _white(0.96 * a), "semibold", digits=True)
        size = timer.size()
        timer.drawAtPoint_((x1 - 14 - used - size.width, cy - size.height / 2))
    elif mode == "working":
        dot(AMBER, 1.0)
        bars(lx + 16, "wave")
        for i in range(3):
            glow = 0.3 + 0.7 * max(0.0, math.sin(phase * 5 - i * 0.9))
            _oval(x1 - 14 - 2.5 - (2 - i) * 8.5, cy, 2.4, _white(glow * a))
    elif mode == "done":
        _oval(lx + 5, cy, 8.5, _rgb(GREEN, a))
        _draw_symbol("checkmark", 9, NSColor.colorWithSRGBRed_green_blue_alpha_(0.01, 0.14, 0.05, 1.0), lx + 5, cy, a, "bold")
        label = _text("Typed", 12, _white(0.96 * a), "semibold")
        label.drawAtPoint_((lx + 20, cy - label.size().height / 2))
        words = s.get("words")
        if words:
            right([(_text(f"{words} word{'' if words == 1 else 's'}", 12, _white(0.72 * a), "semibold", digits=True), 0)])
    else:  # missed, note: something to say, or just a quiet grey moment
        if mode == "note":
            dot(GREEN, 0.9)
        else:
            _oval(lx + 4, cy, 4, _white(0.45 * a))
        bars(lx + 16, "flat")

    message = s.get("text") or ""
    b = max(0.0, min(1.0, (row2 - 0.5) * 2)) * a
    if message and b > 0.0:
        action = s.get("action") or ""
        ry = h + (ROW2 - 5) / 2 - 1
        icon = "checkmark.circle.fill" if mode == "note" else "exclamationmark.triangle.fill"
        tint = _rgb(GREEN if mode == "note" else AMBER, 1.0)
        chip = _text(action, 11, _white(0.96 * b), "semibold") if action else None
        chip_w = chip.size().width + 18 + 8 if chip is not None else 0.0
        room = (x1 - x0) - 28 - 21 - chip_w
        label = _text(message, 12, _white(0.92 * b), "medium", truncate=True)
        label_w = min(label.size().width + 1, room)
        total = 21 + label_w + chip_w
        x = cx - total / 2
        _draw_symbol(icon, 12, tint, x + 7, ry, b)
        label.drawInRect_(NSMakeRect(x + 21, ry - label.size().height / 2, label_w, label.size().height + 2))
        if chip is not None:
            _round_rect(x + 21 + label_w + 8, ry - 9.5, chip_w - 8, 19, 9.5, _white(0.16 * b))
            chip.drawAtPoint_((x + 21 + label_w + 8 + 9, ry - chip.size().height / 2))


class _IslandView(NSView):
    def initWithFrame_(self, frame):
        self = objc.super(_IslandView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.state = {}
        self.on_click = None
        return self

    def isFlipped(self):
        return True

    def isOpaque(self):
        return False

    def acceptsFirstMouse_(self, event):
        return True

    def drawRect_(self, rect):
        if self.state:
            draw_island(self.bounds(), self.state)

    def mouseUp_(self, event):  # (on release: a menu opened on the press would close again with it)
        if self.on_click is not None:
            self.on_click()


class Island:
    """What is shown: `set(mode)` for what Whisper is doing now ("starting", "listening", "working"
    or None), `flash(mode, seconds, ...)` for a moment's message once nothing else is going on
    ("done" with words=N, "missed" / "note" with text=..., action=... for a clickable chip)."""

    def __init__(self, level_source=None, on_click=None, on_place=None):
        self.app = ensure_app()
        self.level_source = level_source or (lambda: 0.0)
        self.on_click = on_click
        self.on_place = on_place     # told in words where the island sits, each time that changes
        self._placed = ""
        self.tag = ""
        self._lock = threading.Lock()
        self._want: str | None = None                 # any thread, under the lock
        self._flash: tuple[str, float, dict] | None = None
        # main thread only from here on
        self.panel = None
        self.view = None
        self.timer = None
        self._ticker = _Target.alloc().initWithCallback_(lambda _t: self._tick())
        self._open = 0.0
        self._row2 = 0.0
        self._last: dict = {}        # what was drawn last: it stays while the island closes
        self._levels = [0.0] * BARS
        self._sampled = 0.0
        self._since = 0.0            # when listening began (for the timer)
        self._mode = None
        self._panel_at = 0.0
        self._geometry: dict = {}
        self._shape = None
        self._complained = False
        self._ticked = 0.0

    # -- any thread --------------------------------------------------------- #

    def set(self, mode: str | None) -> None:
        with self._lock:
            said = self._flash is not None and bool(self._flash[2].get("text"))
            if mode in ("starting", "listening") or (mode is not None and not said):
                self._flash = None  # a new take drops what was still showing; a message in words outlasts "working"
            if mode == self._want and mode is None:
                return
            self._want = mode
        on_main(self._sync)

    def flash(self, mode: str, seconds: float, **info) -> None:
        with self._lock:
            self._flash = (mode, time.monotonic() + seconds, info)
        on_main(self._sync)

    @property
    def active(self) -> bool:
        return self.panel is not None

    # -- main thread -------------------------------------------------------- #

    def _wanted(self) -> tuple[str | None, dict]:
        with self._lock:
            if self._flash is not None and time.monotonic() >= self._flash[1]:
                self._flash = None
            if self._want in ("starting", "listening") or (self._want is not None and self._flash is None):
                return self._want, {}
            if self._flash is not None:  # (also while the next take is being worked on)
                return self._flash[0], self._flash[2]
            return None, {}

    def _sync(self) -> None:
        mode, _ = self._wanted()
        if mode is not None and self.timer is None:
            self._ticked = time.monotonic()
            self.timer = AppKit.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
                1 / 60, self._ticker, "fire:", None, True)
            # common modes: the island keeps moving while a menu is open
            AppKit.NSRunLoop.mainRunLoop().addTimer_forMode_(self.timer, AppKit.NSRunLoopCommonModes)
        if self.timer is not None:
            self._tick()

    def _tick(self) -> None:
        try:
            self._step()
        except Exception as exc:  # noqa: BLE001 - never 60 errors a second: put the island away instead
            if not self._complained:
                self._complained = True
                print(f"[whisper] island error: {exc!r}", flush=True)
            self._hide()

    def _step(self) -> None:
        now = time.monotonic()
        dt = min(0.1, max(0.0, now - self._ticked))
        self._ticked = now
        mode, info = self._wanted()

        if mode is None and self._open <= 0.0:
            self._hide()
            return

        if mode is not None:
            if mode != self._mode:
                if mode == "listening" and self._mode != "listening":
                    self._since = now
                if mode in ("starting", "listening") and self._mode not in ("starting", "listening"):
                    self._levels = [0.0] * BARS
            self._last = {"mode": mode, **info}
        self._mode = mode

        # a fresh panel each time it appears, and again when macOS left it behind on another Space
        if self.panel is not None and now - self._panel_at >= 0.25 and mode is not None:
            if not self.panel.isVisible() or not self.panel.isOnActiveSpace():
                self._drop_panel()
        if self.panel is None:
            if mode is None:
                self._open = 0.0
                self._hide()
                return
            self._make_panel()
            if self.panel is None:  # no screen right now (lid closed, display gone): try at the next tick
                return

        ease = min(1.0, dt * 16)
        self._open += ((1.0 if mode is not None else 0.0) - self._open) * ease
        has_text = mode is not None and bool(self._last.get("text"))
        self._row2 += ((1.0 if has_text else 0.0) - self._row2) * ease
        if mode is None and self._open < 0.02:
            self._open = 0.0
        if self._open > 0.995:
            self._open = 1.0
        if self._row2 < 0.01:
            self._row2 = 0.0

        if mode == "listening" and now - self._sampled >= 1 / 35:
            level = max(0.0, min(1.0, float(self.level_source())))
            self._levels = self._levels[1:] + [level]
            self._sampled = now

        state = dict(self._geometry)
        state.update(self._last)
        state.update(open=self._open, row2=self._row2, phase=now, levels=self._levels,
                     elapsed=now - self._since, tag=self.tag)
        self.view.state = state
        clickable = bool(self._last.get("action")) and mode is not None and self.on_click is not None
        self.panel.setIgnoresMouseEvents_(not clickable)
        self.view.setNeedsDisplay_(True)
        self.panel.displayIfNeeded()
        shape = (self._open, self._row2)
        if self._geometry.get("capsule") and shape != self._shape:  # its shadow follows its outline
            self.panel.invalidateShadow()
        self._shape = shape

    def _hide(self) -> None:
        self._drop_panel()
        self._mode = None
        self._row2 = 0.0
        if self.timer is not None:
            self.timer.invalidate()
            self.timer = None

    def _drop_panel(self) -> None:
        if self.panel is not None:
            self.panel.orderOut_(None)
            self.panel.close()
            self.panel = None
            self.view = None

    def _screen(self):
        screens = list(NSScreen.screens() or ())
        if not screens:
            return None
        mouse = NSEvent.mouseLocation()
        for candidate in screens:
            f = candidate.frame()
            if f.origin.x <= mouse.x <= f.origin.x + f.size.width and f.origin.y <= mouse.y <= f.origin.y + f.size.height:
                return candidate
        return NSScreen.mainScreen() or screens[0]

    def _make_panel(self) -> None:
        screen = self._screen()
        if screen is None:
            return
        frame, notch = screen.frame(), notch_of(screen)
        if notch is not None:
            nw, nh = notch
            width, height = nw + 2 * (WING + FILLET) + 2, nh + ROW2 + 2
            origin = (frame.origin.x + (frame.size.width - width) / 2, frame.origin.y + frame.size.height - height)
            self._geometry = {"capsule": False, "notch_w": nw, "notch_h": nh}
        else:
            area = screen.visibleFrame()
            width, height = CAPSULE_GAP + CAPSULE_WIDER + 2 * WING + 2, CAPSULE_H + ROW2 + 2
            origin = (area.origin.x + (area.size.width - width) / 2, area.origin.y + area.size.height - 6 - height)
            self._geometry = {"capsule": True}

        # A fresh NSPanel on each appearance: one that was hidden and is shown again can end up
        # on another full-screen Space, drawn where nobody sees it.
        style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(origin[0], origin[1], width, height), style, AppKit.NSBackingStoreBuffered, False)
        panel.setReleasedWhenClosed_(False)
        panel.setFloatingPanel_(True)
        panel.setCanHide_(False)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(notch is None)
        panel.setLevel_(AppKit.NSPopUpMenuWindowLevel)
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setAnimationBehavior_(AppKit.NSWindowAnimationBehaviorNone)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        view = _IslandView.alloc().initWithFrame_(NSMakeRect(0, 0, width, height))
        view.on_click = self._clicked
        panel.setContentView_(view)
        panel.orderFrontRegardless()
        self.panel, self.view = panel, view
        self._panel_at = time.monotonic()
        placed = (f"at the notch ({nw:.0f} x {nh:.0f} points)" if notch is not None else "a capsule under the menu bar (no notch)") \
            + f" on a {frame.size.width:.0f} x {frame.size.height:.0f} screen"
        if placed != self._placed and self.on_place is not None:
            self._placed = placed
            try:
                self.on_place(placed)
            except Exception:  # noqa: BLE001 - a line for the log must never cost the island
                pass

    def _clicked(self) -> None:
        if self.on_click is not None:
            self.on_click()


# --------------------------------------------------------------------------- #
# the menu bar
# --------------------------------------------------------------------------- #

MENU_W = 340.0


class _MenuView(NSView):
    """A row of the menu that draws itself. `draw(view, bounds, lit)` paints it; `click(view, x, y)`
    handles a click and returns True when the menu should close."""

    def initWithFrame_(self, frame):
        self = objc.super(_MenuView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.draw = None
        self.click = None
        self.hover = False
        self.lights = False  # whether the row lights up under the pointer
        return self

    def isFlipped(self):
        return True

    def acceptsFirstMouse_(self, event):
        return True

    def updateTrackingAreas(self):
        for area in list(self.trackingAreas()):
            self.removeTrackingArea_(area)
        options = (AppKit.NSTrackingMouseEnteredAndExited | AppKit.NSTrackingActiveAlways
                   | AppKit.NSTrackingInVisibleRect)
        self.addTrackingArea_(AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
            self.bounds(), options, self, None))
        objc.super(_MenuView, self).updateTrackingAreas()

    def mouseEntered_(self, event):
        self.hover = True
        self.setNeedsDisplay_(True)

    def mouseExited_(self, event):
        self.hover = False
        self.setNeedsDisplay_(True)

    @objc.python_method
    def lit(self) -> bool:
        if not self.lights:
            return False
        item = self.enclosingMenuItem()
        return self.hover or (item is not None and item.isHighlighted())

    def drawRect_(self, rect):
        if self.draw is not None:
            self.draw(self, self.bounds(), self.lit())

    def mouseUp_(self, event):
        if self.click is None:
            return
        point = self.convertPoint_fromView_(event.locationInWindow(), None)
        if self.click(self, point.x, point.y):
            item = self.enclosingMenuItem()
            if item is not None and item.menu() is not None:
                item.menu().cancelTracking()


class _MenuDelegate(AppKit.NSObject):
    def initWithCallback_(self, callback):
        self = objc.super(_MenuDelegate, self).init()
        if self is None:
            return None
        self.callback = callback
        self.closed = None
        return self

    def menuNeedsUpdate_(self, menu):
        self.callback()

    def menuDidClose_(self, menu):
        if self.closed is not None:
            self.closed()


def _ago(seconds: float) -> str:
    if seconds < 50:
        return "just now"
    if seconds < 3000:
        return f"{max(1, round(seconds / 60))} min ago"
    if seconds < 86400 * 0.9:
        hours = max(1, round(seconds / 3600))
        return f"{hours} hr{'' if hours == 1 else 's'} ago"
    days = max(1, round(seconds / 86400))
    return f"{days} day{'' if days == 1 else 's'} ago"


class MenuBar:
    """The microphone in the menu bar and its menu. `source` is the app; it needs:

    languages (dict), language (str), set_language(code)
    recent() -> list of history items, type_again(id), clear_history()
    microphones() -> (names, chosen name or "", name in use), set_microphone(name or "")
    dictionary() -> list, set_dictionary(list)
    switches() -> {key: (title, on)}, set_switch(key, on)
    triggers() -> ({key: title}, current key), set_trigger(key)
    health() -> (ok, text), hint() -> the line under the name, quit()
    """

    SHOWN = 4

    def __init__(self, source):
        self.source = source
        self.item = AppKit.NSStatusBar.systemStatusBar().statusItemWithLength_(AppKit.NSVariableStatusItemLength)
        button = self.item.button()
        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_("mic.fill", "Whisper")
        if image is not None:
            image.setTemplate_(True)
            button.setImage_(image)
        else:
            button.setTitle_("🎙")
        self.menu = AppKit.NSMenu.alloc().init()
        self.menu.setAutoenablesItems_(False)
        try:
            self.menu.setMinimumWidth_(MENU_W)
            self.menu.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        except Exception:  # noqa: BLE001
            pass
        self._delegate = _MenuDelegate.alloc().initWithCallback_(self._rebuild)
        self._delegate.closed = self._closed
        self._reopen = False
        self.menu.setDelegate_(self._delegate)
        self.item.setMenu_(self.menu)
        self._targets: list = []  # keeps the menu items' targets alive
        self._all = False
        self._editor = None
        self._rebuild()

    def show(self, code: str) -> None:  # the language changed elsewhere; the menu is rebuilt when it opens
        pass

    def where(self) -> str:
        """Where the microphone sits in the menu bar, in words for the log (main thread). macOS
        gives an icon that finds no room right of the notch no place there, and tells nobody.
        The first word is the answer: "in" (its place) or "hidden"."""
        try:
            window = self.item.button().window()
            if window is None:
                return "hidden: it has no place in the menu bar"
            frame, screen = window.frame(), window.screen()
            if screen is None:
                return f"hidden: macOS found no room for it in the menu bar (at x {frame.origin.x:.0f}, on no screen)"
            whole = screen.frame()
            x = frame.origin.x - whole.origin.x
            facts = f"at x {x:.0f}, {frame.size.width:.0f} wide, on a screen {whole.size.width:.0f} wide"
            if notch_of(screen) is not None:
                ends = whole.size.width - screen.auxiliaryTopRightArea().size.width
                facts += f" whose notch ends at x {ends:.0f}"
                if x < ends:
                    return f"hidden: too many icons, macOS found no room for it right of the notch ({facts})"
            if not window.occlusionState() & AppKit.NSWindowOcclusionStateVisible:
                return f"in its place, though the menu bar is covered right now, as by an app in full screen ({facts})"
            return f"in its place ({facts})"
        except Exception as exc:  # noqa: BLE001
            return f"somewhere unknown ({type(exc).__name__})"

    def open(self) -> None:
        """Open the menu as if the microphone in the menu bar was clicked (main thread)."""
        try:
            self.item.button().performClick_(None)
        except Exception:  # noqa: BLE001
            pass

    # -- building ----------------------------------------------------------- #

    def _view(self, height, draw, click=None, lights=False):
        view = _MenuView.alloc().initWithFrame_(NSMakeRect(0, 0, MENU_W, height))
        view.draw, view.click, view.lights = draw, click, lights
        item = AppKit.NSMenuItem.alloc().init()
        item.setView_(view)
        self.menu.addItem_(item)
        return view

    def _plain(self, title, callback, symbol=None, menu=None, checked=False, enabled=True):
        target = _Target.alloc().initWithCallback_(lambda _s: callback()) if callback is not None else None
        item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, "fire:" if target is not None else None, "")
        if target is not None:
            item.setTarget_(target)
            self._targets.append(target)
        if symbol:
            image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None)
            if image is not None:
                item.setImage_(image)
        item.setState_(AppKit.NSControlStateValueOn if checked else AppKit.NSControlStateValueOff)
        item.setEnabled_(enabled)
        (menu or self.menu).addItem_(item)
        return item

    def _rebuild(self) -> None:
        src = self.source
        self.menu.removeAllItems()
        self._targets = []

        ok, health = src.health()
        self._view(62, lambda v, b, lit: self._draw_header(b, src.hint(), ok))

        names, chosen, in_use = src.microphones()
        rows = [("", "System default", in_use)] + [(n, n, "") for n in names]
        self._view(18 + 28 * len(rows) + 52,
                   lambda v, b, lit: self._draw_controls(b, rows, chosen, src.languages, src.language),
                   lambda v, x, y: self._click_controls(v, x, y, rows))

        items = src.recent()
        shown = items if self._all else items[: self.SHOWN]
        self._view(30, lambda v, b, lit: self._draw_title(b, "RECENT", ("Show less" if self._all else "Show all") if len(items) > self.SHOWN else ""),
                   lambda v, x, y: self._toggle_all(x) if len(items) > self.SHOWN else False)
        if not shown:
            self._view(44, lambda v, b, lit: _text("Nothing dictated yet. Hold the key and talk.", 12.5, _white(0.45)).drawAtPoint_((20, 12)))
        now = time.time()
        for entry in shown:
            height = self._row_height(entry["text"])
            self._view(height, lambda v, b, lit, e=entry: self._draw_recent(b, lit, e, now),
                       lambda v, x, y, e=entry: self._click_recent(v, x, e), lights=True)

        self._view(8, lambda v, b, lit: None)
        self.menu.addItem_(AppKit.NSMenuItem.separatorItem())
        words = src.dictionary()
        self._plain(f"Dictionary…  ({len(words)} word{'' if len(words) == 1 else 's'})", self._edit_dictionary, "character.book.closed")
        settings = AppKit.NSMenu.alloc().init()
        settings.setAutoenablesItems_(False)
        for key, (title, on) in src.switches().items():
            self._plain(title, lambda k=key, o=on: src.set_switch(k, not o), menu=settings, checked=on)
        settings.addItem_(AppKit.NSMenuItem.separatorItem())
        keys, current = src.triggers()
        key_menu = AppKit.NSMenu.alloc().init()
        key_menu.setAutoenablesItems_(False)
        for key, title in keys.items():
            self._plain(title, lambda k=key: src.set_trigger(k), menu=key_menu, checked=key == current)
        holder = self._plain("Key to hold", None, menu=settings)
        holder.setSubmenu_(key_menu)
        settings.addItem_(AppKit.NSMenuItem.separatorItem())
        self._plain("Clear recent dictations", src.clear_history, menu=settings, enabled=bool(items))
        holder = self._plain("Settings", None, "slider.horizontal.3")
        holder.setSubmenu_(settings)
        self.menu.addItem_(AppKit.NSMenuItem.separatorItem())
        self._view(30, lambda v, b, lit: self._draw_health(b, ok, health))
        self._plain("Quit Whisper", src.quit)

    # -- header ------------------------------------------------------------- #

    def _draw_header(self, b, hint, ok) -> None:
        _round_rect(16, 14, 34, 34, 10, NSColor.blackColor())
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(16.25, 14.25, 33.5, 33.5), 10, 10).setLineWidth_(0.5)
        _oval(25.5, 31, 3, _rgb(RED))
        for i, bar in enumerate((7, 13, 9)):
            _round_rect(31.5 + i * 4.5, 31 - bar / 2, 2.5, bar, 1.25, _white(0.96))
        _text("Whisper", 15, _white(0.96), "semibold").drawAtPoint_((60, 14))
        _text(hint, 11, _white(0.5), truncate=True).drawInRect_(NSMakeRect(60, 33, MENU_W - 60 - 96, 15))
        label = _text("Ready" if ok else "Check", 12, _rgb((0.49, 0.91, 0.60) if ok else (1.0, 0.78, 0.35)), "semibold")
        w = label.size().width + 27
        x = MENU_W - 16 - w
        _round_rect(x, 19.5, w, 23, 11.5, _rgb(GREEN if ok else AMBER, 0.16))
        _oval(x + 11.5, 31, 3.5, _rgb(GREEN if ok else AMBER))
        label.drawAtPoint_((x + 19.5, 31 - label.size().height / 2 - 0.5))

    # -- microphone + language ------------------------------------------------ #

    def _draw_controls(self, b, rows, chosen, languages, language) -> None:
        h = 28 * len(rows) + 8
        _round_rect(12, 4, MENU_W - 24, h + 48, 13, _white(0.065))
        for i, (name, title, note) in enumerate(rows):
            y = 8 + i * 28
            picked = name == chosen
            if picked:
                _draw_symbol("checkmark", 11, _white(0.96), 28, y + 14, 1.0, "bold")
            label = _text(title, 13, _white(0.96 if picked else 0.74), "medium" if picked else "regular", truncate=True)
            room = MENU_W - 24 - 44 - 34
            label.drawInRect_(NSMakeRect(44, y + 5, room, 18))
            used = label.size().width + 7
            if note and room - used > 40:  # which microphone that is right now
                _text(note, 12, _white(0.42), truncate=True).drawInRect_(NSMakeRect(44 + used, y + 6, room - used, 17))
            if i == 0:
                _draw_symbol("mic.fill", 12, _white(0.5), MENU_W - 34, y + 14)
        y = 8 + len(rows) * 28 + 4
        _white(0.1).setFill()
        AppKit.NSRectFillUsingOperation(NSMakeRect(24, y - 2, MENU_W - 48, 0.5), AppKit.NSCompositingOperationSourceOver)
        _draw_symbol("globe", 13, _white(0.86), 30, y + 20)
        _text("Language", 13, _white(0.96)).drawAtPoint_((46, y + 11))
        segments = self._segments(languages)
        total = sum(w for _, _, w in segments) + 4
        x = MENU_W - 24 - total
        _round_rect(x, y + 7, total, 26, 8, NSColor.colorWithSRGBRed_green_blue_alpha_(0, 0, 0, 0.3))
        sx = x + 2
        for code, label, w in segments:
            on = code == language
            if on:
                _round_rect(sx, y + 9, w, 22, 6, _white(0.22))
            text = _text(label, 12, _white(1.0 if on else 0.62), "medium")
            text.drawAtPoint_((sx + (w - text.size().width) / 2, y + 20 - text.size().height / 2))
            sx += w

    @staticmethod
    def _segments(languages):
        short = {"auto": "Auto", "en": "EN", "nl": "NL"}
        out = []
        for code in languages:
            label = short.get(code, code.upper())
            out.append((code, label, _text(label, 12, _white(), "medium").size().width + 22))
        return out

    def _click_controls(self, view, x, y, rows) -> bool:
        src = self.source
        for i, (name, _title, _note) in enumerate(rows):
            if 8 + i * 28 <= y < 8 + (i + 1) * 28:
                src.set_microphone(name)
                return True
        top = 8 + len(rows) * 28 + 4
        if top + 5 <= y <= top + 35:
            segments = self._segments(src.languages)
            sx = MENU_W - 24 - (sum(w for _, _, w in segments) + 4) + 2
            for code, _label, w in segments:
                if sx <= x < sx + w:
                    src.set_language(code)
                    return True
                sx += w
        return False

    # -- recent --------------------------------------------------------------- #

    def _draw_title(self, b, title, link) -> None:
        _text(title, 11, _white(0.45), "semibold", kern=0.8).drawAtPoint_((20, 11))
        if link:
            label = _text(link, 12, _white(0.55), "medium")
            label.drawAtPoint_((MENU_W - 20 - label.size().width, 10))

    def _toggle_all(self, x) -> bool:
        if x < MENU_W - 110:
            return False
        self._all = not self._all
        self._reopen = True  # the menu closes, and opens again with the longer (or shorter) list
        return True

    def _closed(self) -> None:
        if self._reopen:
            self._reopen = False
            on_main(self.open)  # after this event: the old menu is gone by then

    @staticmethod
    def _text_box(text, width):
        label = _text(text, 13, _white(0.96))
        box = label.boundingRectWithSize_options_(
            (width, 1000.0), AppKit.NSStringDrawingUsesLineFragmentOrigin | AppKit.NSStringDrawingUsesFontLeading)
        return label, box.size.height

    def _row_height(self, text) -> float:
        _, h = self._text_box(text, MENU_W - 40 - 72)
        return (51.0 if h < 24 else 68.0)

    def _draw_recent(self, b, lit, entry, now) -> None:
        if lit:
            _round_rect(12, 1, MENU_W - 24, b.size.height - 2, 11, _white(0.09))
        width = MENU_W - 40 - 72
        label, h = self._text_box(entry["text"], width)
        lines = 1 if h < 24 else 2
        label.drawWithRect_options_(NSMakeRect(20, 8, width, 17.0 * lines + 2),
                                    AppKit.NSStringDrawingUsesLineFragmentOrigin | AppKit.NSStringDrawingTruncatesLastVisibleLine)
        parts = [_ago(now - float(entry.get("at", now)))]
        if entry.get("app"):
            parts.append(entry["app"])
        parts.append(f"{entry.get('words', 0)} word{'' if entry.get('words') == 1 else 's'}")
        if entry.get("improved"):
            parts.append("fixed up")
        _text(" · ".join(parts), 11, _white(0.46), truncate=True).drawInRect_(NSMakeRect(20, 11 + 17.0 * lines, width, 15))
        if lit:
            cy = b.size.height / 2
            _round_rect(MENU_W - 20 - 29 - 5 - 29, cy - 14.5, 29, 29, 8.5, _white(0.13))
            _draw_symbol("doc.on.doc", 11.5, _white(0.96), MENU_W - 20 - 29 - 5 - 14.5, cy)
            _round_rect(MENU_W - 20 - 29, cy - 14.5, 29, 29, 8.5, _white(1.0))
            _draw_symbol("arrow.turn.down.left", 11.5, NSColor.colorWithSRGBRed_green_blue_alpha_(0.07, 0.07, 0.07, 1.0), MENU_W - 20 - 14.5, cy, 1.0, "semibold")

    def _click_recent(self, view, x, entry) -> bool:
        copy_left = MENU_W - 20 - 29 - 5 - 29
        if copy_left - 3 <= x < copy_left + 29 + 2:
            board = AppKit.NSPasteboard.generalPasteboard()
            board.clearContents()
            board.setString_forType_(entry["text"], AppKit.NSPasteboardTypeString)
            return True
        # anywhere else on the row: type it again, once the menu is gone and the app in front has
        # the keys back
        threading.Timer(0.25, self.source.type_again, args=(entry["id"],)).start()
        return True

    # -- foot ----------------------------------------------------------------- #

    def _draw_health(self, b, ok, text) -> None:
        cy = b.size.height / 2
        w = _draw_symbol("checkmark" if ok else "exclamationmark.triangle.fill", 10.5, _rgb(GREEN if ok else AMBER), 26, cy, 1.0, "bold")
        _text(text, 11.5, _white(0.55), truncate=True).drawInRect_(NSMakeRect(26 + max(w, 12) / 2 + 6, cy - 8, MENU_W - 60, 16))

    # -- dictionary ----------------------------------------------------------- #

    def _edit_dictionary(self) -> None:
        if self._editor is None:
            self._editor = _DictionaryEditor.alloc().init()
        self._editor.open(self.source.dictionary(), self.source.set_dictionary)


class _DictionaryEditor(AppKit.NSObject):
    """A small window: the names and words Whisper should spell right, one per line."""

    @objc.python_method
    def open(self, words, on_save) -> None:
        self.on_save = on_save
        if getattr(self, "window", None) is None:
            style = AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable
            window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                NSMakeRect(0, 0, 360, 380), style, AppKit.NSBackingStoreBuffered, False)
            window.setTitle_("Whisper dictionary")
            window.setReleasedWhenClosed_(False)
            window.setLevel_(AppKit.NSFloatingWindowLevel)
            content = window.contentView()
            note = AppKit.NSTextField.labelWithString_("Names and words to spell right. One per line.")
            note.setFrame_(NSMakeRect(20, 344, 320, 18))
            note.setTextColor_(NSColor.secondaryLabelColor())
            content.addSubview_(note)
            scroll = AppKit.NSScrollView.alloc().initWithFrame_(NSMakeRect(20, 60, 320, 276))
            scroll.setHasVerticalScroller_(True)
            scroll.setBorderType_(AppKit.NSBezelBorder)
            text = AppKit.NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, 304, 276))
            text.setFont_(NSFont.systemFontOfSize_(13))
            text.setRichText_(False)
            text.setAutomaticSpellingCorrectionEnabled_(False)
            text.setAutomaticTextReplacementEnabled_(False)
            text.setVerticallyResizable_(True)
            text.setAutoresizingMask_(AppKit.NSViewWidthSizable)
            scroll.setDocumentView_(text)
            content.addSubview_(scroll)
            save = AppKit.NSButton.buttonWithTitle_target_action_("Save", self, "save:")
            save.setFrame_(NSMakeRect(250, 16, 90, 32))
            save.setKeyEquivalent_("s")  # Cmd+S; Return stays a new line in the list
            save.setKeyEquivalentModifierMask_(AppKit.NSEventModifierFlagCommand)
            content.addSubview_(save)
            cancel = AppKit.NSButton.buttonWithTitle_target_action_("Cancel", self, "cancel:")
            cancel.setFrame_(NSMakeRect(156, 16, 90, 32))
            cancel.setKeyEquivalent_("\x1b")
            content.addSubview_(cancel)
            window.setDelegate_(self)
            self.window, self.text = window, text
        self.text.setString_("\n".join(words))
        self.window.center()
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        self.window.makeKeyAndOrderFront_(None)

    def save_(self, sender):
        words, seen = [], set()
        for line in str(self.text.string()).splitlines():
            word = line.strip()
            if word and word.lower() not in seen:
                seen.add(word.lower())
                words.append(word)
        self._close()
        self.on_save(words)

    def cancel_(self, sender):
        self._close()

    def windowWillClose_(self, notification):
        AppKit.NSApp.hide_(None)

    @objc.python_method
    def _close(self) -> None:
        self.window.orderOut_(None)
        AppKit.NSApp.hide_(None)  # hand the keyboard back to the app that was in front: the next dictation goes there


# --------------------------------------------------------------------------- #
# pictures for the tests: nothing appears on the screen
# --------------------------------------------------------------------------- #

def picture(view, path: str) -> None:
    """Save what `view` draws as a PNG."""
    rep = view.bitmapImageRepForCachingDisplayInRect_(view.bounds())
    view.cacheDisplayInRect_toBitmapImageRep_(view.bounds(), rep)
    rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, None).writeToFile_atomically_(path, True)


class _Backdrop(NSView):
    """A stand-in for the top of the screen (or the menu's dark material) behind what is tested."""

    def isFlipped(self):
        return True

    def drawRect_(self, rect):
        self.colour.setFill()
        AppKit.NSRectFill(self.bounds())


class _Holder(NSView):
    def isFlipped(self):
        return True


def island_picture(state: dict, path: str) -> None:
    capsule = state.get("capsule", False)
    width = (CAPSULE_GAP + CAPSULE_WIDER if capsule else state["notch_w"]) + 2 * (WING + FILLET) + 60
    height = (CAPSULE_H if capsule else state["notch_h"]) + ROW2 + 24
    back = _Backdrop.alloc().initWithFrame_(NSMakeRect(0, 0, width, height))
    back.colour = NSColor.colorWithSRGBRed_green_blue_alpha_(0.20, 0.30, 0.66, 1.0)
    view = _IslandView.alloc().initWithFrame_(NSMakeRect(29, 10 if capsule else 0, width - 58, height - 10))
    view.state = state
    back.addSubview_(view)
    picture(back, path)


def menu_picture(menu_bar: "MenuBar", path: str, lit_row: int | None = 0) -> None:
    """The menu's own rows stacked as they appear (the standard items at the bottom are left out)."""
    views = [item.view() for item in menu_bar.menu.itemArray() if item.view() is not None]
    height = sum(v.frame().size.height for v in views) + 12
    back = _Backdrop.alloc().initWithFrame_(NSMakeRect(0, 0, MENU_W, height))
    back.colour = NSColor.colorWithSRGBRed_green_blue_alpha_(0.11, 0.11, 0.13, 1.0)
    y, recent = 6.0, 0
    for view in views:
        if view.lights:
            view.hover = recent == lit_row
            recent += 1
        # a menu item's view keeps its own origin, so each row gets a holder at the right height
        holder = _Holder.alloc().initWithFrame_(NSMakeRect(0, y, MENU_W, view.frame().size.height))
        holder.addSubview_(view)
        back.addSubview_(holder)
        y += view.frame().size.height
    picture(back, path)
