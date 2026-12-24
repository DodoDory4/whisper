"""Tiny floating pill at the bottom of the screen that shows Whisper's state.

starting   -> dim dot + flat bars: key seen, microphone still opening (don't talk yet)
listening  -> red pulsing dot + live mic level bars
working    -> amber dot + subtle wave
missed     -> grey dot + flat bars, shown briefly when a take ended with nothing typed
None       -> hidden

All AppKit calls happen on the main thread in tick(); other threads only call set().
"""
from __future__ import annotations

import math
import time

import AppKit
import objc
from AppKit import (
    NSBezierPath,
    NSColor,
    NSEvent,
    NSMakeRect,
    NSPanel,
    NSScreen,
)

W, H = 94, 30
BARS = 9
_WAKE_SUBTYPE = 0x4D55  # "MU" — internal wakeup event for pump()


def ensure_app():
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    app.finishLaunching()
    return app


def pump(app, timeout: float) -> None:
    """Run the main loop for up to `timeout` seconds, handling clicks and key taps."""
    event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
        AppKit.NSEventMaskAny,
        AppKit.NSDate.dateWithTimeIntervalSinceNow_(timeout),
        AppKit.NSDefaultRunLoopMode,
        True,
    )
    if event is not None and not (
        event.type() == AppKit.NSEventTypeApplicationDefined
        and event.subtype() == _WAKE_SUBTYPE
    ):
        app.sendEvent_(event)


class _MenuTarget(AppKit.NSObject):
    def initWithCallback_(self, callback):
        self = objc.super(_MenuTarget, self).init()
        if self is None:
            return None
        self.callback = callback
        return self

    def pick_(self, sender):
        self.callback(sender.representedObject())


class MenuBar:
    """Menu-bar button showing the dictation language; click to switch or quit."""

    def __init__(self, languages: dict, current: str, on_pick, on_quit,
                 toggles: dict | None = None, on_toggle=None):
        """toggles: {key: (title, is_on)}; on_toggle(key, new_state)."""
        self.on_pick, self.on_quit, self.on_toggle = on_pick, on_quit, on_toggle
        self.target = _MenuTarget.alloc().initWithCallback_(self._picked)
        self.item = AppKit.NSStatusBar.systemStatusBar().statusItemWithLength_(
            AppKit.NSVariableStatusItemLength
        )
        menu = AppKit.NSMenu.alloc().init()
        menu.addItemWithTitle_action_keyEquivalent_("Dictation language", None, "")
        self.language_items = {}
        for code, name in languages.items():
            entry = self._add(menu, name, code)
            self.language_items[code] = entry
        self.toggle_items = {}
        if toggles:
            menu.addItem_(AppKit.NSMenuItem.separatorItem())
            for key, (title, is_on) in toggles.items():
                entry = self._add(menu, title, f"toggle:{key}")
                entry.setState_(AppKit.NSControlStateValueOn if is_on else AppKit.NSControlStateValueOff)
                self.toggle_items[key] = entry
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        self._add(menu, "Quit Whisper", "__quit__")
        self.item.setMenu_(menu)
        self.show(current)

    def _add(self, menu, title: str, value: str):
        entry = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, "pick:", "")
        entry.setTarget_(self.target)
        entry.setRepresentedObject_(value)
        menu.addItem_(entry)
        return entry

    def _picked(self, value: str) -> None:
        if value == "__quit__":
            self.on_quit()
        elif value.startswith("toggle:"):
            key = value.split(":", 1)[1]
            entry = self.toggle_items[key]
            new_state = entry.state() != AppKit.NSControlStateValueOn
            entry.setState_(AppKit.NSControlStateValueOn if new_state else AppKit.NSControlStateValueOff)
            if self.on_toggle:
                self.on_toggle(key, new_state)
        else:
            self.on_pick(value)

    def show(self, code: str) -> None:
        title = "🎙" if code == "auto" else f"🎙 {code.upper()}"
        self.item.button().setTitle_(title)
        for c, entry in self.language_items.items():
            entry.setState_(AppKit.NSControlStateValueOn if c == code else AppKit.NSControlStateValueOff)


class _PillView(AppKit.NSView):
    def initWithFrame_(self, frame):
        self = objc.super(_PillView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.mode = "listening"
        self.levels = [0.0] * BARS
        self.phase = 0.0
        return self

    def isOpaque(self):
        return False

    def drawRect_(self, rect):
        bounds = self.bounds()
        pill = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(bounds, H / 2, H / 2)
        NSColor.colorWithCalibratedWhite_alpha_(0.08, 0.92).setFill()
        pill.fill()

        # Subtle crisp rim so the pill stands out cleanly against dark windows too.
        inset = NSMakeRect(0.5, 0.5, bounds.size.width - 1.0, bounds.size.height - 1.0)
        border = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(inset, (H - 1) / 2, (H - 1) / 2)
        border.setLineWidth_(1.0)
        NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.14).setStroke()
        border.stroke()

        listening = self.mode == "listening"
        idle = self.mode in ("starting", "missed")  # nothing is being heard: flat, dimmed bars
        if listening:
            dot = NSColor.systemRedColor().colorWithAlphaComponent_(0.6 + 0.4 * math.sin(self.phase * 6) ** 2)
        elif self.mode == "starting":
            dot = NSColor.systemRedColor().colorWithAlphaComponent_(0.35)
        elif self.mode == "missed":
            dot = NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.45)
        else:
            dot = NSColor.systemOrangeColor()
        dot.setFill()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(12, H / 2 - 4, 8, 8)).fill()

        NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.35 if idle else 0.92).setFill()
        x = 30
        for i, level in enumerate(self.levels):
            if idle:
                level = 0.0
            elif not listening:
                level = 0.15 + 0.35 * (1 + math.sin(self.phase * 7 - i * 0.8)) / 2
            h = 4 + level * 18
            NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                NSMakeRect(x, H / 2 - h / 2, 3, h), 1.5, 1.5
            ).fill()
            x += 6


class Hud:
    def __init__(self, level_source=None):
        """level_source: callable returning the current mic level 0..1 (any thread)."""
        self.app = ensure_app()
        self.panel = None
        self.view = None
        self.level_source = level_source or (lambda: 0.0)
        self.tag = ""                  # e.g. "EN" / "NL"
        self.want: str | None = None   # written by any thread
        self.flash_mode: str | None = None  # shown for a moment whenever nothing else is wanted
        self.flash_until = 0.0
        self.shown: str | None = None  # main thread only
        self._levels = [0.0] * BARS
        self._last_sample = 0.0
        self._panel_at = 0.0

    def set(self, mode: str | None) -> None:
        if mode is not None:
            self.flash_until = 0.0  # something new is going on: a flash still pending is dropped
        if mode == self.want:
            return
        self.want = mode
        self._wake()

    def flash(self, mode: str, seconds: float) -> None:
        """Show `mode` for a moment (any thread), unless something else is going on."""
        self.flash_mode = mode
        self.flash_until = time.monotonic() + seconds
        self._wake()

    def _wake(self) -> None:
        # Wake the main-thread pump() immediately instead of waiting up to 100 ms.
        try:
            ev = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
                AppKit.NSEventTypeApplicationDefined, (0, 0), 0, 0, 0, None, _WAKE_SUBTYPE, 0, 0
            )
            if ev is not None:
                self.app.postEvent_atStart_(ev, True)
        except Exception:  # noqa: BLE001
            pass

    @property
    def active(self) -> bool:
        return self.shown is not None or self.want is not None or time.monotonic() < self.flash_until

    def _create_panel(self, mode: str) -> None:
        # Build a fresh NSPanel on each appearance. Reusing a long-lived
        # orderOut'd panel across native Full-Screen Spaces triggers a macOS
        # WindowServer bug where the panel gets trapped on an inactive Space
        # and orderFrontRegardless() renders invisibly off-space.
        style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, W, H), style, AppKit.NSBackingStoreBuffered, False
        )
        panel.setReleasedWhenClosed_(False)
        panel.setFloatingPanel_(True)
        panel.setCanHide_(False)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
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
        view = _PillView.alloc().initWithFrame_(NSMakeRect(0, 0, W, H))
        view.mode = mode
        view.levels = list(self._levels)
        panel.setContentView_(view)
        self._place(panel)
        panel.orderFrontRegardless()
        self.panel = panel
        self.view = view
        self._panel_at = time.monotonic()

    def _destroy_panel(self) -> None:
        if self.panel is not None:
            self.panel.orderOut_(None)
            self.panel.close()
            self.panel = None
            self.view = None

    def tick(self) -> None:
        """Call often (~30 Hz) from the main thread."""
        mode = self.want
        if mode is None and time.monotonic() < self.flash_until:
            mode = self.flash_mode
        if mode is None:
            if self.panel is not None or self.shown is not None:
                self._destroy_panel()
                self.shown = None
            return

        now = time.monotonic()
        if self.shown is None:
            self._levels = [0.0] * BARS
            self._last_sample = 0.0

        # Create a fresh panel when showing, or rescue it if macOS dropped it
        # off the active Space (e.g. user swiped Spaces mid-take).
        needs_panel = self.panel is None
        if not needs_panel and (now - self._panel_at) >= 0.25:
            if not self.panel.isVisible() or not self.panel.isOnActiveSpace():
                needs_panel = True

        if needs_panel:
            self._destroy_panel()
            self._create_panel(mode)
        elif mode != self.shown:
            self.panel.orderFrontRegardless()

        self.shown = mode
        self.view.mode = mode
        self.view.phase = now
        if mode == "listening" and (now - self._last_sample) >= (1 / 35):
            level = max(0.0, min(1.0, float(self.level_source())))
            self._levels = self._levels[1:] + [level]
            self.view.levels = self._levels
            self._last_sample = now
        self.view.setNeedsDisplay_(True)
        self.panel.displayIfNeeded()

    def _place(self, panel) -> None:
        screens = list(NSScreen.screens() or ())
        if not screens:
            return
        mouse = NSEvent.mouseLocation()
        screen = None
        for candidate in screens:
            f = candidate.frame()
            if (
                f.origin.x <= mouse.x <= f.origin.x + f.size.width
                and f.origin.y <= mouse.y <= f.origin.y + f.size.height
            ):
                screen = candidate
                break
        if screen is None:
            screen = NSScreen.mainScreen() or screens[0]
        area = screen.visibleFrame()
        x = area.origin.x + (area.size.width - W) / 2
        y = area.origin.y + 28
        panel.setFrameOrigin_((x, y))
