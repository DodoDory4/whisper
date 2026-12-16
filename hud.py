"""Tiny floating pill at the bottom of the screen that shows Murmur's state.

listening  -> red pulsing dot + live mic level bars + "Listening"
working    -> amber dot + wave + "Transcribing…"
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
    NSFont,
    NSMakeRect,
    NSPanel,
    NSScreen,
    NSString,
)

W, H = 194, 38
BARS = 7
LABELS = {"listening": "Listening", "working": "Transcribing…"}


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
    if event is not None:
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
        self._add(menu, "Quit Murmur", "__quit__")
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
        self.item.button().setTitle_(f"🎙 {code.upper()}")
        for c, entry in self.language_items.items():
            entry.setState_(AppKit.NSControlStateValueOn if c == code else AppKit.NSControlStateValueOff)


class _PillView(AppKit.NSView):
    def initWithFrame_(self, frame):
        self = objc.super(_PillView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.mode = "listening"
        self.tag = ""
        self.levels = [0.0] * BARS
        self.phase = 0.0
        return self

    def isOpaque(self):
        return False

    def drawRect_(self, rect):
        bounds = self.bounds()
        NSColor.colorWithCalibratedWhite_alpha_(0.08, 0.9).setFill()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(bounds, H / 2, H / 2).fill()

        listening = self.mode == "listening"
        if listening:
            dot = NSColor.systemRedColor().colorWithAlphaComponent_(0.6 + 0.4 * math.sin(self.phase * 6) ** 2)
        else:
            dot = NSColor.systemOrangeColor()
        dot.setFill()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(15, H / 2 - 5, 10, 10)).fill()

        NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.9).setFill()
        x = 34
        for i, level in enumerate(self.levels):
            if not listening:
                level = 0.15 + 0.35 * (1 + math.sin(self.phase * 7 - i * 0.9)) / 2
            h = 4 + level * 20
            NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                NSMakeRect(x, H / 2 - h / 2, 3, h), 1.5, 1.5
            ).fill()
            x += 6

        attrs = {
            AppKit.NSFontAttributeName: NSFont.systemFontOfSize_weight_(13, AppKit.NSFontWeightMedium),
            AppKit.NSForegroundColorAttributeName: NSColor.whiteColor(),
        }
        label = LABELS.get(self.mode, "")
        if self.tag and listening:
            label += f" · {self.tag}"
        NSString.stringWithString_(label).drawAtPoint_withAttributes_(
            (x + 8, H / 2 - 8.5), attrs
        )


class Hud:
    def __init__(self, level_source=None):
        """level_source: callable returning the current mic level 0..1 (any thread)."""
        ensure_app()

        style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, W, H), style, AppKit.NSBackingStoreBuffered, False
        )
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
        )
        self.view = _PillView.alloc().initWithFrame_(NSMakeRect(0, 0, W, H))
        panel.setContentView_(self.view)

        self.panel = panel
        self.level_source = level_source or (lambda: 0.0)
        self.tag = ""                  # e.g. "EN" / "NL"
        self.want: str | None = None   # written by any thread
        self.shown: str | None = None  # main thread only

    def set(self, mode: str | None) -> None:
        self.want = mode

    @property
    def active(self) -> bool:
        return self.shown is not None or self.want is not None

    def tick(self) -> None:
        """Call often (~30 Hz) from the main thread."""
        mode = self.want
        if mode != self.shown:
            if mode is None:
                self.panel.orderOut_(None)
            else:
                if self.shown is None:
                    self.view.levels = [0.0] * BARS
                    self._place()
                self.panel.orderFrontRegardless()
            self.shown = mode
        if mode is None:
            return
        self.view.mode = mode
        self.view.tag = self.tag
        self.view.phase = time.monotonic()
        if mode == "listening":
            level = max(0.0, min(1.0, float(self.level_source())))
            self.view.levels = self.view.levels[1:] + [level]
        self.view.setNeedsDisplay_(True)
        self.panel.displayIfNeeded()

    def _place(self) -> None:
        mouse = NSEvent.mouseLocation()
        screen = NSScreen.mainScreen()
        for candidate in NSScreen.screens():
            if AppKit.NSMouseInRect(mouse, candidate.frame(), False):
                screen = candidate
                break
        area = screen.visibleFrame()
        x = area.origin.x + (area.size.width - W) / 2
        y = area.origin.y + 28
        self.panel.setFrameOrigin_((x, y))
