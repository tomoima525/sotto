"""Floating window that shows live text while you speak.

It never takes keyboard focus, so the final paste still lands in your app. Build
and call it on the main thread only.
"""

from __future__ import annotations

from AppKit import (
    NSBackingStoreBuffered,
    NSColor,
    NSFont,
    NSMakeRect,
    NSPanel,
    NSScreen,
    NSStatusWindowLevel,
    NSTextField,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowCollectionBehaviorStationary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
)

WIDTH, MAX_TEXT_HEIGHT = 560.0, 90.0  # about five lines
MARGIN_TOP, PAD_X, PAD_Y = 12.0, 16.0, 12.0
PLACEHOLDER = "Listening…"


class _Panel(NSPanel):
    def canBecomeKeyWindow(self):  # noqa: N802
        return False

    def canBecomeMainWindow(self):  # noqa: N802
        return False


class LiveTextWindow:
    def __init__(self) -> None:
        panel = _Panel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, WIDTH, 40),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered, False,
        )
        panel.setLevel_(NSStatusWindowLevel)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        content = panel.contentView()
        content.setWantsLayer_(True)
        content.layer().setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0.0, 0.8).CGColor())
        content.layer().setCornerRadius_(12.0)
        label = NSTextField.wrappingLabelWithString_("")
        label.setSelectable_(False)
        label.setTextColor_(NSColor.whiteColor())
        label.setFont_(NSFont.systemFontOfSize_(14.0))
        content.addSubview_(label)
        self.panel, self._label = panel, label

    def show(self) -> None:
        self.set_text("")
        self.panel.orderFrontRegardless()

    def set_text(self, text: str) -> None:
        text = text.strip() or PLACEHOLDER
        height, cut = self._measure(text), 0
        while height > MAX_TEXT_HEIGHT:  # keep the newest words
            cut += 10
            height = self._measure("…" + text[cut:])
        self._label.setFrame_(NSMakeRect(PAD_X, PAD_Y, WIDTH - 2 * PAD_X, height))
        screen = NSScreen.mainScreen()  # the one with the focused window
        if screen is None:
            return
        area, total = screen.visibleFrame(), height + 2 * PAD_Y
        self.panel.setFrame_display_(NSMakeRect(
            area.origin.x + (area.size.width - WIDTH) / 2,
            area.origin.y + area.size.height - total - MARGIN_TOP, WIDTH, total), True)

    def _measure(self, text: str) -> float:
        self._label.setStringValue_(text)
        return self._label.cell().cellSizeForBounds_(
            NSMakeRect(0, 0, WIDTH - 2 * PAD_X, 10_000)).height

    def hide(self) -> None:
        self.panel.orderOut_(None)
        self._label.setStringValue_("")  # do not keep the transcript around
