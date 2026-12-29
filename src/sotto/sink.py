"""Paste sink bound to the app that was focused when the user stopped talking."""

from __future__ import annotations

from AppKit import NSPasteboard, NSPasteboardTypeString, NSWorkspace

from .injector import accessibility_trusted, inject


class PastePermissionError(RuntimeError):
    """macOS Accessibility permission is missing, so Cmd+V would be ignored."""


class PasteSink:
    def target(self) -> int | None:
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        return int(app.processIdentifier()) if app is not None else None

    def paste(self, text: str) -> None:
        if not accessibility_trusted():
            self.keep(text)  # the user can still paste it by hand
            raise PastePermissionError("Accessibility permission is not granted")
        inject(text)

    def keep(self, text: str) -> None:
        """Leave the text on the clipboard without pasting it anywhere."""
        pasteboard = NSPasteboard.generalPasteboard()
        pasteboard.clearContents()
        pasteboard.setString_forType_(text, NSPasteboardTypeString)
