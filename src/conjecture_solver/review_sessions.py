"""Resume an independent reader only against the same immutable report packet."""

import hashlib
import json
from pathlib import Path

from .workspace_sessions import load_session, save_session


class ReviewSession:
    def __init__(self, root, turn, config):
        self.directory = None
        self.config = config
        self.identity = None
        self.messages = []
        if root is None or turn is None:
            return
        purpose = Path(turn) / "purpose.json"
        if not purpose.is_file():
            return
        metadata = json.loads(purpose.read_text())
        relative = metadata.get("review_packet")
        if relative is None:
            return
        base = Path(root).resolve()
        packet = base / relative
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or packet.is_symlink()
            or not packet.resolve().is_relative_to(base / "report_reviews")
            or packet.name != "packet.json"
        ):
            raise ValueError("A review session requires a frozen study report packet")
        self.identity = hashlib.sha256(packet.read_bytes()).hexdigest()
        if self.identity != metadata.get("review_packet_sha256"):
            raise ValueError("Frozen review packet changed before session recovery")
        self.directory = packet.parent / "review-session"
        previous = load_session(self.directory, config)
        if previous.get("packet_sha256") == self.identity:
            self.messages = previous.get("history", [])

    def save(self, messages):
        if self.directory is not None:
            save_session(
                self.directory, self.config, packet_sha256=self.identity, history=messages
            )


def review_binding(root, frozen):
    packet = Path(frozen) / "packet.json"
    return {
        "review_packet": str(packet.relative_to(root)),
        "review_packet_sha256": hashlib.sha256(packet.read_bytes()).hexdigest(),
    }
