"""Source contract: existing values and semantics, before any model adaptation."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np


class VideoSource(Protocol):
    shape: tuple[int, int, int]
    frame_count: int

    def get_frame(self, index: int) -> np.ndarray:
        ...

    def close(self) -> None:
        ...


@dataclass
class SourceEpisode:
    name: str
    source_kind: str
    source_root: Path
    input_hashes: dict[str, str]
    fps: float
    frame_count: int
    arrays: dict[str, np.ndarray]  # numeric [N,D], string [N]; derived physical fields have separate names/contracts
    videos: dict[str, VideoSource]
    fields: list[dict]
    attributes: list[dict]
    segments: list[tuple[int, int]]
    valid_mask: np.ndarray
    task: str | None = None
    robot_type: str | None = None
    origin_id: str | None = None
    json_documents: dict[str, str] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    action_valid: np.ndarray | None = None  # Only supplied when source semantics are known.
    feature_prefix: str = 'source'

    def close(self) -> None:
        for video in self.videos.values():
            video.close()
