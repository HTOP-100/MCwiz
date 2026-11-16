from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class BlockState:
    name: str
    properties: dict[str, str] = field(default_factory=dict)

    def base_name(self) -> str:
        return self.name.removeprefix("minecraft:")

    def __str__(self) -> str:
        if not self.properties:
            return self.name
        props = ",".join(f"{k}={v}" for k, v in sorted(self.properties.items()))
        return f"{self.name}[{props}]"

    @classmethod
    def from_string(cls, s: str) -> BlockState:
        if "[" in s:
            name, rest = s.split("[", 1)
            props_str = rest.rstrip("]")
            properties = {}
            for pair in props_str.split(","):
                k, v = pair.split("=", 1)
                properties[k] = v
            return cls(name=name, properties=properties)
        return cls(name=s)


@dataclass
class Structure:
    width: int
    height: int
    length: int
    palette: list[BlockState]
    blocks: np.ndarray  # shape (width, height, length), dtype int32, values are palette indices

    label: Optional[str] = None
    description: Optional[str] = None
    source_file: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.width, self.height, self.length)

    @property
    def block_count(self) -> int:
        air_idx = self._air_index()
        if air_idx is None:
            return int(self.blocks.size)
        return int(np.count_nonzero(self.blocks != air_idx))

    @property
    def density(self) -> float:
        return self.block_count / self.blocks.size

    def _air_index(self) -> Optional[int]:
        for i, bs in enumerate(self.palette):
            if bs.name in ("minecraft:air", "air"):
                return i
        return None

    def material_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        unique, freq = np.unique(self.blocks, return_counts=True)
        air_idx = self._air_index()
        for idx, count in zip(unique, freq):
            if idx == air_idx:
                continue
            name = self.palette[int(idx)].base_name()
            counts[name] = counts.get(name, 0) + int(count)
        return dict(sorted(counts.items(), key=lambda x: -x[1]))
