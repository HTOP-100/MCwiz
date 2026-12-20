"""The list of block kinds a voxel model reads, and how it changes between game versions.

A vocabulary is a list of kind names; a tile and a model mean a kind by its
index in it. Kept apart from `voxel_tiles`, which cuts the tiles, so that the
trainer on a rented machine can use it without the world readers.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np


AIR_KIND, OTHER_KIND, OUTSIDE_KIND = "air", "<other>", "<outside>"
AIR_INDEX, OTHER_INDEX = 0, 1
# Names one block has had in other game versions, old to new: `grass` became `short_grass` in
# 1.20.3 and `chain` became `iron_chain` in 1.21.9. A model trained with these (`train-voxel
# --kind-aliases`) reads the block as one kind whatever version saved the world. Without them the
# chains of the training world (1.21.3) and those of a 26.x server are two kinds, and the model has
# seen the second only in mineshafts.
KIND_ALIASES: dict[str, str] = {"grass": "short_grass", "chain": "iron_chain"}


def check_kind_vocabulary(vocab: Sequence[str]) -> list[str]:
    vocab = [str(kind) for kind in vocab]
    if vocab[:2] != [AIR_KIND, OTHER_KIND]:
        raise ValueError(f"a kind vocabulary starts with {AIR_KIND!r} and {OTHER_KIND!r}, not {vocab[:2]}")
    if len(set(vocab)) != len(vocab):
        raise ValueError("the kind vocabulary lists a kind twice")
    if len(vocab) > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"{len(vocab)} kinds do not fit into uint16")
    return vocab


def alias_table(vocab: Sequence[str], aliases: Mapping[str, str] | None) -> np.ndarray | None:
    """Kind index to kind index under `aliases`, or None when nothing changes.

    For tiles that were cut before a model began to alias: the tile holds the
    index of `chain`, the model wants that of `iron_chain`. An alias whose
    target the vocabulary lacks is left alone, so the kind keeps its own entry.
    """
    index = {kind: i for i, kind in enumerate(vocab)}
    table = np.arange(len(vocab), dtype=np.uint16)
    for old, new in (aliases or {}).items():
        if old in index and new in index:
            table[index[old]] = index[new]
    return None if np.array_equal(table, np.arange(len(vocab))) else table


def extend_kind_vocabulary(vocab: Sequence[str], kinds: Iterable[str]) -> list[str]:
    """`vocab` with the kinds it lacks appended in sorted order.

    Appending keeps every index of the old list, so tiles cut with the old
    vocabulary stay valid under the new one and need no rebuild.
    """
    vocab = check_kind_vocabulary(vocab)
    known = set(vocab)
    return check_kind_vocabulary([*vocab, *sorted({str(kind) for kind in kinds} - known - {""})])


def compatible_vocabularies(first: Sequence[str], second: Sequence[str]) -> bool:
    """True when one list is the beginning of the other: every index both know means the same kind."""
    shorter, longer = sorted((list(first), list(second)), key=len)
    return longer[: len(shorter)] == shorter
