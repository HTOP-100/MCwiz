"""What differs between the world formats of Minecraft versions, in one place.

Every reader of region files goes through this module, so that a world comes
out as the same block states whatever version saved it:

- Until 26.1 the Overworld's region files lie in `<world>/region`. From 26.1 on
  they lie in `<world>/dimensions/minecraft/overworld/region`.
- Until 26.3 an entry of a chunk section's block palette is a compound with
  `Name` and `Properties`. From 26.3 (snapshot 7) on the fields are `id` and
  `properties`, the properties are left out when the block is in its default
  state, and such a block is written as a plain string. A palette that mixes
  strings and compounds stores each string as a compound with the single key
  `""`, the way the game writes any list of mixed types since 1.21.5; in the
  world generated on Paper 26.3 that is the most common form of all. A reader
  that only knows `Name` takes every such block for air and reports an empty
  world without an error.

One region file of an upgraded world can hold chunks in both forms, so the
form is decided entry by entry, never per world.

The properties a 26.3 chunk leaves out are put back from the table of default
states that `scripts/build_block_tables.py` makes from the game's own block
report. Rules elsewhere read properties from the block name (`persistent=true`
for leaves set by hand, `up=true` for a mushroom stem), and a block must have
one palette key, not one per format.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from mcwiz_data.io.unified import BlockState


AIR = "minecraft:air"
LEGACY_REGION_SUBDIR = Path("region")
OVERWORLD_REGION_SUBDIR = Path("dimensions") / "minecraft" / "overworld" / "region"
DEFAULT_STATES_PATH = Path(__file__).resolve().parents[1] / "data" / "block_default_states.json"


def overworld_region_dir(world_dir: str | Path) -> Path:
    """The directory holding the Overworld's `r.X.Z.mca` files of a world of any version.

    A world that has neither layout gets the old path back, so that the caller's
    "no region files" error names a directory people recognise.
    """
    world_dir = Path(world_dir)
    legacy = world_dir / LEGACY_REGION_SUBDIR
    if legacy.is_dir():
        return legacy
    current = world_dir / OVERWORLD_REGION_SUBDIR
    if current.is_dir():
        return current
    return legacy


@lru_cache(maxsize=1)
def default_states() -> dict[str, dict[str, str]]:
    """Block id (with namespace) to the property values of its default state; blocks without properties are absent."""
    if not DEFAULT_STATES_PATH.exists():
        return {}
    return json.loads(DEFAULT_STATES_PATH.read_text(encoding="utf-8"))["defaults"]


def palette_entry_state(entry: object, defaults: Mapping[str, Mapping[str, str]] | None = None) -> BlockState:
    """The block state of one palette entry in any of the forms a chunk can hold.

    `entry` is a compound with `Name`/`Properties` (until 26.2), a compound with
    `id`/`properties` (26.3 on), or a plain string (26.3 on, default state),
    which inside a mixed palette is wrapped as `{"": string}`. In the new forms
    the properties the entry lacks are those of the default state. An old entry
    is taken as it is: it always lists every property, and filling it from a
    newer table could give a block a property its version did not have.
    """
    if defaults is None:
        defaults = default_states()
    if not isinstance(entry, str) and len(entry) == 1 and "" in entry:
        entry = entry[""]
    if isinstance(entry, str):
        name = str(entry)
        return BlockState(name=name, properties=dict(defaults.get(name, {})))
    if "Name" in entry:
        properties = entry.get("Properties") or {}
        return BlockState(name=str(entry["Name"]), properties={str(k): str(v) for k, v in properties.items()})
    if "id" in entry:
        name = str(entry["id"])
        properties = dict(defaults.get(name, {}))
        properties.update({str(k): str(v) for k, v in (entry.get("properties") or {}).items()})
        return BlockState(name=name, properties=properties)
    return BlockState(name=AIR)
