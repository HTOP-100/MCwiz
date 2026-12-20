"""The MCwiz index: what the detector found in a world, in one SQLite file.

`store` opens the file and holds the mask codec, `grouping` derives objects
from the voxels the models call a player's, and `build` runs the detector over
a world and fills the index. The plugin reads and updates the same file, see
`data/index_schema.sql` for the format.
"""
