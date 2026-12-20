use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Read;

use fastnbt::{from_bytes, Value};
use flate2::read::ZlibDecoder;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

const SECTION_SIZE: usize = 16;
const CHUNKS_PER_REGION: usize = 32;
const REGION_SIZE: usize = SECTION_SIZE * CHUNKS_PER_REGION;
const RAW_MASK_REGION_MAGIC: &[u8; 8] = b"MCRMRG1\0";
const RAW_MASK_REGION_VERSION: i32 = 1;
const RAW_MASK_REGION_HEADER_SIZE: usize = 88;
const RAW_MASK_REGION_INDEX_ENTRY_SIZE: usize = 36;
const IGNORED_PROPERTIES: &[&str] = &["waterlogged", "powered", "lit", "open", "in_wall", "snowy"];
/// Palette entry forms this build reads: 1 is `Name`/`Properties` (until 26.2), 2 adds
/// `id`/`properties` and plain strings (26.3 on). The Python side refuses a build below 2,
/// because such a build reads every block of a 26.3 chunk as air.
const PALETTE_FORMS: i32 = 2;

/// Block id to the property values of its default state.
type DefaultStates = HashMap<String, Vec<(String, String)>>;

#[pyfunction]
#[pyo3(signature = (region_path, block_to_id, group_variants, default_states=None))]
fn load_region_sections<'py>(
    py: Python<'py>,
    region_path: &str,
    block_to_id: &Bound<'py, PyDict>,
    group_variants: bool,
    default_states: Option<&Bound<'py, PyDict>>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyList>)> {
    let data = fs::read(region_path).map_err(|e| PyIOError::new_err(e.to_string()))?;
    let mut palette = python_palette(block_to_id)?;
    let defaults = python_default_states(default_states)?;
    let mut new_keys: Vec<String> = Vec::new();
    let chunks = PyDict::new_bound(py);

    for cz in 0..CHUNKS_PER_REGION {
        for cx in 0..CHUNKS_PER_REGION {
            let header_offset = 4 * (cx + cz * CHUNKS_PER_REGION);
            if header_offset + 4 > data.len() {
                continue;
            }
            let raw = u32::from_be_bytes([
                data[header_offset],
                data[header_offset + 1],
                data[header_offset + 2],
                data[header_offset + 3],
            ]);
            if raw == 0 {
                continue;
            }

            let sector_offset = ((raw >> 8) as usize) * 4096;
            if sector_offset + 5 > data.len() {
                continue;
            }
            let length = u32::from_be_bytes([
                data[sector_offset],
                data[sector_offset + 1],
                data[sector_offset + 2],
                data[sector_offset + 3],
            ]) as usize;
            if length == 0 || sector_offset + 4 + length > data.len() {
                continue;
            }
            let compression = data[sector_offset + 4];
            if compression != 2 {
                continue;
            }

            let chunk_data = &data[sector_offset + 5..sector_offset + 4 + length];
            let mut decoder = ZlibDecoder::new(chunk_data);
            let mut decompressed = Vec::new();
            if decoder.read_to_end(&mut decompressed).is_err() {
                continue;
            }
            let Ok(nbt) = from_bytes::<Value>(&decompressed) else {
                continue;
            };
            let sections = parse_chunk_sections(
                py,
                &nbt,
                &mut palette,
                &mut new_keys,
                group_variants,
                &defaults,
            )?;
            if sections.len() > 0 {
                chunks.set_item((cx as i32, cz as i32), sections)?;
            }
        }
    }

    Ok((chunks, PyList::new_bound(py, new_keys)))
}

#[pyfunction]
fn read_raw_mask_region_mask<'py>(
    py: Python<'py>,
    region_path: &str,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyAny>)> {
    let data = fs::read(region_path).map_err(|e| PyIOError::new_err(e.to_string()))?;
    if data.len() < RAW_MASK_REGION_HEADER_SIZE {
        return Err(PyValueError::new_err("raw mask region header is truncated"));
    }
    if &data[0..8] != RAW_MASK_REGION_MAGIC {
        return Err(PyValueError::new_err("unsupported raw mask region magic"));
    }

    let version = read_i32_be(&data, 8)?;
    if version != RAW_MASK_REGION_VERSION {
        return Err(PyValueError::new_err("unsupported raw mask region version"));
    }
    let rx = read_i32_be(&data, 12)?;
    let rz = read_i32_be(&data, 16)?;
    let y_min = read_i32_be(&data, 20)?;
    let y_count = read_i32_be(&data, 24)? as usize;
    let tile_count = read_i32_be(&data, 28)?;
    let included_voxels = read_i64_be(&data, 32)?;
    let index_offset = read_i64_be(&data, 40)? as usize;
    let payload_offset = read_i64_be(&data, 48)? as usize;
    if y_count == 0 {
        return Err(PyValueError::new_err("raw mask region y_count is zero"));
    }
    if index_offset + CHUNKS_PER_REGION * CHUNKS_PER_REGION * RAW_MASK_REGION_INDEX_ENTRY_SIZE > data.len() {
        return Err(PyValueError::new_err("raw mask region index is truncated"));
    }
    if payload_offset > data.len() {
        return Err(PyValueError::new_err("raw mask region payload offset is invalid"));
    }

    let mode_raw = &data[56..88];
    let mode_end = mode_raw.iter().position(|b| *b == 0).unwrap_or(mode_raw.len());
    let mode = String::from_utf8_lossy(&mode_raw[..mode_end]).to_string();
    let mut mask = vec![false; REGION_SIZE * y_count * REGION_SIZE];

    for local_cx in 0..CHUNKS_PER_REGION {
        for local_cz in 0..CHUNKS_PER_REGION {
            let entry_i = local_cx * CHUNKS_PER_REGION + local_cz;
            let entry_offset = index_offset + entry_i * RAW_MASK_REGION_INDEX_ENTRY_SIZE;
            let present = data[entry_offset] != 0;
            if !present {
                continue;
            }
            let chunk_x = read_i32_be(&data, entry_offset + 4)?;
            let chunk_z = read_i32_be(&data, entry_offset + 8)?;
            let _included = read_i32_be(&data, entry_offset + 12)?;
            let uncompressed = read_i32_be(&data, entry_offset + 16)? as usize;
            let offset = read_i64_be(&data, entry_offset + 20)? as usize;
            let length = read_i64_be(&data, entry_offset + 28)? as usize;
            if offset + length > data.len() {
                return Err(PyValueError::new_err("raw mask region payload is truncated"));
            }
            let expected_chunk_x = rx * CHUNKS_PER_REGION as i32 + local_cx as i32;
            let expected_chunk_z = rz * CHUNKS_PER_REGION as i32 + local_cz as i32;
            if chunk_x != expected_chunk_x || chunk_z != expected_chunk_z {
                return Err(PyValueError::new_err("raw mask region index coordinate mismatch"));
            }

            let mut decoder = ZlibDecoder::new(&data[offset..offset + length]);
            let mut packed = Vec::new();
            decoder
                .read_to_end(&mut packed)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if packed.len() != uncompressed {
                return Err(PyValueError::new_err(
                    "raw mask region tile decompressed size mismatch",
                ));
            }

            let tile_bits = SECTION_SIZE * y_count * SECTION_SIZE;
            let x0 = local_cx * SECTION_SIZE;
            let z0 = local_cz * SECTION_SIZE;
            for bit_idx in 0..tile_bits {
                let byte = packed.get(bit_idx / 8).copied().unwrap_or(0);
                if byte & (1 << (bit_idx % 8)) == 0 {
                    continue;
                }
                let y = bit_idx / (SECTION_SIZE * SECTION_SIZE);
                let rem = bit_idx % (SECTION_SIZE * SECTION_SIZE);
                let z = rem / SECTION_SIZE;
                let x = rem % SECTION_SIZE;
                let dst = ((x0 + x) * y_count + y) * REGION_SIZE + (z0 + z);
                mask[dst] = true;
            }
        }
    }

    let header = PyDict::new_bound(py);
    header.set_item("region_x", rx)?;
    header.set_item("region_z", rz)?;
    header.set_item("region", (rx, rz))?;
    header.set_item("y_min", y_min)?;
    header.set_item("y_count", y_count as i32)?;
    header.set_item("mode", mode)?;
    header.set_item("tiles", tile_count)?;
    header.set_item("included_voxels", included_voxels)?;
    header.set_item("index_offset", index_offset as i64)?;
    header.set_item("payload_offset", payload_offset as i64)?;

    let arr = PyArray1::from_vec_bound(py, mask)
        .reshape([REGION_SIZE, y_count, REGION_SIZE])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((header, arr.into_any()))
}

fn python_palette(block_to_id: &Bound<'_, PyDict>) -> PyResult<HashMap<String, i32>> {
    let mut out = HashMap::new();
    for (key, value) in block_to_id.iter() {
        out.insert(key.extract::<String>()?, value.extract::<i32>()?);
    }
    Ok(out)
}

fn python_default_states(default_states: Option<&Bound<'_, PyDict>>) -> PyResult<DefaultStates> {
    let mut out = DefaultStates::new();
    let Some(default_states) = default_states else {
        return Ok(out);
    };
    for (block, properties) in default_states.iter() {
        let properties = properties.downcast::<PyDict>()?;
        let mut values = Vec::with_capacity(properties.len());
        for (key, value) in properties.iter() {
            values.push((key.extract::<String>()?, value.extract::<String>()?));
        }
        out.insert(block.extract::<String>()?, values);
    }
    Ok(out)
}

fn parse_chunk_sections<'py>(
    py: Python<'py>,
    nbt: &Value,
    palette: &mut HashMap<String, i32>,
    new_keys: &mut Vec<String>,
    group_variants: bool,
    defaults: &DefaultStates,
) -> PyResult<Bound<'py, PyDict>> {
    let sections_out = PyDict::new_bound(py);
    let Some(root) = compound_root(nbt) else {
        return Ok(sections_out);
    };
    let Some(Value::List(sections)) = root.get("sections") else {
        return Ok(sections_out);
    };

    for section in sections {
        let Value::Compound(section_map) = section else {
            continue;
        };
        let y = int_value(section_map.get("Y")).unwrap_or(0);
        let Some(Value::Compound(block_states)) = section_map.get("block_states") else {
            continue;
        };
        let Some(Value::List(section_palette)) = block_states.get("palette") else {
            continue;
        };
        if section_palette.is_empty() {
            continue;
        }

        let mut local_palette = Vec::with_capacity(section_palette.len());
        // Every entry gets an id, also one this build cannot read: skipping one would shift
        // the indices of all entries after it.
        for entry in section_palette {
            let key = normalize_block_state(entry, group_variants, defaults);
            let id = get_or_add_id(palette, new_keys, key);
            local_palette.push(id);
        }
        if local_palette.is_empty() {
            continue;
        }

        let blocks = if local_palette.len() == 1 {
            vec![local_palette[0]; SECTION_SIZE * SECTION_SIZE * SECTION_SIZE]
        } else {
            let packed = match block_states.get("data") {
                Some(Value::LongArray(v)) => &v[..],
                _ => &[],
            };
            unpack_section(packed, &local_palette)
        };
        let blocks = section_blocks_xyz(blocks)?;
        let arr = PyArray1::from_vec_bound(py, blocks)
            .reshape([SECTION_SIZE, SECTION_SIZE, SECTION_SIZE])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        sections_out.set_item(y, arr)?;
    }

    Ok(sections_out)
}

fn compound_root(value: &Value) -> Option<&HashMap<String, Value>> {
    let Value::Compound(root) = value else {
        return None;
    };
    match root.get("") {
        Some(Value::Compound(inner)) => Some(inner),
        _ => Some(root),
    }
}

/// The palette key of one entry of a chunk section's block palette, in any of its three forms.
///
/// Until 26.2 an entry is a compound with `Name` and `Properties` and lists every property.
/// From 26.3 on it is a compound with `id` and `properties`, or a plain string, and the
/// properties it leaves out are those of the block's default state, which `defaults` holds.
/// A palette that mixes strings and compounds stores each string as a compound with the single
/// key `""`, which is how the game writes a list of mixed types since 1.21.5.
/// Must give the same key as `BlockPalette._normalize` of `mcwiz_data.io.anvil.palette_entry_state`.
fn normalize_block_state(entry: &Value, group_variants: bool, defaults: &DefaultStates) -> String {
    let mut props: BTreeMap<String, String> = BTreeMap::new();
    let mut name = "minecraft:air";
    let entry = match entry {
        Value::Compound(map) if map.len() == 1 => map.get("").unwrap_or(entry),
        _ => entry,
    };
    match entry {
        Value::String(id) => {
            name = id.as_str();
            add_default_properties(&mut props, name, defaults);
        }
        Value::Compound(map) => {
            if let Some(old_name) = string_value(map.get("Name")) {
                name = old_name;
                add_properties(&mut props, map.get("Properties"));
            } else if let Some(id) = string_value(map.get("id")) {
                name = id;
                add_default_properties(&mut props, name, defaults);
                add_properties(&mut props, map.get("properties"));
            }
        }
        _ => {}
    }

    let mut base = name.strip_prefix("minecraft:").unwrap_or(name).to_string();
    if group_variants {
        if let Some(grouped) = material_group(&base) {
            base = grouped.to_string();
        }
    }
    for ignored in IGNORED_PROPERTIES {
        props.remove(*ignored);
    }
    if props.is_empty() {
        return base;
    }
    let props = props
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(",");
    format!("{base}[{props}]")
}

fn add_default_properties(props: &mut BTreeMap<String, String>, name: &str, defaults: &DefaultStates) {
    if let Some(values) = defaults.get(name) {
        for (key, value) in values {
            props.insert(key.clone(), value.clone());
        }
    }
}

fn add_properties(props: &mut BTreeMap<String, String>, properties: Option<&Value>) {
    let Some(Value::Compound(properties)) = properties else {
        return;
    };
    for (key, value) in properties {
        if let Some(value) = string_value(Some(value)) {
            props.insert(key.clone(), value.to_string());
        }
    }
}

fn get_or_add_id(
    palette: &mut HashMap<String, i32>,
    new_keys: &mut Vec<String>,
    key: String,
) -> i32 {
    if let Some(id) = palette.get(&key) {
        return *id;
    }
    let id = palette.len() as i32;
    palette.insert(key.clone(), id);
    new_keys.push(key);
    id
}

fn unpack_section(packed_data: &[i64], local_palette: &[i32]) -> Vec<i32> {
    let total = SECTION_SIZE * SECTION_SIZE * SECTION_SIZE;
    let bits_per_block = std::cmp::max(
        4,
        usize::BITS as usize - (local_palette.len() - 1).leading_zeros() as usize,
    );
    let mask = (1u64 << bits_per_block) - 1;
    let entries_per_long = 64 / bits_per_block;
    let mut blocks = vec![0i32; total];
    let mut idx = 0usize;

    for long_val in packed_data {
        let unsigned = *long_val as u64;
        for entry in 0..entries_per_long {
            if idx >= total {
                break;
            }
            let local_idx = ((unsigned >> (entry * bits_per_block)) & mask) as usize;
            if local_idx < local_palette.len() {
                blocks[idx] = local_palette[local_idx];
            }
            idx += 1;
        }
    }
    blocks
}

fn section_blocks_xyz(blocks_yzx: Vec<i32>) -> PyResult<Vec<i32>> {
    if blocks_yzx.len() != SECTION_SIZE * SECTION_SIZE * SECTION_SIZE {
        return Err(PyValueError::new_err(
            "section block vector has invalid length",
        ));
    }

    let mut blocks_xyz = vec![0i32; SECTION_SIZE * SECTION_SIZE * SECTION_SIZE];
    for y in 0..SECTION_SIZE {
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                let src = (y * SECTION_SIZE + z) * SECTION_SIZE + x;
                let dst = (x * SECTION_SIZE + y) * SECTION_SIZE + z;
                blocks_xyz[dst] = blocks_yzx[src];
            }
        }
    }

    Ok(blocks_xyz)
}

fn int_value(value: Option<&Value>) -> Option<i32> {
    match value {
        Some(Value::Byte(v)) => Some(*v as i32),
        Some(Value::Short(v)) => Some(*v as i32),
        Some(Value::Int(v)) => Some(*v),
        Some(Value::Long(v)) => Some(*v as i32),
        _ => None,
    }
}

fn read_i32_be(data: &[u8], offset: usize) -> PyResult<i32> {
    if offset + 4 > data.len() {
        return Err(PyValueError::new_err("unexpected end of file reading i32"));
    }
    Ok(i32::from_be_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ]))
}

fn read_i64_be(data: &[u8], offset: usize) -> PyResult<i64> {
    if offset + 8 > data.len() {
        return Err(PyValueError::new_err("unexpected end of file reading i64"));
    }
    Ok(i64::from_be_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
        data[offset + 4],
        data[offset + 5],
        data[offset + 6],
        data[offset + 7],
    ]))
}

fn string_value(value: Option<&Value>) -> Option<&str> {
    match value {
        Some(Value::String(v)) => Some(v.as_str()),
        _ => None,
    }
}

fn material_group(base: &str) -> Option<&'static str> {
    match base {
        "oak_planks" | "spruce_planks" | "birch_planks" | "jungle_planks" | "acacia_planks"
        | "dark_oak_planks" | "mangrove_planks" | "cherry_planks" | "bamboo_planks"
        | "crimson_planks" | "warped_planks" => Some("wood_planks"),
        "oak_log" | "spruce_log" | "birch_log" | "jungle_log" | "acacia_log" | "dark_oak_log"
        | "mangrove_log" | "cherry_log" => Some("wood_log"),
        "oak_stairs" | "spruce_stairs" | "birch_stairs" | "jungle_stairs" | "acacia_stairs"
        | "dark_oak_stairs" => Some("wood_stairs"),
        "oak_slab" | "spruce_slab" | "birch_slab" | "jungle_slab" | "acacia_slab"
        | "dark_oak_slab" => Some("wood_slab"),
        "oak_fence" | "spruce_fence" | "birch_fence" | "jungle_fence" => Some("wood_fence"),
        "white_wool" | "orange_wool" | "magenta_wool" | "light_blue_wool" | "yellow_wool"
        | "lime_wool" | "pink_wool" | "gray_wool" | "cyan_wool" | "purple_wool" | "blue_wool"
        | "brown_wool" | "green_wool" | "red_wool" | "black_wool" => Some("wool"),
        "white_concrete" | "orange_concrete" | "magenta_concrete" | "light_blue_concrete" => {
            Some("concrete")
        }
        "white_stained_glass" | "orange_stained_glass" => Some("stained_glass"),
        _ => None,
    }
}

#[pymodule]
fn mcwiz_anvil(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(load_region_sections, module)?)?;
    module.add_function(wrap_pyfunction!(read_raw_mask_region_mask, module)?)?;
    module.add("PALETTE_FORMS", PALETTE_FORMS)?;
    Ok(())
}
