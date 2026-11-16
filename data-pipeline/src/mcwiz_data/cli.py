from __future__ import annotations

from pathlib import Path

import click


@click.group()
def main():
    """MCwiz Data Pipeline — Minecraft structure classification toolkit."""
    pass


@main.command()
@click.argument("input_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(path_type=Path), default=None,
              help="Existing palette.json to reuse")
def convert(input_dir: Path, output_dir: Path, palette: Path | None):
    """Convert labeled schematics to numpy tensors.

    INPUT_DIR should contain subdirectories named by category,
    each containing .litematic/.schem/.schematic files.
    """
    from mcwiz_data.convert.batch_convert import batch_convert

    result = batch_convert(input_dir, output_dir, palette_path=palette)
    click.echo(f"Converted {result['converted']} structures.")
    click.echo(f"Palette size: {result['palette_size']} block types.")


@main.command()
@click.argument("data_dir", type=click.Path(exists=True, path_type=Path))
@click.option("--train-ratio", default=0.7, help="Training split ratio")
@click.option("--val-ratio", default=0.15, help="Validation split ratio")
@click.option("--seed", default=42, help="Random seed")
def split(data_dir: Path, train_ratio: float, val_ratio: float, seed: int):
    """Create train/val/test splits from converted data."""
    from mcwiz_data.dataset.splits import create_splits

    splits = create_splits(data_dir, train_ratio, val_ratio, seed)
    for name, indices in splits.items():
        click.echo(f"  {name}: {len(indices)} samples")


@main.command()
@click.argument("schematic_path", type=click.Path(exists=True, path_type=Path))
def describe(schematic_path: Path):
    """Generate a description for a schematic file."""
    from mcwiz_data.io import read_schematic
    from mcwiz_data.features.extractor import extract_features
    from mcwiz_data.features.description import generate_description

    structures = read_schematic(schematic_path)
    for i, structure in enumerate(structures):
        features = extract_features(structure)
        desc = generate_description(features)
        click.echo(f"Structure {i}: {desc}")
        click.echo(f"  Materials: {', '.join(features.primary_materials[:5])}")
        click.echo(f"  Functional: {features.functional_profile}")


@main.command()
@click.argument("world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--num-samples", default=200, help="Number of terrain cubes to extract")
@click.option("--cube-size", default=32, help="Vertical size of each sample")
@click.option("--seed", default=42, help="Random seed")
def sample_terrain(world_dir: Path, output_dir: Path, num_samples: int, cube_size: int, seed: int):
    """Extract natural terrain samples from a Minecraft world for detection training."""
    from mcwiz_data.detection.terrain_sampler import TerrainSampler

    sampler = TerrainSampler(cube_size=cube_size)
    samples = sampler.sample_from_world(world_dir, num_samples=num_samples, output_dir=output_dir, seed=seed)
    click.echo(f"Extracted {len(samples)} terrain samples to {output_dir}")


@main.command()
@click.argument("data_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--epochs", default=50, help="Training epochs")
@click.option("--batch-size", default=8, help="Batch size")
@click.option("--lr", default=1e-3, help="Learning rate")
def train_detector(data_dir: Path, output_dir: Path, epochs: int, batch_size: int, lr: float):
    """Train the terrain anomaly detection model."""
    from mcwiz_data.detection.train import train_detector as _train

    result = _train(data_dir, output_dir, epochs=epochs, batch_size=batch_size, lr=lr)
    click.echo(f"Training complete. Final loss: {result['final_loss']:.4f}")
    click.echo(f"Model saved to: {result['model_path']}")


@main.command()
@click.argument("world_dir", type=click.Path(exists=True, path_type=Path))
@click.option("--model-dir", type=click.Path(exists=True, path_type=Path), required=True,
              help="Directory containing terrain_autoencoder.pt and config.json")
@click.option("--palette", type=click.Path(exists=True, path_type=Path), default=None,
              help="palette.json path (defaults to model-dir or terrain_data)")
@click.option("--baselines", type=click.Path(exists=True, path_type=Path), default=None,
              help="Statistical baselines directory (optional, boosts detection)")
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None,
              help="Output path for detections.json (defaults to world_dir/detections.json)")
@click.option("--threshold", default=2.0, help="Neural model anomaly threshold")
@click.option("--stat-threshold", default=0.1, help="Statistical divergence threshold")
@click.option("--min-volume", default=30, help="Minimum detection volume in blocks")
@click.option("--gap-tolerance", default=5, help="Max gap between fragments to merge (blocks)")
def detect(world_dir: Path, model_dir: Path, palette: Path | None, baselines: Path | None,
           output: Path | None, threshold: float, stat_threshold: float, min_volume: int, gap_tolerance: int):
    """Scan a world for player-built structures using the trained detector."""
    from mcwiz_data.detection.scanner import WorldScanner

    model_path = model_dir / "terrain_autoencoder.pt"
    config_path = model_dir / "config.json"

    if palette is None:
        for candidate in [model_dir / "palette.json", Path("terrain_data") / "palette.json"]:
            if candidate.exists():
                palette = candidate
                break
    if palette is None:
        raise click.ClickException("Could not find palette.json. Specify with --palette")

    if output is None:
        output = world_dir / "detections.json"

    scanner = WorldScanner(
        model_path=model_path, config_path=config_path,
        palette_path=palette, baselines_path=baselines,
        threshold=threshold, stat_threshold=stat_threshold, min_volume=min_volume,
    )
    scanner.scan_world(world_dir, output, gap_tolerance=gap_tolerance)


@main.command()
@click.argument("data_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
def train_baselines(data_dir: Path, output_dir: Path):
    """Train per-biome statistical baselines (mixture of biome experts)."""
    from mcwiz_data.detection.statistical import BiomeBaselineModel

    model = BiomeBaselineModel()
    model.train(data_dir)
    model.save(output_dir)


@main.command()
@click.argument("terrain_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("structure_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), default=None,
              help="palette.json for decoding block IDs into BEV feature groups")
@click.option("--samples-per-epoch", default=1000, help="Synthetic samples per epoch")
@click.option("--tile-x", default=64, help="Training tile X size")
@click.option("--tile-y", default=64, help="Training tile Y size")
@click.option("--tile-z", default=64, help="Training tile Z size")
@click.option("--max-structures", default=3, help="Maximum pasted structures per tile")
@click.option("--epochs", default=20, help="Training epochs")
@click.option("--batch-size", default=8, help="Batch size")
@click.option("--lr", default=1e-3, help="Learning rate")
@click.option("--val-ratio", default=0.15, help="Synthetic validation samples as a fraction of train samples")
@click.option("--pos-weight", default=4.0, help="Positive BCE class weight; set 0 to disable")
@click.option("--seed", default=42, help="Random seed")
def train_bev_detector(
    terrain_dir: Path,
    structure_dir: Path,
    output_dir: Path,
    palette: Path | None,
    samples_per_epoch: int,
    tile_x: int,
    tile_y: int,
    tile_z: int,
    max_structures: int,
    epochs: int,
    batch_size: int,
    lr: float,
    val_ratio: float,
    pos_weight: float,
    seed: int,
):
    """Train the BEV synthetic built-area segmentation detector."""
    from mcwiz_data.detection.train_bev import train_bev_detector as _train

    result = _train(
        terrain_dir=terrain_dir,
        structure_dir=structure_dir,
        output_dir=output_dir,
        palette_path=palette,
        samples_per_epoch=samples_per_epoch,
        tile_shape=(tile_x, tile_y, tile_z),
        max_structures=max_structures,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        val_ratio=val_ratio,
        pos_weight=pos_weight,
        seed=seed,
    )
    click.echo(f"Training complete. Final loss: {result['final_loss']:.4f}")
    click.echo(f"Model saved to: {result['model_path']}")


@main.command()
@click.argument("data_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--target-mode", type=click.Choice(["weak", "label", "combined"]), default="combined",
              help="Which mask to train against")
@click.option("--base-channels", default=32, help="U-Net base channel count")
@click.option("--epochs", default=20, help="Training epochs")
@click.option("--batch-size", default=8, help="Batch size")
@click.option("--lr", default=1e-3, help="Learning rate")
@click.option("--val-ratio", default=0.15, help="Validation split ratio")
@click.option("--pos-weight", default=4.0,
              help="Positive BCE class weight; set 0 to disable")
@click.option("--feature-mode", type=click.Choice(["target", "paired"]), default="target",
              help="Model input features: target is deployable with detect-bev; paired keeps clean/delta channels")
@click.option("--seed", default=42, help="Random seed")
@click.option("--split-by", type=click.Choice(["sample", "region"]), default="sample",
              help="Validation split unit. region holds out whole Anvil regions, which avoids "
                   "tiles of one build landing in both train and val")
@click.option("--norm", type=click.Choice(["group", "batch"]), default="group",
              help="Normalization layers. batch reproduces models trained before November 2026, "
                   "but its held-out scores are unstable on BEV tiles")
@click.option("--min-proposal-voxels", default=0,
              help="Ignore proposals with fewer voxels: their columns get no loss instead of a positive label. "
                   "Needs a dataset from build-proposal-bev-pairs")
@click.option("--val-regions-from", type=click.Path(exists=True, path_type=Path), default=None,
              help="Hold out the val_regions of this model config.json (or a JSON list of region names) "
                   "instead of drawing them from --seed. Implies --split-by region")
def train_bev_pairs(
    data_dir: Path,
    output_dir: Path,
    target_mode: str,
    base_channels: int,
    epochs: int,
    batch_size: int,
    lr: float,
    val_ratio: float,
    pos_weight: float,
    feature_mode: str,
    seed: int,
    split_by: str,
    norm: str,
    min_proposal_voxels: int,
    val_regions_from: Path | None,
):
    """Train BEV U-Net from paired clean-vs-target samples."""
    import json

    from mcwiz_data.detection.train_bev_pairs import train_bev_pairs as _train

    val_regions = None
    if val_regions_from is not None:
        loaded = json.loads(val_regions_from.read_text())
        val_regions = loaded.get("val_regions") if isinstance(loaded, dict) else loaded
        if not val_regions:
            raise click.UsageError(f"{val_regions_from} lists no validation regions")
        split_by = "region"

    result = _train(
        min_proposal_voxels=min_proposal_voxels,
        val_regions=val_regions,
        data_dir=data_dir,
        output_dir=output_dir,
        target_mode=target_mode,
        base_channels=base_channels,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        val_ratio=val_ratio,
        pos_weight=pos_weight,
        feature_mode=feature_mode,
        seed=seed,
        split_by=split_by,
        norm=norm,
    )
    click.echo(f"Training complete. Final train loss: {result['final_train_loss']:.4f}")
    if result["final_val_loss"] is not None:
        click.echo(f"Final val loss: {result['final_val_loss']:.4f}")
    click.echo(f"Samples: {result['train_samples']} train, {result['val_samples']} val")
    if result["val_regions"]:
        click.echo(f"Held-out regions: {', '.join(result['val_regions'])}")
    best = result["best_metrics"]
    if best:
        click.echo(
            f"Best epoch {result['best_epoch'] + 1} ({result['best_metric']}): "
            f"iou={best['iou']:.4f} precision={best['precision']:.4f} "
            f"recall={best['recall']:.4f} f1={best['f1']:.4f}"
        )
    click.echo(f"Model saved to: {result['model_path']}")


@main.command()
@click.argument("data_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("model_dir", type=click.Path(exists=True, path_type=Path))
@click.option("--region", "regions", multiple=True,
              help="Region to evaluate on, e.g. r.-1.-1; can be repeated. "
                   "Defaults to the regions held out during training")
@click.option("--min-blob-columns", default=16,
              help="A background tile counts as a false alarm from this many predicted columns")
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None,
              help="Where to write the JSON report (defaults to model_dir/eval.json)")
@click.option("--min-proposal-voxels", default=None, type=int,
              help="Score against labels without proposals smaller than this. "
                   "Defaults to the limit the model was trained with")
def eval_bev_pairs(
    data_dir: Path,
    model_dir: Path,
    regions: tuple[str, ...],
    min_blob_columns: int,
    output: Path | None,
    min_proposal_voxels: int | None,
):
    """Report column-level metrics of a BEV model on held-out regions."""
    from mcwiz_data.detection.eval_bev_pairs import evaluate_bev_pairs

    result = evaluate_bev_pairs(
        data_dir=data_dir,
        model_dir=model_dir,
        regions=regions or None,
        min_blob_columns=min_blob_columns,
        output_path=output,
        min_proposal_voxels=min_proposal_voxels,
    )
    scope = "held-out regions" if result["held_out"] else "regions (NOT all held out)"
    click.echo(f"Evaluated {result['samples']} samples from {len(result['regions']) or 'all'} {scope}")
    if result["min_proposal_voxels"]:
        click.echo(f"Proposals under {result['min_proposal_voxels']} voxels are not labelled")
    click.echo(f"Labelled columns: {result['positive_columns']} positive, {result['negative_columns']} negative")
    for name, values in result["metrics"].items():
        click.echo(
            f"  {name:<28} precision={values['precision']:.4f} "
            f"recall={values['recall']:.4f} iou={values['iou']:.4f}"
        )
    if result["unlabeled_predicted_positive_ratio"] is not None:
        click.echo(
            f"Unlabelled columns predicted positive: {result['unlabeled_predicted_positive_ratio']:.2%} "
            f"of {result['unlabeled_columns']}"
        )
    click.echo(
        f"Background tiles with a false blob of >= {result['min_blob_columns']} columns: "
        f"{result['background_tiles_with_false_blob']} of {result['background_tiles']}"
    )
    if result["by_tile_positive_columns"]:
        click.echo("By labelled positive columns in the tile (threshold 0.5):")
        for row in result["by_tile_positive_columns"]:
            upper = row["max_columns"] if row["max_columns"] is not None else "+"
            click.echo(
                f"  {row['min_columns']:>5}..{upper:<5} {row['tiles']:>6} tiles  precision={row['precision']:.2f} "
                f"recall={row['recall']:.2f} iou={row['iou']:.2f}"
            )
    if result["recall_by_proposal_voxels"]:
        click.echo("Columns predicted positive, by size of the proposal that covers them (all proposals):")
        for row in result["recall_by_proposal_voxels"]:
            upper = row["max_voxels"] if row["max_voxels"] is not None else "+"
            click.echo(
                f"  {row['min_voxels']:>5}..{upper:<5} voxels  {row['columns']:>9} columns  recall={row['recall']:.2f}"
            )
    click.echo(f"Report: {result['output_path']}")


@main.command()
@click.argument("world_dir", type=click.Path(exists=True, path_type=Path))
@click.option("--model-dir", type=click.Path(exists=True, path_type=Path), required=True,
              help="Directory containing bev_unet.pt and config.json")
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="palette.json used to decode block IDs into BEV features")
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None,
              help="Output path for detections.json (defaults to world_dir/detections.json)")
@click.option("--threshold", default=0.5, help="Built-area probability threshold")
@click.option("--min-area", default=16, help="Minimum X/Z component area in columns")
@click.option("--min-volume", default=30, help="Minimum solid voxel count inside component")
@click.option("--gap-tolerance", default=5, help="Max gap between fragments to merge")
@click.option("--y-min", default=-64, help="Minimum world Y to scan")
@click.option("--y-max", default=320, help="Maximum world Y to scan, exclusive")
@click.option("--x-stride", default=None, type=int, help="Tile stride in X; defaults to model tile X")
@click.option("--z-stride", default=None, type=int, help="Tile stride in Z; defaults to model tile Z")
@click.option("--y-stride", default=None, type=int, help="Tile stride in Y; defaults to half tile Y")
@click.option("--max-regions", default=None, type=int, help="Debug limit on number of regions to scan")
def detect_bev(
    world_dir: Path,
    model_dir: Path,
    palette: Path,
    output: Path | None,
    threshold: float,
    min_area: int,
    min_volume: int,
    gap_tolerance: int,
    y_min: int,
    y_max: int,
    x_stride: int | None,
    z_stride: int | None,
    y_stride: int | None,
    max_regions: int | None,
):
    """Scan a world with the BEV segmentation detector."""
    from mcwiz_data.detection.bev_scanner import BEVWorldScanner

    if output is None:
        output = world_dir / "detections.json"

    scanner = BEVWorldScanner(
        model_path=model_dir / "bev_unet.pt",
        config_path=model_dir / "config.json",
        palette_path=palette,
        threshold=threshold,
        min_area=min_area,
        min_volume=min_volume,
        x_stride=x_stride,
        z_stride=z_stride,
        y_stride=y_stride,
    )
    scanner.scan_world(
        world_dir=world_dir,
        output_path=output,
        y_min=y_min,
        y_max=y_max,
        gap_tolerance=gap_tolerance,
        max_regions=max_regions,
    )


@main.command()
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--clean-world", type=click.Path(exists=True, path_type=Path), default=None,
              help="Optional clean world to check for missing target chunks")
@click.option("--region-subdir", default="region",
              help="Region directory relative to the world folder, e.g. region, DIM-1/region, DIM1/region")
@click.option("--chunky-world", default="world", help="Chunky target world name used in generated commands")
@click.option("--chunky-version", default="1.21.3", help="Minecraft version to target for Chunky metadata")
@click.option("--chunky-loader", default="paper", help="Chunky loader/server platform to target")
@click.option("--chunky-mode", type=click.Choice(["exact-rectangles", "region-rectangles"]), default="exact-rectangles",
              help="Chunky command generation strategy (region-rectangles = 1 task per region, fewer commands)")
@click.option("--max-commands-per-file", default=500, type=int,
              help="Split large Chunky command lists into part files near this command-line count")
@click.option("--write-chunky-download/--no-write-chunky-download", default=True,
              help="Write a PowerShell snippet for downloading the matching Chunky jar")
@click.option("--fail-on-missing", is_flag=True,
              help="Exit with an error when --clean-world is supplied and coverage is incomplete")
def plan_clean_pregen(
    target_world_dir: Path,
    output_dir: Path,
    clean_world: Path | None,
    region_subdir: str,
    chunky_world: str,
    chunky_version: str,
    chunky_loader: str,
    chunky_mode: str,
    max_commands_per_file: int,
    write_chunky_download: bool,
    fail_on_missing: bool,
):
    """Write a clean-world pregeneration plan from target-world occupied chunks."""
    from mcwiz_data.detection.pregen_plan import build_clean_pregen_plan

    result = build_clean_pregen_plan(
        target_world_dir=target_world_dir,
        output_dir=output_dir,
        clean_world_dir=clean_world,
        region_subdir=region_subdir,
        chunky_world=chunky_world,
        chunky_version=chunky_version,
        chunky_loader=chunky_loader,
        chunky_mode=chunky_mode,
        max_commands_per_file=max_commands_per_file,
        write_chunky_download=write_chunky_download,
    )
    click.echo(f"Target chunks: {result['target_chunks']}")
    click.echo(f"Target regions: {result['target_regions']}")
    click.echo(f"Chunky generation tasks: {result['chunky']['generation_tasks']}")
    click.echo(f"Chunky command lines: {result['chunky']['command_lines']}")
    if result["chunky"]["part_files"]:
        click.echo(f"Chunky command part files: {len(result['chunky']['part_files'])}")
    if clean_world is not None:
        click.echo(f"Missing clean chunks: {result['missing_clean_chunks']}")
        click.echo(f"Missing clean regions: {result['missing_clean_regions']}")
        if fail_on_missing and result["missing_clean_chunks"]:
            raise click.ClickException(
                f"Clean world is missing {result['missing_clean_chunks']} target chunks. "
                f"See {output_dir / 'missing_clean_chunks.csv'}"
            )
    click.echo(f"Wrote pregeneration plan to: {output_dir / 'pregen_plan.json'}")


@main.command()
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="Base palette.json. An updated copy is saved into output_dir.")
@click.option("--labels", type=click.Path(exists=True, path_type=Path), default=None,
              help="Optional Fabric label mod labeled_data/labels.json")
@click.option("--tile-x", default=64, help="Sample tile X size")
@click.option("--tile-y", default=64, help="Sample tile Y size")
@click.option("--tile-z", default=64, help="Sample tile Z size")
@click.option("--x-stride", default=64, help="Tile stride in X")
@click.option("--z-stride", default=64, help="Tile stride in Z")
@click.option("--y-stride", default=64, help="Tile stride in Y")
@click.option("--y-min", default=-64, help="Minimum world Y to sample")
@click.option("--y-max", default=320, help="Maximum world Y to sample, exclusive")
@click.option("--max-regions", default=None, type=int, help="Debug limit on regions")
@click.option("--max-samples", default=None, type=int, help="Maximum samples to write")
@click.option("--min-changed-columns", default=8,
              help="Keep unlabeled positive tiles with at least this many changed columns")
@click.option("--min-changed-blocks-per-column", default=1,
              help="Column is weak-positive after this many clean-vs-target block changes")
@click.option("--max-changed-column-ratio", default=0.85,
              help="Skip unlabeled tiles above this changed-column ratio; use 1.0 to disable")
@click.option("--negative-keep-probability", default=0.02,
              help="Probability of keeping tiles with no labels and few changes")
@click.option("--feature-mode", type=click.Choice(["target", "paired"]), default="target",
              help="Saved training features: target is deployable with detect-bev; paired keeps clean/delta channels")
@click.option("--allow-missing-clean-chunks", is_flag=True,
              help="Do not skip target chunks absent from the clean world")
@click.option("--seed", default=42, help="Random seed for negative retention")
def build_bev_pairs(
    clean_world_dir: Path,
    target_world_dir: Path,
    output_dir: Path,
    palette: Path,
    labels: Path | None,
    tile_x: int,
    tile_y: int,
    tile_z: int,
    x_stride: int,
    z_stride: int,
    y_stride: int,
    y_min: int,
    y_max: int,
    max_regions: int | None,
    max_samples: int | None,
    min_changed_columns: int,
    min_changed_blocks_per_column: int,
    max_changed_column_ratio: float,
    negative_keep_probability: float,
    feature_mode: str,
    allow_missing_clean_chunks: bool,
    seed: int,
):
    """Build paired clean-vs-target BEV samples and masks."""
    from mcwiz_data.detection.paired_bev import build_paired_bev_dataset

    result = build_paired_bev_dataset(
        clean_world_dir=clean_world_dir,
        target_world_dir=target_world_dir,
        output_dir=output_dir,
        palette_path=palette,
        labels_path=labels,
        tile_shape=(tile_x, tile_y, tile_z),
        x_stride=x_stride,
        z_stride=z_stride,
        y_stride=y_stride,
        y_min=y_min,
        y_max=y_max,
        max_regions=max_regions,
        max_samples=max_samples,
        min_changed_columns=min_changed_columns,
        min_changed_blocks_per_column=min_changed_blocks_per_column,
        max_changed_column_ratio=max_changed_column_ratio,
        negative_keep_probability=negative_keep_probability,
        feature_mode=feature_mode,
        require_clean_coverage=not allow_missing_clean_chunks,
        seed=seed,
    )
    click.echo(f"Wrote {result['samples']} paired BEV samples to {result['output_dir']}")
    click.echo(f"Skipped empty/low-change tiles: {result['skipped_empty']}")
    click.echo(f"Skipped suspicious high-change unlabeled tiles: {result['skipped_mismatched']}")
    click.echo(f"Skipped tiles missing clean chunks: {result['skipped_missing_clean_chunks']}")
    if result["skipped_missing_clean_regions"]:
        click.echo(f"Skipped {result['skipped_missing_clean_regions']} target regions missing in clean world")


@main.command()
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="Base palette.json. An updated copy is saved into output_dir.")
@click.option("--tile-x", default=64, help="Diff tile X size")
@click.option("--tile-y", default=64, help="Diff tile Y size")
@click.option("--tile-z", default=64, help="Diff tile Z size")
@click.option("--x-stride", default=64, help="Tile stride in X")
@click.option("--z-stride", default=64, help="Tile stride in Z")
@click.option("--y-stride", default=64, help="Tile stride in Y")
@click.option("--y-min", default=-64, help="Minimum world Y to scan")
@click.option("--y-max", default=320, help="Maximum world Y to scan, exclusive")
@click.option("--max-regions", default=None, type=int, help="Debug limit on regions")
@click.option("--max-proposals", default=None, type=int, help="Maximum proposals to write")
@click.option("--min-changed-voxels", default=8, help="Minimum changed voxels per proposal")
@click.option("--min-changed-columns", default=2, help="Minimum changed X/Z columns per proposal")
@click.option("--max-component-x", default=128, help="Split components wider than this in X")
@click.option("--max-component-z", default=128, help="Split components wider than this in Z")
@click.option("--component-source",
              type=click.Choice(["target-solid", "all", "added", "replaced"]),
              default="target-solid",
              help="Which raw diff voxels become proposal masks")
@click.option("--column-close-radius", default=1,
              help="Accepted for compatibility; contextual mode uses 3D connected components")
@click.option("--max-y-gap", default=3,
              help="Split vertical parts separated by more than this many empty Y levels")
@click.option("--allow-missing-clean-chunks", is_flag=True,
              help="Do not skip target chunks absent from the clean world")
@click.option("--workers", default=0, type=int,
              help="Number of parallel worker processes (default: CPU count - 1)")
def gen_diff_proposals(
    clean_world_dir: Path,
    target_world_dir: Path,
    output_dir: Path,
    palette: Path,
    tile_x: int,
    tile_y: int,
    tile_z: int,
    x_stride: int,
    z_stride: int,
    y_stride: int,
    y_min: int,
    y_max: int,
    max_regions: int | None,
    max_proposals: int | None,
    min_changed_voxels: int,
    min_changed_columns: int,
    max_component_x: int,
    max_component_z: int,
    component_source: str,
    column_close_radius: int,
    max_y_gap: int,
    allow_missing_clean_chunks: bool,
    workers: int,
):
    """Generate precise clean-vs-target diff proposals for human review."""
    from mcwiz_data.detection.diff_proposals import generate_diff_proposals

    result = generate_diff_proposals(
        clean_world_dir=clean_world_dir,
        target_world_dir=target_world_dir,
        output_dir=output_dir,
        palette_path=palette,
        tile_shape=(tile_x, tile_y, tile_z),
        x_stride=x_stride,
        z_stride=z_stride,
        y_stride=y_stride,
        y_min=y_min,
        y_max=y_max,
        max_regions=max_regions,
        max_proposals=max_proposals,
        min_changed_voxels=min_changed_voxels,
        min_changed_columns=min_changed_columns,
        max_component_x=max_component_x,
        max_component_z=max_component_z,
        component_source=component_source,
        column_close_radius=column_close_radius,
        max_y_gap=max_y_gap,
        require_clean_coverage=not allow_missing_clean_chunks,
        workers=workers,
    )
    click.echo(f"Wrote {result['proposals']} diff proposals to {result['output_dir']}")
    click.echo(f"Skipped target chunks missing clean coverage: {result['skipped_missing_clean_chunks']}")


@main.command()
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="Base palette.json. An updated copy is saved into output_dir.")
@click.option("--y-min", default=-64, help="Minimum world Y to scan")
@click.option("--y-max", default=320, help="Maximum world Y to scan, exclusive")
@click.option("--mode",
              type=click.Choice(["target-solid", "all", "added", "replaced"]),
              default="target-solid",
              help="Which raw diff voxels are included in the server raw mask cache")
@click.option("--max-regions", default=None, type=int, help="Debug limit on regions")
@click.option("--allow-missing-clean-chunks", is_flag=True,
              help="Do not skip target chunks absent from the clean world")
@click.option("--workers", default=0, type=int,
              help="Number of parallel worker processes (default: CPU count - 1)")
def gen_raw_diffs(
    clean_world_dir: Path,
    target_world_dir: Path,
    output_dir: Path,
    palette: Path,
    y_min: int,
    y_max: int,
    mode: str,
    max_regions: int | None,
    allow_missing_clean_chunks: bool,
    workers: int,
):
    """Generate server-ready raw clean-vs-target mask region bundles."""
    from mcwiz_data.detection.diff_proposals import generate_raw_diffs

    result = generate_raw_diffs(
        clean_world_dir=clean_world_dir,
        target_world_dir=target_world_dir,
        output_dir=output_dir,
        palette_path=palette,
        y_min=y_min,
        y_max=y_max,
        mode=mode,
        max_regions=max_regions,
        require_clean_coverage=not allow_missing_clean_chunks,
        workers=workers,
    )
    click.echo(f"Wrote {result['raw_mask_regions']} raw mask region bundles to {result['raw_mask_cache_dir']}")
    click.echo(f"Changed voxels: {result['changed_voxels']}")
    click.echo(f"Included voxels: {result['included_voxels']}")
    click.echo(f"Cache version: {result['cache_version']}")
    click.echo(f"Skipped target chunks missing clean coverage: {result['skipped_missing_clean_chunks']}")


@main.command()
@click.argument("raw_regions_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="Base palette.json. A copy is saved into output_dir.")
@click.option("--max-regions", default=None, type=int, help="Debug limit on raw regions")
@click.option("--min-changed-voxels", default=8, help="Minimum changed voxels per proposal")
@click.option("--min-changed-columns", default=2, help="Minimum X/Z changed columns per proposal")
@click.option("--max-component-x", default=128, help="Split components wider than this in X")
@click.option("--max-component-z", default=128, help="Split components wider than this in Z")
@click.option("--component-source",
              type=click.Choice(["target-solid", "all", "added", "replaced"]),
              default="target-solid",
              help="Which raw diff voxels become proposal masks")
@click.option("--column-close-radius", default=1,
              help="2D X/Z close radius before connected components")
@click.option("--max-y-gap", default=3,
              help="Split vertical parts separated by more than this many empty Y levels")
def componentize_raw_diffs(
    raw_regions_dir: Path,
    output_dir: Path,
    palette: Path,
    max_regions: int | None,
    min_changed_voxels: int,
    min_changed_columns: int,
    max_component_x: int,
    max_component_z: int,
    component_source: str,
    column_close_radius: int,
    max_y_gap: int,
):
    """Rebuild diff proposals from saved raw per-region diff masks."""
    from mcwiz_data.detection.diff_proposals import componentize_raw_diff_directory

    result = componentize_raw_diff_directory(
        raw_regions_dir=raw_regions_dir,
        output_dir=output_dir,
        palette_path=palette,
        min_changed_voxels=min_changed_voxels,
        min_changed_columns=min_changed_columns,
        max_component_x=max_component_x,
        max_component_z=max_component_z,
        component_source=component_source,
        column_close_radius=column_close_radius,
        max_y_gap=max_y_gap,
        max_regions=max_regions,
    )
    click.echo(f"Wrote {result['proposals']} diff proposals from {result['regions']} raw regions to {result['output_dir']}")


@main.command()
@click.argument("raw_mask_cache_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="Palette used to parse clean and target world blocks")
@click.option("--max-regions", default=None, type=int, help="Debug limit on raw mask regions")
@click.option("--region", "regions", multiple=True,
              help="Specific region to process, e.g. -1,-1 or r.-1.-1; can be repeated")
@click.option("--min-changed-voxels", default=8, help="Minimum changed voxels per proposal")
@click.option("--min-changed-columns", default=2, help="Minimum X/Z changed columns per proposal")
@click.option("--max-component-x", default=128, help="Split components wider than this in X")
@click.option("--max-component-z", default=128, help="Split components wider than this in Z")
@click.option("--column-close-radius", default=1,
              help="Accepted for compatibility; contextual mode uses 3D connected components")
@click.option("--max-y-gap", default=3,
              help="Split vertical parts separated by more than this many empty Y levels")
@click.option("--cave-margin", default=4,
              help="Voxel is cave-context when y <= clean surface_y - this margin")
@click.option("--build-protection-radius", default=3,
              help="Protect cave voxels this many blocks around strong build evidence")
@click.option("--trial-chamber-expand", default=4,
              help="Expand parsed trial chamber boxes by this many blocks")
@click.option("--strong-build-only/--no-strong-build-only", default=True,
              help="Only propose voxels protected by strong build evidence")
@click.option("--suppress-surface-vegetation/--no-suppress-surface-vegetation", default=True,
              help="Suppress surface tree/vegetation diffs unless near hard build evidence")
@click.option("--vegetation-surface-depth", default=8,
              help="Treat voxels this many blocks below clean surface as surface vegetation context")
@click.option("--vegetation-build-protection-radius", default=4,
              help="Preserve vegetation within this radius of hard non-vegetation build evidence")
@click.option("--split-landscape-shell/--no-split-landscape-shell", default=True,
              help="Split large terrain-surface shells from embedded object proposals")
@click.option("--emit-landscape-proposals/--no-emit-landscape-proposals", default=True,
              help="Write peeled terrain shells as landscape proposals")
@click.option("--landscape-shell-depth", default=8,
              help="Surface band depth used to detect steep terraforming shells")
@click.option("--landscape-min-footprint-columns", default=128,
              help="Minimum component bbox footprint columns for landscape shell splitting")
@click.option("--landscape-min-shell-ratio", default=0.60, type=float,
              help="Minimum surface-shell voxel ratio for landscape shell splitting")
@click.option("--landscape-min-material-ratio", default=0.55, type=float,
              help="Minimum landscape-material voxel ratio for landscape shell splitting")
@click.option("--landscape-max-structural-ratio", default=0.08, type=float,
              help="Maximum structural evidence ratio before a component is treated as object-heavy")
@click.option("--soft-preserve-structural-radius", default=3,
              help="Do not peel terrain shell voxels within this radius of structural evidence")
@click.option("--workers", default=0, type=int,
              help="Worker processes for contextual region processing; 0 auto-selects")
@click.option("--backend", type=click.Choice(["auto", "rust", "python"]), default="auto",
              help="Anvil loading backend. rust fails if mcwiz_anvil is unavailable")
@click.option("--stitch/--no-stitch", default=True,
              help="Merge components that touch across region boundaries")
@click.option("--stats-mode", type=click.Choice(["basic", "rich"]), default="basic",
              help="Final proposal stats mode. basic is scale-safe for full stitched runs")
@click.option("--resume/--no-resume", default=True,
              help="Reuse completed per-region checkpoint parts")
@click.option("--profile", is_flag=True,
              help="Write per-stage timing data to config and noise summary")
def componentize_raw_mask_cache(
    raw_mask_cache_dir: Path,
    clean_world_dir: Path,
    target_world_dir: Path,
    output_dir: Path,
    palette: Path,
    max_regions: int | None,
    regions: tuple[str, ...],
    min_changed_voxels: int,
    min_changed_columns: int,
    max_component_x: int,
    max_component_z: int,
    column_close_radius: int,
    max_y_gap: int,
    cave_margin: int,
    build_protection_radius: int,
    trial_chamber_expand: int,
    strong_build_only: bool,
    suppress_surface_vegetation: bool,
    vegetation_surface_depth: int,
    vegetation_build_protection_radius: int,
    split_landscape_shell: bool,
    emit_landscape_proposals: bool,
    landscape_shell_depth: int,
    landscape_min_footprint_columns: int,
    landscape_min_shell_ratio: float,
    landscape_min_material_ratio: float,
    landscape_max_structural_ratio: float,
    soft_preserve_structural_radius: int,
    workers: int,
    backend: str,
    stitch: bool,
    stats_mode: str,
    resume: bool,
    profile: bool,
):
    """Build context-aware proposals from server-ready raw mask region bundles."""
    from mcwiz_data.detection.diff_proposals import componentize_raw_mask_cache_directory

    def parse_region(value: str) -> tuple[int, int]:
        text = value.strip()
        if text.startswith("r."):
            text = text[2:]
        text = text.replace(",", ".")
        parts = text.split(".")
        if len(parts) != 2:
            raise click.BadParameter(f"region must look like rx,rz or r.rx.rz, got {value!r}")
        return int(parts[0]), int(parts[1])

    result = componentize_raw_mask_cache_directory(
        raw_mask_cache_dir=raw_mask_cache_dir,
        clean_world_dir=clean_world_dir,
        target_world_dir=target_world_dir,
        output_dir=output_dir,
        palette_path=palette,
        min_changed_voxels=min_changed_voxels,
        min_changed_columns=min_changed_columns,
        max_component_x=max_component_x,
        max_component_z=max_component_z,
        column_close_radius=column_close_radius,
        max_y_gap=max_y_gap,
        max_regions=max_regions,
        regions=tuple(parse_region(region) for region in regions) if regions else None,
        cave_margin=cave_margin,
        build_protection_radius=build_protection_radius,
        trial_chamber_expand=trial_chamber_expand,
        strong_build_only=strong_build_only,
        suppress_surface_vegetation=suppress_surface_vegetation,
        vegetation_surface_depth=vegetation_surface_depth,
        vegetation_build_protection_radius=vegetation_build_protection_radius,
        split_landscape_shell=split_landscape_shell,
        emit_landscape_proposals=emit_landscape_proposals,
        landscape_shell_depth=landscape_shell_depth,
        landscape_min_footprint_columns=landscape_min_footprint_columns,
        landscape_min_shell_ratio=landscape_min_shell_ratio,
        landscape_min_material_ratio=landscape_min_material_ratio,
        landscape_max_structural_ratio=landscape_max_structural_ratio,
        soft_preserve_structural_radius=soft_preserve_structural_radius,
        workers=workers,
        backend=backend,
        stitch=stitch,
        stats_mode=stats_mode,
        resume=resume,
        profile=profile,
    )
    click.echo(
        f"Wrote {result['proposals']} contextual diff proposals from "
        f"{result['regions']} raw mask regions to {result['output_dir']}"
    )
    click.echo(f"Raw mask voxels: {result['raw_mask_voxels']}")
    click.echo(f"Filtered noise voxels: {result['filtered_noise_voxels']}")
    click.echo(f"Remaining voxels: {result['remaining_voxels']}")
    click.echo(f"Proposal candidate voxels: {result['proposal_candidate_voxels']}")
    click.echo(f"Workers: {result['workers']}; backend: {result['backend_used']}; stats: {result['stats_mode']}")


@main.command()
@click.argument("raw_regions_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--mode",
              type=click.Choice(["target-solid", "all", "added", "replaced"]),
              default="target-solid",
              help="Which raw diff voxels are included in the hologram cache")
@click.option("--max-regions", default=None, type=int, help="Debug limit on raw regions")
def export_raw_mask_cache(
    raw_regions_dir: Path,
    output_dir: Path,
    mode: str,
    max_regions: int | None,
):
    """Export raw region diffs into server-ready lazy region-bundled mask cache."""
    from mcwiz_data.detection.diff_proposals import export_raw_mask_cache as export_cache

    result = export_cache(
        raw_regions_dir=raw_regions_dir,
        output_dir=output_dir,
        mode=mode,
        max_regions=max_regions,
        repair_legacy_section_axis=False,
    )
    click.echo(f"Wrote {result['regions']} raw mask region bundles to {result['output_dir']}")
    click.echo(f"Included voxels: {result['included_voxels']}")
    click.echo(f"Cache version: {result['cache_version']}")


@main.command()
@click.argument("raw_regions_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--mode",
              type=click.Choice(["target-solid", "all", "added", "replaced"]),
              default="target-solid",
              help="Which raw diff voxels are included in the server raw mask cache")
@click.option("--max-regions", default=None, type=int, help="Debug limit on raw regions")
@click.option("--repair-legacy-section-axis/--no-repair-legacy-section-axis", default=True,
              help="Repair raw NPZ diffs generated before the Anvil section axis fix")
def convert_raw_diffs_to_mask_regions(
    raw_regions_dir: Path,
    output_dir: Path,
    mode: str,
    max_regions: int | None,
    repair_legacy_section_axis: bool,
):
    """Convert legacy raw NPZ diffs into server-ready region-bundled mask cache."""
    from mcwiz_data.detection.diff_proposals import convert_raw_diffs_to_mask_regions as convert_cache

    result = convert_cache(
        raw_regions_dir=raw_regions_dir,
        output_dir=output_dir,
        mode=mode,
        max_regions=max_regions,
        repair_legacy_section_axis=repair_legacy_section_axis,
    )
    click.echo(f"Wrote {result['regions']} raw mask region bundles to {result['output_dir']}")
    click.echo(f"Included voxels: {result['included_voxels']}")
    click.echo(f"Cache version: {result['cache_version']}")


@main.command()
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("cache_dir", type=click.Path(exists=True, path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="Palette used to parse target world blocks")
@click.option("--max-regions", default=None, type=int, help="Debug limit on cache regions")
@click.option("--max-voxels-per-region", default=100_000, type=int,
              help="Sample at most this many mask voxels per region; use 0 to check all")
def verify_raw_mask_cache(
    target_world_dir: Path,
    cache_dir: Path,
    palette: Path,
    max_regions: int | None,
    max_voxels_per_region: int,
):
    """Check that target-solid raw mask voxels land on non-air target blocks."""
    from mcwiz_data.detection.diff_proposals import verify_raw_mask_cache_against_target

    result = verify_raw_mask_cache_against_target(
        target_world_dir=target_world_dir,
        cache_dir=cache_dir,
        palette_path=palette,
        max_regions=max_regions,
        max_voxels_per_region=max_voxels_per_region,
    )
    click.echo(
        f"Checked {result['checked_voxels']} raw mask voxels from "
        f"{result['checked_tiles']} tiles in {result['checked_regions']} regions"
    )
    click.echo(f"Skipped sampled voxels: {result['skipped_voxels']}")
    click.echo(
        f"Air mismatches: {result['air_mismatches']} "
        f"({result['air_mismatch_ratio']:.6%})"
    )
    click.echo(f"Missing target regions: {result['missing_target_regions']}")
    click.echo(f"Missing target sections: {result['missing_target_sections']}")
    if result["examples"]:
        click.echo("Example mismatches:")
        for example in result["examples"]:
            click.echo(
                "  world={world} chunk={chunk} local={local} region={region} section_y={section_y}".format(
                    **example
                )
            )


@main.command()
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("review_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="Base palette.json. An updated copy is saved into output_dir.")
@click.option("--tile-x", default=64, help="Sample tile X size")
@click.option("--tile-y", default=64, help="Sample tile Y size")
@click.option("--tile-z", default=64, help="Sample tile Z size")
@click.option("--x-stride", default=64, help="Tile stride in X")
@click.option("--z-stride", default=64, help="Tile stride in Z")
@click.option("--y-stride", default=64, help="Tile stride in Y")
@click.option("--y-min", default=-64, help="Minimum world Y to sample")
@click.option("--y-max", default=320, help="Maximum world Y to sample, exclusive")
@click.option("--max-regions", default=None, type=int, help="Debug limit on regions")
@click.option("--max-samples", default=None, type=int, help="Maximum samples to write")
@click.option("--feature-mode", type=click.Choice(["target", "paired"]), default="target",
              help="Saved training features: target is deployable with detect-bev; paired keeps clean/delta channels")
@click.option("--allow-missing-clean-chunks", is_flag=True,
              help="Do not skip tiles whose target chunks are absent from the clean world")
def build_reviewed_bev_pairs(
    clean_world_dir: Path,
    target_world_dir: Path,
    review_path: Path,
    output_dir: Path,
    palette: Path,
    tile_x: int,
    tile_y: int,
    tile_z: int,
    x_stride: int,
    z_stride: int,
    y_stride: int,
    y_min: int,
    y_max: int,
    max_regions: int | None,
    max_samples: int | None,
    feature_mode: str,
    allow_missing_clean_chunks: bool,
):
    """Build BEV pair samples from accepted/hard-rejected reviewed diff labels only."""
    from mcwiz_data.detection.diff_proposals import build_reviewed_bev_pair_dataset

    result = build_reviewed_bev_pair_dataset(
        clean_world_dir=clean_world_dir,
        target_world_dir=target_world_dir,
        review_path=review_path,
        output_dir=output_dir,
        palette_path=palette,
        tile_shape=(tile_x, tile_y, tile_z),
        x_stride=x_stride,
        z_stride=z_stride,
        y_stride=y_stride,
        y_min=y_min,
        y_max=y_max,
        max_regions=max_regions,
        max_samples=max_samples,
        feature_mode=feature_mode,
        require_clean_coverage=not allow_missing_clean_chunks,
    )
    click.echo(f"Wrote {result['samples']} reviewed BEV samples to {result['output_dir']}")
    click.echo(f"Loaded verified review records: {result['reviews']}")
    click.echo(f"Skipped unreviewed tiles: {result['skipped_unreviewed']}")
    click.echo(f"Skipped tiles missing clean chunks: {result['skipped_missing_clean_chunks']}")


@main.command()
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("proposals_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="Base palette.json. An updated copy is saved into output_dir.")
@click.option("--tile-x", default=64, help="Sample tile X size")
@click.option("--tile-y", default=64, help="Sample tile Y size")
@click.option("--tile-z", default=64, help="Sample tile Z size")
@click.option("--x-stride", default=64, help="Tile stride in X")
@click.option("--z-stride", default=64, help="Tile stride in Z")
@click.option("--y-stride", default=64, help="Tile stride in Y")
@click.option("--y-min", default=-64, help="Minimum world Y to sample")
@click.option("--y-max", default=320, help="Maximum world Y to sample, exclusive")
@click.option("--region", "regions", multiple=True,
              help="Specific region to use, e.g. r.-1.-1; can be repeated")
@click.option("--max-regions", default=None, type=int, help="Debug limit on regions")
@click.option("--max-samples", default=None, type=int, help="Maximum samples to write")
@click.option("--min-positive-columns", default=4,
              help="A tile with at least this many proposal columns is always kept")
@click.option("--negative-ratio", default=1.0, type=float,
              help="Background tiles sampled per positive tile, per region")
@click.option("--min-background-per-region", default=2,
              help="Background tiles sampled from a region even if it has no positive tiles")
@click.option("--max-changed-column-ratio", default=0.85, type=float,
              help="Skip background tiles whose changed-column ratio exceeds this value")
@click.option("--include-landscape/--no-include-landscape", default=False,
              help="Treat landscape-layer proposals as positive instead of ignoring them")
@click.option("--min-proposal-voxels", default=0,
              help="Ignore proposals smaller than this instead of treating them as positive")
@click.option("--seed", default=42, help="Random seed for background sampling")
@click.option("--feature-mode", type=click.Choice(["target", "paired"]), default="target",
              help="Saved training features: target is deployable with detect-bev; paired keeps clean/delta channels")
@click.option("--allow-missing-clean-chunks", is_flag=True,
              help="Do not skip tiles whose target chunks are absent from the clean world")
def build_proposal_bev_pairs(
    clean_world_dir: Path,
    target_world_dir: Path,
    proposals_dir: Path,
    output_dir: Path,
    palette: Path,
    tile_x: int,
    tile_y: int,
    tile_z: int,
    x_stride: int,
    z_stride: int,
    y_stride: int,
    y_min: int,
    y_max: int,
    regions: tuple[str, ...],
    max_regions: int | None,
    max_samples: int | None,
    min_positive_columns: int,
    negative_ratio: float,
    min_background_per_region: int,
    max_changed_column_ratio: float,
    include_landscape: bool,
    min_proposal_voxels: int,
    seed: int,
    feature_mode: str,
    allow_missing_clean_chunks: bool,
):
    """Build weakly labelled BEV samples from unreviewed contextual diff proposals.

    Proposal columns are positive, columns identical in both worlds are
    negative, and every other changed column is excluded from the loss.
    """
    from mcwiz_data.detection.proposal_bev_pairs import build_proposal_bev_pair_dataset

    def parse_region(value: str) -> tuple[int, int]:
        text = value.strip()
        if text.startswith("r."):
            text = text[2:]
        parts = text.replace(",", ".").split(".")
        if len(parts) != 2:
            raise click.BadParameter(f"region must look like rx,rz or r.rx.rz, got {value!r}")
        return int(parts[0]), int(parts[1])

    result = build_proposal_bev_pair_dataset(
        clean_world_dir=clean_world_dir,
        target_world_dir=target_world_dir,
        proposals_dir=proposals_dir,
        output_dir=output_dir,
        palette_path=palette,
        tile_shape=(tile_x, tile_y, tile_z),
        x_stride=x_stride,
        z_stride=z_stride,
        y_stride=y_stride,
        y_min=y_min,
        y_max=y_max,
        regions=tuple(parse_region(region) for region in regions) if regions else None,
        max_regions=max_regions,
        max_samples=max_samples,
        min_positive_columns=min_positive_columns,
        negative_ratio=negative_ratio,
        min_background_per_region=min_background_per_region,
        max_changed_column_ratio=max_changed_column_ratio,
        include_landscape=include_landscape,
        min_proposal_voxels=min_proposal_voxels,
        seed=seed,
        feature_mode=feature_mode,
        require_clean_coverage=not allow_missing_clean_chunks,
    )
    click.echo(
        f"Wrote {result['samples']} samples from {result['regions']} regions to {result['output_dir']} "
        f"({result['positive_samples']} positive, {result['background_samples']} background)"
    )
    click.echo(f"Proposals used: {result['proposals']}; skipped landscape: {result['skipped_landscape']}")
    click.echo(
        f"Skipped tiles: empty={result['skipped_empty']} mismatched={result['skipped_mismatched']} "
        f"missing_clean_chunks={result['skipped_missing_clean_chunks']}"
    )
    click.echo(f"Positive columns unchanged vs clean: {result['positive_unchanged_ratio']:.4%}")
    if result["positive_unchanged_ratio"] > 0.01:
        click.echo(
            "WARNING: proposal masks do not line up with the clean-vs-target diff. "
            "Check that the worlds match the ones the proposals were built from."
        )


if __name__ == "__main__":
    main()
