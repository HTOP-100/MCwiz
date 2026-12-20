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
@click.option("--hard-negatives/--no-hard-negatives", default=True,
              help="Train on confirmed false positives: the hard_negative samples and mask of the dataset")
@click.option("--noise-negatives/--no-noise-negatives", default=False,
              help="Treat columns that differ from the clean world only by natural noise as negative "
                   "instead of ignoring them")
@click.option("--structure-channel/--no-structure-channel", default=False,
              help="Add the boxes of generated structure pieces as an input channel. Such a model needs "
                   "the structure index of the world it is run on")
@click.option("--exclude-sample-tag", "exclude_tags", multiple=True,
              help="Leave out the samples whose manifest entry carries this tag, e.g. the samples a merged "
                   "dataset took from another world. Repeatable")
@click.option("--hard-negative-weight", default=1.0,
              help="What a confirmed false positive column counts for in the loss. 4 makes it count as much "
                   "as a positive column does under the default --pos-weight")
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
    hard_negatives: bool,
    noise_negatives: bool,
    structure_channel: bool,
    exclude_tags: tuple[str, ...],
    hard_negative_weight: float,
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
        hard_negatives=hard_negatives,
        noise_negatives=noise_negatives,
        structure_channel=structure_channel,
        exclude_tags=exclude_tags,
        hard_negative_weight=hard_negative_weight,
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
@click.argument("data_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--workers", default=4, help="Threads reading the sample files")
def pack_bev_pairs(data_dir: Path, workers: int):
    """Copy a BEV pair dataset into uncompressed arrays that training reads directly.

    train-bev-pairs and eval-bev-pairs use <data_dir>/packed when it matches
    the manifest. Run this again after the dataset was rebuilt.
    """
    from mcwiz_data.detection.train_bev_pairs import pack_bev_pair_dataset

    result = pack_bev_pair_dataset(data_dir, workers=workers)
    click.echo(
        f"Packed {result['samples']} samples ({', '.join(result['keys'])}) into {result['packed_dir']}: "
        f"{result['bytes'] / 1e9:.1f} GB in {result['seconds']:.0f}s"
    )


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
@click.option("--hard-negatives/--no-hard-negatives", default=None,
              help="Score the hard_negative samples and count their columns as negative. "
                   "Defaults to what the model was trained with")
@click.option("--noise-negatives/--no-noise-negatives", default=None,
              help="Count columns changed only by natural noise as negative. "
                   "Defaults to what the model was trained with")
def eval_bev_pairs(
    data_dir: Path,
    model_dir: Path,
    regions: tuple[str, ...],
    min_blob_columns: int,
    output: Path | None,
    min_proposal_voxels: int | None,
    hard_negatives: bool | None,
    noise_negatives: bool | None,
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
        hard_negatives=hard_negatives,
        noise_negatives=noise_negatives,
    )
    scope = "held-out regions" if result["held_out"] else "regions (NOT all held out)"
    click.echo(f"Evaluated {result['samples']} samples from {len(result['regions']) or 'all'} {scope}")
    if result["min_proposal_voxels"]:
        click.echo(f"Proposals under {result['min_proposal_voxels']} voxels are not labelled")
    click.echo(
        f"Labels: hard negatives {'on' if result['hard_negatives'] else 'off'}, "
        f"noise-only columns {'negative' if result['noise_negatives'] else 'ignored'}"
    )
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
    if result["by_y_window"]:
        click.echo("By Y window (threshold 0.5):")
        for row in result["by_y_window"]:
            click.echo(
                f"  y {row['y_min']:>4}..  {row['tiles']:>6} tiles  precision={row['precision']:.2f} "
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
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("proposals_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--model-dir", type=click.Path(exists=True, path_type=Path), required=True,
              help="Directory containing bev_unet.pt and config.json")
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="palette.json used to decode block IDs into BEV features")
@click.option("--region", "regions", multiple=True,
              help="Region to score, e.g. r.-1.-1; can be repeated. Defaults to the regions the model held out")
@click.option("--structures", type=click.Path(exists=True, path_type=Path), default=None,
              help="Index written by index-structures; defaults to indexing the target world now")
@click.option("--reference-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Cache for everything that does not depend on the model. Reuse it to score "
                   "another model on the same regions without reading the clean world again")
@click.option("--min-proposal-voxels", default=None, type=int,
              help="Proposals from this size on are the positives. Defaults to the limit the model was trained with")
@click.option("--min-blob-columns", default=16, help="Smallest group of predicted columns counted as a blob")
@click.option("--quiet-radius", default=4,
              help="A proposal column farther than this from every change a player could have made "
                   "counts as a negative. -1 leaves every proposal column a positive")
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None,
              help="Where to write the JSON report (defaults to model_dir/eval_world.json)")
@click.option("--workers", default=1, help="Parallel processes; each loads its own copy of the model")
@click.option("--overlap/--no-overlap", default=False,
              help="Also predict on tile grids shifted by half a tile and keep for every column the answer "
                   "of the tile that centres it best")
@click.option("--overlap-gate", default=0.1,
              help="With --overlap, a shifted tile is only predicted where the unshifted grid gave a column it "
                   "answers at least this probability. 0 predicts all of them, 3.5 times the work")
def eval_bev_world(
    target_world_dir: Path,
    clean_world_dir: Path,
    proposals_dir: Path,
    model_dir: Path,
    palette: Path,
    regions: tuple[str, ...],
    structures: Path | None,
    reference_dir: Path | None,
    min_proposal_voxels: int | None,
    min_blob_columns: int,
    quiet_radius: int,
    output: Path | None,
    workers: int,
    overlap: bool,
    overlap_gate: float,
):
    """Score a BEV model on every column of whole regions, against the clean world.

    Unlike eval-bev-pairs this needs no dataset: the model input is built from
    the world, so models with different features or channels can be compared.
    """
    from mcwiz_data.detection.eval_bev_world import evaluate_bev_world
    from mcwiz_data.detection.generated_structures import load_structure_index

    result = evaluate_bev_world(
        target_world_dir=target_world_dir,
        clean_world_dir=clean_world_dir,
        proposals_dir=proposals_dir,
        model_dir=model_dir,
        palette_path=palette,
        regions=regions or None,
        structures=load_structure_index(structures) if structures else None,
        reference_dir=reference_dir,
        min_proposal_voxels=min_proposal_voxels,
        min_blob_columns=min_blob_columns,
        quiet_radius=quiet_radius,
        output_path=output,
        workers=workers,
        overlap=overlap,
        overlap_gate=overlap_gate,
    )
    scope = "held-out regions" if result["held_out"] else "regions (NOT all held out)"
    click.echo(f"Scored {result['model']} on {len(result['regions'])} {scope}")
    click.echo(f"Positives: columns of diff proposals with at least {max(result['min_proposal_voxels'], 1)} voxels")
    for name, values in result["metrics"].items():
        click.echo(
            f"  {name:<10} precision={values['precision']:.4f} recall={values['recall']:.4f} "
            f"iou={values['iou']:.4f}  false positive columns={values['fp']}"
        )
    click.echo("By Y window (threshold 0.5):")
    for row in result["by_y_window"]:
        click.echo(
            f"  y {row['y_min']:>4}..  precision={row['precision']:.2f} recall={row['recall']:.2f} "
            f"iou={row['iou']:.2f}  fp={row['fp']:>8}  positives={row['positive_columns']}"
        )
    click.echo("Predicted share by column class (threshold 0.5):")
    for name, values in result["columns"].items():
        ratio = values["predicted_ratio"]
        click.echo(
            f"  {name:<24} {values['predicted']:>9} of {values['columns']:>10}"
            + (f"  ({ratio:.2%})" if ratio is not None else "")
        )
    click.echo("Columns found, by size of the proposal that covers them:")
    for row in result["recall_by_proposal_voxels"]:
        upper = row["max_voxels"] if row["max_voxels"] is not None else "+"
        click.echo(f"  {row['min_voxels']:>5}..{upper:<5} voxels  {row['columns']:>9} columns  recall={row['recall']:.2f}")
    blobs = result["blobs"]
    click.echo(
        f"Blobs of >= {result['min_blob_columns']} columns: {blobs['blobs']}, of which {blobs['false_blobs']} "
        f"({blobs['false_blob_columns']} columns) hold no change a player could have made"
    )
    click.echo("By threshold: false blobs, and columns found in proposals of 128..255 and 256..1023 voxels:")
    for key, summary in result["by_threshold"].items():
        found = {row["min_voxels"]: row["recall"] for row in summary["recall_by_proposal_voxels"]}
        click.echo(
            f"  {key:<4} false blobs={summary['blobs']['false_blobs']:>5} of {summary['blobs']['blobs']:>5}  "
            + "  ".join(f"{lower}+: {found[lower]:.2f}" for lower in (128, 256) if lower in found)
        )
    if result["structures"]:
        click.echo("Inside generated structure boxes: negatives marked, and positives found:")
        for kind, values in result["structures"].items():
            marked = values["negative_predicted_ratio"]
            found = values["positive_recall"]
            click.echo(
                f"  {kind:<20} marked {values['negative_predicted']:>7} of {values['negative_columns']:>8}"
                + (f" ({marked:.1%})" if marked is not None else "")
                + (f"; found {found:.2f} of {values['positive_columns']} positives" if found is not None else "")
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
@click.argument("world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--model-dir", type=click.Path(exists=True, path_type=Path), required=True,
              help="Directory containing bev_unet.pt and config.json")
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="palette.json used to decode block IDs into BEV features")
@click.option("--region", "regions", multiple=True,
              help="Only export this region, e.g. r.4.0. Repeatable")
@click.option("--held-out-only", is_flag=True,
              help="Only export the regions the model did not train on")
@click.option("--threshold", default=0.5, help="Built-area probability threshold")
@click.option("--min-area", default=16, help="Minimum X/Z component area in columns")
@click.option("--max-component-x", default=128, help="Cut components wider than this into pieces")
@click.option("--max-component-z", default=128, help="Cut components longer than this into pieces")
@click.option("--id-prefix", default=None,
              help="Prefix of the proposal ids; defaults to bev-<model directory name>")
@click.option("--resume", is_flag=True, help="Keep the region files an earlier run already wrote")
@click.option("--workers", default=1, help="Parallel processes; each loads its own copy of the model")
@click.option("--structures", type=click.Path(exists=True, path_type=Path), default=None,
              help="Index written by index-structures. Only read for a model with a structure channel; "
                   "defaults to indexing the world now")
@click.option("--overlap/--no-overlap", default=False,
              help="Also predict on tile grids shifted by half a tile and keep for every column the answer "
                   "of the tile that centres it best: fewer false blobs along tile edges")
@click.option("--overlap-gate", default=0.1,
              help="With --overlap, a shifted tile is only predicted where the unshifted grid gave a column it "
                   "answers at least this probability. 0 predicts all of them, 3.5 times the work")
def export_bev_proposals(
    world_dir: Path,
    output_dir: Path,
    model_dir: Path,
    palette: Path,
    regions: tuple[str, ...],
    held_out_only: bool,
    threshold: float,
    min_area: int,
    max_component_x: int,
    max_component_z: int,
    id_prefix: str | None,
    resume: bool,
    workers: int,
    structures: Path | None,
    overlap: bool,
    overlap_gate: float,
):
    """Write the predictions of a BEV model as per-region proposal JSONL.

    The output directory can be served by the Paper plugin as its proposals-dir,
    so the model output can be looked at in-game through the proposal overlay.
    """
    from mcwiz_data.detection.bev_proposals import export_bev_proposals as run_export
    from mcwiz_data.detection.generated_structures import load_structure_index

    result = run_export(
        structures=load_structure_index(structures) if structures else None,
        world_dir=world_dir,
        model_dir=model_dir,
        palette_path=palette,
        output_dir=output_dir,
        regions=regions or None,
        held_out_only=held_out_only,
        threshold=threshold,
        min_area=min_area,
        max_component_x=max_component_x,
        max_component_z=max_component_z,
        id_prefix=id_prefix,
        resume=resume,
        workers=workers,
        overlap=overlap,
        overlap_gate=overlap_gate,
    )
    click.echo(
        f"Regions: {result['regions']} ({result['held_out_regions']} held out), "
        f"{result['regions_with_proposals']} with proposals"
    )
    click.echo(
        f"Predicted columns: {result['predicted_columns']}, of which {result['dropped_small_columns']} "
        f"dropped in {result['dropped_small_components']} components under {result['min_area']} columns"
    )
    click.echo(f"Predicted columns holding no block in their window: {result['columns_without_blocks']}")
    click.echo(f"Proposals: {result['proposals']}, {result['proposal_voxels']} voxels")
    click.echo(f"Summary: {Path(result['output_dir']) / 'bev_export.json'}")


@main.command()
@click.argument("palettes", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output", "-o", type=click.Path(dir_okay=False, path_type=Path), required=True,
              help="Where to write the vocabulary, a JSON list. Every voxel tile dataset of one model must "
                   "be built with the same file")
def build_kind_vocabulary(palettes: tuple[Path, ...], output: Path):
    """Write the block kind vocabulary of the voxel model from one or more palette files.

    A kind is a block name without its state and its wood, and every air is
    `air`. A block whose kind is missing from the list reaches the model as
    `<other>`, so build it from the most complete palettes at hand.
    """
    from mcwiz_data.detection.voxel_tiles import build_kind_vocabulary as build_vocabulary
    from mcwiz_data.detection.voxel_tiles import save_kind_vocabulary

    vocab = build_vocabulary(palettes)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_kind_vocabulary(vocab, output)
    click.echo(f"Kinds: {len(vocab)} from {len(palettes)} palette(s), air and <other> included")
    click.echo(f"Vocabulary: {output}")


@main.command()
@click.argument("target_world_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("clean_world_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("marks_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--palette", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="palette.json to start from; blocks it lacks are added while a region loads")
@click.option("--vocab", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="Kind vocabulary written by build-kind-vocabulary. A model is trained and served with one "
                   "vocabulary, so every dataset for it must use the same file")
@click.option("--structures", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="Index of the target world written by index-structures. Without it no structure exchanges "
                   "are applied, so the blocks of a wreck or ruin that regenerated differently are labelled "
                   "a player's")
@click.option("--clean-structures", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="Index of the clean world written by index-structures. When given, non-village structures "
                   "whose piece layout differs between target and clean (e.g. trial chambers or igloos) are "
                   "treated as clean-material exchange boxes instead of false player builds")
@click.option("--proposals-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None,
              help="Diff proposals, per-region files r.X.Z.jsonl as componentize-raw-mask-cache writes them, "
                   "e.g. context_components_full_v3. Every tile then also holds the id of the proposal each "
                   "voxel lies in, for a later head that separates objects")
@click.option("--region", "regions", multiple=True,
              help="Only build this region, e.g. r.4.0. Repeatable")
@click.option("--min-marked-columns", default=8,
              help="Take a tile when the first stage marked at least this many of its columns in its Y window")
@click.option("--tag", "tags", multiple=True,
              help="Tag written on every tile of this run, so that train-voxel --exclude-sample-tag can leave "
                   "them out, e.g. clean_world for tiles built with the clean world as both worlds. Repeatable")
@click.option("--allow-missing-clean-chunks", is_flag=True,
              help="Do not skip tiles whose target chunks are absent from the clean world")
@click.option("--workers", default=1,
              help="Parallel processes, one region each. A worker holds two regions in memory, about 2 GB")
@click.option("--max-tiles-per-region", default=None, type=int,
              help="Keep at most this many tiles of a region, the first in a fixed order; for quick probes")
def build_voxel_tiles(
    target_world_dir: Path,
    clean_world_dir: Path,
    marks_dir: Path,
    output_dir: Path,
    palette: Path,
    vocab: Path,
    structures: Path | None,
    clean_structures: Path | None,
    proposals_dir: Path | None,
    regions: tuple[str, ...],
    min_marked_columns: int,
    tags: tuple[str, ...],
    allow_missing_clean_chunks: bool,
    workers: int,
    max_tiles_per_region: int | None,
):
    """Write voxel tiles with per-block labels for the tiles a first-stage model marked.

    MARKS_DIR is the output of export-bev-proposals. Every block of a taken
    tile is labelled natural, generated, or placed by a player, against the
    clean world. train-voxel trains the second detector stage on the result.
    """
    from mcwiz_data.detection.voxel_tiles import build_voxel_tiles as run_build

    result = run_build(
        target_world_dir=target_world_dir,
        clean_world_dir=clean_world_dir,
        marks_dir=marks_dir,
        output_dir=output_dir,
        palette_path=palette,
        vocab=vocab,
        structures=structures,
        clean_structures=clean_structures,
        regions=regions or None,
        min_marked_columns=min_marked_columns,
        tags=tags,
        allow_missing_clean_chunks=allow_missing_clean_chunks,
        workers=workers,
        max_tiles_per_region=max_tiles_per_region,
        proposals_dir=proposals_dir,
    )
    click.echo(
        f"Regions: {result['regions']} built, {result['regions_with_tiles']} with tiles, "
        f"{result['regions_passed_over']} passed over (no marks, or a world lacks the region)"
    )
    capped = result["marked_tiles"] - result["skipped_missing_clean_chunks"] - result["tiles"]
    click.echo(
        f"Tiles: {result['tiles']} written of {result['marked_tiles']} marked; skipped "
        f"{result['skipped_missing_clean_chunks']} lacking clean chunks"
        + (f" and {capped} over --max-tiles-per-region" if capped else "")
    )
    click.echo(
        f"Core voxels: {result['player_voxels']} player, {result['generated_voxels']} generated, "
        f"{result['natural_voxels']} natural (air included); {result['solid_voxels']} are not air"
        + (f"; {result['ignored_voxels']} ignored" if result.get("ignored_voxels") else "")
    )
    click.echo(f"Blocks a player took away, labelled natural: {result['removed_voxels']}")
    if proposals_dir is not None and "instance_voxels" in result:
        click.echo(
            f"Voxels with a proposal id: {result['instance_voxels']}; "
            f"landscape-layer proposals left out: {result.get('skipped_landscape_proposals', 0)}"
        )
    click.echo(f"Dataset: {result['output_dir']}")


@main.command()
@click.argument("world_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("structures", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--palette", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="palette.json to start from; blocks it lacks are added while a region loads")
@click.option("--vocab", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="Kind vocabulary written by build-kind-vocabulary")
@click.option("--kind", "kinds", multiple=True,
              help="Structure kind to sample, e.g. mansion, monument, village. Repeatable; defaults to rare/confusable structures")
@click.option("--all-kinds", is_flag=True, help="Sample from every structure kind in the index")
@click.option("--max-tiles-per-kind", default=150, type=int,
              help="Maximum tiles drawn per structure kind (0 for unlimited)")
@click.option("--max-tiles-per-region", default=None, type=int,
              help="Keep at most this many tiles per region")
@click.option("--min-generated-voxels", default=32, type=int,
              help="Skip tiles with fewer generated voxels in the core")
@click.option("--region", "regions", multiple=True, help="Only sample this region, e.g. r.0.0. Repeatable")
@click.option("--exclude-region", "exclude_regions", multiple=True,
              help="Skip this region, e.g. held-out validation regions. Repeatable")
@click.option("--exclude-regions-from", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="Skip every region listed in val_regions of this config.json (or a JSON list of region names)")
@click.option("--region-prefix", default="",
              help="Prefix prepended to filenames and manifest region names (e.g. pregen_) to prevent collisions when merging")
@click.option("--tag", "tags", multiple=True, default=("structure_clean",),
              help="Tag written on every tile of this run. Repeatable")
@click.option("--workers", default=1, help="Parallel processes, one region each")
@click.option("--seed", default=42, help="Random seed for per-kind sampling")
def build_structure_voxel_tiles(
    world_dir: Path,
    structures: Path,
    output_dir: Path,
    palette: Path,
    vocab: Path,
    kinds: tuple[str, ...],
    all_kinds: bool,
    max_tiles_per_kind: int,
    max_tiles_per_region: int | None,
    min_generated_voxels: int,
    regions: tuple[str, ...],
    exclude_regions: tuple[str, ...],
    exclude_regions_from: Path | None,
    region_prefix: str,
    tags: tuple[str, ...],
    workers: int,
    seed: int,
):
    """Write clean voxel tiles centered on generated structures of an untouched vanilla world.

    Does not need BEV marks or a second world copy: every voxel is labelled
    natural or generated, with 0 player voxels. Merge with a target dataset
    to supply balanced coverage of rare structures (mansions, monuments, igloos,
    snowy villages, temples, etc.).
    """
    import json

    from mcwiz_data.detection.voxel_tiles import (
        DEFAULT_STRUCTURE_TILE_KINDS,
        build_structure_voxel_tiles as run_build,
    )

    excluded = list(exclude_regions)
    if exclude_regions_from is not None:
        loaded = json.loads(exclude_regions_from.read_text())
        listed = loaded.get("val_regions") if isinstance(loaded, dict) else loaded
        if not listed:
            raise click.UsageError(f"{exclude_regions_from} lists no regions to exclude")
        excluded.extend(str(r) for r in listed)

    chosen_kinds = None if all_kinds else (kinds if kinds else DEFAULT_STRUCTURE_TILE_KINDS)
    result = run_build(
        world_dir=world_dir,
        structures=structures,
        output_dir=output_dir,
        palette_path=palette,
        vocab=vocab,
        kinds=chosen_kinds,
        max_tiles_per_kind=None if max_tiles_per_kind <= 0 else max_tiles_per_kind,
        max_tiles_per_region=max_tiles_per_region,
        min_generated_voxels=min_generated_voxels,
        regions=regions or None,
        exclude_regions=excluded or None,
        region_prefix=region_prefix,
        tags=tags,
        workers=workers,
        seed=seed,
    )
    click.echo(
        f"Regions: {result['regions']} scanned, {result['regions_with_tiles']} with tiles; "
        f"{result['tiles']} tiles written, {result['generated_voxels']} generated voxels"
    )
    for kind, count in (result.get("tiles_by_structure_kind") or {}).items():
        click.echo(f"  {kind:<20} {count}")
    click.echo(f"Dataset: {result['output_dir']}")


@main.command()
@click.argument("data_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--epochs", default=20, help="Training epochs")
@click.option("--batch-size", default=4, help="Tiles per batch")
@click.option("--lr", default=1e-3, help="Learning rate")
@click.option("--base-channels", default=16, help="3D U-Net base channel count")
@click.option("--embed-dim", default=16, help="Length of the learned vector each block kind is turned into")
@click.option("--class-weights", nargs=3, type=float, default=(1.0, 1.0, 4.0),
              help="Loss weights of the classes natural, generated, and player, e.g. --class-weights 1 1 4. "
                   "A higher player weight makes a missed player block cost more")
@click.option("--val-regions-from", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="Hold out the val_regions of this model config.json (or a JSON list of region names) "
                   "instead of drawing them from --seed. The config of the first-stage model keeps its "
                   "held-out regions out of training here too")
@click.option("--val-ratio", default=0.15,
              help="Share of the tiles held out, in whole regions, when --val-regions-from is not given. "
                   "0 trains on every tile and picks the epoch by the training score")
@click.option("--seed", default=42, help="Random seed")
@click.option("--num-workers", default=0,
              help="DataLoader processes reading the tiles. Inflating a tile takes milliseconds, so a GPU run "
                   "wants a few; on Windows each one starts by importing torch")
@click.option("--amp/--no-amp", default=True, help="Mixed precision on the GPU; ignored on the CPU")
@click.option("--world-y/--no-world-y", "use_world_y", default=True,
              help="Append 3 vertical world-Y coordinate channels to the block-kind embedding")
@click.option("--dilated-bottleneck/--no-dilated-bottleneck", default=True,
              help="Add a residual dilated 3x3x3 conv block at the bottleneck for tile-wide 3D context")
@click.option("--naturalize-prob", default=0.1, type=float,
              help="Probability of remapping player block kinds of geometrically strong 3D builds into natural "
                   "terrain palettes during training (0 disables)")
@click.option("--generated-dice-weight", default=1.0, type=float,
              help="Weight of the per-tile Dice term on the generated class (0 disables; 1.0 prevents small "
                   "surface vanilla structures on terrain from being diluted in CE)")
@click.option("--structure-oversample-target", default=0, type=int,
              help="Upsample rare/surface generated structure tiles via WeightedRandomSampler toward this many "
                   "expected draws per epoch per kind (0 disables)")
@click.option("--structure-oversample-max-weight", default=15.0, type=float,
              help="Maximum per-tile sampling weight cap when --structure-oversample-target > 0")
@click.option("--tag-weight", "tag_weight_specs", multiple=True,
              help="Override minimum sampling weight for tiles carrying a tag, as TAG=WEIGHT (e.g. w263_springs=3). Repeatable")
@click.option("--init-from", default=None, type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Warm-start VoxelUNet weights from a trained model directory with matching architecture and prefix vocabulary")
@click.option("--exclude-sample-tag", "exclude_tags", multiple=True,
              help="Leave out the tiles whose manifest entry carries this tag, e.g. clean_world. Repeatable")
@click.option("--kind-aliases/--no-kind-aliases", default=False,
              help="Read a block that was renamed between game versions as one kind (chain as iron_chain, "
                   "grass as short_grass), for a model that serves worlds of several versions")
@click.option("--max-samples", default=None, type=int,
              help="Train on a seeded subset of this many tiles, for smoke tests")
@click.option("--device", default="auto", help="Torch device such as cuda or cpu; auto takes the GPU if there is one")
def train_voxel(
    data_dir: Path,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    base_channels: int,
    embed_dim: int,
    class_weights: tuple[float, float, float],
    val_regions_from: Path | None,
    val_ratio: float,
    seed: int,
    num_workers: int,
    amp: bool,
    use_world_y: bool,
    dilated_bottleneck: bool,
    naturalize_prob: float,
    generated_dice_weight: float,
    structure_oversample_target: int,
    structure_oversample_max_weight: float,
    tag_weight_specs: tuple[str, ...],
    init_from: Path | None,
    exclude_tags: tuple[str, ...],
    kind_aliases: bool,
    max_samples: int | None,
    device: str,
):
    """Train the voxel model, the second detector stage, on tiles from build-voxel-tiles.

    The weights of the epoch with the best player IoU on the held-out regions
    are kept.
    """
    import json

    from mcwiz_data.detection.train_voxel import train_voxel as _train
    from mcwiz_data.detection.kind_vocabulary import KIND_ALIASES

    val_regions = None
    if val_regions_from is not None:
        loaded = json.loads(val_regions_from.read_text())
        val_regions = loaded.get("val_regions") if isinstance(loaded, dict) else loaded
        if not val_regions:
            raise click.UsageError(f"{val_regions_from} lists no validation regions")

    tag_weights: dict[str, float] = {}
    for spec in tag_weight_specs:
        if "=" not in spec:
            raise click.UsageError(f"--tag-weight must be TAG=WEIGHT, got {spec!r}")
        tag_name, raw_weight = spec.split("=", 1)
        tag_name = tag_name.strip()
        try:
            weight_val = float(raw_weight)
        except ValueError as exc:
            raise click.UsageError(f"Invalid weight in --tag-weight {spec!r}") from exc
        if not tag_name or weight_val <= 0:
            raise click.UsageError(f"--tag-weight requires non-empty tag and positive weight, got {spec!r}")
        tag_weights[tag_name] = weight_val

    result = _train(
        data_dir=data_dir,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        base_channels=base_channels,
        embed_dim=embed_dim,
        class_weights=class_weights,
        val_regions=val_regions,
        val_ratio=val_ratio,
        seed=seed,
        device=device,
        num_workers=num_workers,
        amp=amp,
        exclude_tags=exclude_tags,
        max_samples=max_samples,
        use_world_y=use_world_y,
        dilated_bottleneck=dilated_bottleneck,
        naturalize_prob=naturalize_prob,
        generated_dice_weight=generated_dice_weight,
        structure_oversample_target=structure_oversample_target,
        structure_oversample_max_weight=structure_oversample_max_weight,
        tag_weights=tag_weights or None,
        init_from=init_from,
        kind_aliases=KIND_ALIASES if kind_aliases else None,
    )
    if result["final_train_loss"] is not None:
        click.echo(f"Training complete. Final train loss: {result['final_train_loss']:.4f}")
    if result["final_val_loss"] is not None:
        click.echo(f"Final val loss: {result['final_val_loss']:.4f}")
    click.echo(f"Tiles: {result['train_samples']} train, {result['val_samples']} val")
    if result["val_regions"]:
        click.echo(f"Held-out regions ({len(result['val_regions'])}): {', '.join(result['val_regions'])}")
    best = result["best_metrics"]
    if best:
        click.echo(
            f"Best epoch {result['best_epoch'] + 1} ({result['best_metric']}): "
            f"player_iou={best['player_iou']:.4f} generated_iou={best['generated_iou']:.4f} loss={best['loss']:.4f}"
        )
    click.echo(f"Model saved to: {result['model_path']}")


@main.command()
@click.argument("data_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--model-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True,
              help="Directory containing voxel_unet.pt and config.json, written by train-voxel")
@click.option("--region", "regions", multiple=True,
              help="Region to evaluate on, e.g. r.-1.-1; can be repeated. "
                   "Defaults to the regions held out during training")
@click.option("--min-player-voxels", default=3,
              help="A tile counts as truly built from this many blocks labelled player in its core; "
                   "with fewer it is one of the first stage's false tiles")
@click.option("--batch-size", default=4, help="Tiles per batch")
@click.option("--num-workers", default=0, help="DataLoader processes reading the tiles")
@click.option("--device", default="auto", help="Torch device such as cuda or cpu; auto takes the GPU if there is one")
@click.option("--output", "-o", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Where to write the JSON report (defaults to model_dir/eval_voxel_tiles.json)")
def eval_voxel_tiles(
    data_dir: Path,
    model_dir: Path,
    regions: tuple[str, ...],
    min_player_voxels: int,
    batch_size: int,
    num_workers: int,
    device: str,
    output: Path | None,
):
    """Report whether the voxel model rejects the first stage's false tiles and keeps the real builds.

    The model keeps a tile when it calls at least k of its blocks player. The
    report holds the per-tile counts, so other rules can be tried without
    running the model again.
    """
    from mcwiz_data.detection.train_voxel import evaluate_voxel_tiles

    result = evaluate_voxel_tiles(
        data_dir=data_dir,
        model_dir=model_dir,
        regions=regions or None,
        min_player_voxels=min_player_voxels,
        batch_size=batch_size,
        device=device,
        num_workers=num_workers,
        output_path=output,
    )

    def share(value: float | None, count: int | None = None, total: int | None = None) -> str:
        if value is None:
            return "-"
        return f"{value:.3f}" if count is None else f"{value:.3f} ({count}/{total})"

    if result["regions"]:
        scope = "held-out regions" if result["held_out"] else "regions (NOT all held out)"
        click.echo(f"Evaluated {result['tiles']} tiles from {len(result['regions'])} {scope}")
    else:
        click.echo(f"Evaluated all {result['tiles']} tiles; the model held out no regions")
    click.echo(
        f"Tiles with >= {result['min_player_voxels']} player blocks in the core: {result['true_tiles']} true, "
        f"{result['false_tiles']} false"
    )
    rows = result["by_threshold"]
    if rows:
        buckets = rows[0]["true_by_build_size"]
        names = [
            f"{bucket['min_player_voxels']}..{bucket['max_player_voxels']}"
            if bucket["max_player_voxels"] is not None else f"{bucket['min_player_voxels']}+"
            for bucket in buckets
        ]
        click.echo(
            "True tiles by player blocks: "
            + ", ".join(f"{name}: {bucket['tiles']}" for name, bucket in zip(names, buckets))
        )
        click.echo("Kept when the model calls at least k blocks player; true tiles kept also by player blocks:")
        click.echo(
            f"  {'k':>3}  {'false rejected':>22}  {'true kept':>22}  "
            + "  ".join(f"{name:>9}" for name in names)
        )
        for row in rows:
            click.echo(
                f"  {row['min_predicted_player_voxels']:>3}  "
                f"{share(row['false_rejected_share'], row['false_rejected'], row['false_tiles']):>22}  "
                f"{share(row['true_kept_share'], row['true_kept'], row['true_tiles']):>22}  "
                + "  ".join(f"{share(bucket['kept_share']):>9}" for bucket in row["true_by_build_size"])
            )
    voxels = result["voxels"]
    player = voxels["player"]
    click.echo(
        f"Player voxels: precision={player['precision']:.4f} recall={player['recall']:.4f} "
        f"iou={player['iou']:.4f} ({player['true_voxels']} labelled, {player['predicted_voxels']} predicted, "
        f"{voxels['scored']} scored)"
    )
    called = voxels["generated_called_player_share"]
    click.echo(
        f"Generated blocks called player: {voxels['generated_called_player']}"
        + (f" ({called:.2%})" if called is not None else "")
    )
    by_kind = result.get("by_structure_kind") or {}
    if by_kind:
        click.echo("By structure kind (voxels inside tiles overlapping each structure):")
        click.echo(f"  {'kind':<18} {'tiles':>5} {'gen_vox':>9} {'gen->gen':>9} {'gen->pl':>9} {'nat->pl':>8}")
        for kind, info in by_kind.items():
            rec = f"{info['generated_recall']:.1%}" if info["generated_recall"] is not None else "-"
            fp = f"{info['generated_called_player_share']:.1%}" if info["generated_called_player_share"] is not None else "-"
            click.echo(
                f"  {kind:<18} {info['tiles']:>5} {info['generated_voxels']:>9} {rec:>9} {fp:>9} {info['natural_called_player']:>8}"
            )
    click.echo(f"Report: {result['output_path']}")


@main.command()
@click.argument("world_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("marks_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--model-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True,
              help="Directory containing voxel_unet.pt and config.json, written by train-voxel")
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="palette.json used to decode block IDs")
@click.option("--region", "regions", multiple=True,
              help="Only this region of the marks directory, e.g. r.4.0. Repeatable")
@click.option("--min-player-voxels", default=4,
              help="A first-stage proposal is kept when the voxel model calls at least this many of its blocks "
                   "a player's; with fewer it is rejected")
@click.option("--rejected-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Also write the rejected proposals here, unchanged, so that they can be looked at in-game")
@click.option("--batch-size", default=4, help="Tiles per batch")
@click.option("--device", default="auto", help="Torch device such as cuda or cpu; auto takes the GPU if there is one")
@click.option("--resume", is_flag=True, help="Keep the region files an earlier run already wrote")
@click.option("--spillover-rounds", default=4,
              help="Max BFS tile-boundary spillover rounds across touching 64^3 tile faces/edges (0 disables)")
@click.option("--seed-rare-blocks/--no-seed-rare-blocks", default=True,
              help="Also seed 64^3 tiles containing never-generated Overworld blocks (beacon, emerald_block, "
                   "shulker_box, etc.) even when the first stage missed them")
@click.option("--anchor/--no-anchor", default=True,
              help="Require each 3D component to touch a first-stage proposal or contain a rare seed block")
def export_voxel_proposals(
    world_dir: Path,
    marks_dir: Path,
    output_dir: Path,
    model_dir: Path,
    palette: Path,
    regions: tuple[str, ...],
    min_player_voxels: int,
    rejected_dir: Path | None,
    batch_size: int,
    device: str,
    resume: bool,
    spillover_rounds: int,
    seed_rare_blocks: bool,
    anchor: bool,
):
    """Run the voxel model over a world seeded by MARKS_DIR and export 3D player proposals.

    MARKS_DIR is the output of export-bev-proposals. The voxel model evaluates
    all seeded 64^3 tiles (plus adjacent tiles reached by boundary spillover and
    tiles containing rare player-only blocks) and writes 26-connected 3D player
    components in the per-region proposal format served by the Paper plugin.
    """
    from mcwiz_data.detection.voxel_proposals import export_voxel_proposals as run_export

    result = run_export(
        world_dir=world_dir,
        marks_dir=marks_dir,
        model_dir=model_dir,
        palette_path=palette,
        output_dir=output_dir,
        regions=regions or None,
        min_player_voxels=min_player_voxels,
        rejected_dir=rejected_dir,
        batch_size=batch_size,
        device=device,
        resume=resume,
        spillover_rounds=spillover_rounds,
        seed_rare_blocks=seed_rare_blocks,
        anchor=anchor,
    )
    click.echo(json_summary(result))


def json_summary(result: dict) -> str:
    """The scalar entries of a result dict, one per line, for commands whose result has no fixed shape yet."""
    return "\n".join(f"{key}: {value}" for key, value in result.items() if not isinstance(value, (dict, list)))



@main.command()
@click.argument("world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--workers", default=4, help="Parallel processes")
def index_structures(world_dir: Path, output: Path, workers: int):
    """List the structures the world generator placed, with the box of every piece.

    The record comes from the chunk NBT of the world itself, so no seed is needed.
    A world captured by a client-side downloader does not have it.
    """
    from collections import Counter

    from mcwiz_data.detection.generated_structures import (
        index_world_structures,
        save_structure_index,
        structure_kind,
    )

    structures = index_world_structures(world_dir, workers=workers)
    save_structure_index(structures, output, world_dir)
    counts = Counter(structure_kind(structure["id"]) for structure in structures)
    click.echo(f"Structures: {len(structures)}")
    for kind, count in counts.most_common():
        click.echo(f"  {kind:<20} {count}")
    click.echo(f"Index: {output}")


@main.command()
@click.argument("proposals_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="palette.json used to decode block IDs")
@click.option("--structures", type=click.Path(exists=True, path_type=Path), default=None,
              help="Index written by index-structures; defaults to indexing the target world now")
@click.option("--removed-dir", type=click.Path(path_type=Path), default=None,
              help="Also write what was removed, as proposals, to look at it in-game")
@click.option("--region", "regions", multiple=True, help="Only filter this region, e.g. r.3.1. Repeatable")
@click.option("--max-changed-voxels", default=4,
              help="A piece with at most this many changed blocks still counts as generated")
@click.option("--max-changed-ratio", default=0.02,
              help="...or with at most this share of its generated blocks changed")
@click.option("--min-columns", default=16,
              help="Drop what is left of a trimmed proposal below this size, unless it holds a real change")
@click.option("--drop-unchanged", is_flag=True,
              help="Also remove proposals that hold no change a player could have made, structure or not")
@click.option("--workers", default=2, help="Parallel processes; each holds two regions in memory")
def filter_generated_structures(
    proposals_dir: Path,
    target_world_dir: Path,
    clean_world_dir: Path,
    output_dir: Path,
    palette: Path,
    structures: Path | None,
    removed_dir: Path | None,
    regions: tuple[str, ...],
    max_changed_voxels: int,
    max_changed_ratio: float,
    min_columns: int,
    drop_unchanged: bool,
    workers: int,
):
    """Copy a proposal directory without the generated structures nobody touched.

    A column is removed only if it lies in the box of a generated piece that
    still matches the clean world and holds no change a player could have made.
    With --drop-unchanged a whole proposal goes too when none of its columns
    holds such a change. That rule cannot see a build made only of sand, gravel,
    ice, snow, plants, or fluids.
    """
    from mcwiz_data.detection.generated_structures import (
        filter_generated_structures as run_filter,
        load_structure_index,
    )

    result = run_filter(
        proposals_dir=proposals_dir,
        target_world_dir=target_world_dir,
        clean_world_dir=clean_world_dir,
        output_dir=output_dir,
        palette_path=palette,
        structures=load_structure_index(structures) if structures else None,
        removed_dir=removed_dir,
        regions=regions or None,
        max_changed_voxels=max_changed_voxels,
        max_changed_ratio=max_changed_ratio,
        min_columns=min_columns,
        drop_unchanged=drop_unchanged,
        workers=workers,
    )
    click.echo(f"Regions: {result['regions']}, of which {result['regions_filtered']} were compared with the clean world")
    if result["regions_without_clean"]:
        click.echo(f"Regions left alone for lack of a clean region: {result['regions_without_clean']}")
    click.echo(
        f"In those regions: {result['proposals']} proposals, {result['proposals_removed']} removed entirely, "
        f"{result['proposals_changed']} trimmed; {result['removed_columns']} columns removed"
    )
    click.echo(f"Small remainders kept because they hold a real change: {result['kept_small_remainders']}")
    if result["drop_unchanged"]:
        click.echo(
            f"Proposals removed for holding no change a player could have made: {result['proposals_unchanged']} "
            f"({result['unchanged_columns']} columns)"
        )
    for kind, values in result["by_kind"].items():
        click.echo(
            f"  {kind:<18} pieces as generated {values['intact_pieces']:>6}, modified {values['modified_pieces']:>5}, "
            f"columns removed {values['removed_columns']:>8}"
        )
    click.echo(f"Summary: {Path(result['output_dir']) / 'structure_filter.json'}")


@main.command()
@click.argument("proposals_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("target_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("clean_world_dir", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--palette", type=click.Path(exists=True, path_type=Path), required=True,
              help="palette.json used to decode block IDs")
@click.option("--region", "regions", multiple=True, help="Only mine this region, e.g. r.3.1. Repeatable")
@click.option("--protect-radius", default=4,
              help="Leave out columns within this many blocks of a change a player could have made")
@click.option("--min-columns", default=8, help="Drop what is mined from one proposal below this size")
@click.option("--structures", "structures_path", type=click.Path(exists=True, path_type=Path), default=None,
              help="Index written by index-structures; defaults to indexing the target world now")
@click.option("--workers", default=2, help="Parallel processes; each holds two regions in memory")
def mine_hard_negatives(
    proposals_dir: Path,
    target_world_dir: Path,
    clean_world_dir: Path,
    output_dir: Path,
    palette: Path,
    regions: tuple[str, ...],
    protect_radius: int,
    min_columns: int,
    structures_path: Path | None,
    workers: int,
):
    """Write the columns of a model's proposals that no player changed, as hard negatives.

    PROPOSALS_DIR is the unfiltered output of export-bev-proposals. A column is
    taken when neither it nor a column within --protect-radius holds a change a
    player could have made, so the rim of a build stays out. Pass OUTPUT_DIR to
    build-proposal-bev-pairs --hard-negatives-dir. Fields, paths, and drained
    water count as natural noise and are mined where the model marks them, and
    so are shipwrecks, ocean ruins, ruined portals, and trail ruins whose own
    blocks differ from the clean world's copy.
    """
    from mcwiz_data.detection.generated_structures import (
        index_world_structures,
        load_structure_index,
        mine_hard_negatives as run_mining,
    )

    if structures_path is not None:
        structures = load_structure_index(structures_path)
    else:
        click.echo("Indexing the structures of the target world...")
        structures = index_world_structures(target_world_dir, workers=max(workers, 1))
    result = run_mining(
        structures=structures,
        proposals_dir=proposals_dir,
        target_world_dir=target_world_dir,
        clean_world_dir=clean_world_dir,
        output_dir=output_dir,
        palette_path=palette,
        regions=regions or None,
        protect_radius=protect_radius,
        min_columns=min_columns,
        workers=workers,
    )
    total = max(result["column_windows"], 1)
    click.echo(f"Regions: {result['regions']}, of which {result['regions_mined']} were compared with the clean world")
    click.echo(
        f"Predicted columns: {result['column_windows']}, of them {result['significant_column_windows']} "
        f"({result['significant_column_windows'] / total:.1%}) hold a change a player could have made"
    )
    click.echo(
        f"Mined as untouched: {result['quiet_column_windows']} ({result['quiet_column_windows'] / total:.1%}), "
        f"in {result['proposals_mined']} of {result['proposals']} proposals"
    )
    click.echo(f"Summary: {Path(result['output_dir']) / 'hard_negatives.json'}")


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
@click.option("--structures", type=click.Path(exists=True, path_type=Path), default=None,
              help="Index written by index-structures, for the structure mask; "
                   "defaults to indexing the target world now")
@click.option("--hard-negatives-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None,
              help="Proposal files of confirmed false positives, e.g. the --removed-dir of "
                   "filter-generated-structures --drop-unchanged. Tiles holding them are added as hard negatives")
@click.option("--min-hard-negative-columns", default=8,
              help="A tile with at least this many confirmed false positive columns becomes a hard negative")
@click.option("--quiet-radius", default=4,
              help="A proposal column farther than this from every change a player could have made "
                   "is not positive. -1 keeps every proposal column")
@click.option("--feature-version", type=click.IntRange(2, 3), default=2,
              help="2: the sixteen channels. 3: those plus one channel per block kind; a model trained on such "
                   "a dataset reads 81 channels")
@click.option("--workers", default=1, help="Parallel processes, one region each")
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
    structures: Path | None,
    hard_negatives_dir: Path | None,
    min_hard_negative_columns: int,
    quiet_radius: int,
    feature_version: int,
    workers: int,
):
    """Build weakly labelled BEV samples from unreviewed contextual diff proposals.

    Proposal columns are positive, columns identical in both worlds are
    negative, and every other changed column is excluded from the loss.
    """
    from mcwiz_data.detection.generated_structures import index_world_structures, load_structure_index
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
        structures=(
            load_structure_index(structures) if structures
            else index_world_structures(target_world_dir, workers=max(workers, 1))
        ),
        hard_negatives_dir=hard_negatives_dir,
        min_hard_negative_columns=min_hard_negative_columns,
        quiet_radius=quiet_radius,
        feature_version=feature_version,
        workers=workers,
    )
    click.echo(
        f"Wrote {result['samples']} samples from {result['regions']} regions to {result['output_dir']} "
        f"({result['positive_samples']} positive, {result['background_samples']} background, "
        f"{result['hard_negative_samples']} hard negative)"
    )
    click.echo(
        f"Columns: {result['positive_columns']} positive, of which {result['positive_insignificant_columns']} "
        f"hold no change a player could have made; {result['noise_only_columns']} changed by natural noise only; "
        f"{result['hard_negative_columns']} confirmed false positives; {result['structure_columns']} in structure boxes"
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


@main.command("build-index")
@click.argument("world_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("index_path", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--bev-model-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True,
              help="Directory of the first-stage model (bev_pairs_v7_ruins_hnw4)")
@click.option("--voxel-model-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True,
              help="Directory of the second-stage model (voxel_v6)")
@click.option("--palette", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="palette.json used to decode block IDs")
@click.option("--world-name", default="world", help="Name the server gives the world (Bukkit world name)")
@click.option("--marks-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None,
              help="Directory written by export-bev-proposals with the same model and settings; saves the first stage")
@click.option("--region", "regions", multiple=True, help="Only this region, e.g. r.4.0. Repeatable")
@click.option("--threshold", default=0.2, type=float, help="First-stage probability from which a column is marked")
@click.option("--min-area", default=4, type=int, help="Smallest first-stage blob, in columns")
@click.option("--overlap/--no-overlap", default=True, help="Predict the first stage on shifted tile grids as well")
@click.option("--spillover-rounds", default=4, type=int, help="How far the second stage follows a build into unmarked tiles")
@click.option("--batch-size", default=4, type=int, help="Voxel tiles per batch")
@click.option("--device", default="auto", help="Torch device such as cuda or cpu")
@click.option("--resume", is_flag=True, help="Pass over regions the index already holds for these models")
@click.option("--group/--no-group", default=True, help="Build the objects after scanning")
def build_index_cmd(
    world_dir: Path,
    index_path: Path,
    bev_model_dir: Path,
    voxel_model_dir: Path,
    palette: Path,
    world_name: str,
    marks_dir: Path | None,
    regions: tuple[str, ...],
    threshold: float,
    min_area: int,
    overlap: bool,
    spillover_rounds: int,
    batch_size: int,
    device: str,
    resume: bool,
    group: bool,
):
    """Scan a world with both detector stages and write the index the plugin reads.

    The index is one SQLite file: the voxels the models call a player's, tile
    by tile, and the objects built from them across region borders.
    """
    from mcwiz_data.index.build import build_index

    result = build_index(
        world_dir, index_path, bev_model_dir, voxel_model_dir, palette,
        world_name=world_name, marks_dir=marks_dir, regions=regions or None, threshold=threshold,
        min_area=min_area, overlap=overlap, spillover_rounds=spillover_rounds, batch_size=batch_size,
        device=device, resume=resume, group=group,
    )
    click.echo(
        f"Scanned {result['regions']} regions ({result['resumed']} already done) in {result['scan_seconds']}s: "
        f"{result['tiles']} tiles written, {result['player_voxels']} player voxels"
    )
    if "grouping" in result:
        grouping = result["grouping"]
        click.echo(
            f"Objects: {result['objects']} ({grouping['created']} new, {grouping['kept']} kept, "
            f"{grouping['removed']} removed) in {result['group_seconds']}s"
        )
    click.echo(f"Bundle: {result['bundle']}")
    click.echo(f"Index: {index_path}")


@main.command("regroup-index")
@click.argument("index_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--world-name", default="world", help="World whose objects are rebuilt")
def regroup_index_cmd(index_path: Path, world_name: str):
    """Rebuild the objects of an index from its tiles, keeping the ids of objects that still exist."""
    from mcwiz_data.index.grouping import regroup
    from mcwiz_data.index.store import open_index, world_id

    conn = open_index(index_path, create=False)
    stats = regroup(conn, world_id(conn, world_name))
    conn.commit()
    conn.close()
    click.echo(
        f"Objects: {stats['objects']} ({stats['created']} new, {stats['kept']} kept, {stats['removed']} removed) "
        f"from {stats['tiles']} tiles"
    )


@main.command("index-info")
@click.argument("index_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def index_info_cmd(index_path: Path):
    """Print the counts of an index."""
    from mcwiz_data.index.build import index_summary

    summary = index_summary(index_path)
    click.echo(f"Bundles: {', '.join(summary['bundles']) or 'none'}")
    for world in summary["worlds"]:
        click.echo(
            f"{world['world']}: {world['scanned_columns']} column stacks scanned ({world['dirty_columns']} dirty), "
            f"{world['tiles']} tiles, {world['player_voxels']} player voxels, {world['objects']} objects "
            f"({world['objects_32_plus']} of 32 voxels or more, largest {world['largest']}, "
            f"{world['object_voxels']} voxels in objects)"
        )


@main.command("export-plugin-bundle")
@click.argument("bev_model_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("voxel_model_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("blocks_report", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("out_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--threshold", default=0.2, type=float, help="First-stage probability from which a column is marked")
@click.option("--min-area", default=4, type=int, help="Smallest first-stage blob, in columns")
@click.option("--parity-world", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None,
              help="World to take test tiles from, for the plugin's parity tests")
@click.option("--parity-region", default=None, help="Region of that world, e.g. r.4.0")
@click.option("--palette", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="palette.json, needed for the parity files")
def export_plugin_bundle_cmd(
    bev_model_dir: Path,
    voxel_model_dir: Path,
    blocks_report: Path,
    out_dir: Path,
    threshold: float,
    min_area: int,
    parity_world: Path | None,
    parity_region: str | None,
    palette: Path | None,
):
    """Write what the plugin needs to run the detector: both models as ONNX and the block tables.

    BLOCKS_REPORT is the game's blocks.json (see scripts/build_block_tables.py). With
    --parity-world and --parity-region the bundle also gets tiles of that region with the values
    this side computes for them, which the plugin's tests compare their own against.
    """
    from mcwiz_data.plugin_bundle import export_plugin_bundle

    result = export_plugin_bundle(
        bev_model_dir, voxel_model_dir, blocks_report, out_dir, threshold=threshold, min_area=min_area,
        parity_world=parity_world, parity_region=parity_region, palette_path=palette,
    )
    click.echo(f"Bundle {result['name']}: {result['blocks']} blocks in the tables")
    click.echo(
        f"bev.onnx {result['bev.onnx'] / 1e6:.1f} MB, voxel.onnx {result['voxel.onnx'] / 1e6:.1f} MB, "
        f"block_tables.json {result['block_tables.json'] / 1e3:.0f} KB"
    )
    if "parity" in result:
        parity = result["parity"]
        click.echo(
            f"ONNX Runtime against PyTorch on the parity tiles: largest probability difference "
            f"{parity['max_probability_difference']:.2e}, {parity['player_voxels_that_differ']} player voxels differ"
        )
    click.echo(f"Written to {result['out_dir']}")


if __name__ == "__main__":
    main()
