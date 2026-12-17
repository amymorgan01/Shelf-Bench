"""
Code to calculate the MDE of ground truth labels with predicted fronts
Code inspired by Gourmelen et al. (2022)
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import os
import gc
import re
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from scipy.ndimage import binary_erosion, binary_dilation, binary_opening, binary_closing
from scipy.spatial.distance import cdist
import cv2
from collections import defaultdict
import matplotlib.pyplot as plt
import json
import pandas as pd
from data_processing.ice_data import IceDataset
from omegaconf import OmegaConf
from pathlib import Path
from paths import ROOT_GWS, ROOT_LOCAL

# Use the unified amp autocast API
from torch.amp import autocast
USE_OLD_AUTOCAST = False


@dataclass
class ModelSpec:
    arch: str
    name: str
    ckpt_path: str


# ============ SWEEP CSV LOADING ============

def _resolve_model_path(raw_path: str, root_gws: Path) -> str:
    """Resolve a manifest path relative to the configured GWS root."""
    path = Path(raw_path.strip())
    return str(path if path.is_absolute() else root_gws / path)


def load_sweep_models_from_csv(
    csv_path: str,
    root_gws: Path,
) -> Tuple[List[ModelSpec], Dict[str, Dict]]:
    """
    Read the sweep-table CSV, resolve relative checkpoint paths against ROOT_GWS, and return:
      - model_specs : List[ModelSpec]  ready to pass to load_models()
      - model_meta  : Dict[model_name -> {arch, run_id, ckpt_path, + all other CSV cols}]

    Expected CSV columns (order may vary):
      architecture, selection_criterion, sweep_id, run_id, saved_epoch,
      val_iou_saved, val_loss_saved, test_mean_iou, test_loss,
      model_name, model_path

    The checkpoint path is always taken from the 'model_path' column if present,
    otherwise falls back to the last column.
    """
    df = pd.read_csv(csv_path)

    # Determine the checkpoint column
    if "model_path" in df.columns:
        ckpt_col = "model_path"
    else:
        ckpt_col = df.columns[-1]
        print(f"  'model_path' column not found; using last column: '{ckpt_col}'")

    print(f"Loading sweep models from: {csv_path}")
    print(f"  Checkpoint column : '{ckpt_col}'")
    print(f"  Rows in CSV       : {len(df)}")

    model_specs: List[ModelSpec] = []
    model_meta: Dict[str, Dict] = {}
    seen_names: Dict[str, int] = {}

    for _, row in df.iterrows():
        raw_path = str(row[ckpt_col]).strip()
        if not raw_path or raw_path.lower() in {"nan", "none", ""}:
            print(f"  Skipping row with empty path: {row.to_dict()}")
            continue

        ckpt_path = _resolve_model_path(raw_path, root_gws)

        # derive arch
        if "architecture" in df.columns and str(row.get("architecture", "")).strip() not in {"", "nan"}:
            arch = str(row["architecture"]).strip()
        else:
            arch = Path(ckpt_path).parent.name

        # derive run_id
        if "run_id" in df.columns and str(row.get("run_id", "")).strip() not in {"", "nan"}:
            run_id = str(row["run_id"]).strip()
        else:
            stem = Path(ckpt_path).stem
            m = re.search(r"_run_([a-z0-9]+)", stem)
            run_id = m.group(1) if m else stem

        # quality suffix
        if "selection_criterion" in df.columns and str(row.get("selection_criterion", "")).strip() not in {"", "nan"}:
            suffix = str(row["selection_criterion"]).strip()
        else:
            stem = Path(ckpt_path).stem
            suffix = "checkpoint"
            for candidate in ["best_iou", "best_loss", "best_val", "final", "last"]:
                if candidate in stem:
                    suffix = candidate
                    break

        # unique friendly model name
        base_name = f"{arch}_{run_id}_{suffix}"
        if base_name in seen_names:
            seen_names[base_name] += 1
            model_name = f"{base_name}_{seen_names[base_name]}"
        else:
            seen_names[base_name] = 0
            model_name = base_name

        # collect all CSV columns as metadata
        extra_meta = {col: row[col] for col in df.columns if col != ckpt_col}

        model_specs.append(ModelSpec(arch=arch, name=model_name, ckpt_path=ckpt_path))
        model_meta[model_name] = {
            "arch": arch,
            "run_id": run_id,
            "suffix": suffix,
            "ckpt_path": ckpt_path,
            **extra_meta,
        }

    print(f"  Loaded {len(model_specs)} model specs from sweep CSV")
    return model_specs, model_meta


# ============ FILE FILTERING ============

def load_background_filters(base_dir: str) -> Dict[str, bool]:
    background_info_dir = os.path.join(base_dir, "background_scenes", "background_info")
    json_files = ["Envisat_backgrounds.json", "ERS_backgrounds.json", "Sentinel-1_backgrounds.json"]

    combined_filters = {}
    for json_file in json_files:
        json_path = os.path.join(background_info_dir, json_file)
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                combined_filters.update(json.load(f))

    return combined_filters


def get_valid_file_indices(dataset, background_filters: Dict[str, bool]) -> List[int]:
    valid_indices = []
    image_files = getattr(dataset, 'image_files', getattr(dataset, 'image_paths', []))

    basename_to_status = {os.path.basename(k): v for k, v in background_filters.items()}

    for idx, img_path in enumerate(image_files):
        basename = os.path.basename(img_path)
        if basename in basename_to_status and not basename_to_status[basename]:
            valid_indices.append(idx)

    print(f"Dataset filtering: {len(valid_indices)} valid, "
          f"{len(image_files) - len(valid_indices)} skipped")
    return valid_indices


def create_filtered_dataloader(dataset, valid_indices: List[int], batch_size: int = 8,
                               num_workers: int = None, pin_memory: bool = True) -> DataLoader:
    if num_workers is None:
        try:
            num_workers = max(1, (os.cpu_count() or 4) - 1)
        except Exception:
            num_workers = 4
    filtered_dataset = Subset(dataset, valid_indices)
    kwargs = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers,
                  pin_memory=pin_memory, persistent_workers=True, prefetch_factor=2)
    return DataLoader(filtered_dataset, **kwargs)


# ============ MASK PROCESSING ============

def normalize_mask_to_2d(mask: np.ndarray) -> np.ndarray:
    """
    Convert any mask-like array to a single 2D binary array.
    Handles shapes like:
      [H, W], [1, H, W], [C, H, W], [B, 1, H, W] (if one sample is passed in)
    """
    mask = np.asarray(mask)
    mask = np.squeeze(mask)
    while mask.ndim > 2:
        mask = mask[0]
    return mask.astype(np.uint8)


def apply_morphological_filter(mask: np.ndarray, operation: str = 'opening',
                                iterations: int = 2) -> np.ndarray:
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    mask_binary = (mask > 0).astype(np.uint8)

    ops = {'erosion': binary_erosion, 'dilation': binary_dilation,
           'opening': binary_opening, 'closing': binary_closing}

    return ops[operation](mask_binary, structure=structure, iterations=iterations).astype(np.uint8)


# ============ BOUNDARY EXTRACTION ============

def extract_boundary_contour(mask: np.ndarray,
                             image: Optional[np.ndarray] = None,
                             morphological_iterations: int = 1,
                             min_contour_length: int = 50) -> Optional[np.ndarray]:
    """
    Extract a single boundary contour from a 2D binary mask.
    Expects 1 = ice, 0 = ocean/background.
    """
    mask_binary = normalize_mask_to_2d(mask)

    if np.unique(mask_binary).size < 2:
        return None

    if morphological_iterations > 0:
        mask_binary = binary_opening(mask_binary, iterations=morphological_iterations).astype(np.uint8)

    ocean_mask = (mask_binary == 0)
    ocean_dilated = binary_dilation(ocean_mask, iterations=2).astype(np.uint8)
    ice_ocean_interface = mask_binary & ocean_dilated

    if not np.any(ice_ocean_interface):
        return None

    contours, _ = cv2.findContours(
        (ice_ocean_interface * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    candidates = []
    for c in contours:
        if len(c) < min_contour_length:
            continue

        boundary = c.squeeze()
        if boundary.ndim == 1:
            boundary = boundary.reshape(1, -1)

        boundary = boundary[:, [1, 0]].astype(np.float32)

        if is_boundary_straight_line(boundary):
            continue
        if is_boundary_on_patch_edge(boundary, mask_binary.shape):
            continue

        candidates.append((len(c), boundary))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def is_boundary_straight_line(boundary: np.ndarray, threshold: float = 0.95) -> bool:
    if boundary is None or len(boundary) < 10:
        return False

    try:
        coords = boundary.astype(np.float64)
        coords_centered = coords - np.mean(coords, axis=0)
        _, s, _ = np.linalg.svd(coords_centered, full_matrices=False)
        if len(s) > 1 and s[0] > 0:
            return (1 - s[1] / s[0]) > threshold
    except Exception:
        pass

    rows, cols = boundary[:, 0], boundary[:, 1]
    return np.std(rows) < 3.0 or np.std(cols) < 3.0


def is_boundary_on_patch_edge(boundary: np.ndarray, image_shape: tuple,
                               edge_threshold: int = 8) -> bool:
    if boundary is None or len(boundary) == 0:
        return False

    height, width = image_shape
    rows, cols = boundary[:, 0], boundary[:, 1]

    edge_ratios = [
        np.sum(rows <= edge_threshold) / len(boundary),
        np.sum(rows >= height - edge_threshold - 1) / len(boundary),
        np.sum(cols <= edge_threshold) / len(boundary),
        np.sum(cols >= width - edge_threshold - 1) / len(boundary),
    ]

    return max(edge_ratios) > 0.3


# ============ DISTANCE CALCULATION ============

def calculate_boundary_distance(pred_boundary, gt_boundary,
                                pixel_resolution_m, metric='mean'):
    if (pred_boundary is None or gt_boundary is None
            or len(pred_boundary) == 0 or len(gt_boundary) == 0):
        return np.nan

    distances_p2g = cdist(pred_boundary, gt_boundary, metric='euclidean').min(axis=1)
    distances_g2p = cdist(gt_boundary, pred_boundary, metric='euclidean').min(axis=1)
    all_distances = np.concatenate([distances_p2g, distances_g2p])

    if metric == 'hausdorff':
        distance_pixels = max(distances_p2g.max(), distances_g2p.max())
    elif metric == 'median':
        distance_pixels = np.median(all_distances)
    else:
        distance_pixels = np.mean(all_distances)

    return distance_pixels * pixel_resolution_m


def get_satellite_resolution(filename: str) -> float:
    """Get pixel resolution in metres for the satellite."""
    fu = filename.upper()
    if 'S1' in fu:
        return 40.0
    elif 'ERS' in fu or 'ENV' in fu:
        return 30.0
    return 30.0


def get_satellite_name(filename: str) -> str:
    """Extract satellite name from filename."""
    fu = filename.upper()
    if 'S1' in fu or 'SENTINEL' in fu:
        return 'Sentinel-1'
    elif 'ERS' in fu:
        return 'ERS'
    elif 'ENV' in fu or 'ENVISAT' in fu:
        return 'Envisat'
    return 'Unknown'

def save_gt_mask_sanity_check(raw_mask, processed_mask, out_path: str):
    """
    Save raw mask vs processed mask vs extracted boundary.
    This normalizes masks for display so the figure is not misleading/blank.
    """
    raw = raw_mask.detach().cpu().numpy() if torch.is_tensor(raw_mask) else np.asarray(raw_mask)
    proc = processed_mask.detach().cpu().numpy() if torch.is_tensor(processed_mask) else np.asarray(processed_mask)

    raw = np.squeeze(raw)
    proc = np.squeeze(proc)

    if raw.max() > 1:
        raw = raw / 255.0
    if proc.max() > 1:
        proc = proc / 255.0

    raw = (raw > 0.5).astype(np.uint8)
    proc = (proc > 0.5).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

    axes[0].imshow(raw, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Raw GT mask")
    axes[0].axis("off")

    axes[1].imshow(proc, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("After process_mask()")
    axes[1].axis("off")

    axes[2].imshow(proc, cmap="gray", vmin=0, vmax=1)
    boundary = extract_boundary_contour(proc, morphological_iterations=0)
    if boundary is not None:
        axes[2].plot(boundary[:, 1], boundary[:, 0], color="red", linewidth=2)
    axes[2].set_title("Processed mask + extracted boundary")
    axes[2].axis("off")

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

# ============ MODEL MANAGEMENT ============

def prepare_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        gc.collect()
    return device


def load_models(model_specs: List[ModelSpec], cfg,
                device: torch.device) -> Dict[str, torch.nn.Module]:
    """Load models using the standardized load_full_model_state function."""
    from load_functions import load_model, load_full_model_state

    models = {}
    for spec in model_specs:
        try:
            cfg_copy = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))

            if 'model' in cfg_copy and isinstance(cfg_copy.model, dict):
                cfg_copy.model = OmegaConf.create(cfg_copy.model)

            if not hasattr(cfg_copy, 'model'):
                cfg_copy.model = OmegaConf.create({})

            if (not hasattr(cfg_copy.model, 'segmentation_head')
                    or cfg_copy.model.get('segmentation_head') in [None, ""]):
                default_head = getattr(cfg, 'model', {}).get('segmentation_head', 'unet')
                cfg_copy.model.segmentation_head = default_head

            if 'dino' in spec.arch.lower() or 'dinov3' in spec.arch.lower():
                if (not hasattr(cfg_copy.model, 'satellite_weights_path')
                        or cfg_copy.model.get('satellite_weights_path') in [None, ""]):
                    if hasattr(cfg, 'model') and hasattr(cfg.model, 'satellite_weights_path'):
                        cfg_copy.model.satellite_weights_path = cfg.model.satellite_weights_path
                    else:
                        cfg_copy.model.satellite_weights_path = ""

            cfg_copy.model.name = spec.arch
            model = load_model(cfg_copy, device)

            ckpt = torch.load(spec.ckpt_path, map_location=device, weights_only=False)

            if "model_state_dict" in ckpt:
                state_dict = ckpt["model_state_dict"]
            elif "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
            else:
                state_dict = ckpt

            model = load_full_model_state(model, state_dict, spec.name)
            model.to(device)
            model.eval()
            models[spec.name] = model

            del ckpt, state_dict
            gc.collect()

            print(f"  ✓ {spec.name} loaded → {device}")

        except Exception as e:
            print(f"  ✗ Error loading {spec.name}: {e}")
            print(f"    Skipping — continuing with remaining models...")

    return models

def process_mask(masks: torch.Tensor) -> torch.Tensor:
    """
    Keep the mask convention unchanged:
      1 = ice
      0 = ocean/background

    Do NOT invert.
    """
    if masks.max() > 1:
        masks = masks / 255.0
    if masks.dim() == 4 and masks.size(1) == 1:
        masks = masks.squeeze(1)
    return (masks > 0.5).long()

def logits_to_pred_mask(outputs: torch.Tensor) -> np.ndarray:
    """
    Decode model outputs to a binary prediction mask.

    - 2-channel logits: softmax + argmax
    - 1-channel logits: sigmoid + threshold
    """
    if outputs.dim() == 4 and outputs.size(1) == 2:
        pred = torch.softmax(outputs, dim=1).argmax(dim=1)
        return pred.detach().cpu().numpy().astype(np.uint8)

    if outputs.dim() == 4 and outputs.size(1) == 1:
        pred = (torch.sigmoid(outputs) > 0.5).long().squeeze(1)
        return pred.detach().cpu().numpy().astype(np.uint8)

    pred = (torch.sigmoid(outputs) > 0.5).long()
    if pred.dim() == 3:
        return pred.detach().cpu().numpy().astype(np.uint8)

    return pred.squeeze(1).detach().cpu().numpy().astype(np.uint8)

# ============ OPTIMISED PARALLEL / GPU HELPERS ============

def calculate_boundary_distance_gpu(pred_boundary: np.ndarray,
                                    gt_boundary: np.ndarray,
                                    pixel_resolution_m: float,
                                    metric: str = 'mean',
                                    device: torch.device = None) -> float:
    """GPU-accelerated symmetric boundary distance calculation."""
    if (pred_boundary is None or gt_boundary is None
            or len(pred_boundary) == 0 or len(gt_boundary) == 0):
        return np.nan

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        pred_t = torch.from_numpy(pred_boundary.astype(np.float32)).to(device)
        gt_t = torch.from_numpy(gt_boundary.astype(np.float32)).to(device)

        chunk_size = 1000
        min_p2g, min_g2p = [], []

        if metric == 'hausdorff':
            max_p2g = max_g2p = 0.0
            for i in range(0, len(pred_t), chunk_size):
                chunk = pred_t[i:i + chunk_size]
                dists = torch.cdist(chunk.unsqueeze(0), gt_t.unsqueeze(0), p=2).squeeze(0)
                max_p2g = max(max_p2g, dists.min(dim=1)[0].max().item())
            for i in range(0, len(gt_t), chunk_size):
                chunk = gt_t[i:i + chunk_size]
                dists = torch.cdist(chunk.unsqueeze(0), pred_t.unsqueeze(0), p=2).squeeze(0)
                max_g2p = max(max_g2p, dists.min(dim=1)[0].max().item())
            distance_pixels = max(max_p2g, max_g2p)
        else:
            for i in range(0, len(pred_t), chunk_size):
                chunk = pred_t[i:i + chunk_size]
                dists = torch.cdist(chunk.unsqueeze(0), gt_t.unsqueeze(0), p=2).squeeze(0)
                min_p2g.append(dists.min(dim=1)[0])
            for i in range(0, len(gt_t), chunk_size):
                chunk = gt_t[i:i + chunk_size]
                dists = torch.cdist(chunk.unsqueeze(0), pred_t.unsqueeze(0), p=2).squeeze(0)
                min_g2p.append(dists.min(dim=1)[0])

            all_min = torch.cat(min_p2g + min_g2p)
            distance_pixels = (
                all_min.mean().item() if metric == 'mean'
                else all_min.median().item()
            )

        return distance_pixels * pixel_resolution_m

    except Exception as e:
        print(f"  GPU calc failed, using CPU fallback: {e}")
        return calculate_boundary_distance(pred_boundary, gt_boundary, pixel_resolution_m, metric)


def extract_boundary_worker(args):
    mask, morphological_iterations, min_contour_length = args
    return extract_boundary_contour(mask, None, morphological_iterations, min_contour_length)


def extract_boundaries_parallel(masks: np.ndarray,
                                morphological_iterations: int = 1,
                                min_contour_length: int = 50,
                                max_workers: int = None) -> List[Optional[np.ndarray]]:
    from concurrent.futures import ThreadPoolExecutor
    import multiprocessing as mp

    if max_workers is None:
        max_workers = min(mp.cpu_count(), 8)

    args_list = [(mask, morphological_iterations, min_contour_length) for mask in masks]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        boundaries = list(executor.map(extract_boundary_worker, args_list))
    return boundaries


def bootstrap_ci_fast(data: np.ndarray,
                      stat_func=np.mean,
                      n_boot: int = 1000,
                      alpha: float = 0.05,
                      rng_seed: int = 0) -> Tuple[float, float]:
    """Vectorised bootstrap confidence interval."""
    if data.size < 2:
        return (float('nan'), float('nan'))

    rng = np.random.default_rng(rng_seed)
    n = data.size
    indices = rng.integers(0, n, size=(n_boot, n))
    boot_samples = data[indices]

    if stat_func == np.mean:
        boot_stats = np.mean(boot_samples, axis=1)
    elif stat_func == np.median:
        boot_stats = np.median(boot_samples, axis=1)
    else:
        boot_stats = np.array([stat_func(s) for s in boot_samples])

    boot_stats = boot_stats[np.isfinite(boot_stats)]
    if boot_stats.size == 0:
        return (float('nan'), float('nan'))

    lower = np.percentile(boot_stats, 100 * (alpha / 2.0))
    upper = np.percentile(boot_stats, 100 * (1.0 - alpha / 2.0))
    return (float(lower), float(upper))


def calculate_satellite_breakdown(distances_by_satellite: Dict[str, List[float]],
                                  ci_n_boot: int = 1000,
                                  ci_alpha: float = 0.05) -> Dict[str, Dict]:
    """Calculate MDE statistics for each satellite separately."""
    satellite_results = {}
    for sat_name, distances in distances_by_satellite.items():
        if len(distances) > 0:
            arr = np.asarray(distances, dtype=float)
            mean_ci_lower, mean_ci_upper = bootstrap_ci_fast(
                arr, stat_func=np.mean, n_boot=ci_n_boot, alpha=ci_alpha, rng_seed=0)
            median_ci_lower, median_ci_upper = bootstrap_ci_fast(
                arr, stat_func=np.median, n_boot=ci_n_boot, alpha=ci_alpha, rng_seed=1)
            satellite_results[sat_name] = {
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr)),
                'median': float(np.median(arr)),
                'n_samples': int(arr.size),
                'mean_ci': (mean_ci_lower, mean_ci_upper),
                'median_ci': (median_ci_lower, median_ci_upper),
            }
        else:
            satellite_results[sat_name] = {
                'mean': float('nan'), 'std': float('nan'),
                'median': float('nan'), 'n_samples': 0,
                'mean_ci': (float('nan'), float('nan')),
                'median_ci': (float('nan'), float('nan')),
            }
    return satellite_results


# ============ VISUALISATION HELPERS ============

def _to_display_image(image) -> np.ndarray:
    """Convert a tensor/array image to a clean 2D display array."""
    if torch.is_tensor(image):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image)

    arr = np.squeeze(arr)
    if arr.ndim == 3:
        arr = arr[0]

    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr)

    lo, hi = np.percentile(arr, [1, 99])
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = arr - arr.min()

    return np.clip(arr, 0.0, 1.0)


def _plot_boundary(ax, boundary: Optional[np.ndarray], color: str, label: str):
    if boundary is None or len(boundary) == 0:
        return None
    return ax.plot(boundary[:, 1], boundary[:, 0], color=color, linewidth=2.0, label=label)[0]


def save_sensor_panel_figure(
    examples_by_satellite: Dict[str, Dict],
    model_name: str,
    out_path: str,
):
    """
    Save a large qualitative panel for one model:
    rows = sensors, columns = image / GT mask / pred mask / overlay
    """
    sat_order = ["Sentinel-1", "ERS", "Envisat"]
    n_rows = len(sat_order)
    n_cols = 4

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(24, 6.0 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    col_titles = ["Input image", "GT mask", "Pred mask", "Overlay: GT vs Pred"]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=14, pad=12)

    legend_handles = None

    for r, sat in enumerate(sat_order):
        row_axes = axes[r]
        for ax in row_axes:
            ax.axis("off")

        row_axes[0].set_ylabel(
            sat,
            fontsize=14,
            rotation=0,
            labelpad=50,
            va="center",
            ha="right",
        )

        ex = examples_by_satellite.get(sat)
        if ex is None:
            row_axes[1].text(
                0.5, 0.5, "No valid example",
                ha="center", va="center", fontsize=12
            )
            continue

        img = _to_display_image(ex["image"])
        gt_mask = np.squeeze(ex["gt_mask"])
        pred_mask = np.squeeze(ex["pred_mask"])

        row_axes[0].imshow(img, cmap="gray")
        row_axes[1].imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        row_axes[2].imshow(pred_mask, cmap="gray", vmin=0, vmax=1)

        row_axes[3].imshow(img, cmap="gray")
        gt_line = _plot_boundary(row_axes[3], ex["gt_boundary"], "lime", "GT boundary")
        pred_line = _plot_boundary(row_axes[3], ex["pred_boundary"], "red", "Pred boundary")

        fname = Path(ex["filename"]).name
        row_axes[3].set_title(
            f"{fname}\nMDE = {ex['distance_m']:.2f} m",
            fontsize=11,
            pad=10,
        )

        if legend_handles is None and gt_line is not None and pred_line is not None:
            legend_handles = [gt_line, pred_line]

    if legend_handles is not None:
        fig.legend(
            handles=legend_handles,
            labels=["GT boundary", "Pred boundary"],
            loc="upper right",
            frameon=False,
            fontsize=12,
        )

    fig.suptitle(f"{model_name} — representative MDE examples by sensor", fontsize=16, y=1.01)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============ MAIN EVALUATION ============
def run_mde_evaluation_optimized(
    models: Dict[str, torch.nn.Module],
    test_loader: DataLoader,
    device: torch.device,
    output_dir: str = './mde_results',
    filter_iterations: int = 1,
    original_filenames: Optional[List[str]] = None,
    ci_n_boot: int = 1000,
    ci_alpha: float = 0.05,
    use_gpu_distances: bool = True,
    model_metadata: Optional[Dict[str, Dict]] = None,
    save_sensor_panels: bool = True,
    distance_metric: str = "mean",
    debug_first_batch: bool = True,
) -> Dict[str, Dict]:
    """Optimised MDE evaluation with satellite-specific breakdown and sweep metadata."""

    all_results = {}
    os.makedirs(output_dir, exist_ok=True)
    sanity_check_saved = False

    if original_filenames is None:
        original_filenames = getattr(
            test_loader.dataset, 'image_files',
            [f"sample_{i}" for i in range(len(test_loader.dataset))]
        )

    def _meta(model_name: str, key: str, default: str = "") -> str:
        if model_metadata and model_name in model_metadata:
            val = model_metadata[model_name].get(key, default)
            return "" if (val is None or str(val).lower() == "nan") else str(val)
        return default

    extra_cols: List[str] = []
    if model_metadata:
        skip = {"arch", "run_id", "suffix", "ckpt_path"}
        sample = next(iter(model_metadata.values()), {})
        extra_cols = [k for k in sample if k not in skip]

    for model_idx, (model_name, model) in enumerate(models.items(), 1):
        print(f"\n{'='*60}")
        print(f"Processing {model_idx}/{len(models)}: {model_name}")
        print(f"{'='*60}")

        model = model.to(device)
        model.eval()

        model_dir = os.path.join(output_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)

        all_distances: List[float] = []
        all_valid_filenames: List[str] = []
        distances_by_satellite: Dict[str, List[float]] = defaultdict(list)
        skipped_counts: Dict[str, int] = defaultdict(int)
        example_records: Dict[str, Dict] = {}
        total_batches = len(test_loader)

        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                if (batch_idx + 1) % 10 == 0:
                    print(f"  Batch {batch_idx + 1}/{total_batches} processed...")

                if len(batch) == 3:
                    images, masks, batch_filenames = batch
                else:
                    images, masks = batch
                    batch_start = batch_idx * test_loader.batch_size
                    batch_filenames = [
                        original_filenames[batch_start + i]
                        for i in range(len(images))
                        if batch_start + i < len(original_filenames)
                    ]

                images_gpu = images.to(device, non_blocking=True)

                if device.type == 'cuda':
                    with torch.amp.autocast(device_type='cuda', enabled=True):
                        outputs = model(images_gpu)
                else:
                    outputs = model(images_gpu)

                # Proper prediction decoding:
                pred_masks_np = logits_to_pred_mask(outputs)
                if pred_masks_np.ndim == 2:
                    pred_masks_np = pred_masks_np[np.newaxis, ...]

                masks_t = process_mask(masks)
                masks_np = masks_t.cpu().numpy()

                if debug_first_batch and batch_idx == 0:
                    print(f"  DEBUG outputs shape      : {tuple(outputs.shape)}")
                    print(f"  DEBUG pred_masks_np shape: {pred_masks_np.shape}")
                    print(f"  DEBUG masks_np shape      : {masks_np.shape}")
                    print(f"  DEBUG pred unique values  : {np.unique(pred_masks_np[:1])}")
                    print(f"  DEBUG gt unique values    : {np.unique(masks_np[:1])}")

                if not sanity_check_saved:
                    sanity_path = os.path.join(model_dir, f"{model_name}_gt_mask_sanity_check.png")
                    save_gt_mask_sanity_check(masks[0], masks_t[0], sanity_path)
                    sanity_check_saved = True
                    print(f"  ✓ Saved GT mask sanity check: {sanity_path}")

                pred_boundaries = extract_boundaries_parallel(
                    pred_masks_np,
                    morphological_iterations=filter_iterations,
                )
                gt_boundaries = extract_boundaries_parallel(
                    masks_np,
                    morphological_iterations=filter_iterations,
                )

                for i, filename in enumerate(batch_filenames):
                    pred_boundary = pred_boundaries[i] if i < len(pred_boundaries) else None
                    gt_boundary = gt_boundaries[i] if i < len(gt_boundaries) else None

                    if pred_boundary is None or gt_boundary is None:
                        skipped_counts['no_boundary'] += 1
                        continue

                    pixel_res = get_satellite_resolution(filename)
                    satellite_name = get_satellite_name(filename)

                    if use_gpu_distances and device.type == 'cuda':
                        distance = calculate_boundary_distance_gpu(
                            pred_boundary, gt_boundary, pixel_res, distance_metric, device)
                    else:
                        distance = calculate_boundary_distance(
                            pred_boundary, gt_boundary, pixel_res, distance_metric)

                    if not np.isnan(distance):
                        all_distances.append(distance)
                        all_valid_filenames.append(filename)
                        distances_by_satellite[satellite_name].append(distance)

                        if save_sensor_panels and satellite_name not in example_records:
                            example_records[satellite_name] = {
                                "image": images[i].detach().cpu(),
                                "gt_mask": masks_np[i].copy(),
                                "pred_mask": pred_masks_np[i].copy(),
                                "gt_boundary": gt_boundary.copy() if gt_boundary is not None else None,
                                "pred_boundary": pred_boundary.copy() if pred_boundary is not None else None,
                                "filename": filename,
                                "distance_m": float(distance),
                            }

                del outputs, pred_masks_np, masks_np, images_gpu
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

        model = model.to('cpu')
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

        if len(all_distances) > 0:
            arr = np.asarray(all_distances, dtype=float)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr))
            median_val = float(np.median(arr))
            n_samples = int(arr.size)

            print(f"\n  Computing bootstrap confidence intervals...")
            mean_ci_lower, mean_ci_upper = bootstrap_ci_fast(
                arr, stat_func=np.mean, n_boot=ci_n_boot, alpha=ci_alpha, rng_seed=0)
            median_ci_lower, median_ci_upper = bootstrap_ci_fast(
                arr, stat_func=np.median, n_boot=ci_n_boot, alpha=ci_alpha, rng_seed=1)

            satellite_breakdown = calculate_satellite_breakdown(
                distances_by_satellite, ci_n_boot, ci_alpha)

            results = {
                'overall': {
                    'mean': mean_val,
                    'std': std_val,
                    'median': median_val,
                    'n_samples': n_samples,
                    'mean_ci': (mean_ci_lower, mean_ci_upper),
                    'median_ci': (median_ci_lower, median_ci_upper),
                },
                'by_satellite': satellite_breakdown,
            }
            all_results[model_name] = results

            print(f"\n  ✓ Results for {model_name}:")
            print(f"    Overall Mean MDE   : {mean_val:.2f} m "
                  f"(95% CI [{mean_ci_lower:.2f}, {mean_ci_upper:.2f}])")
            print(f"    Overall Median MDE : {median_val:.2f} m "
                  f"(95% CI [{median_ci_lower:.2f}, {median_ci_upper:.2f}])")
            print(f"    Valid samples      : {n_samples}")
            print(f"\n  Satellite Breakdown:")
            for sat_name, sr in satellite_breakdown.items():
                if sr['n_samples'] > 0:
                    print(f"    {sat_name}:")
                    print(f"      Mean   : {sr['mean']:.2f} m  "
                          f"(95% CI [{sr['mean_ci'][0]:.2f}, {sr['mean_ci'][1]:.2f}])")
                    print(f"      Median : {sr['median']:.2f} m  "
                          f"(95% CI [{sr['median_ci'][0]:.2f}, {sr['median_ci'][1]:.2f}])")
                    print(f"      N      : {sr['n_samples']}")

            with open(os.path.join(model_dir, 'MDE_results.csv'), 'w') as f:
                f.write("filename,satellite,distance_m\n")
                for fn, dist in zip(all_valid_filenames, all_distances):
                    sat = get_satellite_name(fn)
                    f.write(f"{fn},{sat},{dist:.4f}\n")

            with open(os.path.join(model_dir, 'MDE_satellite_breakdown.csv'), 'w') as f:
                f.write("satellite,mean_m,std_m,median_m,n_samples,"
                        "mean_ci_lower,mean_ci_upper,median_ci_lower,median_ci_upper\n")
                for sat_name, sr in satellite_breakdown.items():
                    if sr['n_samples'] > 0:
                        f.write(
                            f"{sat_name},{sr['mean']:.2f},{sr['std']:.2f},"
                            f"{sr['median']:.2f},{sr['n_samples']},"
                            f"{sr['mean_ci'][0]:.2f},{sr['mean_ci'][1]:.2f},"
                            f"{sr['median_ci'][0]:.2f},{sr['median_ci'][1]:.2f}\n"
                        )

            if save_sensor_panels:
                panel_path = os.path.join(model_dir, f"{model_name}_sensor_panel.png")
                save_sensor_panel_figure(example_records, model_name, panel_path)
                print(f"  ✓ Saved sensor panel: {panel_path}")

        else:
            all_results[model_name] = {
                'overall': {'mean': float('nan'), 'n_samples': 0},
                'by_satellite': {},
            }
            print(f"  ✗ No valid samples for {model_name}")

    extra_header = "".join(f",{c}" for c in extra_cols)

    def _extra_vals(model_name: str) -> str:
        return "".join(f",{_meta(model_name, c)}" for c in extra_cols)

    with open(os.path.join(output_dir, 'MDE_model_comparison.csv'), 'w') as f:
        f.write(f"model,arch,run_id{extra_header},mean_mde_m,std_m,median_m,n_valid\n")
        for mn, res in all_results.items():
            if res['overall'].get('n_samples', 0) > 0:
                r = res['overall']
                f.write(
                    f"{mn},"
                    f"{_meta(mn, 'arch', mn.split('_')[0])},"
                    f"{_meta(mn, 'run_id')}"
                    f"{_extra_vals(mn)},"
                    f"{r['mean']:.2f},{r['std']:.2f},{r['median']:.2f},{r['n_samples']}\n"
                )

    with open(os.path.join(output_dir, 'MDE_model_comparison_ci.csv'), 'w') as f:
        f.write(
            f"model,arch,run_id{extra_header},"
            "mean_mde_m,std_m,median_m,n_valid,"
            "mean_ci_lower_m,mean_ci_upper_m,median_ci_lower_m,median_ci_upper_m\n"
        )
        for mn, res in all_results.items():
            r = res['overall']
            arch_str = _meta(mn, 'arch', mn.split('_')[0])
            run_id_str = _meta(mn, 'run_id', '')
            extra_str = _extra_vals(mn)
            if r.get('n_samples', 0) > 0:
                mean_ci = r.get('mean_ci', (float('nan'), float('nan')))
                median_ci = r.get('median_ci', (float('nan'), float('nan')))
                f.write(
                    f"{mn},{arch_str},{run_id_str}{extra_str},"
                    f"{r['mean']:.2f},{r['std']:.2f},{r['median']:.2f},{r['n_samples']},"
                    f"{mean_ci[0]:.2f},{mean_ci[1]:.2f},{median_ci[0]:.2f},{median_ci[1]:.2f}\n"
                )
            else:
                f.write(f"{mn},{arch_str},{run_id_str}{extra_str},"
                        "nan,nan,nan,0,nan,nan,nan,nan\n")

    with open(os.path.join(output_dir, 'MDE_all_models_satellite_breakdown.csv'), 'w') as f:
        f.write(
            f"model,arch,run_id{extra_header},satellite,"
            "mean_m,median_m,n_samples,"
            "mean_ci_lower,mean_ci_upper,median_ci_lower,median_ci_upper\n"
        )
        for mn, res in all_results.items():
            arch_str = _meta(mn, 'arch', mn.split('_')[0])
            run_id_str = _meta(mn, 'run_id', '')
            extra_str = _extra_vals(mn)
            if 'by_satellite' in res:
                for sat_name, sr in res['by_satellite'].items():
                    if sr['n_samples'] > 0:
                        f.write(
                            f"{mn},{arch_str},{run_id_str}{extra_str},{sat_name},"
                            f"{sr['mean']:.2f},{sr['median']:.2f},{sr['n_samples']},"
                            f"{sr['mean_ci'][0]:.2f},{sr['mean_ci'][1]:.2f},"
                            f"{sr['median_ci'][0]:.2f},{sr['median_ci'][1]:.2f}\n"
                        )

    print(f"\n{'='*60}")
    print(f"✓ All results saved to {output_dir}")
    print(f"  - MDE_model_comparison.csv")
    print(f"  - MDE_model_comparison_ci.csv")
    print(f"  - MDE_all_models_satellite_breakdown.csv")
    print(f"  - <model>/MDE_results.csv  (per-file distances)")
    print(f"  - <model>/MDE_satellite_breakdown.csv")
    print(f"  - <model>/<model>_sensor_panel.png")
    print(f"{'='*60}")
    return all_results


# ============ ENTRY POINT ============

if __name__ == "__main__":

    parent_dir = ROOT_GWS / "benchmark_data_CB" / "Shelf-Bench"
    sweep_csv_path = (
        ROOT_LOCAL
        / "conf"
        / "sweep_saved_models_table.csv"
    )

    batch_size = 8
    device = prepare_device()

    cfg = OmegaConf.create({
        'model': {
            'name': 'Unet',
            'encoder_name': 'resnet50',
            'encoder_weights': 'imagenet',
            'in_channels': 1,
            'classes': 2,
            'img_size': 256,
            'pretrained_path': str(ROOT_LOCAL / 'models' / 'ViT-L_16.npz'),
            'satellite_weights_path': str(
                ROOT_LOCAL / 'models' / 'dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth'
            ),
            'segmentation_head': 'unet',
            'freeze_backbone': True,
        }
    })

    # load model specs from sweep CSV
    model_specs, model_metadata = load_sweep_models_from_csv(
        csv_path=str(sweep_csv_path),
        root_gws=ROOT_GWS,
    )

    models = load_models(model_specs, cfg, device)

    if not models:
        raise RuntimeError(
            "No models were loaded successfully — check checkpoint paths and CSV."
        )

    # dataset & dataloader
    test_datasets = IceDataset.create_test_datasets(parent_dir)
    test_dataset = list(test_datasets.values())[0]

    background_filters = load_background_filters(str(parent_dir))
    valid_indices = get_valid_file_indices(test_dataset, background_filters)
    test_loader = create_filtered_dataloader(
        test_dataset, valid_indices, batch_size, num_workers=6, pin_memory=True
    )

    original_filenames = [
        os.path.basename(test_dataset.image_files[idx]) for idx in valid_indices
    ]

    # run evaluation
    results = run_mde_evaluation_optimized(
        models,
        test_loader,
        device,
        output_dir='./mde_results_sweep_080526',
        filter_iterations=1,
        original_filenames=original_filenames,
        ci_n_boot=1000,
        use_gpu_distances=True,
        model_metadata=model_metadata,
        save_sensor_panels=True,
        distance_metric="mean",
        debug_first_batch=True,
    )