#!/usr/bin/env python3
"""Build a DTW graph from training inputs only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd


SCHEMA = "ssl_topo_train_only_dtw_v1"


def sha256_file(path, block_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_string_sequence(values):
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


def manifest_path_for(artifact_path):
    return os.path.splitext(artifact_path)[0] + ".manifest.json"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Resolved experiment JSON")
    parser.add_argument(
        "--raw-data-root",
        required=True,
        help="Directory containing DATASET/ or the dataset files directly",
    )
    parser.add_argument("--output", required=True, help="Output .npz artifact")
    parser.add_argument("--topk", required=True, type=int, help="Non-self neighbors")
    parser.add_argument("--radius", type=int, default=6, help="FastDTW radius")
    parser.add_argument(
        "--dtw-backend",
        choices=("auto", "fastdtw", "numba_banded"),
        default="auto",
        help="Formal runs should select fastdtw explicitly; numba is a local fallback",
    )
    parser.add_argument(
        "--normalization", choices=("zscore", "none"), default="zscore"
    )
    parser.add_argument(
        "--daily-aggregation", choices=("mean", "median"), default="mean"
    )
    return parser.parse_args()


def resolve_dataset_dir(raw_root, dataset, dyna_name):
    candidates = [
        os.path.abspath(os.path.join(raw_root, dataset)),
        os.path.abspath(raw_root),
    ]
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, dyna_name + ".dyna")):
            return candidate
    raise FileNotFoundError(
        "cannot find {}.dyna under {}".format(dyna_name, candidates)
    )


def first_data_file(config):
    value = config.get("data_files", config.get("dyna_file", config["dataset"]))
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(
                "DTW builder currently requires exactly one chronological dyna file"
            )
        value = value[0]
    return str(value)


def first_data_column(config):
    value = config.get("data_col", ["traffic_flow"])
    if isinstance(value, str):
        return value
    if not value:
        raise ValueError("data_col must select at least one traffic feature")
    return str(value[0])


def load_aligned_flow(dataset_dir, geo_name, dyna_name, data_column):
    geo_path = os.path.join(dataset_dir, geo_name + ".geo")
    dyna_path = os.path.join(dataset_dir, dyna_name + ".dyna")
    geo = pd.read_csv(geo_path)
    dyna = pd.read_csv(dyna_path)
    required_geo = {"geo_id"}
    required_dyna = {"time", "entity_id", data_column}
    if not required_geo.issubset(geo.columns):
        raise ValueError("geo file is missing geo_id")
    if not required_dyna.issubset(dyna.columns):
        raise ValueError(
            "dyna file is missing: {}".format(
                sorted(required_dyna - set(dyna.columns))
            )
        )
    geo_ids = [str(value) for value in geo["geo_id"].tolist()]
    if len(set(geo_ids)) != len(geo_ids):
        raise ValueError("geo_id values are not unique")
    selected = dyna[["time", "entity_id", data_column]].copy()
    selected["entity_key"] = selected["entity_id"].map(str)
    if selected.duplicated(["time", "entity_key"]).any():
        raise ValueError("dyna contains duplicate time/entity rows")
    times = list(pd.unique(selected["time"]))
    pivot = selected.pivot(index="time", columns="entity_key", values=data_column)
    missing_nodes = sorted(set(geo_ids) - set(pivot.columns))
    extra_nodes = sorted(set(pivot.columns) - set(geo_ids))
    if missing_nodes or extra_nodes:
        raise ValueError(
            "dyna/geo node mismatch: missing={} extra={}".format(
                missing_nodes[:10], extra_nodes[:10]
            )
        )
    pivot = pivot.reindex(index=times, columns=geo_ids)
    flow = pivot.to_numpy(dtype=np.float64)
    if not np.isfinite(flow).all():
        raise ValueError("aligned traffic matrix contains missing/non-finite values")
    return flow, geo_ids, geo_path, dyna_path


def training_input_boundary(total_timesteps, input_window, output_window, train_rate):
    total_samples = total_timesteps - input_window - output_window + 1
    if total_samples <= 0:
        raise ValueError("timeline is shorter than input+output windows")
    train_samples = round(total_samples * train_rate)
    if train_samples <= 0:
        raise ValueError("chronological training split is empty")
    end_exclusive = train_samples + input_window - 1
    if end_exclusive > total_timesteps:
        raise RuntimeError("training-input source boundary exceeds timeline")
    return total_samples, train_samples, end_exclusive


def daily_profile(source, steps_per_day, aggregation):
    complete_days = source.shape[0] // steps_per_day
    if complete_days < 1:
        raise ValueError("training inputs do not contain one complete day")
    # Use complete days from the beginning only; no future padding is allowed.
    days = source[: complete_days * steps_per_day].reshape(
        complete_days, steps_per_day, source.shape[1]
    )
    if aggregation == "median":
        profile = np.median(days, axis=0)
    else:
        profile = np.mean(days, axis=0)
    return profile.T, complete_days


def normalize_profiles(profiles, mode):
    if mode == "none":
        return profiles
    mean = profiles.mean(axis=1, keepdims=True)
    scale = profiles.std(axis=1, keepdims=True)
    return (profiles - mean) / np.maximum(scale, 1e-6)


def _numba_banded_kernel():
    try:
        from numba import njit
    except ImportError as error:
        raise RuntimeError(
            "numba_banded backend requires numba; use --dtw-backend fastdtw "
            "in the formal environment"
        ) from error

    @njit(cache=True)
    def kernel(first, second, radius):
        length_first = first.shape[0]
        length_second = second.shape[0]
        radius = max(radius, abs(length_first - length_second))
        previous = np.full(length_second + 1, np.inf, dtype=np.float64)
        current = np.full(length_second + 1, np.inf, dtype=np.float64)
        previous[0] = 0.0
        for left in range(1, length_first + 1):
            current[:] = np.inf
            start = max(1, left - radius)
            stop = min(length_second, left + radius)
            for right in range(start, stop + 1):
                cost = abs(first[left - 1] - second[right - 1])
                current[right] = cost + min(
                    previous[right], current[right - 1], previous[right - 1]
                )
            swap = previous
            previous = current
            current = swap
        return previous[length_second]

    return kernel


def dtw_distances(profiles, radius, backend):
    fastdtw = None
    if backend in {"auto", "fastdtw"}:
        try:
            from fastdtw import fastdtw as imported_fastdtw
            fastdtw = imported_fastdtw
        except ImportError:
            if backend == "fastdtw":
                raise RuntimeError(
                    "--dtw-backend fastdtw requires the official fastdtw dependency"
                )
    if fastdtw is not None:
        resolved_backend = "fastdtw"
        distance_function = lambda first, second: fastdtw(
            first, second, radius=int(radius)
        )[0]
    else:
        resolved_backend = "numba_banded"
        kernel = _numba_banded_kernel()
        distance_function = lambda first, second: kernel(
            first, second, int(radius)
        )
    nodes = profiles.shape[0]
    distances = np.zeros((nodes, nodes), dtype=np.float32)
    for left in range(nodes):
        for right in range(left + 1, nodes):
            distance = distance_function(profiles[left], profiles[right])
            distances[left, right] = float(distance)
            distances[right, left] = float(distance)
        if left == 0 or (left + 1) % 10 == 0 or left + 1 == nodes:
            print("DTW rows completed: {}/{}".format(left + 1, nodes), flush=True)
    if not np.isfinite(distances).all():
        raise FloatingPointError("DTW distance matrix contains non-finite values")
    return distances, resolved_backend


def build_relation(distance, topk):
    nodes = distance.shape[0]
    if not 0 < topk < nodes:
        raise ValueError("topk must be between 1 and num_nodes-1")
    ranked = distance.copy()
    np.fill_diagonal(ranked, np.inf)
    topk_indices = np.argsort(ranked, axis=1, kind="stable")[:, :topk]
    rows = np.arange(nodes)[:, None]
    if np.any(topk_indices == rows):
        raise RuntimeError("self leaked into non-self Top-K")
    mask = np.zeros((nodes, nodes), dtype=np.float32)
    mask[rows, topk_indices] = 1.0
    np.fill_diagonal(mask, 1.0)
    selected = distance[rows, topk_indices]
    scale = np.median(selected, axis=1, keepdims=True)
    positive = selected[selected > 0]
    global_scale = float(np.median(positive)) if positive.size else 1.0
    scale = np.where(scale > 1e-12, scale, global_scale)
    similarity = np.zeros_like(distance, dtype=np.float32)
    similarity[rows, topk_indices] = np.exp(
        -selected / np.maximum(scale, 1e-12)
    ).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    return mask, similarity, topk_indices.astype(np.int64), scale.squeeze(1)


def main():
    args = parse_args()
    config_path = os.path.abspath(args.config)
    output_path = os.path.abspath(args.output)
    if not output_path.endswith(".npz"):
        raise ValueError("--output must end in .npz")
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    dataset = str(config["dataset"])
    dyna_name = first_data_file(config)
    geo_name = str(config.get("geo_file", dataset))
    data_column = first_data_column(config)
    dataset_dir = resolve_dataset_dir(
        args.raw_data_root, dataset, dyna_name
    )
    flow, geo_ids, geo_path, dyna_path = load_aligned_flow(
        dataset_dir, geo_name, dyna_name, data_column
    )
    input_window = int(config.get("input_window", 12))
    output_window = int(config.get("output_window", 12))
    train_rate = float(config.get("train_rate", 0.6))
    eval_rate = float(config.get("eval_rate", 0.2))
    total_samples, train_samples, train_end = training_input_boundary(
        flow.shape[0], input_window, output_window, train_rate
    )
    source = flow[:train_end]
    profiles, complete_days = daily_profile(
        source,
        int(config.get("steps_per_day", 288)),
        args.daily_aggregation,
    )
    profiles = normalize_profiles(profiles, args.normalization)

    print("DTW GRAPH SOURCE = TRAIN ONLY", flush=True)
    print(
        "dataset={} nodes={} timeline={} train_samples={} source=[0,{})".format(
            dataset, len(geo_ids), flow.shape[0], train_samples, train_end
        ),
        flush=True,
    )
    distance, resolved_backend = dtw_distances(
        profiles, args.radius, args.dtw_backend
    )
    mask, similarity, topk_indices, row_scale = build_relation(
        distance, args.topk
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path,
        mask=mask,
        similarity=similarity,
        distance=distance,
        topk_indices=topk_indices,
        similarity_row_scale=row_scale.astype(np.float32),
        geo_ids=np.asarray(geo_ids, dtype="U"),
    )
    manifest = {
        "schema": SCHEMA,
        "dataset": dataset,
        "num_nodes": len(geo_ids),
        "data_col": [data_column],
        "source_scope": "chronological_training_inputs_only",
        "validation_used": False,
        "test_used": False,
        "training_targets_beyond_input_boundary_used": False,
        "train_input_start_inclusive": 0,
        "train_input_end_exclusive": train_end,
        "total_timesteps": int(flow.shape[0]),
        "total_forecast_samples": int(total_samples),
        "train_samples": int(train_samples),
        "train_rate": train_rate,
        "eval_rate": eval_rate,
        "input_window": input_window,
        "output_window": output_window,
        "steps_per_day": int(config.get("steps_per_day", 288)),
        "complete_training_input_days_used": int(complete_days),
        "daily_aggregation": args.daily_aggregation,
        "normalization": args.normalization,
        "dtw_implementation": resolved_backend,
        "requested_dtw_backend": args.dtw_backend,
        "dtw_radius": int(args.radius),
        "topk_nonself": int(args.topk),
        "self_fallback": True,
        "config_path": config_path,
        "config_sha256": sha256_file(config_path),
        "geo_path": geo_path,
        "geo_sha256": sha256_file(geo_path),
        "geo_ids_sha256": sha256_string_sequence(geo_ids),
        "dyna_path": dyna_path,
        "dyna_sha256": sha256_file(dyna_path),
        "artifact_path": output_path,
        "artifact_sha256": sha256_file(output_path),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = manifest_path_for(output_path)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, ensure_ascii=False)
    print("artifact={}".format(output_path), flush=True)
    print("manifest={}".format(manifest_path), flush=True)
    print("artifact_sha256={}".format(manifest["artifact_sha256"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
