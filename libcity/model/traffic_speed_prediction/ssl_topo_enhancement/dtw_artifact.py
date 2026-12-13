"""Validate DTW graphs built from training data."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np


DTW_ARTIFACT_SCHEMA = "ssl_topo_train_only_dtw_v1"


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
    root, _ = os.path.splitext(artifact_path)
    return root + ".manifest.json"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_train_only_dtw_artifact(
    artifact_path,
    *,
    expected_dataset,
    expected_nodes,
    expected_k,
    expected_data_col,
    expected_input_window,
    expected_output_window,
    expected_train_rate,
    expected_backend=None,
    verify_sha256=True,
    verify_source_sha256=False,
):
    """Load and validate a DTW graph without trusting filename conventions."""

    if not artifact_path:
        raise ValueError("dtw_graph_path is required when use_dtw=true")
    artifact_path = os.path.abspath(artifact_path)
    if not os.path.isfile(artifact_path):
        raise FileNotFoundError(artifact_path)
    manifest_path = manifest_path_for(artifact_path)
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(manifest_path)

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    _require(manifest.get("schema") == DTW_ARTIFACT_SCHEMA, "DTW artifact schema mismatch")
    _require(manifest.get("dataset") == expected_dataset, "DTW artifact dataset mismatch")
    _require(int(manifest.get("num_nodes", -1)) == int(expected_nodes), "DTW node count mismatch")
    _require(int(manifest.get("topk_nonself", -1)) == int(expected_k), "DTW K mismatch")
    expected_data_col = (
        [expected_data_col] if isinstance(expected_data_col, str)
        else list(expected_data_col)
    )
    _require(manifest.get("data_col") == expected_data_col, "DTW data_col mismatch")
    _require(
        int(manifest.get("input_window", -1)) == int(expected_input_window),
        "DTW input_window mismatch",
    )
    _require(
        int(manifest.get("output_window", -1)) == int(expected_output_window),
        "DTW output_window mismatch",
    )
    _require(
        abs(float(manifest.get("train_rate", -1.0)) - float(expected_train_rate))
        < 1e-12,
        "DTW train_rate mismatch",
    )
    if expected_backend:
        _require(
            manifest.get("dtw_implementation") == expected_backend,
            "DTW implementation mismatch",
        )
    _require(
        manifest.get("source_scope") == "chronological_training_inputs_only",
        "DTW graph source is not training-input-only",
    )
    _require(manifest.get("validation_used") is False, "DTW manifest admits validation data")
    _require(manifest.get("test_used") is False, "DTW manifest admits test data")
    _require(
        manifest.get("training_targets_beyond_input_boundary_used") is False,
        "DTW manifest admits target/future values",
    )
    _require(
        int(manifest.get("train_input_start_inclusive", -1)) == 0,
        "DTW source must start at chronological index zero",
    )
    total_timesteps = int(manifest.get("total_timesteps", -1))
    total_samples = total_timesteps - int(expected_input_window) - int(
        expected_output_window
    ) + 1
    _require(total_samples > 0, "DTW manifest timeline is too short")
    expected_train_samples = round(total_samples * float(expected_train_rate))
    expected_end = expected_train_samples + int(expected_input_window) - 1
    _require(
        int(manifest.get("total_forecast_samples", -1)) == total_samples,
        "DTW total sample count mismatch",
    )
    _require(
        int(manifest.get("train_samples", -1)) == expected_train_samples,
        "DTW training sample count mismatch",
    )
    _require(
        int(manifest.get("train_input_end_exclusive", -1)) == expected_end,
        "DTW training-input boundary mismatch",
    )
    _require(
        int(manifest.get("train_input_end_exclusive", -1))
        <= total_timesteps,
        "DTW source range exceeds the dataset timeline",
    )
    if verify_sha256:
        _require(
            manifest.get("artifact_sha256") == sha256_file(artifact_path),
            "DTW artifact SHA256 mismatch",
        )
    if verify_source_sha256:
        for path_key, hash_key in (
            ("geo_path", "geo_sha256"),
            ("dyna_path", "dyna_sha256"),
        ):
            source_path = manifest.get(path_key, "")
            _require(
                source_path and os.path.isfile(source_path),
                "DTW source file is unavailable: {}".format(path_key),
            )
            _require(
                manifest.get(hash_key) == sha256_file(source_path),
                "DTW source SHA256 mismatch: {}".format(hash_key),
            )

    with np.load(artifact_path, allow_pickle=False) as values:
        required = {
            "mask", "similarity", "distance", "topk_indices", "geo_ids"
        }
        missing = sorted(required - set(values.files))
        _require(not missing, "DTW artifact arrays missing: {}".format(", ".join(missing)))
        mask = np.asarray(values["mask"], dtype=np.float32)
        similarity = np.asarray(values["similarity"], dtype=np.float32)
        distance = np.asarray(values["distance"], dtype=np.float32)
        topk_indices = np.asarray(values["topk_indices"], dtype=np.int64)
        geo_ids = np.asarray(values["geo_ids"]).astype(str)

    expected_square = (int(expected_nodes), int(expected_nodes))
    _require(
        0 < int(expected_k) < int(expected_nodes),
        "DTW K must be between one and num_nodes-1",
    )
    _require(mask.shape == expected_square, "DTW mask shape mismatch")
    _require(similarity.shape == expected_square, "DTW similarity shape mismatch")
    _require(distance.shape == expected_square, "DTW distance shape mismatch")
    _require(
        topk_indices.shape == (int(expected_nodes), int(expected_k)),
        "DTW Top-K index shape mismatch",
    )
    _require(np.isfinite(similarity).all(), "DTW similarity contains non-finite values")
    _require(np.isfinite(distance).all(), "DTW distance contains non-finite values")
    _require(np.all(similarity >= 0.0), "DTW similarity must be non-negative")
    _require(np.allclose(distance, distance.T), "DTW distance must be symmetric")
    _require(np.allclose(np.diag(distance), 0.0), "DTW distance diagonal must be zero")
    _require(((mask == 0.0) | (mask == 1.0)).all(), "DTW mask must be binary")
    _require((np.diag(mask) == 1.0).all(), "DTW attention mask must contain self fallback")
    _require(
        np.allclose(np.diag(similarity), 1.0),
        "DTW self similarity must equal one",
    )
    _require(
        np.all(similarity[mask == 0.0] == 0.0),
        "DTW similarity outside the admissibility mask must be zero",
    )
    _require(
        geo_ids.shape == (int(expected_nodes),),
        "DTW geo_id order shape mismatch",
    )
    _require(
        len(set(geo_ids.tolist())) == int(expected_nodes),
        "DTW geo_id order contains duplicates",
    )
    _require(
        manifest.get("geo_ids_sha256") == sha256_string_sequence(geo_ids),
        "DTW geo_id order SHA256 mismatch",
    )

    nonself = mask.copy()
    np.fill_diagonal(nonself, 0.0)
    degree = nonself.sum(axis=1)
    _require(
        np.all(degree == int(expected_k)),
        "DTW mask must contain exactly K non-self neighbors per node",
    )
    rows = np.arange(int(expected_nodes))[:, None]
    _require(
        not np.any(topk_indices == rows),
        "DTW Top-K indices must exclude self",
    )
    _require(
        np.all(mask[rows, topk_indices] == 1.0),
        "DTW Top-K indices disagree with the mask",
    )
    ranked_distance = distance.copy()
    np.fill_diagonal(ranked_distance, np.inf)
    expected_topk = np.argsort(ranked_distance, axis=1, kind="stable")[
        :, :int(expected_k)
    ]
    _require(
        np.array_equal(topk_indices, expected_topk),
        "DTW Top-K indices are not the nearest non-self distances",
    )
    return {
        "artifact_path": artifact_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "mask": mask,
        "similarity": similarity,
        "distance": distance,
        "topk_indices": topk_indices,
        "geo_ids": geo_ids,
    }
