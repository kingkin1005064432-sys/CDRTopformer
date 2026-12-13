"""Build history windows on demand."""

from __future__ import annotations

import copy
import hashlib
import json
import os

import numpy as np
from torch.utils.data import DataLoader, Dataset

from libcity.data.batch import Batch
from libcity.data.dataset.dataset_subclass.master_staeformer_dataset import (
    MasterSTAEformerDataset,
    OfficialTestLocked,
    _datetime64_ns,
)
from libcity.utils import ensure_dir


LONG_HISTORY_SCHEMA = "long_history_staeformer_dataset_v1"


def _sha256_file(path, block_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(value):
    """Hash an array together with dtype/shape, matching the cache writer."""
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


class _LazyLongHistoryDataset(Dataset):
    def __init__(
        self,
        x,
        y,
        sample_index,
        origin_timestamp,
        target_timestamp,
        source_file,
        origin_position,
        source_values,
        long_window,
        scaler,
        emit_origin_position=False,
        emit_valid_patch_mask=False,
    ):
        self.x = x
        self.y = y
        self.sample_index = sample_index
        self.origin_timestamp = origin_timestamp
        self.target_timestamp = target_timestamp
        self.source_file = source_file
        self.origin_position = origin_position
        self.source_values = source_values
        self.long_window = int(long_window)
        self.scaler = scaler
        self.emit_origin_position = bool(emit_origin_position)
        self.emit_valid_patch_mask = bool(emit_valid_patch_mask)
        if self.emit_valid_patch_mask and self.long_window % 12:
            raise ValueError("valid patch mask requires 12-step aligned history")
        if not (
            len(x) == len(y) == len(sample_index) == len(source_file)
            == len(origin_position)
        ):
            raise ValueError("long-history split arrays are not aligned")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        file_id = int(self.source_file[index])
        end = int(self.origin_position[index]) + 1
        start = end - self.long_window
        source = self.source_values[file_id]
        if start < 0:
            long_history = np.zeros(
                (self.long_window, source.shape[1], 1), dtype=np.float32
            )
        else:
            long_history = source[start:end].copy()
            if long_history.shape[0] != self.long_window:
                raise RuntimeError("causal long-history slice has an invalid length")
            long_history = self.scaler.transform(long_history).astype(
                np.float32, copy=False
            )
        item = (
            self.x[index],
            self.y[index],
            long_history,
            self.sample_index[index],
            self.origin_timestamp[index],
            self.target_timestamp[index],
        )
        if self.emit_origin_position:
            item += (self.origin_position[index],)
        if self.emit_valid_patch_mask:
            # Grid samples with fewer than L observations have an all-zero
            # X_long.  Only the final patch can be repaired from short X.
            valid = np.zeros(self.long_window // 12, dtype=np.int64)
            if start >= 0:
                valid[:] = 1
            elif end >= 12:
                valid[-1] = 1
            item += (valid,)
        return item


class _TailPaddedDataset(Dataset):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.padding = (int(batch_size) - len(dataset) % int(batch_size)) % int(batch_size)

    def __len__(self):
        return len(self.dataset) + self.padding

    def __getitem__(self, index):
        if index < len(self.dataset):
            return self.dataset[index]
        return self.dataset[len(self.dataset) - 1]


class _LazyMemoryDataset(Dataset):
    def __init__(
        self, x, y, sample_index, origin_timestamp, target_timestamp, memory
    ):
        self.x = x
        self.y = y
        self.sample_index = sample_index
        self.origin_timestamp = origin_timestamp
        self.target_timestamp = target_timestamp
        self.memory = memory

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        sample_index = int(self.sample_index[index])
        return (
            self.x[index],
            self.y[index],
            np.asarray(self.memory[sample_index], dtype=np.float32),
            self.sample_index[index],
            self.origin_timestamp[index],
            self.target_timestamp[index],
        )


class LongHistorySTAEformerDataset(MasterSTAEformerDataset):
    """Load observations up to each forecast origin."""

    def __init__(self, config):
        self.long_history_window = int(config.get("long_history_window", 2016))
        self.official_stdmae_pretrain_protocol = bool(
            config.get("official_stdmae_pretrain_protocol", False)
        )
        self.grid_history_protocol = bool(
            config.get("grid_history_protocol", False)
        )
        self.history_protocol = str(config.get("history_protocol", ""))
        self.require_full_long_history = bool(
            config.get("require_full_long_history", False)
        )
        self.memory_cache_path = str(config.get("memory_cache_path", ""))
        self.emit_origin_position = bool(config.get("emit_origin_position", False))
        self.emit_valid_patch_mask = bool(config.get("emit_valid_patch_mask", False))
        if self.emit_origin_position and self.memory_cache_path:
            raise ValueError("origin metadata requires X_long, not X_memory")
        if self.emit_valid_patch_mask and self.memory_cache_path:
            raise ValueError("valid patch mask requires X_long, not X_memory")
        if self.grid_history_protocol:
            # Separate caches by history length.
            allowed_grid_protocols = {
                "grid_stdmae_2day_v1",
                "grid_stdmae_3day_v1",
            }
            if self.history_protocol not in allowed_grid_protocols:
                raise ValueError(
                    "grid long-history data requires an explicit "
                    "history_protocol, received {!r}".format(
                        self.history_protocol
                    )
                )
            if self.long_history_window <= 0:
                raise ValueError("grid long_history_window must be positive")
        elif self.official_stdmae_pretrain_protocol:
            if self.long_history_window not in (864, 2016):
                raise ValueError(
                    "official STD-MAE pretraining history must be 864 or 2016 steps"
                )
        elif self.long_history_window == 864:
            allowed_864_protocols = {
                "official_stdmae_864_reuse",
                "self_trained_stdmae_864_reuse",
                "stdmae_864_frozen_context_v1",
                "final_stdmae_72h_pretrain_v1",
            }
            if self.history_protocol not in allowed_864_protocols:
                raise ValueError(
                    "864-step Context/pretraining requires an explicit "
                    "history_protocol, received {!r}".format(
                        self.history_protocol
                    )
                )
        elif self.long_history_window != 2016:
            raise ValueError(
                "STD-MAE history must be 2016, or 864 with "
                "an explicit frozen-context history_protocol"
            )
        if self.long_history_window % 12:
            raise ValueError("long_history_window must be divisible by patch size 12")
        super().__init__(config)
        if self.num_nodes <= 0:
            raise ValueError("long-history dataset requires a positive node count")
        self.cache_file_name = os.path.join(
            self.cache_file_folder,
            "long_history_{}_{}.npz".format(
                LONG_HISTORY_SCHEMA, self.parameters_str
            ),
        )
        memory_key = "X_memory" if self.memory_cache_path else "X_long"
        self.feature_name = {
            "X": "float",
            "y": "float",
            memory_key: "float",
            "sample_index": "int",
            "forecast_origin_timestamp": "int",
            "target_timestamp": "int",
        }
        if self.emit_origin_position:
            self.feature_name["origin_position"] = "int"
        if self.emit_valid_patch_mask:
            self.feature_name["valid_patch_mask"] = "int"
        self._long_source_values = None
        self._master_all_source_file = None
        self._master_all_origin_position = None
        self._memory_features = None
        self._memory_cache_manifest = None

    def _load_memory_cache(self):
        """Load single-anchor or multi-anchor memory arrays."""
        loaded = np.load(self.memory_cache_path, mmap_mode="r", allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            required = ("train", "valid", "test")
            missing = [name for name in required if name not in loaded.files]
            if missing:
                loaded.close()
                raise ValueError(
                    "multi-anchor NPZ missing splits: {}".format(missing)
                )
            split_lengths = {
                "train": len(self._master_split_arrays["train"]["x"]),
                "valid": len(self._master_split_arrays["validation"]["x"]),
                "test": len(self._master_split_arrays["test"]["x"]),
            }
            arrays = []
            for name in required:
                array = loaded[name]
                if len(array) != split_lengths[name]:
                    loaded.close()
                    raise ValueError(
                        "{} memory split length mismatch: expected {}, received {}"
                        .format(name, split_lengths[name], len(array))
                    )
                arrays.append(array)
            memory = np.concatenate(arrays, axis=0)
            loaded.close()
            return memory
        return loaded

    def _memory_metadata_path(self):
        candidates = [self.memory_cache_path + ".json"]
        stem, suffix = os.path.splitext(self.memory_cache_path)
        if suffix in {".npy", ".npz"}:
            candidates.insert(0, stem + ".manifest.json")
        candidates.insert(0, self.memory_cache_path + ".manifest.json")
        for path in candidates:
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(
            "memory cache metadata not found; checked {}".format(candidates)
        )

    def _generate_data(self):
        data_files = self.data_files.copy() if isinstance(self.data_files, list) else [self.data_files]
        if self.load_external and os.path.exists(self.data_path + self.ext_file + ".ext"):
            external = self._load_ext()
        else:
            external = None
        x_values, y_values = [], []
        origin_values, target_values, timeslot_values = [], [], []
        sample_values, source_file_values, origin_position_values = [], [], []
        sources = []
        sample_offset = 0
        for file_id, filename in enumerate(data_files):
            frame = self._load_dyna(filename)
            file_timeslots = _datetime64_ns(self.timesolts, "timeslots")
            timeslot_values.append(file_timeslots)
            if self.load_external or (
                self.grid_history_protocol
                and (self.add_time_in_day or self.add_day_in_week)
            ):
                # Calendar features do not require external data.
                frame = self._add_external_information(frame, external)
            # Keep the raw dtype until after StandardScaler so short and long
            # histories follow the exact same arithmetic before float32 batching.
            sources.append(frame[..., :1].copy())
            x, y = self._generate_input_data(frame)
            count = x.shape[0]
            origin_position = np.arange(
                self.input_window - 1,
                self.input_window - 1 + count,
                dtype=np.int64,
            )
            target_position = origin_position[:, None] + np.arange(
                1, self.output_window + 1, dtype=np.int64
            )[None, :]
            if target_position.max(initial=-1) >= len(file_timeslots):
                raise RuntimeError("target timestamp exceeds source file")
            x_values.append(x)
            y_values.append(y)
            origin_values.append(file_timeslots[origin_position])
            target_values.append(file_timeslots[target_position])
            sample_values.append(np.arange(sample_offset, sample_offset + count, dtype=np.int64))
            source_file_values.append(np.full(count, file_id, dtype=np.int64))
            origin_position_values.append(origin_position)
            sample_offset += count
        self._long_source_values = sources
        self._master_all_sample_index = np.concatenate(sample_values)
        self._master_all_origin_ns = np.concatenate(origin_values)
        self._master_all_target_ns = np.concatenate(target_values)
        self._master_all_timeslots_ns = np.concatenate(timeslot_values)
        self._master_all_source_file = np.concatenate(source_file_values)
        self._master_all_origin_position = np.concatenate(origin_position_values)
        return np.concatenate(x_values), np.concatenate(y_values)

    def _split_train_val_test(self, x, y):
        num_samples = x.shape[0]
        num_test = round(num_samples * (1 - self.train_rate - self.eval_rate))
        num_train = round(num_samples * self.train_rate)
        num_val = num_samples - num_test - num_train
        bounds = {
            "train": (0, num_train),
            "validation": (num_train, num_train + num_val),
            "test": (num_train + num_val, num_samples),
        }
        arrays = {}
        for split, (start, stop) in bounds.items():
            arrays[split] = {
                "x": x[start:stop],
                "y": y[start:stop],
                "sample_index": self._master_all_sample_index[start:stop],
                "forecast_origin_timestamp": self._master_all_origin_ns[start:stop],
                "target_timestamp": self._master_all_target_ns[start:stop],
                "source_file": self._master_all_source_file[start:stop],
                "origin_position": self._master_all_origin_position[start:stop],
            }
        self._master_split_arrays = arrays
        if self.cache_dataset:
            ensure_dir(self.cache_file_folder)
            payload = {
                "schema": np.array(LONG_HISTORY_SCHEMA),
                "long_history_window": np.array(self.long_history_window),
                "source_count": np.array(len(self._long_source_values)),
                "all_timeslots_ns": self._master_all_timeslots_ns,
            }
            for split, values in arrays.items():
                for name, value in values.items():
                    payload["{}_{}".format(split, name)] = value
            for index, source in enumerate(self._long_source_values):
                payload["long_source_{}".format(index)] = source
            np.savez_compressed(self.cache_file_name, **payload)
        return (
            arrays["train"]["x"], arrays["train"]["y"],
            arrays["validation"]["x"], arrays["validation"]["y"],
            arrays["test"]["x"], arrays["test"]["y"],
        )

    def _load_cache_train_val_test(self):
        cached = np.load(self.cache_file_name, allow_pickle=False)
        if str(cached["schema"].item()) != LONG_HISTORY_SCHEMA:
            raise ValueError("long-history dataset cache schema mismatch")
        if int(cached["long_history_window"].item()) != self.long_history_window:
            raise ValueError("long-history cache window mismatch")
        fields = (
            "x", "y", "sample_index", "forecast_origin_timestamp",
            "target_timestamp", "source_file", "origin_position",
        )
        arrays = {
            split: {name: cached["{}_{}".format(split, name)] for name in fields}
            for split in ("train", "validation", "test")
        }
        self._master_split_arrays = arrays
        self._master_all_sample_index = np.concatenate([
            arrays[name]["sample_index"] for name in ("train", "validation", "test")
        ])
        self._master_all_origin_ns = np.concatenate([
            arrays[name]["forecast_origin_timestamp"]
            for name in ("train", "validation", "test")
        ])
        self._master_all_target_ns = np.concatenate([
            arrays[name]["target_timestamp"] for name in ("train", "validation", "test")
        ])
        self._master_all_source_file = np.concatenate([
            arrays[name]["source_file"] for name in ("train", "validation", "test")
        ])
        self._master_all_origin_position = np.concatenate([
            arrays[name]["origin_position"] for name in ("train", "validation", "test")
        ])
        self._master_all_timeslots_ns = cached["all_timeslots_ns"]
        source_count = int(cached["source_count"].item())
        self._long_source_values = [
            cached["long_source_{}".format(index)] for index in range(source_count)
        ]
        return (
            arrays["train"]["x"], arrays["train"]["y"],
            arrays["validation"]["x"], arrays["validation"]["y"],
            arrays["test"]["x"], arrays["test"]["y"],
        )

    def _make_long_loader(self, split, x, y, shuffle):
        meta = self._master_split_arrays[split]
        if self.require_full_long_history:
            keep = meta["origin_position"] + 1 >= self.long_history_window
            x = x[keep]
            y = y[keep]
            meta = {key: value[keep] for key, value in meta.items()}
            if not len(x):
                raise RuntimeError("full-long-history filter removed every sample")
        if self._memory_features is None:
            dataset = _LazyLongHistoryDataset(
                x=x,
                y=y,
                sample_index=meta["sample_index"],
                origin_timestamp=meta["forecast_origin_timestamp"],
                target_timestamp=meta["target_timestamp"],
                source_file=meta["source_file"],
                origin_position=meta["origin_position"],
                source_values=self._long_source_values,
                long_window=self.long_history_window,
                scaler=self.scaler,
                emit_origin_position=self.emit_origin_position,
                emit_valid_patch_mask=self.emit_valid_patch_mask,
            )
        else:
            dataset = _LazyMemoryDataset(
                x=x,
                y=y,
                sample_index=meta["sample_index"],
                origin_timestamp=meta["forecast_origin_timestamp"],
                target_timestamp=meta["target_timestamp"],
                memory=self._memory_features,
            )
        if self.loader_pad_with_last_sample:
            dataset = _TailPaddedDataset(dataset, self.batch_size)

        def collator(items):
            batch = Batch(self.feature_name)
            for item in items:
                batch.append(copy.deepcopy(item))
            return batch

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=collator,
            shuffle=shuffle,
            drop_last=False,
        )

    def _get_scalar(self, scaler_type, x_train, y_train):
        if (
            self.official_stdmae_pretrain_protocol
            and scaler_type == "standard"
            and x_train.shape[-1] == self.output_dim
        ):
            if len(self._long_source_values) != 1:
                raise RuntimeError(
                    "official STD-MAE scaler currently requires one source file"
                )
            train_stop = int(
                self._master_split_arrays["train"]["origin_position"][-1]
            ) + 1
            source = self._long_source_values[0][
                :train_stop, ..., :self.output_dim
            ]
            from libcity.utils.normalization import StandardScaler
            return StandardScaler(mean=source.mean(), std=source.std())
        return super()._get_scalar(scaler_type, x_train, y_train)

    def get_data(self):
        if self._master_data_ready:
            return self.train_dataloader, self.eval_dataloader, self.test_dataloader
        if self.data is None:
            self.data = {}
            if self.cache_dataset and os.path.exists(self.cache_file_name):
                split = self._load_cache_train_val_test()
            else:
                split = self._generate_train_val_test()
        else:
            split = (
                self._master_split_arrays["train"]["x"],
                self._master_split_arrays["train"]["y"],
                self._master_split_arrays["validation"]["x"],
                self._master_split_arrays["validation"]["y"],
                self._master_split_arrays["test"]["x"],
                self._master_split_arrays["test"]["y"],
            )
        x_train, y_train, x_val, y_val, x_test, y_test = split
        validation_only = bool(self.config.get("validation_only", False))
        if self.robustness_test:
            raise ValueError("robustness noise is outside the long-context expert protocol")
        self.feature_dim = x_train.shape[-1]
        self.ext_dim = self.feature_dim - self.output_dim
        self.scaler = self._get_scalar(
            self.scaler_type, x_train[..., :self.output_dim], y_train[..., :self.output_dim]
        )
        self.ext_scaler = self._get_scalar(
            self.ext_scaler_type, x_train[..., self.output_dim:], y_train[..., self.output_dim:]
        )
        if self.memory_cache_path:
            if not os.path.isfile(self.memory_cache_path):
                raise FileNotFoundError(self.memory_cache_path)
            self._memory_features = self._load_memory_cache()
            memory_width = 2 * int(self.config.get("mae_embed_dim", 96))
            sample_count = len(self._master_all_sample_index)
            configured_anchors = self.config.get("memory_anchors", None)
            if isinstance(configured_anchors, int):
                configured_anchors = [configured_anchors]
            if configured_anchors is None:
                allowed_shapes = [(sample_count, self.num_nodes, memory_width)]
            else:
                configured_anchors = [int(value) for value in configured_anchors]
                allowed_shapes = [(
                    sample_count, self.num_nodes, len(configured_anchors), memory_width
                )]
                if len(configured_anchors) == 1:
                    allowed_shapes.append((sample_count, self.num_nodes, memory_width))
            if tuple(self._memory_features.shape) not in allowed_shapes:
                raise ValueError(
                    "memory cache shape mismatch: expected one of {}, received {}".format(
                        allowed_shapes, self._memory_features.shape
                    )
                )
            if self._memory_features.dtype not in (np.float16, np.float32):
                raise ValueError("memory cache dtype must be float16 or float32")
            metadata_path = self._memory_metadata_path()
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            self._memory_cache_manifest = metadata
            require_v2 = bool(self.config.get(
                "require_memory_checkpoint_metadata",
                self.config.get("formal_run", False),
            ))
            if metadata.get("schema") not in {
                "stdmae_memory_cache_v1", "stdmae_memory_cache_v2",
                "dac_memory_anchor_cache_v1",
            }:
                raise ValueError("memory cache metadata schema mismatch")
            if require_v2 and metadata.get("schema") not in {
                "stdmae_memory_cache_v2", "dac_memory_anchor_cache_v1",
            }:
                raise ValueError("Unsupported memory cache schema")
            if metadata.get("dataset") != self.dataset:
                raise ValueError("memory cache metadata dataset mismatch")
            expected_metadata = {
                "history_len": self.long_history_window,
                "patch_size": int(self.config.get("mae_patch_size", 12)),
                "embed_dim": int(self.config.get("mae_embed_dim", 96)),
                "component_layout": ["temporal", "spatial"],
                "long_history_policy": (
                    "causal_end_at_forecast_origin_zero_if_insufficient"
                ),
            }
            if metadata.get("schema") in {
                "stdmae_memory_cache_v2", "dac_memory_anchor_cache_v1",
            }:
                for key, expected_value in expected_metadata.items():
                    if metadata.get(key) != expected_value:
                        raise ValueError(
                            "memory cache metadata {} mismatch".format(key)
                        )
            expected_shape = list(self._memory_features.shape)
            expected_dtype = str(self._memory_features.dtype)
            if metadata.get("shape") != expected_shape or metadata.get("dtype") != expected_dtype:
                raise ValueError("memory cache metadata shape/dtype mismatch")
            if metadata.get("schema") == "dac_memory_anchor_cache_v1":
                if configured_anchors is None:
                    raise ValueError("DAC anchor cache requires memory_anchors in config")
                resolved = [
                    value + self.long_history_window // 12 if value < 0 else value
                    for value in configured_anchors
                ]
                if metadata.get("anchors") != configured_anchors:
                    raise ValueError("memory cache anchor specification mismatch")
                if metadata.get("resolved_anchors") != resolved:
                    raise ValueError("memory cache resolved anchors mismatch")
                coordinate_hashes = {
                    "sample_index_sha256": _sha256_array(
                        self._master_all_sample_index
                    ),
                    "forecast_origin_timestamp_sha256": _sha256_array(
                        self._master_all_origin_ns
                    ),
                    "target_timestamp_sha256": _sha256_array(
                        self._master_all_target_ns
                    ),
                }
                for key, expected_hash in coordinate_hashes.items():
                    if metadata.get(key) != expected_hash:
                        raise ValueError(
                            "memory cache canonical coordinate {} mismatch"
                            .format(key)
                        )
            elif metadata.get("schema") in {
                "stdmae_memory_cache_v1", "stdmae_memory_cache_v2",
            }:
                # Single-anchor caches use raw int64 sample indices.
                legacy_sample_hash = hashlib.sha256(
                    np.ascontiguousarray(
                        self._master_all_sample_index, dtype=np.int64
                    ).tobytes()
                ).hexdigest()
                recorded = metadata.get("sample_indices_sha256")
                if not recorded and bool(self.config.get("formal_run", False)):
                    raise ValueError(
                        "formal legacy memory cache lacks sample-index provenance"
                    )
                if recorded and recorded != legacy_sample_hash:
                    raise ValueError(
                        "legacy memory cache canonical sample_index mismatch"
                    )
            component = str(self.config.get("memory_component", "both"))
            checkpoint_pairs = []
            if component in {"both", "temporal_only"}:
                checkpoint_pairs.append(
                    ("tmae_sha256", self.config.get("tmae_checkpoint"))
                )
            if component in {"both", "spatial_only"}:
                checkpoint_pairs.append(
                    ("smae_sha256", self.config.get("smae_checkpoint"))
                )
            for hash_key, checkpoint_path in checkpoint_pairs:
                if not checkpoint_path or not os.path.isfile(checkpoint_path):
                    raise FileNotFoundError(checkpoint_path or hash_key)
                if metadata.get(hash_key) != _sha256_file(checkpoint_path):
                    raise ValueError("memory cache was built from a different {}".format(hash_key))
            if bool(self.config.get("verify_memory_sha256", False)):
                if metadata.get("memory_sha256") != _sha256_file(self.memory_cache_path):
                    raise ValueError("memory cache content hash mismatch")
        scaled = [x_train, y_train, x_val, y_val]
        if not validation_only:
            scaled.extend([x_test, y_test])
        for values in scaled:
            values[..., :self.output_dim] = self.scaler.transform(
                values[..., :self.output_dim]
            )
            if self.normal_external:
                values[..., self.output_dim:] = self.ext_scaler.transform(
                    values[..., self.output_dim:]
                )
        self.train_dataloader = self._make_long_loader(
            "train", x_train, y_train, bool(self.config.get("train_shuffle", True))
        )
        self.eval_dataloader = self._make_long_loader(
            "validation", x_val, y_val, False
        )
        if validation_only:
            self.test_dataloader = OfficialTestLocked()
        else:
            self.test_dataloader = self._make_long_loader("test", x_test, y_test, False)
        self.num_batches = len(self.train_dataloader)
        self.split_metadata = self._build_split_metadata()
        self.scaler_metadata = self._describe_scaler()
        self._master_data_ready = True
        return self.train_dataloader, self.eval_dataloader, self.test_dataloader

    def get_data_feature(self):
        feature = super().get_data_feature()
        feature.update({
            "long_history_window": self.long_history_window,
            "long_history_schema": LONG_HISTORY_SCHEMA,
            "long_history_policy": "causal_end_at_forecast_origin_zero_if_insufficient",
            "require_full_long_history": self.require_full_long_history,
            "memory_cache_path": self.memory_cache_path,
            "memory_cache_manifest": self._memory_cache_manifest,
            "grid_history_protocol": self.grid_history_protocol,
            "history_protocol": self.history_protocol,
        })
        return feature
