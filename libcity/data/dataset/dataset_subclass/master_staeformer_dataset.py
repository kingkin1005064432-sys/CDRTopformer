"""Chronological splits and sample indices."""

from __future__ import annotations

import copy
import os

import numpy as np
from torch.utils.data import DataLoader

from libcity.data.batch import Batch
from libcity.data.list_dataset import ListDataset
from libcity.data.dataset.dataset_subclass.staeformer_dataset import (
    STAEformerDataset,
)
from libcity.utils import ensure_dir


MASTER_DATASET_SCHEMA = "master_staeformer_dataset_v1"


class OfficialTestLocked:
    """Sentinel returned during validation-only runs; no test DataLoader exists."""

    created = False

    def __iter__(self):
        raise PermissionError("official test is locked before FREEZE_MANIFEST")

    def __len__(self):
        raise PermissionError("official test is locked before FREEZE_MANIFEST")


def partition_validation_sample_indices(sample_indices, purge=11):
    """Return chronological 40/30/30 partitions after two purge intervals.

    Ratios apply to usable samples after removing exactly ``2 * purge``
    forecast origins.  Remainders are assigned to the final selection split.
    """

    indices = np.asarray(sample_indices, dtype=np.int64)
    purge = int(purge)
    if indices.ndim != 1:
        raise ValueError("validation sample indices must be one-dimensional")
    if purge < 0:
        raise ValueError("validation purge must be non-negative")
    usable = len(indices) - 2 * purge
    if usable < 3:
        raise ValueError(
            "validation is too short for 40/30/30 with two purge intervals"
        )
    n_ckpt = int(np.floor(usable * 0.40))
    n_fit = int(np.floor(usable * 0.30))
    n_select = usable - n_ckpt - n_fit
    if min(n_ckpt, n_fit, n_select) <= 0:
        raise ValueError("every validation partition must contain a sample")

    cursor = 0
    ckpt = indices[cursor: cursor + n_ckpt]
    cursor += n_ckpt
    purge_1 = indices[cursor: cursor + purge]
    cursor += purge
    fit = indices[cursor: cursor + n_fit]
    cursor += n_fit
    purge_2 = indices[cursor: cursor + purge]
    cursor += purge
    select = indices[cursor:]
    if len(select) != n_select or cursor + n_select != len(indices):
        raise RuntimeError("validation partition accounting failed")
    return {
        "V_ckpt": ckpt,
        "purge_1": purge_1,
        "V_fusion_fit": fit,
        "purge_2": purge_2,
        "V_fusion_select": select,
    }


def _datetime64_ns(values, name):
    result = np.asarray(values, dtype="datetime64[ns]")
    if np.isnat(result).any():
        raise ValueError("{} contains NaT; canonical coordinates require timestamps".format(name))
    return result.astype(np.int64)


def _jsonable_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


class MasterSTAEformerDataset(STAEformerDataset):
    """STAE-compatible data plus canonical sample/time coordinates."""

    def __init__(self, config):
        config["pad_with_last_sample"] = False
        super().__init__(config)
        self.pad_with_last_sample = False
        self.loader_pad_with_last_sample = bool(
            config.get("loader_pad_with_last_sample", False)
        )
        self.validation_purge = int(config.get("validation_purge", 11))
        if self.input_window != 12 or self.output_window != 12:
            raise ValueError("MasterSTAEformerDataset requires 12->12 windows")
        if self.output_dim != 1:
            raise ValueError("MasterSTAEformerDataset requires output_dim=1")

        self.cache_file_name = os.path.join(
            self.cache_file_folder,
            "master_stae_{}_{}.npz".format(MASTER_DATASET_SCHEMA, self.parameters_str),
        )
        self.feature_name = {
            "X": "float",
            "y": "float",
            "sample_index": "int",
            "forecast_origin_timestamp": "int",
            "target_timestamp": "int",
        }
        data_col = self.data_col
        if isinstance(data_col, (list, tuple)):
            self.target_channel = str(data_col[0]) if data_col else "target_0"
        else:
            self.target_channel = str(data_col or "target_0")
        self._master_all_sample_index = None
        self._master_all_origin_ns = None
        self._master_all_target_ns = None
        self._master_all_timeslots_ns = None
        self._master_split_arrays = None
        self.split_metadata = None
        self.scaler_metadata = None
        self._master_data_ready = False

    def _generate_data(self):
        if isinstance(self.data_files, list):
            data_files = self.data_files.copy()
        else:
            data_files = [self.data_files]
        if self.load_external and os.path.exists(self.data_path + self.ext_file + ".ext"):
            ext_data = self._load_ext()
        else:
            ext_data = None

        x_list, y_list = [], []
        origin_list, target_time_list, timeslot_list = [], [], []
        sample_offset = 0
        sample_index_list = []
        for filename in data_files:
            df = self._load_dyna(filename)
            file_timeslots = _datetime64_ns(self.timesolts, "timeslots")
            timeslot_list.append(file_timeslots)
            if self.load_external:
                df = self._add_external_information(df, ext_data)
            x, y = self._generate_input_data(df)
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
                raise RuntimeError("window timestamp coordinates exceed source timeslots")
            x_list.append(x)
            y_list.append(y)
            origin_list.append(file_timeslots[origin_position])
            target_time_list.append(file_timeslots[target_position])
            sample_index_list.append(
                np.arange(sample_offset, sample_offset + count, dtype=np.int64)
            )
            sample_offset += count

        self._master_all_sample_index = np.concatenate(sample_index_list)
        self._master_all_origin_ns = np.concatenate(origin_list)
        self._master_all_target_ns = np.concatenate(target_time_list)
        self._master_all_timeslots_ns = np.concatenate(timeslot_list)
        return np.concatenate(x_list), np.concatenate(y_list)

    def _split_train_val_test(self, x, y):
        if self._master_all_sample_index is None:
            raise RuntimeError("Sample coordinates are missing")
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
            }
        self._master_split_arrays = arrays
        if self.cache_dataset:
            ensure_dir(self.cache_file_folder)
            payload = {"schema": np.array(MASTER_DATASET_SCHEMA)}
            for split, values in arrays.items():
                for name, value in values.items():
                    payload["{}_{}".format(split, name)] = value
            payload["all_timeslots_ns"] = self._master_all_timeslots_ns
            np.savez_compressed(self.cache_file_name, **payload)
        return (
            arrays["train"]["x"], arrays["train"]["y"],
            arrays["validation"]["x"], arrays["validation"]["y"],
            arrays["test"]["x"], arrays["test"]["y"],
        )

    def _load_cache_train_val_test(self):
        cached = np.load(self.cache_file_name, allow_pickle=False)
        schema = str(cached["schema"].item()) if "schema" in cached else ""
        if schema != MASTER_DATASET_SCHEMA:
            raise ValueError("Dataset cache schema mismatch")
        arrays = {}
        for split in ("train", "validation", "test"):
            arrays[split] = {
                name: cached["{}_{}".format(split, name)]
                for name in (
                    "x", "y", "sample_index", "forecast_origin_timestamp",
                    "target_timestamp",
                )
            }
        self._master_split_arrays = arrays
        self._master_all_sample_index = np.concatenate(
            [arrays[name]["sample_index"] for name in ("train", "validation", "test")]
        )
        self._master_all_origin_ns = np.concatenate(
            [arrays[name]["forecast_origin_timestamp"] for name in ("train", "validation", "test")]
        )
        self._master_all_target_ns = np.concatenate(
            [arrays[name]["target_timestamp"] for name in ("train", "validation", "test")]
        )
        self._master_all_timeslots_ns = cached["all_timeslots_ns"]
        return (
            arrays["train"]["x"], arrays["train"]["y"],
            arrays["validation"]["x"], arrays["validation"]["y"],
            arrays["test"]["x"], arrays["test"]["y"],
        )

    def _make_loader(self, data, feature_name, batch_size, num_workers, shuffle):
        if self.loader_pad_with_last_sample and data:
            padding = (batch_size - len(data) % batch_size) % batch_size
            data = list(data) + [copy.deepcopy(data[-1]) for _ in range(padding)]
        dataset = ListDataset(data)

        def collator(items):
            batch = Batch(feature_name)
            for item in items:
                batch.append(copy.deepcopy(item))
            return batch

        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collator,
            shuffle=shuffle,
            drop_last=False,
        )

    def _build_split_metadata(self):
        values = self._master_split_arrays
        val_indices = values["validation"]["sample_index"]
        validation = partition_validation_sample_indices(
            val_indices, purge=self.validation_purge
        )
        metadata = {
            "schema": "master_dataset_split_manifest_v1",
            "dataset": self.dataset,
            "input_window": self.input_window,
            "output_window": self.output_window,
            "pad_with_last_sample": False,
            "train_rate": self.train_rate,
            "eval_rate": self.eval_rate,
            "validation_purge": self.validation_purge,
            "splits": {},
            "validation_partitions": {},
        }
        for split in ("train", "validation", "test"):
            indices = values[split]["sample_index"]
            metadata["splits"][split] = {
                "count": int(len(indices)),
                "sample_indices": indices.astype(np.int64).tolist(),
                "first_forecast_origin_timestamp": int(
                    values[split]["forecast_origin_timestamp"][0]
                ) if len(indices) else None,
                "last_forecast_origin_timestamp": int(
                    values[split]["forecast_origin_timestamp"][-1]
                ) if len(indices) else None,
            }
        for name, indices in validation.items():
            metadata["validation_partitions"][name] = {
                "count": int(len(indices)),
                "sample_indices": indices.astype(np.int64).tolist(),
            }
        return metadata

    def _describe_scaler(self):
        result = {"class": type(self.scaler).__name__}
        for name in ("mean", "std", "min", "max", "eps"):
            if hasattr(self.scaler, name):
                result[name] = _jsonable_scalar(getattr(self.scaler, name))
        return result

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
        validation_only = bool(self.config.get("validation_only", True))
        if self.robustness_test and not validation_only:
            x_test = self._add_noise(x_test)
            self._master_split_arrays["test"]["x"] = x_test

        self.feature_dim = x_train.shape[-1]
        self.ext_dim = self.feature_dim - self.output_dim
        self.scaler = self._get_scalar(
            self.scaler_type,
            x_train[..., :self.output_dim],
            y_train[..., :self.output_dim],
        )
        self.ext_scaler = self._get_scalar(
            self.ext_scaler_type,
            x_train[..., self.output_dim:],
            y_train[..., self.output_dim:],
        )
        scaled_arrays = [x_train, y_train, x_val, y_val]
        if not validation_only:
            scaled_arrays.extend([x_test, y_test])
        for array in scaled_arrays:
            array[..., :self.output_dim] = self.scaler.transform(
                array[..., :self.output_dim]
            )
            if self.normal_external:
                array[..., self.output_dim:] = self.ext_scaler.transform(
                    array[..., self.output_dim:]
                )

        def records(split_name, x_value, y_value):
            meta = self._master_split_arrays[split_name]
            return list(zip(
                x_value,
                y_value,
                meta["sample_index"],
                meta["forecast_origin_timestamp"],
                meta["target_timestamp"],
            ))

        train_data = records("train", x_train, y_train)
        val_data = records("validation", x_val, y_val)
        self.train_dataloader = self._make_loader(
            train_data, self.feature_name, self.batch_size, self.num_workers,
            shuffle=bool(self.config.get("train_shuffle", True)),
        )
        self.eval_dataloader = self._make_loader(
            val_data, self.feature_name, self.batch_size, self.num_workers,
            shuffle=False,
        )
        if validation_only:
            self.test_dataloader = OfficialTestLocked()
        else:
            test_data = records("test", x_test, y_test)
            self.test_dataloader = self._make_loader(
                test_data, self.feature_name, self.batch_size, self.num_workers,
                shuffle=False,
            )
        self.num_batches = len(self.train_dataloader)
        self.split_metadata = self._build_split_metadata()
        self.scaler_metadata = self._describe_scaler()
        self._master_data_ready = True
        return self.train_dataloader, self.eval_dataloader, self.test_dataloader

    def get_data_feature(self):
        feature = super().get_data_feature()
        feature.update({
            "geo_ids": [str(value) for value in self.geo_ids],
            "timeslots": (
                self._master_all_timeslots_ns.copy()
                if self._master_all_timeslots_ns is not None else None
            ),
            "split_metadata": copy.deepcopy(self.split_metadata),
            "scaler_metadata": copy.deepcopy(self.scaler_metadata),
            "target_channel": self.target_channel,
            "dataset_schema": MASTER_DATASET_SCHEMA,
            "pad_with_last_sample": False,
        })
        return feature
