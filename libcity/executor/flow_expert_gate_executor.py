"""Training and evaluation for traffic forecasting."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time

import numpy as np
import torch

from libcity.data.batch import Batch
from libcity.executor.traffic_state_executor import TrafficStateExecutor
from libcity.utils import ensure_dir


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _sha256_array(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _sha256_file(path, block_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class FlowExpertGateExecutor(TrafficStateExecutor):
    """Forecast executor that exports canonical predictions and provenance."""

    required_coordinate_keys = (
        "sample_index",
        "forecast_origin_timestamp",
        "target_timestamp",
    )

    def _build_optimizer(self):
        optimizer = super()._build_optimizer()
        for group in optimizer.param_groups:
            group["params"] = [
                parameter for parameter in group["params"]
                if parameter.requires_grad
            ]
        if not any(group["params"] for group in optimizer.param_groups):
            raise RuntimeError("optimizer has no trainable parameters")
        return optimizer

    def __init__(self, config, model, data_feature):
        super().__init__(config, model, data_feature)
        self._memory_diagnostics_path = os.path.join(
            self.evaluate_res_dir, "memory_diagnostics.jsonl"
        )
        self._memory_training_contract_path = os.path.join(
            self.evaluate_res_dir, "memory_training_contract.json"
        )
        self._initial_memory_projection = None
        if hasattr(self.model, "memory_projection"):
            self._initial_memory_projection = {
                name: parameter.detach().cpu().clone()
                for name, parameter in self.model.memory_projection.named_parameters()
            }
            self._write_optimizer_contract()

    def _write_optimizer_contract(self):
        optimizer_ids = {
            id(parameter)
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        }
        named = dict(self.model.named_parameters())
        projection_names = sorted(
            name for name in named if name.startswith("memory_projection.")
        )
        gate_name = "memory_gate"
        required_optimizer_names = [gate_name] + projection_names
        missing_optimizer = [
            name for name in required_optimizer_names
            if name not in named or id(named[name]) not in optimizer_ids
        ]
        frozen_encoder_names = sorted(
            name for name, parameter in named.items()
            if name.startswith(("temporal_memory.", "spatial_memory."))
            and not parameter.requires_grad
        )
        trainable_encoder_names = sorted(
            name for name, parameter in named.items()
            if name.startswith(("temporal_memory.", "spatial_memory."))
            and parameter.requires_grad
        )
        encoder_optimizer_names = sorted(
            name for name, parameter in named.items()
            if name.startswith(("temporal_memory.", "spatial_memory."))
            and id(parameter) in optimizer_ids
        )
        contract = {
            "schema": "stdmae_optimizer_contract_v1",
            "status": "pass" if not missing_optimizer
            and not trainable_encoder_names
            and not encoder_optimizer_names else "fail",
            "required_optimizer_parameters": required_optimizer_names,
            "missing_optimizer_parameters": missing_optimizer,
            "frozen_encoder_parameter_count": len(frozen_encoder_names),
            "trainable_encoder_parameters": trainable_encoder_names,
            "encoder_parameters_in_optimizer": encoder_optimizer_names,
        }
        path = os.path.join(self.evaluate_res_dir, "optimizer_contract.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(contract, handle, indent=2, sort_keys=True)
        if contract["status"] != "pass":
            raise RuntimeError("STD-MAE optimizer contract failed: {}".format(contract))
        self._logger.info("STD-MAE optimizer contract PASS: %s", path)

    def _memory_diagnostics(self, dataloader, epoch_idx=None, split="validation"):
        if not hasattr(self.model, "predict_memory_component"):
            return None
        max_batches = int(self.config.get("memory_diagnostic_batches", 1))
        if max_batches <= 0:
            raise ValueError("memory_diagnostic_batches must be positive")
        delta_sum = {"both": 0.0, "temporal_only": 0.0, "spatial_only": 0.0}
        value_count = 0
        self.model.eval()
        with torch.no_grad():
            for batch_index, batch in enumerate(dataloader):
                if batch_index >= max_batches:
                    break
                batch.to_tensor(self.device)
                memory_features = self.model.memory_features_from_batch(batch)
                off = self.model.predict_memory_component(
                    batch, "off", memory_features=memory_features
                )
                for component in delta_sum:
                    prediction = self.model.predict_memory_component(
                        batch,
                        component,
                        memory_features=memory_features,
                        record_diagnostics=(component == "both"),
                    )
                    prediction = self._scaler.inverse_transform(
                        prediction[..., :self.output_dim]
                    )
                    off_scaled = self._scaler.inverse_transform(
                        off[..., :self.output_dim]
                    )
                    delta_sum[component] += float(
                        (prediction - off_scaled).abs().sum().cpu()
                    )
                value_count += int(off[..., :self.output_dim].numel())
        if value_count == 0:
            raise RuntimeError("memory diagnostics received no batches")
        values = self.model.get_memory_diagnostics()
        values.update({
            "schema": "stdmae_memory_diagnostics_v1",
            "epoch": epoch_idx,
            "split": split,
            "diagnostic_batches": min(max_batches, batch_index + 1),
            "diagnostic_values": value_count,
            "prediction_delta_mae": delta_sum["both"] / value_count,
            "temporal_only_prediction_delta_mae": (
                delta_sum["temporal_only"] / value_count
            ),
            "spatial_only_prediction_delta_mae": (
                delta_sum["spatial_only"] / value_count
            ),
        })
        return values

    def _valid_epoch(self, eval_dataloader, epoch_idx, loss_func=None):
        mean_loss = super()._valid_epoch(eval_dataloader, epoch_idx, loss_func)
        diagnostics = self._memory_diagnostics(
            eval_dataloader, epoch_idx=epoch_idx, split="validation"
        )
        if diagnostics is not None:
            with open(self._memory_diagnostics_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(diagnostics, sort_keys=True) + "\n")
            for key, value in diagnostics.items():
                if isinstance(value, (int, float)) and key not in {
                    "epoch", "diagnostic_batches", "diagnostic_values"
                }:
                    self._writer.add_scalar("memory/{}".format(key), value, epoch_idx)
            self._logger.info(
                "[Epoch %s] MemoryDiagnostics %s",
                epoch_idx,
                json.dumps(diagnostics, sort_keys=True),
            )
        return mean_loss

    def _write_training_contract(self, dataloader):
        if self._initial_memory_projection is None:
            return None
        squared_delta = []
        for name, parameter in self.model.memory_projection.named_parameters():
            initial = self._initial_memory_projection[name].to(parameter.device)
            squared_delta.append(
                (parameter.detach() - initial).float().pow(2).sum()
            )
        projection_delta = float(torch.stack(squared_delta).sum().sqrt().cpu())
        diagnostics = self._memory_diagnostics(
            dataloader, epoch_idx=None, split="validation_best_checkpoint"
        )
        threshold = float(self.config.get("memory_contract_min_delta", 1e-10))
        checks = {
            "gate_nonzero": diagnostics["memory_gate_abs_mean"] > threshold,
            "projection_updated": projection_delta > threshold,
            "prediction_changed": diagnostics["prediction_delta_mae"] > threshold,
        }
        contract = {
            "schema": "stdmae_memory_training_contract_v1",
            "status": "pass" if all(checks.values()) else "fail",
            "threshold": threshold,
            "checks": checks,
            "memory_projection_parameter_delta_l2": projection_delta,
            "diagnostics": diagnostics,
        }
        with open(self._memory_training_contract_path, "w", encoding="utf-8") as handle:
            json.dump(contract, handle, indent=2, sort_keys=True)
        if contract["status"] != "pass":
            raise RuntimeError("STD-MAE post-training contract failed: {}".format(contract))
        self._logger.info(
            "STD-MAE post-training contract PASS: %s",
            self._memory_training_contract_path,
        )
        return contract

    @staticmethod
    def _strip_padded_tail(batch):
        """Discard padded samples before evaluation."""
        sample_index = np.asarray(batch["sample_index"], dtype=np.int64)
        if sample_index.ndim != 1:
            raise RuntimeError("sample_index must be one-dimensional before tensorization")
        _, first_positions = np.unique(sample_index, return_index=True)
        first_positions = np.sort(first_positions)
        if len(first_positions) == len(sample_index):
            return batch

        duplicate_positions = np.setdiff1d(
            np.arange(len(sample_index)), first_positions, assume_unique=True
        )
        expected_positions = np.arange(
            first_positions[-1] + 1, len(sample_index)
        )
        if not np.array_equal(duplicate_positions, expected_positions):
            raise RuntimeError("only contiguous padded tail duplicates are allowed")
        if not np.all(
            sample_index[duplicate_positions] == sample_index[first_positions[-1]]
        ):
            raise RuntimeError("padded duplicates must repeat the final real sample")

        for key in batch.feature_name:
            reference = np.asarray(batch.data[key][first_positions[-1]])
            for position in duplicate_positions:
                if not np.array_equal(
                    np.asarray(batch.data[key][position]), reference
                ):
                    raise RuntimeError(
                        "padded tail input is not an exact duplicate for {}".format(
                            key
                        )
                    )

        unpadded = Batch(batch.feature_name)
        for position in first_positions:
            unpadded.append(
                tuple(batch.data[key][position] for key in batch.feature_name)
            )
        return unpadded

    def _collect_predictions(self, dataloader):
        values = {
            "prediction": [],
            "truth": [],
            "sample_index": [],
            "forecast_origin_timestamp": [],
            "target_timestamp": [],
        }
        self.model.eval()
        with torch.no_grad():
            for batch in dataloader:
                batch = self._strip_padded_tail(batch)
                batch.to_tensor(self.device)
                for key in self.required_coordinate_keys:
                    if key not in batch.data:
                        raise KeyError("missing canonical coordinate '{}'".format(key))
                output = self.model.predict(batch)
                truth = self._scaler.inverse_transform(
                    batch["y"][..., :self.output_dim]
                )
                prediction = self._scaler.inverse_transform(
                    output[..., :self.output_dim]
                )
                values["prediction"].append(prediction.cpu().numpy())
                values["truth"].append(truth.cpu().numpy())
                for key in self.required_coordinate_keys:
                    values[key].append(batch[key].cpu().numpy())
        for key in values:
            values[key] = np.concatenate(values[key], axis=0)
        if values["prediction"].shape != values["truth"].shape:
            raise RuntimeError("prediction and truth shapes differ")
        expected_shape = (
            int(self.config.get("output_window", 12)),
            int(self.data_feature.get("num_nodes", 0)),
            int(self.config.get("output_dim", 1)),
        )
        if values["prediction"].shape[1:] != expected_shape:
            raise RuntimeError(
                "prediction artifact trailing shape mismatch: expected {}, received {}".format(
                    expected_shape, values["prediction"].shape[1:]
                )
            )
        sample_index = values["sample_index"]
        _, first_positions = np.unique(sample_index, return_index=True)
        first_positions = np.sort(first_positions)
        if len(first_positions) != len(sample_index):
            duplicate_positions = np.setdiff1d(
                np.arange(len(sample_index)), first_positions, assume_unique=True
            )
            expected_positions = np.arange(first_positions[-1] + 1, len(sample_index))
            if not np.array_equal(duplicate_positions, expected_positions):
                raise RuntimeError("only contiguous padded tail duplicates are allowed")
            if not np.all(sample_index[duplicate_positions] == sample_index[first_positions[-1]]):
                raise RuntimeError("padded duplicates must repeat the final real sample")
            for key in values:
                reference = values[key][first_positions[-1]]
                for position in duplicate_positions:
                    if not np.array_equal(values[key][position], reference):
                        raise RuntimeError("padded tail is not an exact duplicate for {}".format(key))
            for key in values:
                values[key] = values[key][first_positions]
        if not np.all(np.diff(values["sample_index"]) >= 1):
            raise RuntimeError("sample_index must be consecutive and chronologically ordered")
        if not np.isfinite(values["prediction"]).all():
            raise RuntimeError("prediction artifact contains non-finite values")
        if not np.isfinite(values["truth"]).all():
            raise RuntimeError("truth artifact contains non-finite values")
        return values

    def _save_artifact(self, values, split):
        path = os.path.join(
            self.evaluate_res_dir,
            "{}_{}_{}_canonical_predictions.npz".format(
                split, self.config["model"], self.config["dataset"]
            ),
        )
        np.savez_compressed(path, **values)
        return path

    def _write_audit_files(self, status, artifact_path=None, eval_csv=None):
        raw_config = (
            self.config.config if hasattr(self.config, "config")
            else {key: self.config[key] for key in self.config}
        )
        config = _jsonable(raw_config)
        config_path = os.path.join(self.evaluate_res_dir, "resolved_config.json")
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True, ensure_ascii=False)
        checkpoint_manifest = {}
        if hasattr(self.model, "get_memory_checkpoint_manifest"):
            checkpoint_manifest = self.model.get_memory_checkpoint_manifest()
            manifest_path = os.path.join(
                self.evaluate_res_dir, "memory_checkpoint_manifest.json"
            )
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(
                    _jsonable(checkpoint_manifest),
                    handle,
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                )
        memory_cache_path = str(self.config.get("memory_cache_path", ""))
        run_state = {
            "schema": "flow_expert_gate_run_state_v2",
            "status": status,
            "model": self.config["model"],
            "dataset": self.config["dataset"],
            "seed": int(self.config.get("seed", 0)),
            "protocol_tag": self.config.get("dataset_protocol_tag", ""),
            "source_package": self.config.get("source_package", ""),
            "config_file": self.config.get("config_path", ""),
            "run_dir": os.path.abspath(os.path.dirname(self.evaluate_res_dir)),
            "eval_csv": os.path.abspath(eval_csv) if eval_csv else "",
            "prediction_artifact": os.path.abspath(artifact_path) if artifact_path else "",
            "memory_checkpoint_manifest": _jsonable(checkpoint_manifest),
            "memory_cache": {
                "path": os.path.abspath(memory_cache_path) if memory_cache_path else "",
                "sha256": _sha256_file(memory_cache_path)
                if memory_cache_path and os.path.isfile(memory_cache_path) else "",
            },
            "memory_diagnostics": os.path.abspath(self._memory_diagnostics_path)
            if os.path.isfile(self._memory_diagnostics_path) else "",
            "memory_training_contract": os.path.abspath(
                self._memory_training_contract_path
            ) if os.path.isfile(self._memory_training_contract_path) else "",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        state_path = os.path.join(self.evaluate_res_dir, "run_state.json")
        with open(state_path, "w", encoding="utf-8") as handle:
            json.dump(run_state, handle, indent=2, sort_keys=True, ensure_ascii=False)
        provenance_path = os.path.join(self.evaluate_res_dir, "provenance.tsv")
        columns = (
            "model", "dataset", "config_file", "run_dir", "eval_csv",
            "source_package", "status", "protocol_tag",
        )
        with open(provenance_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
            writer.writeheader()
            writer.writerow({key: run_state.get(key, "") for key in columns})
        return state_path, provenance_path

    def train(self, train_dataloader, eval_dataloader):
        if os.path.isfile(self._memory_diagnostics_path):
            os.unlink(self._memory_diagnostics_path)
        result = super().train(train_dataloader, eval_dataloader)
        self._write_training_contract(eval_dataloader)
        validation = self._collect_predictions(eval_dataloader)
        self._save_artifact(validation, "validation")
        return result

    def evaluate(self, test_dataloader):
        expected = self.config.get("expected_test_samples")
        values = self._collect_predictions(test_dataloader)
        if expected is not None and len(values["truth"]) != int(expected):
            raise RuntimeError(
                "test count mismatch: expected {}, received {}".format(
                    int(expected), len(values["truth"])
                )
            )
        artifact_path = self._save_artifact(values, "test")
        self.evaluator.clear()
        self.evaluator.collect({
            "y_true": torch.tensor(values["truth"]),
            "y_pred": torch.tensor(values["prediction"]),
        })
        before = set(os.listdir(self.evaluate_res_dir))
        result = self.evaluator.save_result(self.evaluate_res_dir)
        after = set(os.listdir(self.evaluate_res_dir))
        csv_candidates = sorted(
            os.path.join(self.evaluate_res_dir, name)
            for name in (after - before)
            if name.endswith(".csv")
        )
        if len(csv_candidates) != 1:
            raise RuntimeError("evaluation must create exactly one result CSV")
        self._write_audit_files("success", artifact_path, csv_candidates[0])
        hashes = {
            key: _sha256_array(values[key])
            for key in ("truth", "sample_index", "forecast_origin_timestamp", "target_timestamp")
        }
        with open(
            os.path.join(self.evaluate_res_dir, "artifact_hashes.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(hashes, handle, indent=2, sort_keys=True)
        return result


class STDMAEPretrainExecutor(TrafficStateExecutor):
    """MAE pretraining executor; test forecasting metrics are intentionally absent."""

    def evaluate(self, test_dataloader):
        del test_dataloader
        export_path = self.config.get("pretrain_export_path")
        if not export_path:
            raise ValueError("pretrain_export_path is required")
        export_path = os.path.abspath(export_path)
        ensure_dir(os.path.dirname(export_path))
        metadata = {
            "dataset": self.config.get("dataset"),
            "axis": self.config.get("mae_axis"),
            "history_len": int(self.config.get("long_history_window", 2016)),
            "patch_size": int(self.config.get("mae_patch_size", 12)),
            "embed_dim": int(self.config.get("mae_embed_dim", 96)),
            "seed": int(self.config.get("seed", 0)),
            "architecture": self.model.encoder.architecture_metadata,
        }
        torch.save({
            "schema": "stdmae_pretrain_checkpoint_v2",
            "model_state_dict": self.model.state_dict(),
            "metadata": metadata,
            "upstream_reference_commit": self.config.get(
                "upstream_reference_commit", ""
            ),
        }, export_path)
        checkpoint_sha256 = _sha256_file(export_path)
        state = {
            "schema": "stdmae_pretrain_state_v2",
            "status": "success",
            "metadata": metadata,
            "dataset": metadata["dataset"],
            "axis": metadata["axis"],
            "history_len": metadata["history_len"],
            "patch_size": metadata["patch_size"],
            "embed_dim": metadata["embed_dim"],
            "seed": metadata["seed"],
            "checkpoint": export_path,
            "checkpoint_sha256": checkpoint_sha256,
        }
        with open(
            os.path.join(self.evaluate_res_dir, "pretrain_run_state.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
        return state
