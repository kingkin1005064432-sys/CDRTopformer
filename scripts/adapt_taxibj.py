"""Wrap a trusted legacy TaxiBJ spatial checkpoint."""
import argparse
import hashlib
from pathlib import Path
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("target", type=Path)
args = parser.parse_args()
SOURCE, TARGET = args.source, args.target
if TARGET.exists():
    raise FileExistsError(TARGET)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    source_sha = sha256(SOURCE)
    payload = torch.load(SOURCE, map_location="cpu")
    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise TypeError("expected legacy (model_state_dict, optimizer_state) payload")
    state, optimizer_state = payload
    if not isinstance(state, dict) or not state:
        raise TypeError("legacy model state is not a non-empty mapping")
    if not any(str(k).startswith("encoder.") for k in state):
        raise ValueError("legacy spatial state has no encoder.* keys")
    architecture = {
        "name": "STDMAEEncoder",
        "patch_size": 12,
        "in_channel": 1,
        "embed_dim": 96,
        "num_heads": 4,
        "mlp_ratio": 4,
        "dropout": 0.1,
        "mask_ratio": 0.25,
        "encoder_depth": 4,
        "decoder_depth": 1,
    }
    wrapped = {
        "schema": "stdmae_pretrain_checkpoint_v2",
        "model_state_dict": state,
        "metadata": {
            "dataset": "TAXIBJ",
            "axis": "spatial",
            "history_len": 144,
            "history_hours": 72,
            "patch_size": 12,
            "embed_dim": 96,
            "seed": 0,
            "architecture": architecture,
            "source_format": "legacy_tuple_model_optimizer",
            "source_checkpoint": SOURCE.name,
            "source_sha256": source_sha,
            "conversion": "metadata_wrapper_only; model_state_dict preserved; optimizer_state discarded",
        },
        "upstream_reference_commit": "legacy_grid",
    }
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    torch.save(wrapped, TARGET)
    loaded = torch.load(TARGET, map_location="cpu")
    assert loaded["schema"] == "stdmae_pretrain_checkpoint_v2"
    assert loaded["metadata"]["history_len"] == 144
    assert len(loaded["model_state_dict"]) == len(state)
    print({
        "source": SOURCE.name,
        "source_sha256": source_sha,
        "target": str(TARGET),
        "target_sha256": sha256(TARGET),
        "tensor_count": len(state),
        "status": "ADAPTED_METADATA_ONLY",
    })


if __name__ == "__main__":
    main()
