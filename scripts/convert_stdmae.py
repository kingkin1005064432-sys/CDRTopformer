"""Rename encoder keys using a source-to-target JSON map without changing tensors."""
import argparse
from _runtime import Path, json, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["PEMS03", "PEMS04", "PEMS07"])
    parser.add_argument("axis", choices=["temporal", "spatial"])
    parser.add_argument("source", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import torch
    from libcity.model.traffic_speed_prediction.STDMAE import STDMAEEncoder

    cfg = settings(args.dataset)
    data = torch.load(args.source, map_location="cpu", weights_only=True)
    state = data.get("model_state_dict", data.get("state_dict", data))
    mapping = json.loads(args.mapping.read_text())
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate target key")
    converted = {new: state[old] for old, new in mapping.items()}
    encoder = STDMAEEncoder(axis=args.axis)
    encoder.load_state_dict(converted, strict=True)
    meta = dict(dataset=cfg["dataset"], axis=args.axis, history_len=cfg["long_history_window"],
                patch_size=encoder.patch_size, embed_dim=encoder.embed_dim,
                seed=cfg["seed"], architecture=encoder.architecture_metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        torch.save(dict(schema="stdmae_pretrain_checkpoint_v2",
                        metadata=meta, model_state_dict=converted), out)


if __name__ == "__main__":
    main()
