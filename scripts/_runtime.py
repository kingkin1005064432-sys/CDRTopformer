"""Command line interface for the seven forecasting datasets."""
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "configs"
DATASETS = sorted(p.stem for p in CONFIG.glob("*.json") if p.stem != "common")


def settings(name):
    cfg = {}
    cfg.update(json.loads((CONFIG / (name + ".json")).read_text()))
    cfg.pop("pretrain", None)
    return cfg


def required(cfg):
    data = Path("raw_data") / cfg["dataset"]
    yield data / "config.json"
    yield data / (cfg["geo_file"] + ".geo")
    grid = cfg["grid_history_protocol"]
    if not grid:
        yield data / (cfg["rel_file"] + ".rel")
    for stem in cfg["data_files"]:
        yield data / (stem + (".grid" if grid else ".dyna"))
    if cfg.get("ext_file") and cfg.get("ext_col"):
        yield data / (cfg["ext_file"] + ".ext")
    graph = Path(cfg["cdr_dtw_graph_path"])
    yield graph
    yield graph.with_suffix(".manifest.json")
    for key in ("tmae_checkpoint", "smae_checkpoint"):
        yield Path(cfg[key])


def main(action):
    parser = argparse.ArgumentParser(description=__doc__)
    if action == "train":
        parser.add_argument("--check", action="store_true")
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    args.action = "check" if getattr(args, "check", False) else action
    if (args.action == "evaluate") != bool(args.checkpoint):
        parser.error("Use --checkpoint only with evaluate, where it is required.")
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    os.chdir(ROOT)
    cfg = settings(args.dataset)
    missing = [str(p) for p in required(cfg) if not p.is_file()]
    if missing:
        raise SystemExit("Missing files:\n" + "\n".join(missing))
    if args.action == "check":
        print("All required files are present.")
        return
    if checkpoint and not checkpoint.is_file():
        parser.error("Checkpoint does not exist.")

    import torch
    from libcity.utils import get_logger, set_random_seed
    from libcity.data.dataset.dataset_subclass.long_history_staeformer_dataset import LongHistorySTAEformerDataset
    from libcity.data.dataset.dataset_subclass.grid_long_history_staeformer_dataset import GridLongHistorySTAEformerDataset
    from model.cdrtopformer import CDRTopformer
    from model.executor import ForecastExecutor

    if not torch.cuda.is_available():
        raise SystemExit("Select a CUDA device before training or evaluation.")
    run_id = args.dataset + "_" + uuid4().hex[:12]
    cfg.update(exp_id=run_id, exp_name=run_id, gpu=True, device=torch.device("cuda"))
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    get_logger(cfg)
    set_random_seed(cfg["prediction_seed"])
    dataset_type = GridLongHistorySTAEformerDataset if cfg["grid_history_protocol"] else LongHistorySTAEformerDataset
    dataset = dataset_type(cfg)
    train, valid, test = dataset.get_data()
    if len(test.dataset) != cfg["expected_test_samples"]:
        raise ValueError("Test split size differs from the dataset configuration.")
    features = dataset.get_data_feature()
    model = CDRTopformer(cfg, features)
    executor = ForecastExecutor(cfg, model, features)
    try:
        if checkpoint:
            executor.load_model(str(checkpoint))
        else:
            executor.train(train, valid)
            output = Path(executor.cache_dir) / "forecast.m"
            executor.save_model(str(output))
            print("Checkpoint:", output)
        executor.evaluate(test)
        print("Results:", executor.evaluate_res_dir)
    finally:
        executor._writer.close()


