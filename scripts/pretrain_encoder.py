"""Pretrain one memory encoder from a dataset configuration."""
import argparse
from _runtime import ROOT, CONFIG, Path, os, json, uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["PEMS08", "NYCTaxi", "NYCBike", "TaxiBJ"])
    parser.add_argument("axis", choices=["temporal", "spatial"])
    parser.add_argument("--config", type=Path, help="Pretraining overrides, required for PEMS08")
    args = parser.parse_args()
    cfg = json.loads((CONFIG / (args.dataset + ".json")).read_text())
    options = cfg.pop("pretrain", None)
    if args.config:
        options = json.loads(args.config.read_text())
    if not options:
        parser.error("Provide the pretraining configuration with --config")
    os.chdir(ROOT)
    target = Path(cfg["tmae_checkpoint" if args.axis == "temporal" else "smae_checkpoint"])
    if target.exists():
        raise FileExistsError(target)

    import torch
    from libcity.model.traffic_speed_prediction.STDMAE import STDMAEPretrain
    from libcity.executor.flow_expert_gate_executor import STDMAEPretrainExecutor
    from libcity.data.dataset.dataset_subclass.grid_long_history_staeformer_dataset import GridLongHistorySTAEformerDataset
    from libcity.data.dataset.dataset_subclass.long_history_staeformer_dataset import LongHistorySTAEformerDataset
    from libcity.utils import get_logger, set_random_seed

    cfg.update(options)
    tag = uuid4().hex[:12]
    cfg.update(exp_id=tag, exp_name=tag, device=torch.device("cuda"), gpu=True,
               model="STDMAEPretrain", mae_axis=args.axis, train_loss="none",
               pretrain_export_path=str(target))
    get_logger(cfg)
    set_random_seed(cfg["seed"])
    loader = GridLongHistorySTAEformerDataset if cfg["grid_history_protocol"] else LongHistorySTAEformerDataset
    dataset = loader(cfg)
    train, valid, test = dataset.get_data()
    features = dataset.get_data_feature()
    executor = STDMAEPretrainExecutor(cfg, STDMAEPretrain(cfg, features), features)
    try:
        executor.train(train, valid)
        executor.evaluate(test)
    finally:
        executor._writer.close()


if __name__ == "__main__":
    main()
