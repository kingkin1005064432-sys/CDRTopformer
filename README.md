# CDRTopformer

English | [简体中文](README_zh-CN.md)

We use the latest 12 time steps to query 72 hours of traffic history with DSQM. ST-CDRformer then combines temporal, spatial and lagged information to predict the next 12 steps.

## Setup

We used Python 3.10 and PyTorch 2.0.1 with CUDA 11.8. Run all commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Data and pretrained encoders

The [configs](configs/) cover PEMS03, PEMS04, PEMS07, PEMS08, NYCTaxi, NYCBike and TaxiBJ. Download the [LibCity data](https://github.com/LibCity/Bigscity-LibCity-Datasets) and use the folder name given by the `dataset` field. For example, PEMS08 goes in `raw_data/PEMSD8/`.

We used [STD-MAE](https://github.com/Jimmy-7664/STD-MAE) checkpoints for PEMS03, PEMS04 and PEMS07 and pretrained both encoders for the other four datasets. This repository does not include the weights, the STD-MAE key map, the PEMS08 pretraining configuration or the DTW graphs for the three grid datasets.

## Run on PEMS08

Build the DTW graph from the training data.

```bash
python -m pip install fastdtw
python scripts/build_dtw.py --config configs/PEMS08.json --raw-data-root raw_data \
    --output assets/pemsd8/PEMSD8_train_only_fastdtw_k16.npz \
    --topk 16 --radius 6 --dtw-backend fastdtw
```

Place `temporal.pt` and `spatial.pt` in `assets/PEMS08/`. Check the input files, train the model and use the checkpoint path printed after training for evaluation.

```bash
python scripts/train.py PEMS08 --check
python scripts/train.py PEMS08
python scripts/test.py PEMS08 --checkpoint path/to/forecast.m
```

## Citation and license

We will add the citation after publication. Our code is released under the [MIT license](LICENSE). See [NOTICE.md](NOTICE.md) for LibCity and other third-party code.
