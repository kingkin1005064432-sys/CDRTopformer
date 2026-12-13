# CDRTopformer

[English](README.md) | 简体中文

CDRTopformer 用最近 12 个时间步的交通状态，通过 DSQM 从过去 72 小时的历史数据中检索相关片段。随后，ST-CDRformer 综合时间、空间和时滞三类信息，预测未来 12 个时间步的交通流量。

## 环境配置

实验使用 Python 3.10、PyTorch 2.0.1 和 CUDA 11.8。以下命令均在仓库根目录执行。

```bash
python -m pip install -r requirements.txt
```

## 数据与预训练编码器

[configs](configs/) 提供 PEMS03、PEMS04、PEMS07、PEMS08、NYCTaxi、NYCBike 和 TaxiBJ 七个数据集的配置。按 [LibCity 数据集说明](https://github.com/LibCity/Bigscity-LibCity-Datasets) 获取数据，文件夹名称以配置中的 `dataset` 字段为准。例如，PEMS08 的数据放在 `raw_data/PEMSD8/`。

PEMS03、PEMS04 和 PEMS07 使用 [STD-MAE](https://github.com/Jimmy-7664/STD-MAE) 官方预训练权重。其余四个数据集的时间和空间编码器由我们分别预训练。当前仓库未包含编码器权重、STD-MAE 参数名映射表、PEMS08 预训练配置及三个城市网格数据集的 DTW 图。

## 以 PEMS08 为例

先用训练集数据构建 DTW 图。

```bash
python -m pip install fastdtw
python scripts/build_dtw.py --config configs/PEMS08.json --raw-data-root raw_data \
    --output assets/pemsd8/PEMSD8_train_only_fastdtw_k16.npz \
    --topk 16 --radius 6 --dtw-backend fastdtw
```

将 `temporal.pt` 和 `spatial.pt` 放在 `assets/PEMS08/`，检查输入文件后开始训练。测试时，将最后一条命令中的 `path/to/forecast.m` 替换为训练结束时输出的模型路径。

```bash
python scripts/train.py PEMS08 --check
python scripts/train.py PEMS08
python scripts/test.py PEMS08 --checkpoint path/to/forecast.m
```

## 引用与许可

论文发表后将补充引用信息。原创代码采用 [MIT 许可证](LICENSE)。LibCity 及其他第三方代码的许可说明见 [NOTICE.md](NOTICE.md)。
