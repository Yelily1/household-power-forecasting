# Household Power Forecasting

本项目完成家庭电力消耗多变量时间序列预测任务。目标是使用过去90天的日级多变量特征，直接预测未来90天和365天的`global_active_power`曲线，并比较LSTM、Transformer和自选改进模型WideTransformer在短期与长期预测场景下的表现。

项目从原始分钟级电力数据出发，完成了数据清洗、日级聚合、天气数据融合、日历周期特征构造、滑动窗口建模、模型训练、多轮重复实验、MSE/MAE统计和结果可视化。默认实验保留三个最终模型；代码中也保留了若干探索性序列模型实现，用于记录模型调研与尝试过程。

## 项目亮点

- 将UCI分钟级家庭电力数据聚合为日级时间序列，并处理缺失值和分项计量剩余量。
- 融合Météo-France Hauts-de-Seine 92省份月度天气数据，自动选择距离Sceaux较近且覆盖率足够的气象站。
- 构造星期、月份、年周期正余弦特征，避免时间类别的断点问题。
- 实现LSTM、Transformer和WideTransformer三种最终对比模型，并保留多种探索性结构接口。
- 对90天和365天两个预测长度分别进行5轮重复实验，报告MSE、MAE的均值和标准差。
- 输出预测曲线、训练曲线和汇总指标图，便于观察模型在不同预测跨度下的误差来源。

## 目录结构

```text
.
├── data/
│   └── processed/              # 已生成的日级数据、train/test切分和元信息
├── outputs/
│   ├── figures/                # 预测曲线、训练曲线、结构示意图
│   └── metrics/                # 每轮实验指标、训练历史、均值和标准差
├── scripts/
│   └── run_experiments.py      # 数据准备、训练、评估和绘图入口
├── src/
│   ├── data.py                 # 数据下载、清洗、聚合、特征工程和滑动窗口
│   ├── models.py               # 序列预测模型实现
│   └── train_eval.py           # 训练与测试逻辑
├── requirements.txt
└── README.md
```

## 环境配置

建议使用Python 3.10或以上版本。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 数据说明

电力数据来自UCI Individual household electric power consumption数据集。原始数据为分钟级记录，主要字段包括`global_active_power`、`global_reactive_power`、`voltage`、`global_intensity`和三个分项计量变量。

天气数据来自Météo-France月度基础气候数据。项目使用法国Hauts-de-Seine省份编号92的数据，因为UCI数据采集地点Sceaux位于该区域。程序会根据经纬度距离和月份覆盖率选择合适气象站，并将月度天气变量映射到日级样本。

处理后的文件包括：

- `data/processed/daily_power_weather.csv`：合并电力、天气和日历特征后的日级数据。
- `data/processed/train.csv`：按时间顺序切分得到的训练集。
- `data/processed/test.csv`：按时间顺序切分得到的测试集。
- `data/processed/tes.csv`：测试集兼容副本。
- `data/processed/metadata.json`：数据来源、天气站点和切分信息。

## 运行实验

默认运行最终三种模型，并在90天和365天两个预测长度上各进行5轮实验。

```bash
python scripts/run_experiments.py --runs 5 --epochs 15 --batch-size 64
```

快速检查代码是否能跑通：

```bash
python scripts/run_experiments.py --runs 1 --epochs 2 --fast
```

如果本地没有原始数据，程序会自动下载UCI电力数据和Météo-France天气数据，并重新生成`data/processed/`下的文件。

## 模型设计

### LSTM

LSTM作为传统循环神经网络基线，按时间顺序读取过去90天的多变量特征，并使用最后时刻隐状态输出未来多步预测。它结构稳定、参数量适中，适合观察递归式序列模型在该任务上的基线表现。

### Transformer

Transformer使用自注意力机制建模历史窗口中不同日期之间的关系。相比LSTM，它不需要把历史信息逐步压缩到递归状态中，更适合捕捉跨周、跨月的非局部依赖。

### WideTransformer

WideTransformer是本项目自选改进模型。它保留普通Transformer的输入投影、位置编码、Encoder和预测头结构，但扩大隐藏维度并调整dropout，用于增强365天长期预测中的年度趋势表达能力。

## 实验结果

五轮实验均值和标准差如下。

| 预测长度 | 模型 | MSE均值±std | MAE均值±std | 平均epoch |
| --- | --- | ---: | ---: | ---: |
| 90 | Transformer | 169708.85±3312.85 | 312.35±2.99 | 15.0 |
| 90 | LSTM | 176578.41±4000.74 | 318.13±4.29 | 15.0 |
| 90 | WideTransformer | 177891.21±3851.44 | 319.35±3.69 | 15.0 |
| 365 | WideTransformer | 175902.90±1829.59 | 316.94±1.56 | 15.0 |
| 365 | Transformer | 181314.47±2962.85 | 320.83±2.47 | 15.0 |
| 365 | LSTM | 188274.80±5144.44 | 328.28±5.47 | 15.0 |

结论上，普通Transformer在90天短期预测中表现最好，说明适中的注意力模型已经能够较好捕捉近期窗口中的局部趋势。WideTransformer在365天长期预测中表现最好，说明当预测跨度扩大到一年时，更宽的隐藏表示有助于学习年度趋势和季节变化。

## 输出文件

运行实验后会生成：

- `outputs/metrics/all_runs.csv`：所有随机种子的测试结果。
- `outputs/metrics/summary.csv`：MSE、MAE均值和标准差。
- `outputs/metrics/history_all.csv`：逐epoch验证集MSE/MAE。
- `outputs/figures/prediction_*`：每个模型的预测值与真实值曲线。
- `outputs/figures/training_*`：每个模型的训练曲线。
- `outputs/figures/metrics_summary.png`：汇总指标图。

## 数据来源

- UCI Machine Learning Repository: Individual household electric power consumption
- data.gouv.fr / Météo-France: Données climatologiques de base mensuelles
