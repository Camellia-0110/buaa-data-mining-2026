# 数据挖掘导论 2026 课程大作业

本项目覆盖四项必做任务和拓展一。要检验的核心问题是，同一种近邻异常评分能否跨图像和表格复用，以及原始距离阈值为何需要重新校准。实验在 CPU 上运行，不下载外部模型，不需要 GPU、API 密钥或联网训练。

## 运行环境

已验证的环境为 macOS arm64、Python 3.13.5。推荐使用 Python 3.11 至 3.13。依赖版本见 `requirements.txt`。在项目根目录运行以下命令，Windows 可将激活命令换为 `.venv\Scripts\activate`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

在已安装这些依赖的环境中可以直接运行，无需重复安装。

## 数据与入口

请使用课程群发布的更新版数据集和教师 LaTeX 模板。仓库不分发原始数据或字库。保留以下文件名，内部 ZIP 无需解压。模板包仅用于读取作图字体。拓展二的数据不参与本项目。

```text
工作目录/
├── DM_2026_Dataset/
│   ├── Cluster.zip
│   ├── Image_Anomaly_Detection.zip
│   ├── thyroid.zip
│   ├── weather.csv
│   └── course-report-template.zip
└── buaa-data-mining-2026/
    ├── run.py
    ├── requirements.txt
    ├── src/
    └── results/
```

从仓库根目录运行下列命令之一。默认目录是项目的同级目录，路径不一致时以 `--data` 指定五个文件所在目录。请将示例路径换为实际路径。

```bash
python run.py
python run.py --data "/path/to/DM_2026_Dataset"
```

首次完整运行通常需要数分钟，扰动聚类与图像检测耗时最长。分阶段实测用时见 `run.log`，具体时间随硬件和数值计算库而异。正常结束时，最后的验证阶段会输出 `PASS`。运行会覆盖同名结果。需要保留历史结果时，请先复制 `results/`。下列命令允许单独复现各阶段，后续阶段依赖前面已经生成的文件。

| 运行命令 | 功能与主要产物 |
|---|---|
| `python run.py --only cluster stress` | 无监督聚类和扰动检验。输出 `cluster_metrics.csv`、`cluster_predictions.csv` 和 `cluster_repeated.csv`（五组扰动），`cluster_stress.csv` 仅含第一组 |
| `python run.py --only vision` | 榛子与拉链的局部距离、热图、监督对照 |
| `python run.py --only weather` | 时间轴核验、模型验证、逐时刻预测和按天重抽样 |
| `python run.py --only thyroid` | 甲状腺单类建模、删列消融和重复向量检查 |
| `python run.py --only robustness` | 三个月的前向验证，30 次正常训练集再划分。输出 `weather_forward.csv` 和 `thyroid_splits.csv` |
| `python run.py --only compare` | 依赖 vision 和 thyroid。比较配对区间、阈值迁移与误报敏感性 |
| `python run.py --only neighbors` | 依赖 vision 和 thyroid。用同一函数检索图像或表格近邻，保存四种邻域大小的分数与 `cross_neighbors.csv` |
| `python run.py --only figures verify` | 要求上述阶段均已完成。绘图后从源标签、热图、逐样本预测和时间戳重算主要指标 |

## 评价规则

- 图像聚类将图像统一为 256 × 256，已知簇数为 6。先固定聚类，再读取标签计算最优匹配准确率、ARI 和 NMI。匹配标签只用于展示。五个随机种子为 2026 至 2030。对每张原图独立抽取旋转角和伽马指数，得到五组扰动。每组重新学习表示，然后用五个聚类种子运行 K-Means。先计算组内均值，再对五个组均值计算均值和样本标准差。
- 异常检测按类别分别拟合。正常训练集的 20% 独立留作阈值校准。图像以 16,384 个正常区域为参考，表格使用全部 1,471 条拟合记录。两者均计算五个欧氏近邻的平均距离。图像聚合前十个局部分数，表格保留单条得分。图像的 SVM 和 Hybrid 额外使用 50 张本类异常训练图，单独报告。
- 任务二另设只修改阈值的对照。在 40 张正常校准图与 50 张训练缺陷图上，按平衡准确率选择阈值，并列时选较大值。候选和效果可从 `*_threshold_train.csv`、`*_threshold_test.csv` 核对。两类各检出 13 张缺陷、误报 2 张。此规则不用于无监督实验或拓展比较。
- 主阈值取正常校准得分升序排列的第 `ceil((n+1)*0.95)` 项，严格大于阈值才报警。评估使用 AUROC、AP、F1、召回率、精确率与误报率。不同阈值的结果只是敏感性分析。甲状腺仅为课程数据实验，重复 30 次拆分只用于分析划分波动。
- 每个气象窗口包含 12 步、21 项指标，预测下一时刻 CO₂ 浓度。修复重复时间戳并恢复十分钟网格，排除无效窗口。训练截止于 2020 年 5 月 1 日零时前，5 月验证，6 月起测试。全量模型只按验证 RMSE 选择。每次预测使用截至当时的真实历史。前向验证固定 Boost 参数，用验证月之前的窗口分别预测 3、4、5 月。
- `src/common.py` 实现共享的近邻、校准和评价函数。默认种子 2026。CPU、操作系统或线性代数库改变时，近似并列点的顺序和神经网络的数值结果可能有小幅差异。

## 结果索引

| 实验 | 核心复核值 | 记录位置 |
|---|---|---|
| 聚类 | 融合 K-Means 的原图 ACC 1.000，受扰动后 0.7495，PCAConv 受扰动后 0.9122 | `cluster_*.csv` |
| 图像 | 近邻前十均值对榛子、拉链的 AUROC 分别为 0.9850、0.9500 | `hazelnut_*`、`zipper_*` |
| 气象 | 测试集 4,309 个窗口。Boost 的 MAE 1.8386、RMSE 3.3222 ppm | `weather_*`、`learning_curve.csv` |
| 甲状腺 | 近邻 AUROC 0.9772，孤立森林 0.9808，稳健近邻 AP 0.8213 | `thyroid_*` |
| 拓展一 | 两类图像交换阈值后分别全报、全漏。统一接口在 k=5 时重现三个对象的主实验分数 | `cross_transfer.csv`、`cross_sensitivity.csv`、`cross_intervals.csv`、`cross_neighbors.csv` |

每个异常检测对象均保留 `*_scores.csv`（含测试标签）、`*_calibration.csv`、`*_metrics.csv` 和 `*_decisions.csv`。图像另有 `*_patches.npz`，其中 `maps` 的第一维与分数表逐行对应。图片 H004 对应 `hazelnut/test/004.png`。论文五幅图由 `src/figures.py` 从结果表和课程材料重建，写入 `results/figures/`。输入文件的 SHA-256 摘要记录在 `results/inputs.json`。

## 核查单个样本

在运行完全部阶段后，可单独执行 `python run.py --only verify`。例如，下面的片段从测试表读取拉链第 40 张图的原始得分，并核对正常校准阈值。输出约为 `3.044 4.103 False`。文件中的真实标签为 1，这是一张漏检图。

```python
import pandas as pd
from math import ceil

scores = pd.read_csv("results/zipper_scores.csv")
normal = pd.read_csv("results/zipper_calibration.csv").KNN.sort_values()
example = scores.loc[scores.id == "zipper/test/040.png"].iloc[0]
tau = normal.iloc[ceil((len(normal) + 1) * 0.95) - 1]
print(round(example.KNN, 3), round(tau, 3), bool(example.KNN > tau))
```

`src/neighbors.py` 的 `score_units` 接收三维数组，三个维度依次为样本、单元和特征。图像使用 1024 × 60，表格使用 1 × 6。该函数按单元总数的 1% 四舍五入且至少取一个单元，计算最高分单元的均值。四个 k 值均重新校准，主实验仍采用 k=5。验证阶段检查两种写法的分数误差和二分类计数。

## 方法依据

两层滤波受 [PCANet](https://doi.org/10.1109/TIP.2015.2475625) 启发，保留连续响应并增加颜色和纹理统计。局部记忆库参考 [Roth 等](https://doi.org/10.1109/CVPR52688.2022.01392)，以本地学习的表示和确定性随机抽样实现。尾部秩校准参考 [Bates 等](https://arxiv.org/abs/2104.08279)。算法细节和其余文献见课程报告。
