# A Study on the Impact of Feature Scale and Feature Weighting in Cluster Analysis

比较 Log1p、Rank、PCA 赋权和 Corr 赋权对 K-Means 与 DBSCAN 的影响。每种处理单独作用于原始特征，统一以 Raw 等权输入为基线。6 个数据集、2 种算法和 5 种输入共得到 **60 组结果**，其中 12 组为基线。

## 复现

在独立的 Python 环境中从项目根目录执行。实测环境为 Python 3.8.5，依赖版本见 [requirements.txt](requirements.txt)。

```bash
python -m pip install -r requirements.txt
python run.py --check
```

完整复现通过时显示 `PASS: 120 runs, 60 conditions.`。省略 `--check` 可只用样本数据计算，不读取历史结果。默认在终端按数据集等权显示均值，不写结果文件。

| 用途 | 命令 |
| --- | --- |
| 复现单个数据集 | `python run.py --dataset Wine --check` |
| 另存逐次记录与汇总 | `python run.py --out outputs/run01` |
| 运行测试 | `python -m unittest discover -s tests` |

导出目录须使用新名称，以免覆盖前一次实验。`runs.csv` 包含每次运行的随机种子或邻域半径，`summary.csv` 每组一行。`outputs/` 不纳入版本管理。

## 项目结构

| 路径 | 作用 |
| --- | --- |
| [run.py](run.py) | 命令行入口、结果核对与导出 |
| [clustering/config.py](clustering/config.py) | 数据集规模、K、种子、初始化次数和邻域参数 |
| [clustering/features.py](clustering/features.py) | 原始输入、两种变换与两种赋权 |
| [clustering/algorithms.py](clustering/algorithms.py) | K-Means 共享初始化与 DBSCAN 半径计算 |
| [clustering/experiment.py](clustering/experiment.py) | 读取样本、聚类、评分和配对汇总 |
| [data/](data/) | 六份固定样本，运行时无需联网 |
| [results/paper.csv](results/paper.csv) | 从原论文实验记录独立提取的基准表 |
| [tests/](tests/) | 实验设置与结果回归测试 |

## 数据

| 数据集 | 样本数 | 特征数 | K | 来源 |
| --- | ---: | ---: | ---: | --- |
| Flame | 240 | 2 | 2 | UEF Flame |
| Iris | 150 | 4 | 3 | UCI Iris，bezdekIris 版本 |
| Seeds | 210 | 7 | 3 | UCI Seeds |
| Wine | 178 | 13 | 3 | UCI Wine |
| WDBC | 569 | 30 | 2 | UCI WDBC，排除样本标识 |
| MNIST | 1,200 | 784 | 10 | MNIST 固定子集 |

每个 NPZ 保存特征 `X`、参考类别 `y`、类别名 `classes` 和从零起算的原始行号 `ids`。前五个数据集使用全部样本。MNIST 按训练集、测试集顺序合并后，以 NumPy 随机种子 66305 无放回抽取 1,200 张，按原始索引排序。所有方法使用相同样本。

## 实验设置与读表

- Log1p 计算 ln(1 + x)。Rank 用列内平均秩除以样本数。PCA 使用第一主成分方向各分量的平方作为权重，保留原始维数。Corr 使用各列绝对 Pearson 相关系数之和的倒数，包含自身。两种赋权都将非常量列的平均权重归一到 1，再将原始特征乘以权重平方根。
- K-Means 的 K 取参考类别数。种子 17、43、89 各生成 6 组初始中心索引，各方法共用。每个种子保留簇内平方和最小的分区，再对三个种子的得分求均值。
- DBSCAN 每组运行一次。MinPts 固定为 5，半径取各自输入空间中包含自身的第 5 邻距中位数。评分将全部噪声点视作一组，簇数排除噪声。WDBC 的 Log1p 结果只有 1 个非噪声簇和 179 个噪声点，仍计入均值。
- 基准表取自第六轮 official 的配对汇总和逐次记录。原方法标识 PC1 和 CorrMass 对应 PCA 和 Corr。`delta_ari` 和 `delta_nmi` 为同数据集、同算法下相对 Raw 的差值。`repeats` 是保留的运行次数，`min_clusters` 是最少非噪声簇数，`noise` 是噪声点数。核对时分数的绝对容差为 1e-9。
- 方法和 DBSCAN 参数经过前期筛选，结论限于这些样本与设置。
