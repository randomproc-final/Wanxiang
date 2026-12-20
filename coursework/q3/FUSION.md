# 第三题｜状态模型、融合与评测复现说明

[实验分稿](../docs/zhang/fusion.md) · [文献与设计依据](../docs/zhang/literature.md) · [选型记录](results/fusion/selection.json) · [实测日志](results/fusion/verify.log)

## 1. 交付范围

| 用途 | 文件 | 依赖 |
|---|---|---|
| 教师离线预测 | `solution.py`、`state_model.py` 与教师原始 `run.py` 同目录 | NumPy、pandas |
| 本地统一评测 | `evaluate.py`、`ensemble.py`、`state_model.py` 及四张组员预测表 | 同上 |
| 误差解释与间隔检查 | `diagnostics.py`、`spacing_check.py` | 同上 |
| 一致性测试 | `verify_fusion.py`，原始学生包 ZIP | 同上 |
| 生成图表 | `fusion_figures.py` | 另需 Matplotlib 及中文字体 |

默认选用 `Markov` 单模型，`solution.py` 导入 `state_model.py` 的两个接口。预测不需要组员预测表、Git、训练好的权重、网络或外部服务。`ensemble.py` 保留融合对照，进入课堂报告的主结果通过 `evaluate.py` 重建。完整试点压缩包包含两位组员交付的四张预测表，未附学生包原始数据。

## 2. 最快复核

在 `coursework/q3` 目录执行，按实际位置设置学生包路径。基准环境为 Windows、Python 3.11.15、NumPy 2.4.4、pandas 3.0.2。另一套 Python 3.12.13、NumPy 2.5.0、pandas 3.0.3 环境也通过了接口核验。预测器无随机训练，配对重采样种子为 42。以下 `python` 指所选环境的解释器。

```powershell
$zip = 'D:\随机过程\Wanxiang_PV_Student.zip'
python -m pip install -r requirements-fusion.txt
python verify_fusion.py $zip
```

核验在临时目录中提取已校验的学生包，先运行原版，再加载候选代码。原始压缩包和驱动保持不变。核验依赖已附的公开结果和选型摘要。预期输出如下。

```text
Original driver and solution:
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.8383%
Original driver and selected solution:
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.6331%
```

若只运行教学驱动，在学生包的**独立副本**中保留原始 `run.py` 和 `train.csv`，将本目录的 `solution.py` 与 `state_model.py` 同时放入该副本，在该目录执行 `python run.py`。提交给教师时保留原始 `run.py`。编程接口仅接收传入的数据，所有盲测样本使用同一算法。

## 3. 从头复算

```powershell
python evaluate.py $zip --public
python diagnostics.py $zip
python spacing_check.py $zip
python verify_fusion.py $zip
```

- `evaluate.py` 同时接受学生包 ZIP 或解压后的 `train.csv`。省略 `--public` 时只跑开发集。试验新配置时建议指定 `--out scratch`，避免覆盖正式结果。测试目录含公开对照时，后续三个命令也支持 `--out scratch`。
- `diagnostics.py` 在预测全部完成后才根据实测天气生成事后分组。`spacing_check.py` 保持同一训练截止日，改变八天区间的起点。`verify_fusion.py` 接收原始 ZIP，按本次锁定版本核验源码摘要及输出。若有意修改候选模型，应另立试验记录，原有核验会识别版本变化。
- 组员模型以交付的预测表为输入，保留其独立训练记录。未在本模块重新训练两位组员的网络或树模型。若需复现其训练，分别参考 [树模型说明](https://github.com/randomproc-final/Wanxiang/blob/ecebf5fa9eb66d123248e927f309d256ffb48a11/coursework/q3/TREE.md) 与 [时序模型说明](https://github.com/randomproc-final/Wanxiang/blob/2c12694713edda880be87a2c20e9fc7a64b4e1e0/coursework/q3/SEQUENCE.md)。
- 组员输入优先读取本目录 `results/tree/rolling_Pair.csv`、`results/tree/Pair.csv`、`results/sequence/rolling_S1.csv` 和 `results/sequence/S1.csv`。若本地文件缺失，评测脚本从本机 Git 中的两个固定提交读取，不切换分支，不联网。完整试点包已包含四张表。自行指定其他预测目录时用 `--peers` 指向包含 `tree/` 和 `sequence/` 的父目录。
- 连接键为 `fold, site, case_id, time`。滚动折号保留前导零。程序拒绝缺失键、重复键、真值错配和非有限预测。公开 1,152 行及滚动 69,984 行分别检验。

重绘配图可使用装有 Matplotlib 3.11.0、微软雅黑或思源黑体的环境，运行 `python fusion_figures.py`。绘图脚本以锁定结果为准，若更换模型须同步更新图中文字。PNG 均为 1920 × 1080。

## 4. 指标表读取

| 文件 | 内容与解读 |
|---|---|
| [summary.csv](results/fusion/summary.csv) | `rolling` 为四折，`dev` 为前三折，`forward` 为后三折，`public` 为 12 个固定样本。只在同一范围内比较。 |
| [days.csv](results/fusion/days.csv) | 每个场站日的 nMAE、起报时状态概率和强度指标。第一折没有历史折可用于估权，学习权重列留空。 |
| [weights.csv](results/fusion/weights.csv) | TS 表示 Pair 与 S1，MT 表示 Markov 与 Pair，MS 表示 Markov 与 S1。权重均指右侧模型占比。 |
| [paired.csv](results/fusion/paired.csv) | 配对差等于方法减对照，单位为百分点。负值表示方法误差较低。 |
| [transitions.csv](results/fusion/transitions.csv) | 按站按折估计的转移概率。状态编号 0、1、2 分别为弱光、波动、强光。 |
| [by_event.csv](results/fusion/by_event.csv)、[by_shift.csv](results/fusion/by_shift.csv) | 按事后状态是否切换，以及事前预报变化幅度分层。 |
| [offsets.csv](results/fusion/offsets.csv) | 8 种采样起点的敏感性，每种为 3 站 × 12 个样本。 |
| `rolling_all.csv.gz`、`public_all.csv.gz` | 各方法逐点预测，单位 MW。`rolling_Markov.csv` 和 `Markov.csv` 可直接交接给组员。 |

## 5. 汇报材料取舍

章涵越负责的 150 秒建议分为三段。前 45 秒通过[转移矩阵](results/fusion/transitions.png)说明状态持续性和预报更新。中间 55 秒结合[四折对照](results/fusion/folds.png)区分原版基线增益、状态消融增益和额外融合收益。最后 50 秒用[C 站连续两天](results/fusion/case.png)解释状态切换的失败风险，并说明公开复核与盲测的差别。
