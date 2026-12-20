# 第三题 · 次日光伏功率预测

本轮候选为 [V4 七天演化与次日曲线](v4/solution.py)。在教师学生包的独立副本中保留原始 `run.py` 和 `train.csv`，复制 `v4/solution.py` 至副本根目录，并把 `v3/__init__.py` 和 `v3/solution.py` 放入副本的 `v3` 子目录。详见[离线目录结构](v4/README.md)。本目录的 `solution.py` 保留用于复现第一轮结果。

| 实验 | 四折滚动 nMAE | 12 月公开 nMAE | 复核材料 |
|---|---:|---:|---|
| 教师原始岭回归 | 3.4221% | 1.8383% | [基准与组员预测对比](FUSION.md) |
| V1 马尔可夫与相似日 | 2.7367% | 1.6331% | [首轮分稿](../docs/zhang/fusion.md) |
| V2 条件回归与混合中位数 | 2.5901% | 1.5766% | [研究与消融](../docs/zhang/iteration_v2.md) · [复现](v2/README.md) |
| V3 预报可信度与历史权重 | 2.5786% | 1.5792% | [研究与消融](../docs/zhang/iteration_v3.md) · [复现](v3/README.md) |
| V4 七天演化与次日预报曲线 | 2.4261% | 1.2521% | [研究与消融](../docs/zhang/iteration_v4.md) · [复现](v4/README.md) |

四折共 729 个站日，公开验证另有 12 个站日。V4 的整体改善主要来自次日辐照与温度曲线。30 个强弱光互跳日的平均误差从 2.1082% 降至 1.7840%，其中 94.8% 的净改善来自同一案例。尚无教师盲测成绩。建议同时检查[逐例影响](v4/results/jumps.csv)、[预警误报](v4/results/alerts.csv)、[分块区间](v4/results/intervals.csv)和[预报精度敏感性](v4/results/stress.csv)。

在本目录执行以下命令，使用本地学生包路径。

```powershell
$zip = 'D:\随机过程\Wanxiang_PV_Student.zip'
python -m pip install -r v4/requirements.txt
python -m v4.study $zip
python -m v4.stress $zip
python -m v4.verify $zip
```

[文献调研](../docs/zhang/literature.md) · [强弱光互跳图](v4/results/jumps.png) · [消融图](v4/results/ablation.png) · [典型案例图](v4/results/cases.png)
