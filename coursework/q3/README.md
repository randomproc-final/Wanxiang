# 第三题 · 次日光伏功率预测

当前自适应候选为 [v3/solution.py](v3/solution.py)。教师公开评测使用原始学生包的 `run.py` 和 `train.csv`，只需将候选文件复制到学生包副本中。父目录内的 `solution.py` 保留用于复现第一轮结果。

| 实验 | 四折滚动 nMAE | 12 月公开 nMAE | 复核材料 |
|---|---:|---:|---|
| 教师原始岭回归 | 3.4221% | 1.8383% | [基准与组员预测对比](FUSION.md) |
| V1 马尔可夫与相似日 | 2.7367% | 1.6331% | [首轮分稿](../docs/zhang/fusion.md) |
| V2 条件回归与混合中位数 | 2.5901% | 1.5766% | [研究与消融](../docs/zhang/iteration_v2.md) · [复现](v2/README.md) |
| V3 预报可信度与历史权重 | 2.5786% | 1.5792% | [研究与消融](../docs/zhang/iteration_v3.md) · [复现](v3/README.md) |

四折共 729 个站日，公开验证另有 12 个站日。V3 在切换日改善，在延续日略差，尚无教师盲测成绩。建议复核时同时检查[极端冲突](v3/results/extreme_conflicts.csv)、[逐折误差](v3/results/summary.csv)和[分块区间](v3/results/intervals.csv)。

在本目录执行以下命令，使用本地学生包路径。

```powershell
$zip = 'D:\随机过程\Wanxiang_PV_Student.zip'
python -m pip install -r v3/requirements.txt
python -m v3.study $zip
python -m v3.verify $zip
```

[文献调研](../docs/zhang/literature.md) · [可信度分组图](v3/results/credibility.png) · [消融图](v3/results/ablation.png) · [典型案例图](v3/results/examples.png)
