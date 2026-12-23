# 第 16 组 · 随机过程期末作业

[实验报告（PDF）](第16组_实验报告.pdf) · [LaTeX 源文件](report.tex) · [课堂汇报（PPTX）](第16组_课堂汇报.pptx) · [第三题正式程序](offline/) · [完整提交说明](../../提交说明.md)

小组组织为 [randomproc-final](https://github.com/randomproc-final)，项目为 [Wanxiang Fork](https://github.com/randomproc-final/Wanxiang)。上游复现基准为 `065315c`。

| 成员 | 工作 |
|---|---|
| 包欣阳 | PVOD 滚动工作流复现、三模型逐点预测与时间对齐、历史特征与双尺度树模型 |
| 佟宇璇 | 天气场景与误差案例、MLP 与 GRU 对照、时序模型逐点预测 |
| 章涵越 | 统一评测、融合对照、天气状态与预报曲线模型 V1 至 V4、消融与离线核验 |

## 第一题 · 路线 B 滚动复现

将去重后最后一段规则的 15 分钟序列按时间约 60% / 20% / 20% 切分。训练内滚动调参，验证集按 MAE 选型。测试以 96 点为预测长度和步长，同样本评价。

| 模型 | 验证 MAE | 测试 MAE | 测试 RMSE |
|---|---:|---:|---:|
| SeasonalNaive | 0.50817 | 0.37272 | 0.77582 |
| AutoRidge | 0.49929 | 0.35036 | 0.69726 |

[环境、命令、划分和预测图](../docs/bao/pvod.md)

## 第二题 · 天气变化与模型误差

按相邻两日实测辐照度的绝对差均值分组。训练阈值为 40.3542，实测只用于事后分析。下表沿用第一题功率单位和测试窗口。

| 场景 | 窗口数 | SeasonalNaive MAE | AutoRidge MAE | AutoRandomForest MAE |
|---|---:|---:|---:|---:|
| 相对稳定 | 10 | 0.14651 | 0.18267 | 0.15661 |
| 变化较大 | 22 | 0.47554 | 0.42658 | 0.48897 |

稳定窗口中昨日同刻法 MAE 最低。变化较大的窗口中 AutoRidge MAE 最低。分组结果受单站、样本数和阈值影响。[RMSE、阈值敏感性和误差案例](../docs/tong/scenarios.md)

## 第三题 · 历史天气线索与次日气象曲线

逐折拟合，以 729 个场站日比较算法，按三站等权 nMAE 评分。另用教师脚本在 12 个公开样本上复核。预测仅用同站过去七天与次日预报，每次返回 96 个 MW 值。

| 模型 | 四折滚动 nMAE | 12 月公开 nMAE |
|---|---:|---:|
| SeasonalNaive | 4.7362% | 2.4727% |
| 原版岭回归 | 3.4221% | 1.8383% |
| 双尺度树 Pair | 2.9430% | 1.8197% |
| V3 | 2.5786% | 1.5792% |
| V4 | 2.4261% | 1.2521% |

V4 联合分析温度和辐照预报曲线，并用七天观测判断后续天气是否偏离近期背景。关闭七天偏离修正后，四折 nMAE 为 2.4382%，较 V4 高 0.0120 个百分点。整体改善主要来自次日预报曲线。30 个强弱光直接互跳站日中，一个案例贡献了 94.8% 的净改善，历史演化对互跳的作用仍需更多样本验证。

[树模型对照](../docs/bao/tree.md) · [时序编码对照](../docs/tong/sequence.md) · [融合评测](../docs/zhang/fusion.md) · [V4 设计、消融与案例](../docs/zhang/iteration_v4.md) · [参考文献](../docs/zhang/literature.md)

## 离线运行

请使用本目录下的 V4 程序，保留原版 `run.py`、`solution.py` 与 `v3/` 子目录。将教师学生包里的 `train.csv` 放入 `offline/`。在该目录安装依赖并运行原版驱动。

```bash
python -m pip install -r requirements.txt
python run.py
```

[完整复现指南](../q3/v4/README.md)

## 扩展报告和 7 分钟汇报

- `report.tex` 汇集三题实验、随机过程理论、V1 至 V4 演进、全部 V4 消融和失败诊断。在本目录运行两次 `xelatex report.tex`。正文用小四宋体和 Times New Roman，论文题目用二号黑体，三级标题依次用三号、四号和小四黑体，图表题注用五号。优先使用 SimSun 和 SimHei，macOS 使用宋体-简和黑体-简。黑白图表位于 figures/。
- `第16组_实验报告.pdf` 为编译版。`第16组_课堂汇报.pptx` 含 9 页主讲，三人共讲 410 秒，预留 10 秒换人。另附[逐页讲稿](第16组_逐页讲稿.md)。
- 从仓库根目录运行 `python coursework/analysis/autocorrelation.py /path/to/train.csv coursework/analysis`，可复算训练期自相关图与数值。
