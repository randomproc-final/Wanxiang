# 第三题 V3 · 天气冲突下的历史权重调整

[报告与论文依据](../../docs/zhang/iteration_v3.md) · [离线预测器](solution.py) · [实验结果](results/summary.csv) · [两套环境核验](results/verify.log)

## 运行候选

将教师学生包解压到独立目录，保留 `train.csv` 和 `run.py`，复制本目录的 `solution.py`、`requirements.txt` 到该目录。该预测器只需 NumPy 和 pandas，推理时不需要其他研究代码、预测表或网络。

```powershell
python -m pip install -r requirements.txt
python run.py
```

预期公开验证结果为 SeasonalNaive 2.4727%、V3 1.5792%。教师提供带 `case_id` 的两个输入表后，文件模式执行 `python run.py 输入目录 输出.csv`。文件模式用全年公开数据拟合。测试脚本用公开样本检查这一接口，分数不属于盲测结果。

## 复算实验

进入本仓库或研究包的 `coursework/q3` 目录，在 Python 3.11 环境执行以下命令。`verify` 校验教师原始 ZIP 摘要和驱动，须使用未经重新打包的 ZIP。`study` 也可直接传入教师 `train.csv`。请勿将原始数据放入 Git。

```powershell
$zip = 'D:\随机过程\Wanxiang_PV_Student.zip'
python -m pip install -r v3/requirements.txt
python -m v3.study $zip
python -m v3.verify $zip
```

- 预测器已在 Python 3.11.15、NumPy 2.4.4、pandas 3.0.2 与 Python 3.12.13、NumPy 2.5.0、pandas 3.0.3 验证。预测无随机性。配对重采样固定种子 20261219。
- `study.py` 复用 `evaluate.py` 的窗口、数据加载和样本接口，导入 `v2/solution.py` 逐点确认 V2 对照。核心实验无需其他组员分支，训练期后不更新模型。`selection.json` 保存首次复核前选定的 V3 源码摘要和参数。
- `python -m v3.figures` 可重新绘制三张图，另需 Matplotlib 和中文字体，例如微软雅黑或思源黑体。已附 PNG。
- `python -m v3.export 目标目录` 可从逐点表拆分出 15 个方案的公开和滚动 CSV，列名为 `fold, site, case_id, time, truth_mw, prediction_mw`。默认仓库保留一份宽表，避免重复存储。
- 同级 `q3/solution.py` 是历史 V1，`q3/v2/solution.py` 是 V2。当前自适应候选为 `q3/v3/solution.py`。

## 结果文件

所有结果位于 `results/`。站日按全天 96 点计算，整体 nMAE 在三站等权。`public` 单独报告，不与四折合并。

| 内容 | 文件 |
|---|---|
| 逐点输出、逐日变量、分组结果 | `points.csv.gz`、`days.csv`、`summary.csv` |
| 按冲突时首选置信度、相似日支持和可信度分组 | `by_confidence.csv`、`by_support.csv`、`credibility.csv` |
| 站点、窗口、预警表现 | `by_site.csv`、`by_fold.csv`、`switch.csv` |
| 强弱光直接互跳、极端冲突、影响最大的 12 天 | `jumps.csv`、`extreme_conflicts.csv`、`influential.csv` |
| 日期分块区间、每次剔除一个日期、模拟八天间隔 | `intervals.csv`、`leave_one_out.csv`、`offsets.csv`、`offset_days.csv` |
| 幻灯片用图和接口实测日志 | `credibility.png`、`ablation.png`、`examples.png`、`verify.log`、`verify_alt.log` |

`V2`、`Static`、`Fixed90` 分别把历史权重固定为 1、0、0.9。`Conflict`、`Trust` 仅用冲突或条件支持。`SelfConfidence` 只用预报模型内部置信度核验。`NoPriorCheck` 用长期频率核验。`BinaryConflict` 把冲突简化为 0 或 1。`NoShrink` 取消频率平滑。`Narrow` 和 `Wide` 检查带宽敏感性。`V3` 是固定候选。`SwitchCost` 将 V3 的切换类相对权重乘二。`Hedge` 和 `Guard` 只混合功率，因此没有独立状态评分，后者为事后压力测试。
