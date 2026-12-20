# 第三题 V2 复现指南

[研究报告](../../docs/zhang/iteration_v2.md) · [可独立运行的预测器](solution.py) · [指标表](results/summary.csv) · [接口核验](results/verify.log)

## 离线运行

V2 的提交文件为本目录的 `solution.py`。在学生包的独立副本中以此文件替换原版同名文件，保留原版 `run.py` 和 `train.csv`。V2 只依赖 NumPy 和 pandas，不需要 `state_model.py`、模型权重、网络、队友预测或 Git。研究包中上一级 `q3/solution.py` 是保留对照的旧版。

```powershell
python -m pip install -r requirements.txt
python run.py
```

公开验证预期输出为 `SeasonalNaive 2.4727%`、`solution 1.5766%`。如使用教师文件接口，按原格式准备带 `case_id` 的 `history.csv`、`forecast.csv` 后执行 `python run.py 输入目录 predictions.csv`。完整训练集在文件模式下用于拟合。用公开样本检查该模式只验证接口，不能作为泛化误差。

## 重建研究结果

研究包保留上一轮四张组员预测表和已对齐的预测快照。数据源为教师提供的原始 `Wanxiang_PV_Student.zip`，不随研究包分发。请在研究包的 `coursework/q3` 目录执行下列命令。

```powershell
$zip = 'D:\随机过程\Wanxiang_PV_Student.zip'
python -m pip install -r v2/requirements.txt
python -m v2.study $zip
python -m v2.verify $zip
```

- `study` 读取 `results/fusion/rolling_all.csv.gz` 及 `public_all.csv.gz` 中的基准列，按窗口、站点、样本、时间戳一对一对齐并核对真值和容量。需要从队友预测表重建基准时，在独立研究包内先执行 `python evaluate.py $zip --public --peers results`。来源版本见 `evaluate.py` 的 `PEERS`。不包含两个组员模型的训练工程。
- `verify` 核对原始包和驱动摘要，在临时目录复跑原版、V2 及全量拟合文件接口，检查输入次序、样本隔离、夜间、96 点边界、权重解、误差恒等式和样本量。V2 预测无随机性。分块重采样种子为 20261219。
- 两套实测环境为 Python 3.11.15、NumPy 2.4.4、pandas 3.0.2 和 Python 3.12.13、NumPy 2.5.0、pandas 3.0.3。依赖清单固定第一套。绘图可另装 Matplotlib 与微软雅黑、思源黑体等中文字体，执行 `python -m v2.figures`。图已随包附带。

## 输出索引

| 文件，均在 `results/` | 内容 |
|---|---|
| `summary.csv`、`days.csv`、`points.csv.gz` | 方法分折误差、全量逐日诊断、逐点预测与真值 |
| `lag.csv`、`texture.csv` | 各站滞后相关与协方差分解、同一预报强度区间的温度波动 |
| `scores.csv`、`switch.csv`、`predicted.csv` | 状态概率、切换预警及按预测事件分组的误差 |
| `by_switched.csv`、`by_risk.csv`、`by_site.csv` | 事后实际切换、预报风险区间和场站分组 |
| `correlation.csv`、`weights.csv` | 相关系数与等权误差分解、只用更早窗口拟合的权重 |
| `intervals.csv`、`offsets.csv`、`offset_days.csv` | 配对区间、八天间隔复核及逐日明细 |
| `continuity.png`、`fusion.png`、`cases.png` | 1920 × 1080 汇报图 |
| `verify.log`、`verify_alt.log` | 两套 Python 环境实测日志 |

`Markov` 为 V1，`Pair` 为组内树模型组合，`S1` 为组内 GRU。`V2` 为本次候选。`Static`、`Lag2`、`WeekVote`、`WeekDecay`、`Order2` 保持 V2 的预报证据和功率恢复部分不变，仅改变状态先验。`NoTempDiff`、`NoGhiDiff`、`NoCurve` 分别移除一个天气特征并重新拟合。`Mean`、`FixedDetail`、`RawScore` 分别更改混合分布的点预测、日内细节和似然权重。
