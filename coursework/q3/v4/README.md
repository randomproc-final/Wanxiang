# 第三题 V4 · 七天演化与次日预报曲线

[报告](../../docs/zhang/iteration_v4.md) · [主程序](solution.py) · [消融指标](results/summary.csv) · [30 个直接互跳站日](results/jumps.csv) · [校验记录](results/verify.log)

## 运行离线候选

在教师学生包的独立副本中保留原始 `run.py` 及 `train.csv`。将本目录的 `solution.py` 与 `requirements.txt` 放入副本。另将上一级的 `v3/__init__.py` 和 `v3/solution.py` 放入副本的 `v3` 子目录。离线候选 ZIP 已按此结构整理，补入教师提供的 `train.csv` 即可。V4 依赖 V3 的状态概率、功率换算及异常曲线回退逻辑。

```text
run.py
train.csv
solution.py
requirements.txt
v3/
    __init__.py
    solution.py
```

```powershell
python -m pip install -r requirements.txt
python run.py
```

教师原始公开验证应输出 SeasonalNaive 2.4727%、solution 1.2521%。请保留 CSV 中气象预报的原始精度。全量拟合和文件模式沿用 `python run.py 输入目录 输出.csv`，每次预测只接收当前案例的 672 行历史和 96 行预报。

## 复算研究

在仓库或研究包的 `coursework/q3` 执行。教师学生包单独保管。不要在仓库中放入完整训练数据。

```powershell
$zip = 'D:\随机过程\Wanxiang_PV_Student.zip'
python -m pip install -r v4/requirements.txt
python -m v4.study $zip
python -m v4.stress $zip
python -m v4.verify $zip
```

- `study.py` 使用 `evaluate.py` 的取样接口和 V3 源码，每折从头拟合，直接比对每个样本的 V3 与 V4 输出。`stress.py` 在四个滚动窗口检查时序与预报舍入的影响。`verify.py` 校验教师 ZIP 摘要、冻结代码、分组、推理隔离及文件模式，用 84,096 个逐点记录复算 19 种方案的站日误差。公开样本重复用于文件模式的接口检查，该路径不报告成绩。
- 运行过的两套环境为 Python 3.11.15、NumPy 2.4.4、pandas 3.0.2 以及 Python 3.12.13、NumPy 2.5.0、pandas 3.0.3。预测确定性运行，分块抽样随机种子 20261220。无需网络、GPU 或 SciPy。
- 可选命令 `python -m v4.figures` 生成 1920 × 1080 汇报图，另需 Matplotlib 与中文字体。`python -m v4.export 结果目录` 将宽表拆为各方法单独 CSV，区分 `rolling_`、`winter_` 和无前缀的公开验证。共 57 份，仓库只保留压缩宽表。

## 指标与结果索引

| 文件，均在 `results/` | 用途 |
|---|---|
| `summary.csv`、`days.csv`、`points.csv.gz` | 分组误差、逐日证据和损失、逐点 MW 预测与真值 |
| `curve_diagnostics.csv`、`fitted.csv` | 同步变化检验、变换后的波动、各折拟合样本及状态中心 |
| `jumps.csv`、`conflicts.csv` | 按事后实测判定的 30 个直接互跳与起报时可判定的 57 个极端冲突 |
| `conflict_duration.csv` | 极端冲突中按昨日状态持续天数统计的真实去向与误差，最多观察七天 |
| `alerts.csv`、`by_site.csv`、`by_fold.csv` | 代理类别、互跳预警、站点与分折表现 |
| `intervals.csv` | 7 天和 14 天的配对分块重采样，变化为左模型减右模型，单位百分点 |
| `offsets.csv`、`offset_days.csv` | 八种预测起点下每站 12 个不重叠案例 |
| `stress.csv`、`stress_days.csv` | 线性趋势外推、前六天倒序及全部 720 种排列的平均损失、预报精度压力测试 |
| `*_curve.csv` | 四个案例的派生气象指标及估计包络 |
| `ablation.png`、`cases.png`、`jumps.png` | 消融、正反案例、单日影响图 |
| `verify.log`、`verify_alt.log` | 两套环境的核验结果 |

`previous_pattern` 须按文本读取，避免前导零丢失。由远及近的七位依次代表弱光 0、波动型 1、强光 2。`alpha3`、`alpha4` 表示两版对昨日状态对数比的保留比例。`shock` 是沿相反方向的标准化偏离经有界映射后的值。`variable` 是新曲线分类器的波动型概率。`V4_jump` 为预测次日处于与昨日相反极端类别的概率，昨日为波动型时该值为 0。
