# 第二题｜辐照度变化与预测误差

沿用包欣阳路线 B 三模型预测。此目录仅做事后评测，无需重新训练。输入为 `coursework/q1/aligned.csv` 和 `coursework/q1/train_weather.csv`，来自组内 `bao/pvod` 的 `272321e173928fcfefe94f7976d5dd1819a3e5bb`。原始数据与预测步骤见该分支的 `coursework/q1/README.md`、`coursework/docs/bao/pvod.md`。

## 运行

在仓库根目录执行。可沿用第一题环境，本次实测为 Windows、Python 3.13.9、NumPy 2.3.5、pandas 2.3.3、Matplotlib 3.10.6。绘图需安装微软雅黑、思源黑体、苹方、冬青黑体、黑体或 Noto Sans CJK SC 之一。分析无随机过程，不需要额外种子。

已有第一题文件时运行

```bash
python coursework/q2/scenario_analysis.py
```

若当前分支尚未合入第一题，但本地已包含上述提交，可从 Git 对象直接读取，保留当前工作区

```bash
python coursework/q2/scenario_analysis.py --q1-ref 272321e
```

默认覆盖本目录下的四张数据表和两幅图。可加 `--out <目录>` 单独输出。脚本检查 32 个连续窗口、每窗 96 个步号、时间间隔、缺失或非有限值，并对可回查的前一日功率和辐照度做一致性检查。

## 输出

| 文件 | 读法 |
|---|---|
| [scenario_metrics.csv](scenario_metrics.csv) | 每个场景和模型一行。bias 为预测减实测的均值，mae_wins 为该模型窗口 MAE 最低的次数。 |
| [window_metrics.csv](window_metrics.csv) | 每个预测起点一行，含场景、辐照度差、逐模型指标和三个 MAE 的算术平均 mean_mae。 |
| [threshold_sensitivity.csv](threshold_sensitivity.csv) | 训练集第 25、50、75 百分位阈值下的分组对照。 |
| [error_case.csv](error_case.csv) | mean_mae 最大窗口的 96 行原始数据，保留时间戳、功率与辐照度。 |
| [scenario_comparison.png](scenario_comparison.png) | 分场景 MAE、RMSE。 |
| [error_case.png](error_case.png) | 案例窗口的功率与辐照度曲线。 |

主分析采用训练中位数，分组使用完整精度。以预测起点 origin 划窗，保留所有时点、原始单位和负预测值。每组先汇总所有平方误差再取均值、开平方。实测辐照度不参与模型训练或事前选型。详细方法和结论见[报告分稿](../docs/tong/scenarios.md)。
