# 第二题交接给佟宇璇

优先读 aligned.csv，已按 origin、ds、lead 对齐三模型和气象量。每个起点恰有 96 行，无缺失，两个实验的共同模型预测已逐点比对。上游长表位于 run3/test_comparison_forecasts.csv，若直接使用须过滤 model，仅保留 SeasonalNaive、AutoRidge、AutoRandomForest，排除两种额外集成。

| 字段 | 含义 |
|---|---|
| origin | 预测前最后一个已观测时刻 |
| ds、lead | 目标时间和步号，ds = origin + 15 分钟 × lead，lead 从 1 至 96 |
| truth、各模型列 | station00 原始功率与预测，不截负值，不更换单位 |
| ghi、ghi_lag96 | ds 与 ds 减 24 小时的 lmd_totalirrad，原时间戳直接连接，不做时区平移 |

建议按 origin 分组计算 mean(abs(ghi−ghi_lag96))。train_weather.csv 取训练末端往回对齐的完整 96 点块，舍弃最前端残块，相邻块辐照度差的中位数为 40.3542。可将不超过中位数定义为稳定，其余为变化较大。阈值和场景结论由分析负责人核定。实测气象只用于事后分组，不得输入预测模型。窗口跨日，不要按自然日期截断。每组汇报窗口数、点数、MAE、RMSE，RMSE 要先汇总平方误差再开方。

```python
import pandas as pd
d = pd.read_csv('coursework/q1/aligned.csv', parse_dates=['origin','ds'])
delta = (d.ghi-d.ghi_lag96).abs().groupby(d.origin).mean()
threshold = pd.read_csv('coursework/q1/train_weather.csv').train_ghi_mad.median()
print((delta <= threshold).value_counts())
```
