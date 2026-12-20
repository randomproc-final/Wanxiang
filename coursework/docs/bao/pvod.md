# 第一题 · 路线 B 的滚动预测复现

包欣阳负责复现及三模型预测。项目为 [randomproc-final/Wanxiang](https://github.com/randomproc-final/Wanxiang)，上游版本 065315cc5542dcdc6963332a47c5f21e691dbae8。运行平台为 macOS arm64、Python 3.12.13、NumPy 2.2.6、pandas 2.3.3、scikit-learn 1.7.2、MLForecast 1.1.0。完整锁定版本见 coursework/requirements.txt。

## 从原始数据到预测

从仓库根目录运行 bash coursework/q1/reproduce.sh。脚本用 seeded.py 设置 Python、NumPy 随机种子 42 后调用上游 examples/pvod_models_pipeline.py，MLForecast 内部 TPE 种子为 0。第一轮指定 SeasonalNaive、AutoRidge 和 --top-k 2，第二轮加入 AutoRandomForest 并设 --top-k 3。两轮 h、step、season-length 均为 96，context 为 672，num-samples 为 3。

上游 load_station 按时间排序、去重，截取最后一次断点以后的连续记录，不插值。得到 15,802 个 15 分钟时点，从 2018-12-31 01:30 开始。按顺序约 60% / 20% / 20% 划分。

| 阶段 | 首时刻 | 末时刻 | 用途 |
|---|---|---|---|
| 训练 | 2018-12-31 01:30 | 2019-04-08 19:30 | 内部 91 个滚动窗口选参数 |
| 验证 | 2019-04-08 19:45 | 2019-05-11 17:30 | 按 MAE 选择模型 |
| 测试 | 2019-05-11 17:45 | 2019-06-13 15:45 | 仅作最终比较 |

各阶段只计算完整窗口，验证与测试分别有 32 个起点、3,072 个计分点。每次预测未来 96 步，向前推进 96 步后才接收新观测。框架区分历史实测 lmd 与可预知 nwp，本次三个适配器仅使用功率历史。昨日同刻按 96 步回看。AutoRidge 训练内滚动重拟合，三次搜索中一次得到非有限目标，其余两次择优，最佳内部 MAE 0.21367，滞后 96，alpha 4.56205，无截距。确定配置后各评测阶段采用冻结策略，预测起点随时间向前移动。context 是上下文参数，拟合可以使用截至训练边界的完整历史。

## 结果

| 验证排名 | 模型 | 验证 MAE | 验证 RMSE | 测试 MAE | 测试 RMSE | 测试平均 MASE |
|---|---|---:|---:|---:|---:|---:|
| 1 | AutoRidge | 0.49929 | 0.96138 | 0.35036 | 0.69726 | 1.17895 |
| 2 | SeasonalNaive | 0.50817 | 1.03185 | 0.37272 | 0.77582 | 1.25761 |
| 3（第二题新增） | AutoRandomForest | 0.51713 | 1.03177 | 0.38511 | 0.77616 | 1.29922 |

第一题两种方法均进入测试，验证首名 AutoRidge 测试 MAE 相对下降 6.0%，RMSE 相对下降 10.1%。数值取自 run2/validation_scores.csv 和 run2/test_comparison_scores.csv，后者还含两种集成，未将它们计入单模型排名。run3 保留相同划分和滚动规则。为控制复跑成本，新增森林通过 AutoRandomForest 的 config 参数固定 64 棵树、平方误差、种子 42，搜索深度、最小分裂样本数和特征比例，另由上游搜索变换与滞后。最佳深度 7，最小分裂样本 72，特征比例约 0.8014。该结果只代表这组搜索预算。

![测试窗口功率曲线](../../q1/window.png)

按 AutoRidge 窗口 MAE 从小到大取第 16 个，起点 2019-05-25 17:30，窗口 MAE 为 0.33866。两种方法都捕捉到日周期，但在 05:45 前后实测功率多次快速下探，两条预测曲线仍处于较高水平。历史功率能提示发电时段，难以独自判断次日短时波动。第二题可结合辐照度检验此解释。

来源为明月·万象 [energy-expert](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8/packages/energy-expert) 的 station00.csv、examples/pvod_models_pipeline.py 与 eneygyexpert/pipeline.py。本组新增启动脚本、第三模型搜索配置、时间对齐检查与绘图。
