# 第三题树模型复跑与交接

在 Python 3.12.13 的独立环境中，从仓库根目录执行。学生包保留在仓库外。绘图使用冬青黑体、微软雅黑、思源黑体或黑体之一。

```bash
cd coursework/q3
python -m pip install -r requirements-tree.txt
python replay_tree.py "/完整路径/Wanxiang_PV_Student.zip"
```

脚本在临时目录原样解出 run.py、solution.py 和 train.csv，先测原版，再将 tree_solution.py 作为临时 solution.py，保持 run.py 不变。最后重建四折、公开验证和图表。仅预测需要 numpy、pandas、scikit-learn 及其依赖。CPU 单线程，随机种子 42。若只需部署，把 tree_model.py、features.py 与入口放在原始 run.py 同目录，离线执行 python run.py。

章涵越可在最终入口同目录使用以下接口。模型不写盘，预测不更新模型。请保留组内统一入口文件名 solution.py，勿把候选入口直接覆盖到组员文件上。

```python
import tree_model
trees = tree_model.fit(train)
mw = tree_model.predict(trees, history, forecast)
```

- 训练按站排序，每天须从零时开始有完整的 96 行，场站 A、B、C。预测按时间顺序输入同一场站 672 行历史与 96 行预报。返回 96 个 MW 数值。
- results/tree/Pair.csv 按 site、case_id、time 对齐，case_id 采用学生包 A01 至 C04。逐点真值和预测均为 MW。public_days.csv 和 rolling_days.csv 含逐样本归一化误差及配对差值，负差代表改善。rolling.csv 的折名表示第一次预测日期。paired.csv 区间单位为百分点。
- 选型根据四折滚动结果，公开 12 个样本仅作固定复核。若需对接融合，使用各折独立 fit 后的预测，禁止用全量训练模型生成历史折预测。所有模型表和失败案例见 [实验分稿](../docs/bao/tree.md)。

## 四折融合交接

在本目录运行 `python benchmark.py /路径/train.csv`，生成 `results/tree/rolling_Pair.csv`。每折独立训练，预测为 T3 和 T5 的等权平均。按场站、时间排序，共 69,984 行。融合选权使用这份表，12 月的 `Pair.csv` 仅供固定复核。

读取两张表时指定 `dtype={"fold": str}` 保留前导零。用 `fold, site, case_id, time` 一对一合并，确认合并后仍有 69,984 行且两侧 truth_mw 完全相同。预测列 prediction_mw 单位为 MW。折号为 0401、0601、0801、1001，样本编号形如 A0401。

## 独立复跑记录

报告和课堂汇报采用同一组存档预测。使用 Python 3.12.13、NumPy 2.2.6、pandas 2.3.3 和 scikit-learn 1.7.2 在 Windows 上独立复跑，Pair 的四折 nMAE 为 2.9423%，存档为 2.9430%。T2 复跑为 3.0507%，存档为 3.0486%，T3 均为 2.9791%。两次实验中加入历史特征后误差均下降。Pair 的公开验证结果均为 1.8197%。
