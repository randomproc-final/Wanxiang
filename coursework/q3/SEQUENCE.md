# 第三题｜时序模型复现与融合交接

佟宇璇 · 默认候选 S1 · 主实验种子 42。实验解释见[报告分稿](../docs/tong/sequence.md)，课堂素材见[讲稿](../docs/tong/sequence_talk.md)。

## 给统一评测和融合的接口

在入口同目录放置 [sequence_model.py](sequence_model.py)。该文件独立提供 fit 和 predict，默认 S1。树模型使用独立的模块名，合入时请保留统一入口和教师原版 run.py。

```python
import sequence_model

# 在每折起点之前的训练集上各拟合一次。正式盲测用驱动传入的全量训练集。
net = sequence_model.fit(train)  # 可显式传 variant="S0" 或 "S2"
mw = sequence_model.predict(net, history, forecast)
```

沿用学生包的 DataFrame 字段，time 解析为日期时间，训练集每站从零点开始、每 15 分钟一条、完整连续。单次预测的 history 为同一站连续七天 672 行，forecast 仅含 site、time、capacity_mw、nwp_ghi、nwp_temp，按时间升序 96 行。输出为形状 (96,) 的 MW 数组。每次重新计算历史向量，不更新已有参数。预测不读取磁盘、网络或其他样本。CPU 即可。单独测试可将 sequence_model.py 的副本命名为 solution.py。

| 用途 | 输入文件（均在 results/sequence） | 对齐规则 |
|---|---|---|
| 训练期融合权重与滚动对照 | [rolling_S1.csv](results/sequence/rolling_S1.csv)，另有 S0、S2 | 69,984 行。fold 为四位字符串 0401、0601、0801、1001。case_id 如 A0401。 |
| 固定公开复核 | [S1.csv](results/sequence/S1.csv)，另有 S0、S2 | 1,152 行，case_id 为 A01 至 C04，勿用来调权。 |
| 误差复核 | rolling.csv、public.csv、两个对应的 _days.csv | 每个模型的 nMAE 已乘 100。差值单位为百分点。 |
| 稳定性 | paired.csv、extra_seeds.csv | 配对统计使用种子 42 的滚动结果，另外两组初始化只保留汇总。 |

请以 site、case_id、time 一对一连接，检查 truth_mw 一致，滚动期额外核对 fold。读取时设置 dtype={"fold": str} 以保留前导零。滚动期与 bao/tree 的 6dfc7d4 按相同训练截止日和目标日生成，已核对场站日编号及两条基线。若统一评测改动了折或起报日期，需调用接口重新拟合。滚动融合还需要相同日期的树模型逐点输出。日均误差无法替代它。

## 复现

Windows 实测 Python 3.11.15、PyTorch 2.12.1+cpu、NumPy 2.4.6、pandas 3.0.3、Matplotlib 3.11.0。训练、预测仅需前三个 Python 包。绘图需微软雅黑、苹方、思源黑体、冬青黑体、黑体或 Noto Sans CJK SC。依赖清单供本分支独立使用，整合后以全组实测环境为准。

以下命令从仓库根目录执行，假设解压后的学生包与仓库并列。安装依赖后可离线运行。原版数据与驱动留在仓库外。

```bash
python -m pip install -r coursework/q3/requirements-sequence.txt
cd coursework/q3
python benchmark_sequence.py ../../../Wanxiang_PV_Student/train.csv
python benchmark_sequence.py ../../../Wanxiang_PV_Student/train.csv --public
python check_sequence.py ../../../Wanxiang_PV_Student
python sequence_stats.py
python sequence_seeds.py ../../../Wanxiang_PV_Student/train.csv
python sequence_figures.py
```

前两次 benchmark 分别重建滚动与公开验证文件。替换种子时同时指定 --out 另存。check_sequence 在临时目录中直接运行原版驱动，并用公开样本模拟文件输入，逐点比对默认模型输出，检查重复输入的一致性。该测试没有教师盲测真值。sequence_stats 重建配对表，sequence_seeds 额外训练两套四折模型，sequence_figures 生成结构图和分折差值图。

训练按 4、6、8、10 月 1 日切分，用当年 1 月 1 日到各起点前一天的数据拟合。每折逐日预测至下一折开始前，末折截至 11 月 29 日。公开复核使用截至 11 月 29 日的训练集，仅预测 12 月 7、15、23、31 日。训练样本内，七天历史和第八天预报按站配对，第八天实测功率只作目标。模型配置见 sequence_model.py 及报告分稿。
