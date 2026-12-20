# 次日光伏功率预测的研究依据与方案取舍

**第 16 组 · 章涵越负责模块 · 2026 年 12 月 19 日**

研究范围为模拟场站单日 96 点预测。起报时可用同站七天观测和完整次日预报，验证指标为包含夜间的 nMAE。本说明按技术决策组织，引用编号与[实验分稿](fusion.md)一致。

## 1. 先读哪些论文

| 优先级 | 资料 | 对本题最有用的内容 | 本次采用与边界 |
|---|---|---|---|
| 1 | [1] Abdellatif 等，2026 | 以概率表示天气类型，结合太阳几何及状态转移刻画天气的连续性 | 从昨日实测曲线构造代理状态，计算三类状态概率。数据没有地理坐标，采用日长近似。未拟合论文的 TA-GMM-HMM。 |
| 2 | [2] Alessandrini 等，2015 | 在历史预报库中寻找与当前预报相似的情形，用对应观测生成预测 | 在每个代理状态内对相似日加权，再合并各类。论文讨论概率预测，本题输出点预测。 |
| 3 | [3] Wang 等，2023 | 比较等权、估计权重、时变组合及组分之间的相关性 | 将等权作为对照。估计权重只用更早折的逐点预测，保留权重为零的解。残差高度相关时检查融合是否有增益。 |
| 4 | [4] Dai 等，2025 | 天气类型本身可能判错，影响按天气选择预测模型的效果 | 用预测时可获得的辐照强度差分组估权。与事后实际切换分组分开。未采用论文的注意力网络与强化学习。 |
| 5 | [5] Zhang 等，2026 | 研究历史观测与未来天气的联合建模、通道依赖和编码器—解码器选择，也涉及 PVOD | 为 S1 的历史信息实验提供更强对照思路。S1 只编码日统计量，不能由 S1 的表现推断完整深度架构的优劣。 |
| 6 | [6] Munkhammar 等，2019 | 利用归一化辐照度和马尔可夫混合分布开展短时预测 | 提供归一化与状态转移的理论参照。原文在分钟级晴空指数上评估，不直接迁移其转移概率。 |

**建议的阅读顺序**　先看 [1] 的状态定义与概率分配，再看 [2] 的历史相似样本构造，最后读 [3] 的权重估计与模型误差依赖。对接第二题时使用 [4] 区分“预测天气类型”和“真实天气类型”。对接时序组时使用 [5] 说明 GRU 对照的适用范围。

## 2. 近期方法和本题的数据规模

[7] 将物理换算和学习残差结合，用状态空间模型修正未来 24 小时的预测。本题保留温度和辐照度的可解释换算，使用相似日估计日强度并恢复预报中的日内起伏。模拟数据只提供两项预报，缺少组件方向、逆变器参数及精确位置，不宜把近似日照曲线称为真实场站的太阳几何计算。

[8] 将多个场站的历史功率、气象观测和次日预报组织为统一序列，研究跨站预训练。该工作使用 479 个场站。本题只有三个模拟站和一年观测，拟合功率换算时按站区分，在天气似然和相似日检索时共享跨站样本即可先检验这一思路。两篇均按 **arXiv 预印本** 对待，不能据此宣称本题复现了相关模型或达到了同等精度。

[9] 介绍滚动起点的时间序列交叉验证。组内四折模型都只训练到该折前一天。融合是第二次学习，因此对融合权重再加一层时间限制。第一折提供权重训练样本，后面三折才计入学习型融合的比较。

## 3. 参考文献及可查原文

1. Abdellatif, A., Mubarak, H., Ramiah, H., & Kanesan, J. (2026). [A physics-informed TA-GMM-HMM framework for probabilistic weather regime clustering and photovoltaic power prediction](https://link.springer.com/article/10.1007/s00477-026-03216-z). *Stochastic Environmental Research and Risk Assessment, 40*, 101.
2. Alessandrini, S., Delle Monache, L., Sperati, S., & Cervone, G. (2015). [An analog ensemble for short-term probabilistic solar power forecast](https://doi.org/10.1016/j.apenergy.2015.08.011). *Applied Energy, 157*, 95–110.
3. Wang, X., Hyndman, R. J., Li, F., & Kang, Y. (2023). [Forecast combinations: An over 50-year review](https://robjhyndman.com/publications/combinations/). *International Journal of Forecasting, 39*, 1518–1547. [DOI](https://doi.org/10.1016/j.ijforecast.2022.11.005)
4. Dai, H., Zhen, Z., Wang, F., Lin, Y., Xu, F., & Duić, N. (2025). [A short-term PV power forecasting method based on weather type credibility prediction and multi-model dynamic combination](https://doi.org/10.1016/j.enconman.2025.119501). *Energy Conversion and Management, 326*, 119501.
5. Zhang, Yujia, Zhang, Yuzhou, Dai, Zhixiang, & Zhang, Rita. (2026). [Rethinking the use of deep learning methods for photovoltaic power forecasting](https://www.nature.com/articles/s41467-026-73817-3). *Nature Communications, 17*, 7613.
6. Munkhammar, J., van der Meer, D., & Widén, J. (2019). [Probabilistic forecasting of high-resolution clear-sky index time-series using a Markov-chain mixture distribution model](https://doi.org/10.1016/j.solener.2019.04.014). *Solar Energy, 184*, 688–695.
7. Aupke, P., Hassan, M., Ali, K., Seema, Kassler, A., & Theocharis, A. (2026). [Physics-Informed State Space Models for Day-Ahead Photovoltaic Power Forecasting](https://arxiv.org/abs/2610.14014). arXiv:2610.14014，预印本。
8. Chen, D., Shi, X., Xu, X., Su, Z., Zhu, S., Deng, R., Zhang, D., Chen, Y., & Yan, J. (2026). [Foundation-Style Pretraining for Scalable and Transferable Distributed PV Forecasting](https://arxiv.org/abs/2610.27763). arXiv:2610.27763，预印本。
9. Hyndman, R. J., & Athanasopoulos, G. (2021). [Time series cross-validation](https://otexts.com/fpp3/tscv.html). *Forecasting: Principles and Practice* (3rd ed., 第 5.10 节). OTexts.

## 4. 检索和使用说明

本次为定向检索。以“day ahead photovoltaic forecasting NWP”“weather regime Markov clear sky index”“analog ensemble solar power”“dynamic forecast combination”“PV forecasting past observations future weather”等英文词组检索期刊出版页、作者主页、arXiv 与教材。优先选择能解释具体实验设计且能核实题名、作者和出处的资料。对 [1]–[5] 另核对 Crossref 元数据。部分出版页只能获取摘要或选段，引用仅覆盖可查内容。未汇总跨论文排名，未使用外部场站数据或预训练权重。

本说明使用 AI 辅助检索、整理与代码试验。正式报告应保留实际采用的方法出处，按课程要求及成员实际工作说明贡献。
