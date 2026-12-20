# 第 16 组 · 随机过程期末作业

[组织 randomproc-final](https://github.com/randomproc-final) · [小组 Fork](https://github.com/randomproc-final/Wanxiang) · [上游基准 065315c](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8)

| 工作 | 负责人 | 入口 |
|---|---|---|
| 路线 B 复现与三模型预测 | 包欣阳 | [复现记录](docs/bao/pvod.md) · [三模型宽表](q1/aligned.csv) |
| 天气分组与时序编码 | 佟宇璇 | [场景分析](q2/README.md) · [时序模型](q3/SEQUENCE.md) |
| 树模型与历史消融 | 包欣阳 | [树模型复现与融合数据](q3/TREE.md) |
| 统一评测、融合与报告 | 章涵越 | [评测与最终候选 V4](q3/README.md) |

[提交说明](../提交说明.md) · [正式报告、PPT 与离线入口](final/README.md)

## 从仓库根目录复现第一、二题预测

使用 Python 3.12.13 和 Bash。macOS 或 Linux 可直接执行，Windows 可在 Git Bash 中激活相应虚拟环境。中文图表需冬青黑体、微软雅黑、思源黑体或黑体。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r coursework/requirements.txt
bash coursework/q1/reproduce.sh
python coursework/q2/scenario_analysis.py
```

无需外部 API 或 GPU。输出写入 coursework/q1，重复运行会更新实验产物。仅核验已保存预测可运行 python coursework/q1/export.py。第三题使用独立的课程学生包，按[离线入口说明](final/README.md)复现。请勿上传原始学生包、个人凭据或虚拟环境。
