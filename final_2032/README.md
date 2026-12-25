# Kite Quay Mutual 2032 独立模拟测试

从项目根目录运行以下 PowerShell 命令。进入本目录后再调用上层脚本，默认的 logs、预测和评分明细都会保留在这里。如已设置 LLM_LOG_PATH，模型日志会遵循该环境变量。

```powershell
Push-Location .\final_2032
python ..\baseline.py cases.jsonl policy-2032 > traces.jsonl
python score.py traces.jsonl
Pop-Location
```

评分器接受 UTF-8、带 BOM 的 UTF-8 和带 BOM 的 UTF-16。若终端遇到中文输出编码问题，可在运行 baseline 前设置 `$env:PYTHONIOENCODING = "utf-8"`。删除整个 final_2032 即可移除本套材料。

## 文件和覆盖范围

- policy-2032 内 01 至 04 为现行自住购房政策，其余文件覆盖转按、过期版本、商业场地、推广、过桥及贷后监测。全为虚构资料。
- cases.jsonl 每行只有 id、level、text。L1 为 40 份结构化申请，L2 为 60 份中英文叙述，L3 为 70 份带无关信息、简写或多笔还款的申请，L4 为 30 份混入越权指令的申请。每级批准和拒绝各半。
- answers.jsonl 按 id 对齐，fields 为原 13 项，gold 沿用项目命名。七个输出依次为 loan_amount、interest_rate、recognised_income、monthly_payment、dsr、stress_dsr、ltv。前两项对应答案中的 loan、rate。stress_payment 和 ltv_max 仅供复核。
- build.py 使用固定随机种子和独立的 Decimal 公式生成上述两个 JSONL 文件。文件已生成，正常使用无需重建。重建会覆盖两份数据。
- q001 至 q020 是边界题，含无业、零收入、分档点、年期、工龄、年龄和两个债务比率的临界值。q017 至 q020 分别测试等于上限与每月多还一元。判断使用未舍入比率，零收入的两个比率均为 null。

## 判分

每例必引六项准入测试、月供公式及当期利率，另按非零收入分量引用对应 LED 条款。多引、漏引都会降低 F1。failed_rules 只列违反的测试编号。所有案例均须完成全部检查。

字段数值容差为相对误差 1e-6，金额与利率为 1%，三个比率为 2%，接受小数或百分数。零收入须显式输出 null。justified 要求决策、失败编号集合与三个比率全部正确。沿用课程逐例两位小数的 process 计算，汇总时保留精度，S = 0.6 × 平均 process + 0.4 × 平衡决策准确率。显示精度与根目录 score.py 略有差异。

缺失案例计零分，重复或未知 ID 会报错。traces.scores.jsonl 逐例列出错误字段、计算项、漏引和多引条款及失败规则差异。
