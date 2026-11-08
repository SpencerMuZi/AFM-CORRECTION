# AFM Drift Correction — Exp2

本分支：`微调大模型`。上传范围与外部数据/权重依赖见 [UPLOAD_NOTES.md](UPLOAD_NOTES.md)。

Qwen3-VL 参数高效适配，用连续回归预测每行横向位移，再从原始 AFM 高度图重采样。

- [运行命令与恢复方法](RUN_QWEN.md)
- [调研、实验设计与验收标准](reports/qwen/实验方案.md)
- [安装与真实 GPU 验证报告](reports/qwen/安装验证报告.md)
- [三组预实验总结与纠偏前后对比图](reports/qwen/pilot_results_20261106/实验总结.md)
- [泛化改进调研、第三轮方案与正式启动命令](reports/qwen/泛化改进方案_20261106.md)
- [新模型 GPU 测评、显存与批量吞吐](reports/qwen/GPU测评报告_20261106.md)
- [第三轮正式实验总结：三组、三种子及四个测试划分](reports/qwen/formal_results_20261107/实验总结.md)
- [DINOv2视觉预训练：五组对照设计、GPU验证与正式命令](reports/dino/实验方案_20261107.md)
- [DINO双卡每卡3任务并行、中断恢复与吞吐实测](reports/dino/双卡并行_20261107.md)
- [DINO正式实验总结：五组、三种子、新审计及旧测试评测](reports/dino/formal_results_20261108/实验总结.md)
- [原始交接说明](QWEN_FINETUNING_HANDOFF.md)

本工程位于 `/home/lichongkai/AFM_DriftCorrection_Exp2`。训练代码和输出与 Exp1 隔离；
`data/` 链接到 Exp1 的固定数据，只读使用。`afm_exp/` 为本工程保存的旧代码快照。

2026-11-06 已完成独立环境安装和固定 revision 权重下载，18 项单元检查、真实 HF/PEFT
微型模型检查、五组完整 GPU 零更新预检及新进程 CSV 推理检查均通过。
用户随后完成三组单种子、各 1,000 步预实验；结果与四个测试划分的事后诊断见上方总结。
2026-11-07 已完成第三轮 baseline/geometry/robust 三组各三种子、20,000 步数值模型正式训练，
并补齐四个测试划分评测、预测校验及总结；见上方第三轮正式实验总结。
Qwen Frozen/LoRA 残差分支的正式训练尚未执行。

2026-11-08 已完成 DINO 五组各三种子正式训练的测试与总结，覆盖新审计集和旧测试集，
并独立校验 9,540 组预测。DINO 相对数值基线有所改善，但未见形貌的零漂移误改仍未达标。

快速入口：

```bash
cd /home/lichongkai/AFM_DriftCorrection_Exp2
source scripts/activate_qwen.sh
python run_qwen_suite.py --stage pilot --gpu 0
```

上述命令依次启动三组预实验；双卡分配、排错和正式训练见 `RUN_QWEN.md`。
当前服务器无需重复安装或下载；在新机器重建环境时使用运行手册第 1 节。
