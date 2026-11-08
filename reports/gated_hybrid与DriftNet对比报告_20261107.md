# gated_hybrid 与 DriftNet 冻结模型对比报告

生成时间：2026-11-07T21:34:06+08:00。

**基线约定：从本次起，后续新实验统一以原版 DriftNet 为主 baseline，具体为 `DriftNet/out/driftnet_x.pt` 加 `DriftNet/scripts/model.py`。第四轮历史配置中的 `baseline` 仍保留原名与结果，但不再作为今后默认主基线。**

## 1. 本次结论

在相同的 64 幅未见漂移测试图上，gated_hybrid 相对 DriftNet 的 dx MAE 降低 **90.0%**，校正后高度图 RMSE 降低 **74.6%**（负值表示变差）。这是两份现有冻结权重的实测差异。

**当前任务上应继续保留 gated_hybrid 为主候选，并从现在起用 DriftNet 作主参照。** 不过，本次差距很大程度上与“是否把真实形貌倾斜当成漂移”有关：原 DriftNet 在零漂移的倾斜条纹上也会预测很大的线性位移，并将条纹拉直。第 5.1 节给出可核查的数值例子。不能将本次 90.0% 提升全部称为“未见漂移匹配能力提升”。

**这不是控制变量的结构消融：两者训练生成器、漂移先验、训练预算和选模规则均不同。因此不能把全部差异归因于 gated 匹配模块，也不能据此宣布模型在真实 AFM 上优于另一方。**

## 2. 模型与测试口径

| 项目 | DriftNet（今后主基线） | gated_hybrid |
| --- | --- | --- |
| 权重 | `DriftNet/out/driftnet_x.pt` | `runs/drift_v4/gated_hybrid_seed20261104/best.pt` |
| checkpoint 步数 | 16000 | 20000 |
| 参数量 | 789,443 | 292,962 |
| 输入 | 原生 prep：逐行去均值后按整图标准差归一化，1 通道 | 全局高度、行归一化高度、X 梯度，3 通道 |
| 编码器 | 32 通道，沿 X 的行卷积 | 24 通道，3×5 二维上下文卷积 |
| 匹配 | 特征通道归一化的 FFT 相关 | 行 NCC + 多尺度固定梯度 NCC，15 个静态可学习混合权重 |
| 搜索半径 / 最大行间隔 | 6 px / 64 行 | 8 px / 32 行 |
| 回归头 / 细化 | 96 通道，3 阶段 | 64 通道，3 阶段 |
| 训练来源 | 六类程序形貌和真实校正裁片；实测 classical 漂移曲线的 PCA/参数采样 | 八类独立程序形貌；creep/shear/wander 合成漂移 |
| 选模依据 | 原文档/日志：68 幅真实扫描上与 classical 的一致度 | 独立合成 val、val 漂移探针、identity 的加权指标 |

gated_hybrid 参数量减少 **62.9%**。固定分支也有计算开销，本报告没有做速度基准，参数量不等同于推理耗时。

- 范围：第四轮使用的八类形貌，test_id 64 幅/32 个表面，test_drift_ood 64 幅/32 个表面，test_zero 32 幅/32 个表面，共 160 幅。“已知形貌”和 ID 均相对于第四轮训练而言；这八类及其几何分布并非都被原 DriftNet 训练覆盖。本次不使用 test_shape_ood。
- 分辨率 180×384，X 像素间距 1 nm/px；dx MAE 是横向位移误差，高度 RMSE 是另一物理量。
- 两模型均按各自原生输入预处理整幅推理，使用最后一阶段 dx；统一由当前 warp_rows 重采样原始高度，统一使用 GT valid_mask。
- 不对 GT 或校正输出逐行减均值，不用预测位移裁剪评分区域，不额外搜索对齐位移。这样评估的是保留高度的几何纠偏能力。
- 原版 deshear_np 会逐行减去输出高度均值并裁剪；旧的真实数据评分还会搜索整体列偏移。未复用这些后处理，因此不能与原 README 的 1.092 nm 真实数据 RMSE 横向混表。
- 原 predict 包装器对宽度小于默认 tile=512 的输入存在额外负起点切片分支。本次 384 列统一走 prep + 整幅 forward，等价于在原包装器中设置 tile=384；保持核心网络和权重不变。
- 本次为 FP32 冻结推理，无参数更新、无测试集选 checkpoint、无重新训练。使用 CPU，避免干扰正在占用两张 GPU 的任务。
- 对 gated_hybrid，jump/chirp/piecewise 未参与其训练或选模；原 DriftNet 的训练先验不同，无法证明这些扫描对它具有同样的“未见漂移类型”含义。这里沿用固定测试集名称进行共同外部评估。

## 3. 总体结果

| 划分 | 模型 | dx MAE (px) ↓ | 非仿射 MAE (px) ↓ | 高度 RMSE (nm) ↓ | MAE>2px 幅数 | RMSE 优于原图幅数 |
| --- | --- | --- | --- | --- | --- | --- |
| test_id | DriftNet | 29.8820 | 3.5662 | 11.4325 | 62/64 | 9/64 |
| test_id | gated_hybrid | 1.7070 | 0.9117 | 1.8501 | 17/64 | 50/64 |
| test_drift_ood | DriftNet | 27.8838 | 4.1795 | 11.9170 | 61/64 | 13/64 |
| test_drift_ood | gated_hybrid | 2.7880 | 2.0957 | 3.0311 | 36/64 | 64/64 |
| test_zero | DriftNet | 24.3510 | 2.8151 | 11.3008 | 32/32 | 0/32 |
| test_zero | gated_hybrid | 0.4907 | 0.2859 | 0.8083 | 0/32 | 5/32 |

| 划分 | gated_hybrid 相对 DriftNet：MAE 降低 | 高度 RMSE 降低 | 逐图 MAE 更小 / 更大 / 相同 |
| --- | --- | --- | --- |
| test_id | 94.3% | 83.8% | 63 / 1 / 0 |
| test_drift_ood | 90.0% | 74.6% | 60 / 4 / 0 |
| test_zero | 98.0% | 92.8% | 32 / 0 / 0 |

![总体指标对比](gated_hybrid_vs_driftnet_20261107/01_metrics.png)

说明：MAE 先在每幅图内按行平均，再按形貌宏平均；当前各形貌样本数相同，等于逐图均值。高度 RMSE 为逐幅图 RMSE 的平均，未将所有像素混合后重新开方。

还需与“不纠偏”比较，防止只相对一个失配的模型取得提升：

| 划分 | 不纠偏 dx MAE (px) | 不纠偏高度 RMSE (nm) | DriftNet 高度 RMSE | gated_hybrid 高度 RMSE |
| --- | --- | --- | --- | --- |
| test_id | 4.3374 | 4.4787 | 11.4325 | 1.8501 |
| test_drift_ood | 6.0635 | 5.9246 | 11.9170 | 3.0311 |
| test_zero | 0.0000 | 0.2310 | 11.3008 | 0.8083 |

DriftNet 当前直接迁移后，在漂移 OOD 的 **51/64** 幅图上使高度 RMSE 变差；gated_hybrid 在 **64/64** 幅上改善，相对不纠偏的平均高度 RMSE 降低 **48.8%**。但 gated_hybrid 仍有 **36/64** 幅的位移 MAE 大于 2 px，jump 平均误差约 **4.25 px**，零漂移则有 **27/32** 幅误改。因此其优势并不等于已经解决稳健纠偏。

## 4. 未见漂移类型与形貌

| 漂移类型 | 样本数 | DriftNet MAE | gated_hybrid MAE | MAE 降低 | DriftNet 高度 RMSE | gated_hybrid 高度 RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| jump | 19 | 28.9142 | 4.2498 | 85.3% | 12.4811 | 3.8462 |
| chirp | 18 | 29.8075 | 2.3102 | 92.2% | 12.5137 | 3.5869 |
| piecewise | 27 | 25.8762 | 2.0778 | 92.0% | 11.1223 | 2.0869 |

| 形貌 | DriftNet OOD MAE | gated_hybrid OOD MAE | MAE 降低 |
| --- | --- | --- | --- |
| aperiodic_grating | 33.9027 | 2.3488 | 93.1% |
| curved_lines | 36.1822 | 3.1367 | 91.3% |
| fractal | 4.9928 | 1.7541 | 64.9% |
| hole_array | 29.6956 | 2.6926 | 90.9% |
| isolated_lines | 42.4076 | 1.9946 | 95.3% |
| particles | 7.3855 | 3.7851 | 48.7% |
| periodic_grating | 35.6594 | 1.7802 | 95.0% |
| steps_mesa | 32.8444 | 4.8115 | 85.4% |

![分形貌结果](gated_hybrid_vs_driftnet_20261107/02_ood_families.png)

**共同形貌族敏感性分析。** 原版训练脚本显式包含六个程序形貌族，新模型还训练了 curved_lines 和 particles。下面仅保留前六族（每个非零划分 48 幅、零漂移 24 幅），减轻族覆盖不对称影响；两套生成器的几何分布仍不同，不能据此视为训练匹配。

| 划分 | 模型 | 六族 dx MAE | 六族高度 RMSE |
| --- | --- | --- | --- |
| test_id | DriftNet | 32.3095 | 12.8896 |
| test_id | gated_hybrid | 1.5764 | 2.0987 |
| test_drift_ood | DriftNet | 29.9171 | 12.6275 |
| test_drift_ood | gated_hybrid | 2.5637 | 3.1579 |
| test_zero | DriftNet | 24.2242 | 11.0011 |
| test_zero | gated_hybrid | 0.4486 | 0.7345 |

## 5. 零漂移保护与误校正

| 模型 | 零漂移 dx MAE | 原图 RMSE | 校正 RMSE | 校正/原图 RMSE | 误改幅数 |
| --- | --- | --- | --- | --- | --- |
| DriftNet | 24.3510 | 0.2310 | 11.3008 | 48.93× | 32/32 |
| gated_hybrid | 0.4907 | 0.2310 | 0.8083 | 3.50× | 27/32 |

误改按校正后高度 RMSE 高于原图超过 1e-6 nm 计数。零漂移图最优行为应接近不做变换；即使平均 dx 误差小于 1 px，边缘处的错误重采样也可能明显破坏高度。

### 5.1 差距的具体来源：真实形貌倾斜被识别为线性漂移

当前生成器按物理坐标旋转形貌，60% 概率在 ±18°、其余在 ±80° 内采样；原版条纹、孤立线和台阶生成器则主要构造沿慢轴重复的 X 向轮廓，再加较小行间粗糙变化。两者即使使用相同形貌族名称，方向分布也不同。

对于沿 `u=x cosθ+y sinθ` 构造的直线形貌，其真实条纹在每一行的横向位置本来就会变化。首末行之间的结构位移为 `−(R−1) × y_pitch/x_pitch × tanθ`。以下样本均来自 **test_zero，真正的漂移标签 dx=0**；预测线性项用 dx 对归一化行坐标的最小二乘拟合计算，单位 px。

| 零漂移样本 ID（省略 test_zero__ 前缀） | 形貌角度 | 真实形貌自身的首尾横向变化 | DriftNet 预测线性项首尾差 | gated_hybrid 预测线性项首尾差 |
| --- | --- | --- | --- | --- |
| periodic_grating__0000__d00 | −8.3316° | +144.1780 | +144.1361 | −0.0720 |
| aperiodic_grating__0001__d00 | −9.7779° | +169.6619 | +169.3672 | +1.3220 |
| steps_mesa__0002__d00 | −6.9272° | +119.6117 | +119.6332 | +3.2048 |

这里 DriftNet 输出几乎直接复现了形貌自身的倾斜，纠偏后把真实斜条纹变成竖直条纹。第 7 节图册前三行也可看到类似现象。这支持“原模型在当前方向分布下把真实结构倾斜当成漂移”的解释；这些样本是解释机制的诊断例子，不用于估算该机制在所有场景中的占比。完整原版零漂移方向诊断见 [zero_shear_diagnostics.json](gated_hybrid_vs_driftnet_20261107/zero_shear_diagnostics.json)。

总体分解也与此一致：漂移 OOD 中，DriftNet 的平均线性首尾误差为 **106.0060 px**，gated_hybrid 为 **5.6862 px**；去掉误差中的常数与线性项后，非仿射 MAE 分别为 **4.1795 / 2.0957 px**，后者仍低约 **49.9%**。非仿射指标只用于诊断，没有修改或重新对齐网络输出；它也不能单独证明匹配模块的因果收益。

单幅未知倾角光栅的真实线性结构变化与线性漂移可能不可辨识，模型必须依赖训练先验或额外观测。当前模型得到较小误差说明它更适配当前生成先验，不能推导出任意真实倾斜表面上的唯一正确恢复。**下一步最有价值的公平对照，是用同一套含旋转形貌的数据重训原版 DriftNet，再比较 gated_hybrid。**

## 6. 配对不确定性与复测校验

以下为候选模型减 DriftNet，负值表示候选更好。按形貌分层、按独立干净表面成组配对 bootstrap，每个表面的两条漂移一起重采样，共 20,000 次。区间仅反映固定模型和当前合成表面抽样的不确定性，不包含训练随机种子、模型选择或真实域差异，也没有多重比较校正。

| 划分 | 指标 | 差值 | 95% 区间 |
| --- | --- | --- | --- |
| test_id | dx_mae_px | -28.1751 | [-33.0680, -22.8540] |
| test_id | image_rmse_nm | -9.5825 | [-11.2006, -7.9583] |
| test_drift_ood | dx_mae_px | -25.0958 | [-29.8972, -20.0069] |
| test_drift_ood | image_rmse_nm | -8.8859 | [-11.1311, -6.7500] |
| test_zero | dx_mae_px | -23.8603 | [-28.3500, -19.5167] |
| test_zero | image_rmse_nm | -10.4925 | [-12.6842, -8.3270] |

候选当前复测与上次 GPU 留档逐样本数值指标最大绝对差为 **0.011063576**；按上轮容差 atol=0.002、rtol=0.001，有 **21** 个字段超出，逐项列在 comparison.json 的 audit 中。CPU/GPU 计算差异需结合具体指标审阅；本报告两模型均使用当前 CPU 实测值比较。

这 21 项均为极值或线性项诊断：14 项是 dx_shear_error_across_scan_px、7 项是 dx_max_error_px。三个划分的宏平均 dx MAE 与此前 GPU 留档的绝对差均小于 **0.0001 px**；本次没有宣称逐字段精确复现了此前 GPU 数值，也没有直接混用历史 GPU 值。

两份权重推理前后 SHA256 一致；所有指标有限，样本 ID 完整且配对一致。此外，以原仓库 demo 的相同种子、相同生成函数重现了六个原版 DriftNet 样本，结果均吻合 README（四舍五入值允许 0.015 px 误差）。这是兼容性校验，不是新增统计评测；具体数据见 driftnet_reference_check.json，可运行 `python verify_driftnet_reference.py` 复现。

| 原版 demo 结构 | 原 README MAE (px) | 本次原版 DriftNet MAE (px) |
| --- | --- | --- |
| grating | 0.63 | 0.6295 |
| aperiodic | 0.54 | 0.5370 |
| isolated | 0.19 | 0.1946 |
| holes | 0.70 | 0.6971 |
| steps | 0.16 | 0.1597 |
| fractal | 0.61 | 0.6076 |

另以 **NumPy 独立实现逐行线性插值和指标计算**，重新核对全部 320 个模型×扫描结果；与当前 PyTorch 指标相比，MAE 最大绝对差为 **1.15×10⁻⁵ px**，高度 RMSE 最大绝对差为 **8.91×10⁻⁶ nm**。核查结果存于 [independent_numpy_check.json](gated_hybrid_vs_driftnet_20261107/independent_numpy_check.json)。这可以交叉检查重采样和指标计算，不能独立验证合成数据的物理真实性。

## 7. 纠偏前后可视化

每行依次为 clean GT、raw、DriftNet 纠偏、候选纠偏、GT/预测 dx 曲线。每行高度图使用同一色标；显示数组比例，未按 X/Y 物理像素间距拉伸。前三行取每个漂移类型的配对 MAE 差中位样本，第四行取候选相对基线的最大 MAE 退步，第五行取候选对零漂移的最大高度扰动。这些是明确规则选择的诊断图，不代表独立随机抽样，具体 ID 见 figure_samples.json。

![纠偏前后与位移曲线](gated_hybrid_vs_driftnet_20261107/03_correction_examples.png)

## 8. 后续实验约定与建议

1. 主 baseline 固定为本报告的原版 DriftNet。每次新模型都在相同 manifest、形貌范围、GT 有效掩膜和后处理上与其配对比较，记录权重/代码/数据哈希。历史 v4 baseline 可作为内部消融参照。
2. 保留“原版冻结权重”比较；若要说明结构收益，另设 DriftNet 同数据重训对照，统一在线样本序列、训练预算、损失与验证选模，不能用原版权重替代控制变量实验。至少补多种子。
3. 优先检查分漂移和分形貌的退步、零漂移误改。是否继续使用 gated_hybrid 应依据主任务与保护指标共同决定，不能仅引用它相对第四轮旧 baseline 的 29.8% 提升。
4. 本地 DriftNet/data 只有说明文件，缺少原始真实 AFM 数据，本次未实测真实图。README 的历史真实结果只用于解释训练来源，不能证明候选真实域性能。现有测试也已多轮查看；下一轮应另冻结独立审计集。

默认约定保存于 `configs/benchmark_baseline.json`。重新执行本次对比：

```bash
conda activate afm-exp1
PYTHONPATH=/tmp/afm_comparison_plotting python compare_driftnet.py --device cpu --threads 4
python verify_driftnet_reference.py
```

绘图需要 matplotlib；上面的 PYTHONPATH 指向本机已有临时绘图依赖目录，其他环境请安装 matplotlib 后省略。`compare_driftnet.py` 会重新生成指标、图像和基础报告；本报告第 5.1 节的倾斜机制分析及独立 NumPy 核查说明是基于本次输出追加的解读。其他候选可复用该脚本的 --candidate 数值评估入口，但报告模板中的结构与训练说明需随实际配置更新。

## 9. 复现文件与审计

- [gated_hybrid_vs_driftnet_20261107/comparison.json](gated_hybrid_vs_driftnet_20261107/comparison.json)：完整逐样本指标、聚合指标、bootstrap 与审计。
- [sample_metrics.csv](gated_hybrid_vs_driftnet_20261107/sample_metrics.csv)、[summary.csv](gated_hybrid_vs_driftnet_20261107/summary.csv)、[bootstrap.csv](gated_hybrid_vs_driftnet_20261107/bootstrap.csv)：可进一步统计的原始表。
- [predictions.npz](gated_hybrid_vs_driftnet_20261107/predictions.npz)：按 comparison.json 中 sample_ids 顺序存储的最终 dx。
- [input_hashes.json](gated_hybrid_vs_driftnet_20261107/input_hashes.json)：所用 manifest、NPZ、模型与评分代码哈希。

| 模型 | 权重 SHA256 |
| --- | --- |
| DriftNet | `86221a278b8fb23cd4d3c478258aedb7f461e81c1d2e22c87edb25ed1d69ab6c` |
| gated_hybrid | `1713515e2eb5ae2bb3df3afd0016ecbebc769012762a4c786e5c52d9d9e2d6c5` |

代码依据：`DriftNet/README.md`、`DriftNet/scripts/model.py`、`DriftNet/scripts/train.py`、`afm_exp/model.py`、`afm_exp/objectives.py`、候选 checkpoint 内保存的训练配置。原 DriftNet 权重只保存 step、mae 和 model，未保存完整训练配置或数据指纹；旧训练细节来自随包文档与脚本，不能完成与第四轮同等级的训练溯源审计。
