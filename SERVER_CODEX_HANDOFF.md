# AFM 实验一 服务器 Codex 交接

日期：2026-11-05。

## 接手目标

在 NVIDIA GPU 上训练纠偏网络 C，验证程序生成的多形貌数据能否支持横向漂移纠偏。先完成实验一；只有实验表明程序形貌多样性不足，再考虑生成网络 G。

工程目录：`AFM_DriftCorrection_Exp1/`。本工程可独立运行，不依赖原 DriftNet 目录或旧权重。详细使用说明见 `README.md`。

迁移文件为同级的 `AFM_DriftCorrection_Exp1_portable.tar.gz` 和 `.sha256` 校验文件。本交接 MD 是后补文件，请单独一起上传，放进解压后的工程目录；原压缩包未更新。

## 当前状态

- 已完成代码、数据、可视化与固定训练/验证/测试划分。
- 564 组样本，304 个独立干净表面，2,572 张 PNG；CSV 与 NPZ 数值一致性、表面隔离和生成可复现检查均通过。
- 8 项测试通过；两种编码器的完整尺寸 CPU 前向/反向通过。
- **没有正式训练，没有更新权重，没有训练后的精度结果。CUDA/AMP 尚未在 NVIDIA GPU 上验证。**

检查记录在 `reports/`；形貌总览在 `data/previews/morphology_overview.png`。

## 实验定义

只预测每行横向位移 **dx**，dy、dz 固定为零。输入含加性高度噪声，GT 和校正输出保留真实高度，不逐行减均值。网络预测位移后做重采样，不生成图像像素。

- 图像尺寸：180×384；像素间距：x=1.0 nm、y=5.5 nm。
- 高度单位 nm；dx 单位像素。
- 前向：`raw[y,x] = clean[y,x-dx[y]] + noise`。
- 纠偏：`corrected[y,x] = raw[y,x+predicted_dx[y]]`。
- PNG 仅供观察；训练读取数值数据。对照图中的 Oracle 使用真值位移，**不是网络结果**；评价排除无效边界。

| 划分 | 样本数 | 用途 |
|---|---:|---|
| train | 256 | 固定训练样本或排错 |
| val | 64 | 选择 checkpoint |
| test_id | 64 | 同分布新表面 |
| test_shape_ood | 72 | 留出形貌 |
| test_drift_ood | 64 | 留出漂移类型 |
| test_zero | 44 | 检查无漂移时的误校正 |

训练形貌有光栅、孤立线、孔阵列、台阶、粗糙面、曲线和颗粒等 8 类；留出环状结构、多边形台面、混合形貌 3 类。不同划分不共享同一干净表面。

默认 **在线生成训练样本**，不是只反复训练磁盘上的 256 组。固定验证和测试数据不要重建或混入训练。

## 服务器执行

复用服务器合适的 Python/CUDA 环境；依赖见 `requirements.txt`。若需安装 PyTorch，按服务器驱动选择 CUDA 构建，参考 `README.md`。本地检查环境为 Python 3.12、PyTorch 2.15.0，不要求服务器盲目复制该版本。

以下从解压后的工程根目录执行，无需 smoke run：

```bash
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python train.py --output runs/context_multishape
python evaluate.py --checkpoint runs/context_multishape/best.pt --output runs/eval_context_multishape
```

默认配置：CUDA、AMP、batch 8、workers 4、20,000 步、学习率 3e-4，每 500 步验证；见 `configs/train.json`。显存不足可降低 `--batch-size`，共享内存受限可设 `--workers 0`，记录实际配置。GPU 时间和显存尚未测量。

按 val 的各形貌平均 dx MAE 选择 `best.pt`，保存 `last.pt` 和优化器状态。恢复使用 `--resume runs/context_multishape/last.pt`，并保持原配置及输出目录。已有非空输出目录不会被静默覆盖。

如需验证多形貌训练的收益，在主实验完成后，用相同预算执行光栅训练对照，并评测同一固定测试集：

```bash
python train.py --train-families periodic_grating aperiodic_grating --output runs/context_grating_only
python evaluate.py --checkpoint runs/context_grating_only/best.pt --output runs/eval_context_grating_only
```

## 需要交回的结果

保留权重、训练日志、实际环境与配置、`all_metrics.json`、逐图 CSV 和网络预测对照 PNG。用一份简短结果报告说明：

1. 是否完成训练，最佳验证步数和误差是多少。
2. 四个测试划分及各形貌的 dx MAE、P90、失败率、图像 RMSE 和 Rq 偏差。
3. 相比不纠偏是否改善，零漂移样本是否被错误修改；如已做光栅对照，多形貌训练是否带来收益。

不要用测试集选择 checkpoint。单图中真实倾斜与线性漂移可能混淆，无纹理区也缺少位移证据；结合线性/非线性误差分析，不能将合成测试通过解释为“所有真实形状都能纠偏”。本实验不要求直接迁移到尺寸、像素间距不同的真实 NFI 扫描。
