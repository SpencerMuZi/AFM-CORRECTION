# AFM 横向漂移纠偏：Qwen 大模型微调交接书

更新时间：2026-11-05 23:00，Asia/Singapore。
工程位置：`/home/lichongkai/AFM_DriftCorrection_Exp1`。
本文面向新接手的 Codex，可单独作为任务背景。状态数据采集于 22:58–23:00，
属于时间快照，接手后先复查。

## 1. 接手任务与用户偏好

目标是评估：Qwen 的预训练表征与参数高效微调，能否改善 AFM 横向漂移纠偏的
跨形貌泛化，以及无漂移扫描被错误修改的问题。

用户先前将大模型作为保留方案，要求先调研、不开展实验；本次要求生成交接书，
交给另一个 Codex 接手。**截至本文生成，没有下载 Qwen 权重，没有实现 Qwen
训练代码，也没有进行 Qwen 微调。不要将本文中的建议写成已实现或已验证的结果。**

用户希望代码由自己启动运行，训练要有进度条，支持断点恢复。接手默认先交付
方案、隔离实现、必要验证和准确命令；不要仅因收到本文就启动正式长训练。
环境准备、模型下载、短验证及正式训练的执行范围，以新会话中用户的实际授权为准；
已经明确获得的授权不必重复申请。

用户不喜欢反复确认；在已授权范围内完成可检查的工作，再报告结果。不要擅自
停止现有小模型实验，或改动它们正在读取的代码、环境、权重和数据。

## 2. 当前工程与结果

### 2.1 第一轮小模型已完成

第一轮为 20,000 步，按 val 各形貌平均 dx MAE 选择第 18,000 步权重。

| 划分 | 不纠偏 dx MAE | 第一轮网络 dx MAE | 不纠偏图像 RMSE | 网络图像 RMSE |
|---|---:|---:|---:|---:|
| test_id | 4.337 px | 3.269 px | 4.479 nm | 3.562 nm |
| test_shape_ood | 4.072 px | 4.944 px | 1.829 nm | 2.153 nm |
| test_drift_ood | 6.064 px | 4.400 px | 5.925 nm | 4.740 nm |
| test_zero | 0 px | 1.365 px | 0.233 nm | 1.140 nm |

文件：

- `runs/context_multishape/best.pt`、`last.pt`。
- `runs/eval_context_multishape/all_metrics.json`、逐图 CSV、`previews/`。

误校正在留出形貌上尤其明显：零漂移的 polygon_mesa、rings、mixed 平均被施加
约 5.594、2.748、3.559 px 位移。相反，零漂移周期光栅约 0.089 px。

### 2.2 第二轮小模型消融已由用户启动

位置：`runs/generalization_v2/`。快照中启动器锁仍被持有，combined 仍在训练，
日志约到 11,750 步。其余四组已有完整评测：

| 组别 | 所选 checkpoint 步数 | ID MAE | 形貌 OOD MAE | 漂移 OOD MAE | 零漂移 MAE |
|---|---:|---:|---:|---:|---:|
| baseline | 19,500 | 2.257 | 5.541 | 3.712 | 1.357 |
| aug | 19,000 | 3.436 | 4.284 | 5.343 | 0.465 |
| matching | 18,000 | 3.323 | 5.104 | 4.068 | 1.257 |
| regularized | 12,500 | 3.449 | 4.326 | 5.014 | 0.653 |
| combined | 尚未完成 | — | — | — | — |

表内单位均为 px，取自各组 `evaluation/all_metrics.json`。不能只挑某个好看的
指标宣称获胜：目前增强/正则组减少了零漂移误改，但 ID 或漂移 OOD 存在退步。
Qwen 应面对这些最新对照，而不是只和较弱的第一轮比较。

第二轮统一选择标准为：

```text
selection_score = val_macro_dx_mae_px + 0.5 * val_identity_macro_dx_mae_px
```

identity 验证视图只由 val 的 clean 与其自身噪声构造，不读 test_zero。
各组主预算为 20,000 个训练循环步 × batch 8；正则组有额外视图，计算量不完全相同。
现有 AMP 可能跳过溢出更新，不能仅由循环步数断言有效 optimizer 更新次数；
新实现应另行统计跳过次数。

### 2.3 环境与硬件

账户 conda 位于 `~/miniforge3`，现有环境名 `afm-exp1`：

| 项目 | 已验证状态 |
|---|---|
| Python | 3.12.16 |
| PyTorch | 2.11.0+cu128，CUDA Runtime 12.8 |
| NumPy / Pillow / tqdm | 2.5.4 / 12.3.0 / 4.70.1 |
| GPU | 两张 RTX 4090，每张约 24 GB；实际空闲情况必须现场查询 |
| transformers / peft / accelerate / bitsandbytes / qwen_vl_utils | 当前 `afm-exp1` 中均未安装 |

小模型 CUDA/AMP 检查及 25 项项目测试通过。**这些检查不代表 Qwen 已能运行。**
先前沙箱内看不到 GPU、无法联网，宿主执行环境可以；不要据沙箱报错误判物理
显卡或驱动失效。新的会话仍需遵守其实际权限设置。

## 3. 必须保持的物理定义

这不是通用图像美化，也不是用语言生成一张“看起来平整”的 AFM 图。

- 输入：带独立加性高度噪声的 AFM 数值高度图，float32，单位 nm。
- 尺寸：180 行 × 384 列；x 像素间距 1.0 nm，y 间距 5.5 nm。
- 输出：每行一个横向位移 dx，共 180 个数，单位快轴像素；dy、dz 固定为零。
- GT 的整体横向平移被固定，dx 的逐图均值约为零。
- 只预测坐标变换，最终输出由原始 raw 重采样得到，不生成新的高度像素。
- 不对 GT 或校正结果逐行减均值，不抹除真实慢轴起伏。

```text
raw[y,x]       = clean[y,x - dx[y]] + noise[y,x]
corrected[y,x] = raw[y,x + predicted_dx[y]]
```

重采样复用 `afm_exp.model.warp_rows`，其坐标与采样计算使用 float32。
输入特征归一化不应改变最终输出的高度单位或基线。预测可做整体 dx 去均值，
不能悄悄去掉线性项后仍声称完成了完整 dx 纠偏。

单幅未知表面的真实倾斜/弯曲与漂移可能混淆，无纹理区域也缺少位移证据。
大模型不能保证消除这种不可辨识性。真实迁移最终应考虑有时序、扫描方向或
独立参考约束的数据，不能把本合成测试等同于真实 AFM 计量能力。

## 4. 数据与隔离协议

固定数据总计 564 组，304 个独立干净表面：

| split | 数量 | 用途 |
|---|---:|---|
| train | 256 | 固定样本/排错，不是默认大规模训练来源 |
| val | 64 | checkpoint 及阈值选择 |
| test_id | 64 | 同分布未见表面 |
| test_shape_ood | 72 | 整个形貌族留出 |
| test_drift_ood | 64 | 留出漂移类型 |
| test_zero | 44 | 零漂移误校正 |

正式训练默认在线生成，使用以下 8 类：

```text
periodic_grating, aperiodic_grating, isolated_lines, hole_array,
steps_mesa, fractal, curved_lines, particles
```

留出形貌为 `rings, polygon_mesa, mixed`；漂移 OOD 为 jump、chirp、piecewise。
主对照不把它们混入训练。各 split 不共享相同干净表面；除 test_zero 外，同一
表面通常有两条漂移版本，统计不确定性应按表面聚类，而不是把它们当完全独立。

```text
data/generation_config.json
data/manifests/<split>.jsonl
data/samples/<split>/<sample_id>/sample.npz
```

NPZ 含 `clean, raw, geometry_raw, dx, dy, dz, valid_mask`。
`geometry_raw` 是无噪声几何偏移图；训练图像损失可对它重采样，网络正常输入
仍为带噪 raw。`valid_mask` 是 GT 几何下的保守评分区域。
PNG、comparison.png、Oracle 面板只供观察，不是网络结果或训练输入的数值替代品。

主训练 forward 只允许 raw 和推理时可获得的采集参数。clean、dx、surface_id、
family 名称及漂移类型不能成为推理输入或提示词答案。clean 仅用于监督和明确
标注的训练/验证 identity 视图；不得把真值相关数组拼进图像以泄漏标签。

先复用 `TrainingDataset` 与 `FixedDataset`；若要改数据分布，建立新配置和新
实验名，并为对照使用同样数据。不要重建、覆盖或改写现有 `data/`。

当前清单校验值，接手可用 `sha256sum` 复核：

```text
train.jsonl  6bb6694a787739efa820114bf81bf6a7598e82659795445e192312ca1d3cf01f
val.jsonl    fc6ba3f84edca61efa678582349caf362d9de25b144e2c442bedca619b54a1a4
```

现有测试已用于开发诊断，不能宣称是完全未接触的最终盲测。稳定方法后应增加
新的冻结审计集；测试指标不用于选 checkpoint、调阈值或选择拒绝纠偏策略。

## 5. 模型选择：区分 Qwen3 与 Qwen3-VL

已复核模型作者资料：

- [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 是因果语言模型，不直接接受高度图。
- [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 提供视觉输入。
- [Qwen3 技术报告](https://arxiv.org/abs/2505.09388)与 [Qwen3-VL 技术报告](https://arxiv.org/abs/2511.21631)
  提供各自架构背景，不构成 AFM 定量回归已获验证的依据。

建议先写明路线再实现，避免把纯文本模型当 VLM 使用：

| 路线 | 输入及输出 | 主要问题 |
|---|---|---|
| A：Qwen3-VL + 数值分支 + 连续回归头 | raw 派生视觉输入与数值 patch 特征；直接回归 180 个 dx | 视觉先验较自然，但要处理 processor 缩放、token 对齐和高度量化损失 |
| B：Qwen3-4B + 数值 token 投影 + 连续回归头 | 学习数值 patch/行编码器，将 embeddings 输入文本主干；直接回归 dx | 接口可能更简单，但文本预训练是否适合数值几何完全待验证 |
| C：仅用 Qwen 视觉编码器 | 视觉特征接小回归网络 | 可以作为低成本对照；若语言主干未参与，不得宣称微调了完整 4B VLM |

优先考虑 A；若实现或显存成本不合适，可说明理由后采用 B 或 C，不必为了
“大模型”名义硬上完整语言主干。不要把完整 69,120 个高度值展开成文本，
也不把生成 180 个 JSON 数字的聊天 SFT 当作默认定量回归方案。

## 6. 推荐的结构与工程接口

以下是待实现设计，不是当前已有代码：

```text
raw height (B,1,180,384), nm
    ├─ 数值归一化 + 小型 patch/行编码器 ─────────────┐
    └─ 确定性视觉表示 → Qwen3-VL 特征/隐藏状态 ────┤
                                                  ↓
                           带坐标信息的融合与逐行 decoder
                                                  ↓
                                      dx (B,180), float32
                                                  ↓
                              warp_rows(original_raw, dx)
```

设计要点：

1. 数值分支保留高度精度和原坐标。VLM 视觉分支若需要 RGB/8-bit，只作为表征输入；
   归一化参数与生成方式写入配置，不能让渲染色标、图中文字或文件名泄漏标签。
2. 记录 processor 的 resize/padding、patch/merge 网格与原图的对应关系。
   180 行并不等于 180 个 vision tokens，不能直接 reshape hidden states。
   可用 180 个带原始 y 坐标的 row queries 交叉注意力读取特征，或显式插值对齐。
3. x/y 物理像素间距不同。若表征分支改变分辨率，要明确 dx 最终仍为原始快轴像素，
   测试物理圆形、倾斜边缘和位移反射的坐标一致性。
4. B 路线要检查因果 attention 对行序列信息的限制；可用读取所有 token 的回归
   decoder，或另设双向/反向视图对照。不要盲目改 attention mask 破坏预训练接口。
5. 推理用一次特征前向与连续回归，不需要生成思维链或自回归输出数字。
6. 必须记录实际使用哪些主干、哪些层训练、总参数和可训练参数。自然图像或文本
   预训练能否改善本任务，属于待实验验证的假设。

建议暴露 `forward_dx(raw, acquisition_metadata=None) -> Tensor[B,180]`。
为了复用现有评测，可额外包装 `forward(raw) -> [dx]`；如果有真实多阶段估计，
再返回对应的多个阶段。**不要伪造三个相同输出并称之为三阶段。**

注意现有 `training_loss` 将阶段权重写成 `(.3,.6,1.)`。
若只有一个输出，直接复用会只乘 0.3。因此单阶段模型应在新模块里实现明确的
阶段权重/损失系数，不能因为接口能运行就悄悄改变监督强度。

## 7. LoRA / QLoRA 的起始方案

先做显存与梯度可运行性验证，再决定 LoRA 或 QLoRA，不默认全参数微调。

- [LoRA 原论文](https://arxiv.org/abs/2106.09685)：冻结主干，训练低秩参数。
- [QLoRA 原论文](https://arxiv.org/abs/2305.14314)：冻结量化主干，训练低秩适配器。
- [PEFT 量化训练官方文档](https://huggingface.co/docs/peft/en/developer_guides/quantization)：
  包含 4-bit、NF4、double quantization 与 `prepare_model_for_kbit_training` 的说明。
- [Qwen3-VL 官方微调目录](https://github.com/QwenLM/Qwen3-VL/tree/main/qwen-vl-finetune)
  提供模型适配参考，但其聊天/多模态 SFT 训练不能直接替代本任务的几何回归目标。

建议起始值，仅作待验证候选，不是已证明最优：

| 设置 | 候选 |
|---|---|
| 主干 | 精确固定模型 ID 和 revision；先单卡单任务 |
| 量化 | QLoRA 可尝试 NF4 + double quantization，先验证该架构与软件栈支持 |
| 计算 dtype | GPU 支持时尝试 BF16；高度与采样坐标仍用 float32 |
| LoRA | r=8 或 16，alpha=2r，dropout=0.05 |
| 目标模块 | 先列出实际模块名，再明确选择主干 attention 投影；避免误适配所有视觉/回归模块 |
| 学习率 | adapter 候选 2e-5，新投影/回归头候选 1e-4，分参数组记录 |
| 单卡 batch | micro-batch=1，accumulation=8，effective batch=8 |
| 优化器 | 只接收明确 requires_grad=True 的参数，记录各组参数量 |
| 节省显存 | 控制 token 数、gradient checkpointing；训练时检查 use_cache 设置 |
| 验证 | 至少复用第二轮统一标准，同时单独报告两个 MAE 项 |

采用量化准备函数后，要再次检查数值编码器和回归头未被意外冻结；必要时使用
`modules_to_save` 或显式保存它们。不要用包住整个主干的 `no_grad` 抹掉 LoRA
梯度，也不要通过整体转 dtype 意外反量化全部权重。

显存说明：4B 的 BF16 权重数据量约 8 GB；4-bit 权重理论数据量约 2 GB，均不含
激活、视觉分支、量化元数据、优化器和临时张量。单张 24 GB 卡是否够用尚未实测。
小模型的“每卡三任务”配置不能直接套用到 Qwen；先每卡一个实例，实测后再决定。
两张 24 GB 卡也不自动等于一个无需配置的 48 GB 训练设备。

## 8. 训练目标、对照与阶段

### 8.1 连续监督

基本目标沿用：位移 Smooth L1、一阶差分误差、有效区归一化图像误差、梯度误差。
图像项重采样无噪声 `geometry_raw`，正常输入仍为带噪 raw。
可独立消融 identity 和反射等变约束，不要一开始同时改模型、数据与全部损失。

identity 视图可复用 `identity_input(batch)`，即 `clean + (raw - geometry_raw)`。
验证保持各组同一构造方式；GT clean 不能作为普通测试样本的模型输入。

只报告“看起来更平滑”不合格；主要看几何误差和真实高度保留。

### 8.2 最小公平对照

至少规划以下三组，先判断收益来自何处：

1. 同样数值编码器与回归头，去掉 Qwen 分支。
2. 固定 Qwen 表征，只训练新增模块。
3. 相同输入/新增模块，加 LoRA 或 QLoRA。

若比较 LoRA 与 QLoRA，要明确量化差异和预算。若数值分支从小模型初始化，记录
来源 checkpoint，并给对照同样初始化，避免把它的能力归到 Qwen。

小模型基线要采用相同数据、损失和验证标准，或明确声明差异。统计主输入样本数、
optimizer steps、额外视图、总 GPU 时间和峰值显存；同样 20,000 steps 不代表
相同训练成本。无溢出跳过时，effective batch=8、20,000 optimizer steps 对应
160,000 主样本；应同时记录实际消费样本数和跳过更新次数，不能把 micro-step
错算为 optimizer step，也不能只比较 step 数而隐藏额外样本预算。

### 8.3 工作阶段

1. 读取本文、源码及最新小模型结果，确认模型路线和新会话执行范围。
2. 在独立环境与模块中实现数据接入、模型、连续回归头、LoRA 和序列化。
3. 无 optimizer 更新的检查：完整尺寸前向/反向、dtype、模块梯度、物理符号、
   保存重载一致性、归一化和 token 对齐、显存测量。模型下载本身按用户授权执行。
4. 仅在用户要求实验时，进行训练集上的小样本过拟合排错及短预算试验；
   这时应明确说明已更新权重，不能继续叫“零更新预检”。
5. 固定方法后执行正式对照与多种子评测，保留完整结果，即使大模型没有收益。

不要等价地把前向能跑、loss 下降或单张示例好看当作泛化成功。

## 9. 复用哪些代码，需要新增哪些代码

先读这些文件：

| 文件 | 用途 |
|---|---|
| `SERVER_CODEX_HANDOFF.md` | 最初实验定义；其“未训练”状态属于历史 |
| `reports/泛化改进调研与实验方案.md` | 第一轮诊断、论文与小模型第二轮设计 |
| `configs/experiment.json`、`data/generation_config.json` | 数据物理尺度和形貌划分 |
| `afm_exp/synthesis.py`、`augmentation.py` | 程序生成和现有训练增强 |
| `afm_exp/dataset.py` | 固定与在线数据、绝对样本序号复现 |
| `afm_exp/model.py` | 当前小模型与 `warp_rows` |
| `afm_exp/objectives.py` | 损失、identity、统一指标计算 |
| `train.py`、`evaluate.py`、`predict_csv.py` | 当前训练、评测和 CSV 推理流程 |
| `run_ablations.py`、`summarize_ablations.py` | 小模型并发启动与结果汇总 |

`evaluate.py` 和 `predict_csv.py` 硬编码构造 `DriftCorrector`，不能直接加载 Qwen
adapter。`evaluate_loader` 则接收通用模型接口，包装好输出后可以复用。
不要拿旧的小模型 optimizer/state_dict 作为 Qwen 的 resume checkpoint。

建议新增独立文件，以下名称**尚不存在，是待交付清单**：

```text
afm_qwen/                 数值编码、Qwen 适配、融合、回归、保存加载
configs/qwen/            固定版本、输入、LoRA、数据、优化器、预算配置
requirements-qwen.txt    经验证并固定的依赖
train_qwen.py            训练/--preflight/--resume/进度条
evaluate_qwen.py         四个固定 split、逐图 CSV、JSON、网络预测 PNG
predict_qwen_csv.py      单幅数值 CSV 推理，检查尺寸和物理间距
tests/test_qwen_*.py     几何、梯度、token 对齐、保存加载及恢复检查
reports/qwen/            设计、环境、兼容性与结果报告
runs/qwen_<variant>/     适配器、新模块、优化器、日志、验证
```

现有小模型仍在读取工程。优先只新增独立模块，不升级它的环境、不修改它的公共
接口、不重新格式化整个仓库。不假定当前目录一定支持新建 Git worktree；需要时先查。

## 10. 环境、版本与运行要求

建议在账户 conda 中另建 `afm-qwen`，不要直接在 `afm-exp1` 批量升级 transformers
或 PyTorch。参考的组件包括 torch、transformers、peft、accelerate、bitsandbytes、
safetensors；选择 VL 路线时按官方接口补齐 processor 相关依赖。
这些组件的组合尚未验证，应检查官方文档后固定兼容版本及模型 revision。
不要把模型卡中的历史最低版本要求当作当前完整兼容性证明。

现有环境及 GPU 的只读检查命令：

```bash
cd /home/lichongkai/AFM_DriftCorrection_Exp1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate afm-exp1
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
tail -n 10 runs/generalization_v2/combined_seed20261104/train_log.csv
sha256sum data/manifests/train.jsonl data/manifests/val.jsonl
```

模型权重缓存使用用户账户下的独立位置；记录模型 ID、revision、processor 版本、
量化配置、缓存路径、依赖版本和加载方式。不把 Hugging Face token 写入源码或日志。
单卡设备分配要明确；不要将推理用的自动设备分派当作已经实现的多卡训练方案。

新训练命令必须由接手者在代码完成后实际核验。下面只是目标接口示例，
**当前不能直接执行，因为这些 Qwen 脚本和配置尚未实现**：

```bash
# 待实现并验证后，提供类似接口：
# CUDA_VISIBLE_DEVICES=0 python train_qwen.py --config configs/qwen/qlora.json --preflight --output reports/qwen/preflight
# CUDA_VISIBLE_DEVICES=0 python train_qwen.py --config configs/qwen/qlora.json --output runs/qwen_qlora --progress always
# CUDA_VISIBLE_DEVICES=0 python train_qwen.py --config configs/qwen/qlora.json --output runs/qwen_qlora --resume runs/qwen_qlora/last
# CUDA_VISIBLE_DEVICES=0 python evaluate_qwen.py --checkpoint runs/qwen_qlora/best --output runs/eval_qwen_qlora
```

长任务提供 tmux 等保活方式；现有终端进程不能通过新建 tmux 自动迁入。
每个实验日志和输出独立；训练阶段进度条要显示 optimizer step、micro-step/
accumulation 状态、loss、验证分数、速度、ETA，避免用户误判总步数。

恢复需要保存并核对：base revision、adapter、新数值分支/回归头、processor 与
归一化、optimizer/scheduler/scaler、RNG、绝对样本序号及已完成的 optimizer step。
checkpoint 应原子写入。无 checkpoint 的中断目录保留后从头跑，已有 checkpoint
恢复，配置冲突报错；不要静默覆盖。小模型启动器已有这种处理，可参考思路。

## 11. 评测、验收与交回材料

checkpoint 使用 val 及 val identity 选择，原则上沿用第二轮分数定义；不同标准必须
明确记录并给公平对照。测试评测保留原 GT mask，不通过扩大预测无效区域降低误差。

交回以下内容：

- 可运行的独立代码、固定依赖和模型 revision、逐组启动/恢复/评测命令。
- LoRA adapter 与完整新增模块，足以在新进程中重新加载复现预测。
- 零更新预检报告及真实训练日志，分别说明是否做过 optimizer 更新。
- 实际样本预算、参数量、GPU 时间、峰值显存、单图推理延迟。
- 四个 split 的 `all_metrics.json`、逐图 CSV、各形貌汇总、网络输出 PNG。
- dx MAE、中位数、逐图 MAE 的 P90、超过 2 px 比例、线性/非线性误差、
  图像 RMSE、几何 RMSE、Oracle 插值参考和 Rq 偏差。
- 与不纠偏、第一轮、第二轮最新小模型的比较；明确正负收益和各组计算差异。

2 px 仅是诊断阈值；PNG 必须标明网络预测，不把 Oracle 当模型效果。
尤其检查 test_zero 的位移和图像变化。若只改善 ID 却损害形貌 OOD 或零漂移，
不能总结为“泛化提升”。若只训一个种子，明确这是初步结果。

没有足够收益也应交回结论，不为了使用大模型继续扩大没有依据的实验预算。

## 12. 给接手 Codex 的开场任务

可以直接使用以下说明启动新会话：

> 请先读取 QWEN_FINETUNING_HANDOFF.md，并复查小模型消融的最新状态。
> 在独立模块和独立 conda 环境中，设计 Qwen3-VL-4B 或 Qwen3-4B 的参数高效适配，
> 用连续回归头预测逐行 dx，保留数值高度和固定几何重采样。
> 先给出具体架构取舍并落地可检查代码、必要验证和启动命令；正式训练由我运行。
> 不停止现有任务，不覆盖原权重和固定测试集，不以聊天生成数字代替默认回归方案。
> 如实际环境或软件接口与文档不同，请依据官方资料修正并记录，不照抄未验证命令。

本文生成时仅新增交接文档及入口链接，没有安装大模型依赖、下载权重或启动训练。
