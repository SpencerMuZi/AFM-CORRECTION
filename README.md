> **数值模型分支｜2026-11-08**
> 本分支独立维护实验一的数值纠偏模型：DriftNet baseline、匹配模块与行上下文改进、第五轮三种子实验及完整测试报告。
> 最新入口：[第五轮测试总结](reports/第五轮多种子测试报告_20261108.md)、[上传范围与复现说明](docs/数值模型分支说明.md)。
> 数据主体与训练运行目录保留在实验服务器；本仓库保留生成代码、固定清单、实验配置、报告与图表。

# AFM 多形貌横向漂移纠偏 实验一

**第五轮 36 个模型训练与 38 个冻结 checkpoint 的测试复测已完成。**
见 [第五轮多种子测试报告（2026-11-08）](reports/第五轮多种子测试报告_20261108.md)：
`gated_dynamic_context` 的 ID / 漂移 OOD MAE 为 **1.5358 / 2.6351 px**，
相对三种子 gated_control 降低 **20.5% / 15.3%**，3/3 种子同时改善；
但仅 2/3 种子通过全部验证约束，零漂移 MAE 均值略增，**本轮无方案满足全部联合目标**。
本次重新推理 6,080 个模型×扫描实例，与原评估数值一致，并完成独立 NumPy 评分核对。

第五轮方案为 12 个方案 × 3 种子（36 任务）。
包含同数据重训 DriftNet、gated_hybrid 对照，以及动态门控、重叠 NCC、行上下文、行注意力、双尺度匹配和 identity 保护实验。
两张 GPU 每卡 3 个任务，自动排队；选模同时约束已知漂移、开发漂移与零漂移误差。
方案、论文来源、达标规则与命令见 [第五轮多种子结构优化方案](reports/第五轮多种子结构优化实验方案_20261107.md)。
`bash run_drift_v5.sh dry-run` 查看 36 个任务；使用 `tmux new-session -A -s afm_v5` 进入会话，
显存充足时可共享正在使用的 GPU；默认要求每卡剩余至少 16 GiB，不限制利用率。
本轮每卡新增三个任务的短程实测已通过，可在 tmux 前台运行 `bash run_drift_v5.sh run`；中断后加 `--resume`。

**后续新实验的主 baseline 统一为原版 DriftNet**：
`DriftNet/out/driftnet_x.pt`，使用其原生 `prep` 和整幅网络推理。
默认协议记录在 [`configs/benchmark_baseline.json`](configs/benchmark_baseline.json)。
第四轮配置中名为 `baseline` 的模型是独立重实现的历史对照，与原版 DriftNet 不同。
候选模型应与 DriftNet 使用相同测试图、形貌范围、GT 有效掩膜和几何重采样评分；
现有冻结权重比较与同数据重训的结构消融应分别报告。
实测对照见 [gated_hybrid 与 DriftNet 对比报告](reports/gated_hybrid与DriftNet对比报告_20261107.md)。
160 幅共同测试中，未见漂移 MAE 为 DriftNet **27.884 px**、gated_hybrid **2.788 px**。
原版六个 demo 已复现；其在当前旋转形貌上存在将真实倾斜当作漂移的问题。
这属于现有权重的迁移比较，结构收益还需同数据重训 DriftNet 后检验。
运行 `python compare_driftnet.py --device cpu --threads 4` 可重新进行本次冻结模型比较；绘图需 matplotlib。

**第四轮 12 组未见漂移泛化实验已全部完成，并独立复测全部冻结模型。**
最新结果见 [第四轮训练与测试总结](reports/第四轮漂移泛化训练总结_20261107.md)：
`gated_hybrid` 的未见漂移 MAE 为 2.788 px，本轮 baseline 为 3.970 px；零漂移误改仍需改善。
实验设计见 [第四轮方案](reports/第四轮漂移泛化实验方案_20261107.md)，
`bash run_drift_v4.sh summary` 可重新汇总保存的开发验证与测试指标。

**第三轮 12 组开发实验已全部完成，每组 20,000 步、40 次验证。**
见 [最新训练总结（2026-11-07）](reports/训练总结报告_20261107.md) 和
[30 页纠偏前后对比汇总 PDF](reports/第三轮纠偏前后对比汇总_20261107.pdf)。
本轮使用六类训练形貌、两类内部留出，仅评估 val；不能当作最终三类形貌的独立测试。
设计与启动命令见 [第三轮调研与实验方案](reports/第三轮泛化调研与实验方案_20261106.md)。
已完成 [双 GPU 实测](reports/第三轮GPU实测_20261106.md)：两张 RTX 4090 每卡三个任务、
batch 8、workers 2、AMP，12 组各 30 步全部通过，整卡采样显存峰值每卡约 11.3 GiB。

这个独立实验先用程序生成干净高度表面、已知漂移及带偏差扫描，再训练纠偏网络 C。目标是检验多形貌合成训练能否改善不同形貌、未见形貌和未见漂移类型上的横向纠偏。当前不训练生成网络 G。

**第一轮及第二轮五组消融的训练与四个测试划分评测均已完成。** 结果、逐形貌诊断与限制见 [训练总结报告（2026-11-06）](reports/训练总结报告_20261106.md)；论文调研、消融配置、Qwen 保留方案和并行命令见 [泛化改进调研与实验方案](reports/泛化改进调研与实验方案.md)。最新小模型结果以总结报告为准，本报告不包含 Qwen 微调实验。数据总量约 1.1 GB，已生成 CSV、float32 NPZ、PNG 及固定划分清单。原来的 `项目资料/DriftNet` 没有修改，新目录可独立复制到 NVIDIA 机器。

同级的 `AFM_DriftCorrection_Exp1_portable.tar.gz` 为迁移包，配有 `.sha256` 校验文件；解压后从本目录继续操作。迁移包不包含本机虚拟环境或训练产物。后续需要重新打包时，可执行 `python package_transfer.py --output ../AFM_DriftCorrection_Exp1_new.tar.gz`。

## 最先查看的文件

- [第三轮总结与前后对比图册](reports/训练总结报告_20261107.md)：12 组指标、完整训练轨迹、开发泛化取舍、零漂移误改及 30 页实际推理对比。
- [纠偏前后对比总图册（PDF）](reports/纠偏前后对比图册_20261106.pdf)：16 页，含中文导读、总览、误差图、真实/预测位移曲线、五模型对比和真实物理比例；样本指标与位移 CSV 已内嵌。
- `data/previews/morphology_overview.png`：11 类形貌总览，每对为干净 GT 和带偏差扫描。
- `data/previews/代表样本索引.md`：每种形貌的代表样本路径。
- `data/samples/<split>/<sample_id>/comparison.png`：干净图、带偏差图、已知位移的 Oracle 重采样参考和漂移曲线。
- `reports/data_validation.json`：全数据检查结果。
- `reports/preflight_context/preflight.json` 与 `reports/preflight_row_disk/preflight.json`：两种编码器的 CPU 前向/反向检查记录。
- `reports/unit_tests.log`：坐标符号、形貌保留、网络梯度、序列化、数据加载和脚本入口测试。

**Oracle 面板不是网络预测。** 它把已知 GT 位移用于无噪声的偏移图，展示重采样能够达到的参考水平。两次插值本身会有误差，因此 Oracle 图也不一定与 GT 完全相同。所有 PNG 仅供观察，训练读取 NPZ 中的数值高度。

## 实验范围

第一阶段只估计每行横向位移 dx。dy 和 dz 保留字段但固定为零；噪声是独立的加性高度噪声。当前没有模拟针尖卷积、反馈迟滞、行内非线性或所有真实 AFM 伪影。这能先检验“改变形貌后，逐行横向纠偏是否仍成立”。

全流程保留真实慢轴高度变化，没有对 GT 或校正输出逐行减均值。网络输入包含全局归一化高度、逐行归一化高度和横向梯度三个通道；逐行归一化仅是其中一个特征分支。

单幅未知表面的真实倾斜和线性剪切漂移可能无法区分。本实验的 dx 标签包含合成剪切分量，是在给定形貌/漂移先验下的监督任务，不构成任意真实表面可唯一纠偏的证明。评测额外区分线性剪切误差与去除仿射分量后的非线性误差。无纹理区域也缺少直接位移证据。

## 数据规模与隔离

默认尺寸为 **180 行 × 384 列**。像素间距 x=1.0 nm，y=5.5 nm；高度单位 nm，dx 单位快轴像素。形貌在物理 nm 坐标上旋转和构造，然后注入逐行漂移。PNG 默认按数组像素比例显示，所以物理圆形可能在图中显得扁；需要物理外观时使用带 physical_aspect 后缀的代表图。

| 划分 | 样本数 | 独立干净表面数 | 用途 |
|---|---:|---:|---|
| train | 256 | 128 | 固定训练集、数据检查与 disk 模式训练 |
| val | 64 | 32 | 独立验证，按形貌平均的 dx MAE 选 checkpoint |
| test_id | 64 | 32 | 同分布但未见的表面 |
| test_shape_ood | 72 | 36 | 整个形貌族留出 |
| test_drift_ood | 64 | 32 | 留出跳变、chirp、分段漂移 |
| test_zero | 44 | 44 | 无漂移的形貌，检查误校正 |
| 合计 | **564** | **304** | 每个非零测试划分的表面均不与训练重用 |

除 test_zero 每表面只有一条零漂移扫描外，其余每个表面配两条独立采样的漂移。train、val 和 test_id 还以 15% 概率含零漂移；test_zero 全部零漂移。不同划分通过独立种子命名空间和表面 SHA256 检查避免相同表面泄漏。所有划分先确定表面身份，再生成漂移版本。

8 类训练形貌：周期光栅、非周期光栅、孤立线、孔/柱阵列、台阶、分形粗糙面、曲线条纹、颗粒。3 类留出形貌：环状结构、多边形台面、颗粒与孔阵列混合。混合形貌测试组合泛化，其组成特征并非完全未知。

**正式训练默认 source=online。** 8 类训练形貌由程序按样本序号持续生成，避免仅记住磁盘上的 256 个样本。默认 20,000 步 × batch 8，共请求 160,000 个在线训练样本；不读取任何测试形貌。固定验证/测试集始终不变。source=disk 则反复使用已导出的 256 个训练样本，适合排错或小规模对照，不宜将其理解为大数据训练。

## 文件格式

```text
AFM_DriftCorrection_Exp1/
  configs/experiment.json       形貌、分辨率、漂移、噪声与固定数据规模
  configs/train.json            NVIDIA 训练配置
  afm_exp/                     生成器、网络、数据加载、损失、评测、绘图
  generate_data.py              离线生成全部数据
  validate_data.py              数据全检，不需要 PyTorch
  train.py                     正式训练或 --preflight
  evaluate.py                  固定测试集评测
  predict_csv.py               训练后单幅 CSV 推理
  tests/                       训练前检查
  data/
    generation_config.json
    summary.json
    manifests/<split>.jsonl
    surfaces/<split>/<surface_id>/
      clean.csv                干净高度图，可被两个漂移版本共享
      clean.png
      metadata.json
    samples/<split>/<sample_id>/
      sample.npz
      raw.csv
      drift.csv
      raw.png
      clean_same_scale.png
      valid_mask.png
      comparison.png
      metadata.json
    previews/
  reports/                     本次执行的检查结果
```

`sample.npz` 包含 clean、raw、geometry_raw、dx、dy、dz、valid_mask。前三项为 float32 高度图，geometry_raw 仅含几何偏移、不含噪声。valid_mask 为 bool，表示执行 GT 几何纠偏后可评分的保守有效区域；白色 PNG 为有效区。

CSV 以 `#` 注释记录单位，可用 `numpy.loadtxt(path, delimiter=',')` 读取。drift.csv 列顺序为 row、dx_px、dy_px、dz_nm、dx_nm。所有清单均使用相对于 data 目录的路径，复制文件夹后无需修改绝对路径。

坐标符号统一为：

```text
raw[y,x]       = clean[y,x-dx[y]] + noise[y,x]
corrected[y,x] = raw[y,x+predicted_dx[y]]
```

训练前向模拟和网络重采样已做 NumPy/PyTorch 交叉检查。边界以边缘值填充，在有效掩膜外不作为真实观测评价。

## 在 NVIDIA 机器上准备环境

账户级 conda 安装可直接运行以下脚本。它将 Miniforge 安装到 `~/miniforge3`，创建
Python 3.12 环境 `afm-exp1`，安装 CUDA 12.8 构建的 PyTorch、NumPy 和 Pillow，
初始化 Bash 的 conda 命令，并检查 CUDA/AMP 前向反向计算。需要在可联网且能访问
GPU 的服务器终端中执行，不需要 sudo：

```bash
bash install_conda_env.sh
source ~/miniforge3/etc/profile.d/conda.sh
conda activate afm-exp1
```

安装日志和环境检查分别保存在 `reports/conda_install.log`（本次安装）及
`reports/conda_setup/`。训练启动脚本会自动识别该账户环境，并在训练成功后评测：

```bash
bash run_training.sh
# 从最近的 last.pt 恢复：
RESUME=1 bash run_training.sh
```

以下为手动创建虚拟环境的替代方法。

建议使用 Python 3.11 或 3.12。以下命令从本目录执行；不依赖原工程，也无需下载真实 AFM 数据。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt
```

Windows PowerShell 的激活命令为 `.venv\Scripts\Activate.ps1`。然后根据 NVIDIA 驱动和系统，在 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择对应 CUDA 构建并执行页面命令。本实验只需要 torch，不需要 torchvision 或 torchaudio；requirements.txt 记录了完整依赖范围，但不替你选择 CUDA 构建。

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python validate_data.py
python -m unittest discover -s tests -v
python train.py --preflight --output runs/preflight_gpu
```

GPU preflight 检查实际 CUDA 和 AMP 路径，只进行一次前向/反向计算，不调用 optimizer.step，也不保存模型权重。**本次本地已验证 CPU 路径；CUDA 显存占用、AMP 和速度应在 NVIDIA 机器用这条命令确认。**如果显存不足，预检及训练同时指定 `--batch-size 4` 或 `--batch-size 2`。如果多进程共享内存受限，可使用 `--workers 0`。

## 正式训练命令 留给 NVIDIA 机器执行

```bash
python train.py --output runs/context_multishape
```

默认设置：CUDA、AMP、batch 8、4 个数据 worker、AdamW、学习率 3e-4、20,000 步，每 500 步验证。主模型约 29.3 万参数。按独立 val 集各形貌 dx MAE 的平均值选择 best.pt，另保存 last.pt、优化器/调度器状态、日志和环境信息。测试集不参与 checkpoint 选择。

```bash
# 中断后用相同配置继续；从最近一次验证保存点恢复。
python train.py --output runs/context_multishape --resume runs/context_multishape/last.pt

# 固定磁盘数据版本，作为对照。
python train.py --source disk --output runs/context_disk

# 相同形貌覆盖、采用逐行编码器，检查二维上下文的贡献。
python train.py --encoder row --output runs/row_multishape

# 相同网络、仅用两种光栅训练，检查形貌覆盖的贡献。
python train.py --train-families periodic_grating aperiodic_grating --output runs/context_grating_only

# 可选重复种子；验证和测试数据保持不变。
python train.py --seed 20261105 --output runs/context_multishape_seed2
```

恢复时拒绝与 checkpoint 不同的数据/训练配置，防止无意更换实验。在线样本由绝对样本序号决定，恢复及改变 worker 数量不改变对应样本；CUDA grid_sample 的反向计算仍可能有非确定性，见 [官方说明](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html)。显卡上的耗时和显存没有在本机测量，不作承诺。

损失为三阶段位移 Smooth L1、位移一阶差分误差、有效区内归一化图像误差和梯度误差。图像损失重采样无噪声 geometry_raw，输入仍是带噪 raw，避免要求坐标变换消除随机噪声。纠偏输出不逐行拉平、不进行学习式像素重绘。

## 训练后评测

```bash
python evaluate.py --checkpoint runs/context_multishape/best.pt --output runs/eval_context_multishape
```

默认评测 test_id、test_shape_ood、test_drift_ood、test_zero，导出逐图 CSV、按形貌汇总 JSON 和实际网络输出对照图。报告 dx MAE、中位数、P90、每图 MAE 超过 2 px 的比例、线性/非线性误差、图像 RMSE、几何 RMSE、Oracle 插值参考和 Rq 粗糙度偏差。2 px 是诊断阈值，并不等于 AFM 计量合格线。

对各训练对照使用同一套固定测试集和同样训练预算。若只看 test_id 提升而 test_shape_ood/zero 恶化，不能宣称整体泛化更好。test_zero 的真值 dx 全为零，它的 MAE 就是模型对真实形貌施加了多少不必要位移。真实数据的泛化仍需独立参考验证。

## 训练后单幅 CSV 推理

```bash
python predict_csv.py --checkpoint runs/context_multishape/best.pt --csv data/samples/test_id/test_id__hole_array__0000__d00/raw.csv --input-unit nm --x-pitch-nm 1.0 --y-pitch-nm 5.5 --output runs/single_csv
```

输出 corrected_x_nm.csv、predicted_dx_px.csv、valid_mask.csv 和原图/纠偏 PNG。它只做 X 几何纠偏，保持高度基线。为避免静默改变物理尺度，当前单图入口要求输入行列数及像素间距与训练一致；原始 NFI 图像通常尺寸不同，需要重新配置并生成相应训练数据，不能直接缩放后当作相同采集条件。

## 扩充或重新生成数据

```bash
python generate_data.py --config configs/experiment.json --output data_regenerated
python validate_data.py --data data_regenerated --output reports/data_regenerated_validation.json
python train.py --data data_regenerated --output runs/regenerated
```

生成器拒绝覆盖非空目录。增大固定数据规模、修改像素间距或行列数时，编辑一份配置后生成到新目录。当前网络要求行数至少 65，生成器保守要求列数至少 64；实际最大位移必须小于列数的三分之一。若日后发现程序形貌覆盖不足，再引入 G，并保持这些固定测试集及评测协议用于判断 G 是否提高 C 的泛化。

## 实现来源

网络采用原 DriftNet 的逐行位移回归、多间隔 FFT 相关和三阶段细化思路，在本目录内独立整理实现；增加了二维编码器选项、完整高度输入和独立合成监督。本实验没有加载旧权重，也不复用传统方法的伪标签、漂移 PCA 或真实裁片，避免验证与原传统基线绑定。
