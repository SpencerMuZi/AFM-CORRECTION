# ICME v7 正式实验

命令从仓库根目录执行。激活包含 PyTorch、Transformers、PEFT、bitsandbytes 和扫描漂移校正依赖的环境后，运行 `export AFM_PYTHON="$(command -v python)"`。默认从 Hugging Face 解析并锁定 Qwen 权重修订，使用工程下的 `.cache/huggingface` 缓存。离线服务器可用绝对路径设置 `AFM_QWEN_BASE`。

## 八条单配置命令

每行启动该配置的数值和 Qwen 两条路线，完成训练后逐一扫描模拟测试集和全部 68 张实测图。单独执行其中任意一行即可。将一次提交的多个配置写进同一个命令，可共享 GPU 队列。

| 配置 | 漂移 | 留出 |
| --- | --- | --- |
| 1 | X | 全形貌 |
| 2 | XY | 全形貌 |
| 3-A | X | 圆形凸点 |
| 3-B | X | 平行线栅 |
| 3-C | X | 交错圆孔 |
| 4-A | XY | 圆形凸点 |
| 4-B | XY | 平行线栅 |
| 4-C | XY | 交错圆孔 |

```bash
bash main_experiments/v7/run.sh --configs 1
bash main_experiments/v7/run.sh --configs 2
bash main_experiments/v7/run.sh --configs 3-A
bash main_experiments/v7/run.sh --configs 3-B
bash main_experiments/v7/run.sh --configs 3-C
bash main_experiments/v7/run.sh --configs 4-A
bash main_experiments/v7/run.sh --configs 4-B
bash main_experiments/v7/run.sh --configs 4-C
```

## tmux 双卡批量运行

### 一次提交正式的 18 个任务

```bash
tmux new -s afm-v7-18 -c "$PWD" 'bash main_experiments/v7/run.sh --configs all --include-orthogonal --gpus 0 1 --slots 2'
```

八个配置各提交数值和 Qwen 两项任务，共 16 项学习任务。两张 GPU 各最多同时执行两项学习任务，每项训练后自动完成模拟和实测评估。Ophus 的 X、XY 各作为一项 CPU 任务，与 GPU 队列并行运行，默认每项四个 CPU worker。两套正交结果分别复用于同漂移设置的所有留出折。可用 `--orthogonal-workers` 调整每项的 worker 数。添加 `--dry-run` 打印全部任务。

调度器优先读取 `nvidia-smi` 的空闲显存和 UUID。NVML 无法使用而 PyTorch 可以访问 GPU 时，改由 CUDA 读取显存，此时 `--gpus` 对应 PyTorch 可见编号。调度日志会显示使用的查询方式。

### 提交训练子集

```bash
tmux new -s afm-v7 'bash main_experiments/v7/run.sh --configs 1 2 3 --gpus 0 1 --slots 3'
tmux new -s afm-v7-six 'bash main_experiments/v7/run.sh --configs 1 2 3-A --gpus 0 1 --slots 3'
tmux new -s afm-v7-all 'bash main_experiments/v7/run.sh --configs all --gpus 0 1 --slots 3'
```

上面三行任选一行使用同一组卡。`3` 展开成 3-A/B/C，第一行共提交十个学习任务。第二行提交六个。 `all` 提交十六个。每张物理 GPU 最多三个任务，其中最多两个 Qwen。显存按 Qwen 7,800 MiB、数值 4,800 MiB 和每卡保留 1,800 MiB 做调度估算，剩余显存不足时任务留在队列。估算可通过 `--qwen-mib`、`--numeric-mib`、`--reserve-mib` 调整。若服务器峰值显存超过估算，可用 `--slots 2 --qwen-slots 1` 重跑同一条命令以降低并发。使用 `--dry-run` 展开命令，无需 CUDA。

```bash
bash main_experiments/v7/run.sh --configs 3-C --method numeric --phase train --gpus 0
bash main_experiments/v7/run.sh --configs 3-C --method qwen --phase evaluate --gpus 1
```

默认产物在 `main_experiments/v7/runs/<配置>/<方法>/`。调度日志在 `runs/logs/`，运行目录保存配置、模型和环境版本、逐 epoch 验证结果、`best.pt`、`last.pt` 及状态。中断后重跑同一命令，从最近完整 epoch 恢复。相同设置的已完成训练会跳过。各任务独立退出，一个任务报错后队列继续，全部结束后调度器返回非零状态。GPU 预约由本工程调度器协调。其他项目占用 GPU 时按实际空闲显存等待。

## 正式训练设置

- 单种子 `20261205`，当前扩充版数据每轮 28,464 次样本曝光，每组 6 个 epoch，每个模型共 170,784 次曝光、21,348 次 AdamW 更新。两种模型按相同 seed 读取相同样本顺序，留出折在两类已见形貌内等量循环抽样。checkpoint 只依据已经过形貌过滤的完整模拟验证集选定，X 用 `Δx` MAE 宏平均，XY 用二维端点误差宏平均。
- 数值路线采用 Gated-DC v6。历史同一合成测试集上，v4 到 v6 的位移 MAE 为 1.9213 到 1.8987 nm，高度 RMSE 为 2.1689 到 2.1319 nm。本轮保留 v6 的 Gated-DC 匹配、ConvNeXt 专家、斜率融合和受约束的逐行残差。各折从随机初始化独立训练，融合候选的斜率和证据沿用 v6，训练时对两个候选的快轴输出加辅助监督。XY 使用同一专家的第二条逐行输出预测慢轴。历史 checkpoint 不参与初始化。历史对照使用同一批合成样本。
- Qwen 路线默认使用 Qwen3-VL-4B-Instruct，NF4 量化语言主干，BF16 计算，视觉编码器冻结，语言注意力的线性投影加 LoRA。回归头基于视觉 token 和原始扫描行坐标输出物理位移。视觉视图按原生像素做高度归一化并填充到 patch 对齐，多模态主干不接收第二张图。两模型的回归和二维校正使用该扫描的像素间距。如需统一使用 2B，首次运行前设置 `AFM_QWEN_BASE=Qwen/Qwen3-VL-2B-Instruct`。已有 4B 输出的情况下，另用 `--run-root main_experiments/v7/runs_2b` 发起完整的单独批次。
- 每个模型对 768 个模拟测试扫描和 68 张实测线栅保存轨迹、纠偏图、支持掩膜和逐图 CSV。模拟固定评分区按真值支持和最大注入位移预先确定。覆盖不足单独登记，仍对固定评分区计算有限的边界延拓高度误差。实测保留原尺寸，以同一固定物理内区比较法向边缘残差、局部同极性边缘节距 MAD 和节距中位数变化。实测评价几何变化，漂移真值来自模拟数据。

## 传统法、单卡计时和汇总

Ophus 使用已有逐行正交求解器。将 v2 的原生矩形栅格重采样到同物理视场的等间距方形网格，按端点轴向转换 90° 扫描，再把求得的逐行位移映射回各自原生扫描。每种漂移设置求解 384 对，逐图对照和双输入融合输出各有一张表。

```bash
afm_python="${AFM_PYTHON:-python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/icme2027-v7-mpl

"$afm_python" -m main_experiments.v7.orthogonal --mode both --workers 8

bash main_experiments/v7/run.sh --configs all --phase profile --gpus 0 --slots 1

"$afm_python" -m main_experiments.v7.report
```

训练任务全部结束后单独执行计时命令，使两种学习模型使用同一张空闲卡。计时从内存里的原始高度开始，包含张量搬运、模型预处理、推理、重采样和回传。每次使用 batch=1，预热 12 个样本，正式测量固定的 96 个样本。Ophus 单列两次输入和 CPU 求解时间。汇总输出在 `runs/report/`，包括模拟主表、按角度结果、留出折配对变化、实测几何汇总、推理成本、模拟及实测纠偏样例。 `status.json` 列出尚缺的配置或阶段。
