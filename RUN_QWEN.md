# Exp2 运行命令

所有命令在 `/home/lichongkai/AFM_DriftCorrection_Exp2` 执行。正式训练尚未运行。
本服务器已完成安装、固定权重下载、18 项单元检查和五组完整模型零更新预检。
现在可直接 `source scripts/activate_qwen.sh`，然后运行第 2 节排错或第 3 节预实验。
实测结果见 [安装验证报告](reports/qwen/安装验证报告.md)。第 1 节保留给重建环境使用。

## 1. 独立环境、下载与预检（本服务器已完成）

```bash
cd /home/lichongkai/AFM_DriftCorrection_Exp2
bash scripts/setup_qwen_env.sh
source scripts/activate_qwen.sh
nvidia-smi
python scripts/download_qwen.py --config configs/qwen/pilot_lora_seed20261104.json

# 每条完整 4B 预检都只 forward/backward/保存重载，不更新 optimizer。
bash scripts/preflight_qwen.sh 0 numeric
bash scripts/preflight_qwen.sh 0 frozen
bash scripts/preflight_qwen.sh 0 lora
```

安装环境位于 `Exp2/.envs/afm-qwen`；模型缓存位于 `Exp2/.cache/huggingface`。
下载约 8.9 GB 权重，另需环境、缓存和实验输出空间。独立安装不会升级 afm-exp1。
预检报告写入带时间戳的 `reports/qwen/preflight_*`。LoRA 报告中应有 backbone adapter
的非零梯度、72 个图像 token、输出 `[1,180]`、重载误差与真实显存数据。
若某张 GPU 被其他任务占用，改命令中的 GPU 编号；每张卡只安排一个新 Qwen 任务。

## 2. 8 样本排错（实际更新权重）

```bash
python run_qwen_suite.py --stage overfit --gpu 0 --variants numeric lora
```

200 optimizer steps，只使用固定 train 前 8 幅，不读取测试集评测。
可以先观察 `runs/qwen/overfit/*/train_*.jsonl` 中训练 curve loss 是否下降。
它是排错，不是正式模型或最终科学比较。

## 3. 三组预实验（推荐首先跑这一阶段）

每组 1,000 optimizer steps，共 8,000 主样本，仅 val 选权重。
开两个终端或 tmux 窗口；在每个窗口中重新 `source scripts/activate_qwen.sh`。

终端 A：

```bash
cd /home/lichongkai/AFM_DriftCorrection_Exp2
source scripts/activate_qwen.sh
python run_qwen_suite.py --stage pilot --gpu 0 --variants numeric lora
```

终端 B：

```bash
cd /home/lichongkai/AFM_DriftCorrection_Exp2
source scripts/activate_qwen.sh
python run_qwen_suite.py --stage pilot --gpu 1 --variants frozen
```

完成后查看验证汇总：

```bash
python summarize_qwen.py
```

运行中有 optimizer step/累积状态/loss/速度/ETA 进度条。验证输出 val、identity 和
selection_score。启动器再次执行同一命令，会检查并恢复 last，已完成训练跳过。
没有 checkpoint 的中断目录会改名保留再从头跑，不静默覆盖。

## 4. 三种子正式对照

在预实验确认值得继续、并固定方法后执行。每组每种子从头训练 20,000 optimizer steps，
160,000 主样本；默认种子 20261104、20261105、20261106。每组结束自动评测四个 test split。
主三组共 9 次训练，不会自动承接预实验权重。

终端 A：

```bash
python run_qwen_suite.py --stage formal --gpu 0 --variants numeric lora
```

终端 B：

```bash
python run_qwen_suite.py --stage formal --gpu 1 --variants frozen
```

随后：

```bash
python summarize_qwen.py
```

只想先跑一个正式种子可加 `--seeds 20261104`，需把结果称作单种子初步结果。
后续完整命令会跳过该种子已完成的任务并补跑其他种子。

## 5. 单组启动、恢复与评测

```bash
CUDA_VISIBLE_DEVICES=0 python train_qwen.py \
  --config configs/qwen/formal_lora_seed20261104.json \
  --output runs/qwen/formal/lora_seed20261104 --progress always

# 中断后，保持相同配置、源码与依赖，恢复同一输出目录的 last。
CUDA_VISIBLE_DEVICES=0 python train_qwen.py \
  --config configs/qwen/formal_lora_seed20261104.json \
  --output runs/qwen/formal/lora_seed20261104 \
  --resume runs/qwen/formal/lora_seed20261104/last --progress always

# 评测输出需为空目录；每张固定测试图均保存数值预测和 NETWORK PNG。
CUDA_VISIBLE_DEVICES=0 python evaluate_qwen.py \
  --checkpoint runs/qwen/formal/lora_seed20261104/best \
  --output runs/qwen/formal/lora_seed20261104/evaluation_manual
```

手动命令和启动器选一种使用，不要同时写同一个输出目录。若要验证中断恢复，可在
新实验第一次启动时加 `--stop-after 10`，再去掉该参数并加 `--resume .../last`；
这会实际训练 10 步，仍保留完整原始调度，不能叫零更新预检。

## 6. BF16 显存不足时的成对量化路线

```bash
bash scripts/preflight_qwen.sh 0 frozen4bit
bash scripts/preflight_qwen.sh 0 qlora
python run_qwen_suite.py --stage pilot --gpu 0 --variants frozen4bit qlora
```

两组在同一张卡依次运行。通过预实验后，对应正式命令：

```bash
python run_qwen_suite.py --stage formal --gpu 0 --variants frozen4bit qlora
```

量化只针对语言主干线性层，视觉保持 BF16。需要真实 CUDA 预检确认 bitsandbytes
兼容性；不得把 BF16 frozen 与 QLoRA 的差异直接解释为纯粹微调收益。

## 7. 单幅高度 CSV 推理

把 `raw.csv` 换成真实输入路径，CSV 无标题、180×384，数值单位 nm。

```bash
CUDA_VISIBLE_DEVICES=0 python predict_qwen_csv.py \
  --checkpoint runs/qwen/formal/lora_seed20261104/best \
  --input raw.csv --output runs/qwen/prediction_example \
  --x-pitch-nm 1.0 --y-pitch-nm 5.5
```

输出 `dx_px.csv`、`corrected_nm.csv`、`sampling_in_bounds.csv` 和采集/变换元数据。
边界之外沿用 border padding；采样范围文件供查看边界可靠性，不用于缩小测试评分 mask。

## 8. 长任务保活与检查

先进入 tmux 再运行上面的启动命令，例如：

```bash
tmux new -s afm-qwen
```

在 tmux 内启动任务，`Ctrl-b d` 离开，`tmux attach -t afm-qwen` 回看。
新 tmux 不会接管已在其他终端运行的任务。当前目录所有脚本的 `--help` 可查看完整参数。

详细的调研、结构、数据隔离、成本比较与验收标准见 [实验方案](reports/qwen/实验方案.md)。
