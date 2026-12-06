# AFM-CORRECTION

ICME 2027 AFM 单图漂移纠偏实验代码。V7 比较 Gated-DC v6 数值模型和 Qwen3-VL-4B-Instruct，在 X 和 XY 漂移设置下运行全形貌与逐类留出实验，并使用 Ophus 正交双扫作为模拟对照。

## 运行

使用 Linux、Python 3.12 和支持 CUDA BF16 的 PyTorch 环境。当前训练环境使用 PyTorch 2.11.0 和 torchvision 0.26.0 的 CUDA 12.8 构建。安装这两项后，安装 [其余 Python 依赖](requirements.txt)。

将扩充版 AFM 数据放在仓库根目录下的 `dataset_v2/`。训练读取其中的 `experiment_views.json`、数据清单、NPZ 和实测原始 CSV。Qwen 基础权重由 Hugging Face 提供，也可通过 `AFM_QWEN_BASE` 指向本地模型目录。

在已激活的环境与仓库根目录中执行以下命令。它会列出 16 个学习任务和两套 CPU 正交任务。

```bash
export AFM_PYTHON="$(command -v python)"
bash main_experiments/v7/run.sh --configs all --include-orthogonal --gpus 0 1 --slots 2 --dry-run
```

移除 `--dry-run` 即可提交正式任务。每个配置的启动方法、日志和评估见 [运行说明](main_experiments/v7/RUNNING.md)。

## 数据与代码

- [正式配置](main_experiments/v7/formal.json) 和训练、评估、调度入口位于 `main_experiments/v7/`。
- [数据格式](main_experiments/v7/DATASET_README.md)、[生成入口](main_experiments/v7/generate_dataset.py) 和 [扩充入口](main_experiments/v7/rebuild_expanded.py) 用于复现模拟数据。完整生成依赖三张参考 JPG、旧版母表面清单和 68 份原始实测 CSV，由数据持有人另行提供。
- `afm_benchmark/` 保存数值模型和共享几何组件。`comparison_experiments/v6/reports/orthogonal_20261120/ophus_reference.py` 提供本轮复用的正交方法接口。
- 数据、权重、缓存及运行产物均由仓库之外的存储提供。

历史的 Qwen3-VL 和 DINOv2 迁移实验见 [微调大模型分支](https://github.com/SpencerMuZi/AFM-CORRECTION/tree/%E5%BE%AE%E8%B0%83%E5%A4%A7%E6%A8%A1%E5%9E%8B)。
