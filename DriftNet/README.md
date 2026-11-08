# DriftNet：AFM 扫描漂移校正

AFM 逐行成像，扫描过程中的漂移会让每一行横向错位。DriftNet 不做图像到图像的恢复，而是回归每行的 X 漂移量（180 个数），校正本身是精确重采样。包里同时有一个不含学习参数的互相关基线（下称 classical）。

方法、实验和局限的完整说明见 `docs/DriftNet_tech_report_solo.docx`，建议先读第 3、5 节。

## 1. 先跑 demo（不需要数据，CPU 上几秒钟）

```bash
pip install -r requirements.txt
python demo.py
```

demo 为 6 种结构各生成一幅带已知漂移的合成扫描，用两种方法估计漂移，打印误差，并把图写到 `demo_out/demo_synthetic.png`。预期的图见 `docs/demo_synthetic_expected.png`。默认种子下，用 `--cpu` 得到的结果是：

| 结构 | 漂移峰峰值 (px) | classical 误差 (px) | DriftNet 误差 (px) |
|---|---:|---:|---:|
| grating | 20.2 | 0.87 | 0.63 |
| aperiodic | 27.2 | 0.73 | 0.54 |
| isolated | 1.7 | 0.43 | 0.19 |
| holes | 18.1 | 115.60 | 0.70 |
| steps | 5.5 | 1.53 | 0.16 |
| fractal | 14.6 | 5.16 | 0.61 |

这只是一组样本，只用来确认环境正常，不能当作方法的评测结果。classical 的失败是双峰的：要么锁定，要么滑掉整整一个周期，换个 `--seed` 数字可能变化很大。正式的统计结果用 `scripts/eval_generalize.py` 跑。

demo 的漂移曲线是手工设定幅度的参数模型，不是训练时用的、由实测曲线拟合的采样器。

有真实数据后，可以跑单幅扫描：

```bash
python demo.py --csv data/1st/image_artifacts/2023-05-00-02-44-39_raw.csv \
               --gt  data/1st/image_artifacts/Corrected_2023-05-00-02-44-39.csv
```

## 2. 真实数据

**包里不含数据**，向导师索取 `1st_Data.zip` 和 `2nd_Data.zip`，然后解压并生成 classical 校正结果：

```bash
unzip 1st_Data.zip -d data/1st
unzip 2nd_Data.zip -d data/2nd
python scripts/run_pipeline.py data/2nd out/2nd_corrected   # 约半分钟
```

`out/2nd_corrected` 是 `train.py` 和 `eval_generalize.py` 的前置依赖：漂移先验来自其中的 `drift_curves.npz`，真实结构裁片来自其中的 `tif/`。

数据分两批：

- **第 1 批**：3 幅带标注的扫描（raw、仅去 Z 漂移、校正后）。
- **第 2 批**：68 幅原始扫描，没有真值。

## 3. 复现结果

```bash
python scripts/eval_real.py                                   # 3 幅真值上的精度
python scripts/eval_generalize.py --ckpt out/driftnet_x.pt --n 128   # 各结构族的泛化
```

`eval_real.py` 的预期输出（存档在 `results/eval_real.json`）：

| 方法 | 平均 RMSE (nm) | 平均 SSIM |
|---|---:|---:|
| classical | 1.047 | 0.973 |
| DriftNet | 1.092 | 0.971 |

与 classical 在 68 幅原始扫描上的漂移曲线平均差异为 0.102 px。泛化表的存档在 `results/eval_gen_*.log`。

重新训练（需要 GPU，训练和评测脚本里写死了 `cuda`）：

```bash
python scripts/train.py --steps 25000 --eval-every 2000 --out out/my_x.pt
python scripts/train.py --steps 12000 --eval-every 2000 --exclude holes fractal --out out/my_heldout.pt
```

步数和评测间隔是从 `results/train_*.log` 推出来的，其余参数日志没有记录，这里用默认值，所以不保证逐位复现。按日志，25000 步约 3.3 小时。

## 4. 权重

| 文件 | 说明 |
|---|---|
| `out/driftnet_x.pt` | 主模型，只估计 dx，25000 步训练中选出第 16000 步。demo 和 `eval_real.py` 默认用它 |
| `out/driftnet_heldout.pt` | 训练时留出 holes 和 fractal 两族，用来测对没见过结构的泛化 |
| `out/driftnet_xy.pt` | 带 dy 头的早期版本。`eval_generalize.py` 不加 `--ckpt` 时默认用它，要复现报告的表请显式传 `--ckpt` |

## 5. 代码结构

| 文件 | 作用 |
|---|---|
| `scripts/model.py` | DriftNet 网络和代价体 |
| `scripts/synthesis.py` | 结构生成器和前向模型，训练数据来自这里 |
| `scripts/drift_model.py` | 由实测曲线拟合的漂移采样器 |
| `scripts/measure_xdrift.py`, `deshear.py` | classical 估计器和校正流程 |
| `scripts/train.py`, `eval_real.py`, `eval_generalize.py` | 训练和评测 |
| `scripts/run_pipeline.py`, `export_corrected.py` | 批量校正和导出 |
| `scripts/nfi_io.py`, `csv_to_tif.py`, `survey.py`, `contact_sheet.py`, `plot_drift.py` | 读数据、格式转换、查看数据 |

## 6. 可以接着探索的方向

下面都来自技术报告第 5、6 节，那里有详细论证。前四条有一个共同的根源：classical 同时是对比基线、漂移先验的来源、模型选择的标准，也是干净结构图的来源。

1. **换 checkpoint 选择标准（T1）。** 现在按“与 classical 的一致度”选模型，所以模型只会被选得像 classical，选不出比它更好的。可以改成按 3 幅真值的 RMSE 选，或者两种都存下来分开报告。这是报告认为最可能改变结论的一条，改动也最小，建议从这里开始。
2. **漂移先验不独立（T2）。** 训练用的漂移曲线就是 classical 的输出，它的系统偏差会被继承。可以放宽采样器的参数部分，看精度是否下降；也可以用正交扫描对做独立的漂移测量。
3. **“真实裁片”这一族是 classical 的不动点（T3）。** 这些图本来就由 classical 校正，所以它在这一行的成绩偏乐观。可以换独立途径校正的结构，或者把这一行从汇总中去掉。
4. **真值太少（T4）。** 监督完全来自合成数据，真实数据上的独立验证只有 3 幅图。行内漂移、针尖形状变化、扫描器非线性都不在前向模型里。
5. **逐行去均值会抹掉慢轴形貌（T5）。** 这在光栅上是精确的，但对慢轴方向有起伏的结构会损失真实信号。需要等有这类扫描时再验证。
6. **classical + DriftNet 混合方案。** classical 的失败是双峰且可检测的，所以“先用 classical，检测到失败再回退到 DriftNet”可能比单用任一方法都好。报告里还没有测试过。

报告 4.6 节列了已经试过但不奏效的做法，比如在这种光栅的单幅扫描上恢复 dy，动手前先看一下，可以少走弯路。

## 注意

- 报告 3.5 节写“训练 16000 步”，实际是训练 25000 步、第 16000 步最优，以 `results/train_x.log` 为准。
- `train.py` 的默认 `--steps` 是 6000，不是报告用的值，复现时要显式指定。
