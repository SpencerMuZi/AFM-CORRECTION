# AFM 单图漂移纠偏数据集 v2

依据 12.04 规划。A 是圆形凸点阵列，B 是平行线格栅，C 是交错圆孔阵列。三张 JPG 用来确定形貌、排列和外观，模拟结果为数值高度矩阵。A、B 图片缺少物理标尺，配置中的物理视场、节距和高度为模拟假设。C 的视场和排布参考图片中的刻度，深度范围是模拟参数。X 幅值参考历史开发范围，Y 幅值和最大梯度是本轮模拟设定。

| 划分 | 每类母表面数（全量配方） | 每个母表面的扫描 | 每种漂移设置的全量扫描数 |
| --- | ---: | --- | ---: |
| 训练 | 1,024 | 4 个独立的连续随机角度 | 12,288 |
| 验证 | 128 | 0° 与 90° | 768 |
| 测试 | 128 | 0° 与 90° | 768 |

以 `validation_report.json` 的实际数量为准。每个 NPZ 提供 X 和 XY 两种观测，同一观测的两种设置共用干净表面、快轴漂移和测量噪声。每组 0°/90° 扫描共用母表面及方形物理视场，独立生成位移和噪声。原始数组为 180×384 像素，两个像素间距分别记录。预览将数组按方形物理视场显示。

## 查看与读取

- `previews/clean_x_xy.png` 展示三类形貌的无漂移原图、X 漂移和 XY 漂移。每行共用色标和长度标尺。
- `previews/examples/` 提供九张单独的 PNG，`previews/selection.json` 记录它们对应的 NPZ、可视化高度范围、角度和漂移幅值。
- `previews/morphologies.png` 把 JPG 形貌参考和 0°、90° 模拟示例并排展示。
- `train/manifest.jsonl`、`validation/manifest.jsonl`、`test/manifest.jsonl` 每行指向一个 NPZ，记录母表面、扫描角、随机种子、单位和指标。各划分的 `surfaces.jsonl` 保存母表面参数。固定角度划分的 `pairs.jsonl` 每行指向一组扫描对。
- `experiment_views.json` 给出八个配置的漂移字段、训练和验证的形貌过滤及共同测试集。训练时按允许的形貌均衡抽样，按记录的暴露量设定每轮预算。留出折需要在允许的训练集合内随机循环抽样以匹配总预算。
- `real_afm_68/original_csv/` 收录 68 份经源哈希核验的原始实测 CSV。实测清单保留以 m 表示的原单位、视场和仪器快扫方向标签。CSV 列与行的间距按头信息计算，实验适配时需确认相对仪器的轴向。该批图缺少独立漂移真值。

## NPZ 的物理约定

| 字段 | 含义 |
| --- | --- |
| `clean`、`raw_x`、`raw_xy` | 无噪声干净高度、带 X 漂移观测、带 XY 漂移观测，单位 nm |
| `dx_nm`、`dy_x_nm`、`dy_xy_nm` | 逐原始扫描行的漂移真值，单位 nm，X 设置的 Y 位移为零 |
| `valid_mask_x`、`valid_mask_xy`、`valid_mask_common` | 干净网格上的观测支撑区域及两设置的交集 |
| `observed_y_x_nm`、`observed_y_xy_nm` | 各原始扫描行实际观察到的局部慢轴位置 |
| `pitch_nm`、`fov_nm`、`local_to_world`、`angle_deg` | 列/行间距、物理视场、局部坐标到样品坐标的矩阵与角度 |

局部 X 对应列，Y 对应行。采集在局部 `x - dx[row]`、`y - dy[row]` 处读取表面。校正先对逐行慢轴位置求逆，再在得到的原始行位置插值快轴漂移，对原观测做二维重采样。评分统一去除全局平移。模拟清单保存每张图用真值重采样的几何 RMSE，用来区分有限像素采样和插值带来的残差。

```python
import json
from pathlib import Path
import numpy as np

root = Path("dataset_v2")
with (root / "train/manifest.jsonl").open() as stream:
    record = json.loads(next(stream))
with np.load(root / record["arrays"]) as sample:
    raw = sample["raw_xy"]
    clean = sample["clean"]
    dx_nm, dy_nm = sample["dx_nm"], sample["dy_xy_nm"]
    mask = sample["valid_mask_xy"]
```

从工程根目录以已安装 NumPy、SciPy 和 Pillow 的环境复现。

```bash
python -m main_experiments.v7.generate_dataset --output /path/to/new/dataset_v2
```

生成器先写临时目录、完成校验，再发布为目标目录。固定种子与数据清单哈希见 `generation_config.json`、`provenance.json`。文件级 NumPy 数组 SHA-256 见各扫描清单。数据阶段使用真值回放检查采样几何，方法训练和 Ophus 求解属于后续实验。
