"""Compare a frozen AFM candidate with the project default DriftNet baseline.

No training. Native input preprocessing, shared resampling and metric code.
Writes a reproducible Markdown report, per-sample metrics, curves, and figures.
"""
import argparse
import hashlib
import importlib.util
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from afm_exp.dataset import FixedDataset, read_manifest
from afm_exp.model import DriftCorrector, warp_rows
from afm_exp.factory import build_model
from afm_exp.objectives import evaluate_loader
from make_v4_training_report import summarize_samples, write_csv

ROOT = Path(__file__).resolve().parent
SHARED = ('periodic_grating', 'aperiodic_grating', 'isolated_lines',
          'hole_array', 'steps_mesa', 'fractal')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Capture(nn.Module):
    def __init__(self, network, legacy=None):
        super().__init__()
        self.network, self.legacy = network, legacy
        self.predictions = []

    def forward(self, raw):
        if self.legacy is None:
            stages = self.network(raw)
        else:
            stages, dy = self.network(self.legacy.prep(raw[:, 0]))
            if dy is not None:
                raise ValueError('The baseline must be the X-only DriftNet')
        self.predictions.append(stages[-1].detach().cpu().numpy())
        return stages


def build_models(args, baseline):
    path = ROOT / baseline['implementation']
    spec = importlib.util.spec_from_file_location('original_driftnet_model', path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    ck = torch.load(ROOT / baseline['checkpoint'], map_location='cpu', weights_only=False)
    # Legacy X checkpoint has no saved cfg. Strict loading checks reconstruction.
    cfg = ck.get('cfg', {})
    original = legacy.DriftNet(**cfg)
    original.load_state_dict(ck['model'], strict=True)
    if original.use_dy:
        raise ValueError('Expected driftnet_x.pt, not the historical XY checkpoint')
    ck2 = torch.load(args.candidate, map_location='cpu', weights_only=False)
    candidate = build_model(ck2['model_config'])
    candidate.load_state_dict(ck2['model'], strict=True)
    audits = {}
    for name, net, checkpoint, weight in (
        ('DriftNet', original, ck, ROOT / baseline['checkpoint']),
        (args.name, candidate, ck2, args.candidate),
    ):
        audits[name] = {
            'checkpoint': str(weight.resolve().relative_to(ROOT)),
            'sha256': sha(weight), 'step': checkpoint['step'],
            'parameters': sum(p.numel() for p in net.parameters()),
            'config': cfg if name == 'DriftNet' else ck2['model_config'],
        }
        if not all(bool(torch.isfinite(x).all()) for x in net.state_dict().values()):
            raise ValueError(f'Nonfinite weight: {name}')
    # Confirm both implementations use the project's correction sign convention.
    test = torch.arange(72, dtype=torch.float32).reshape(1, 1, 6, 12)
    shift = torch.linspace(-1, 1, 6)[None]
    torch.testing.assert_close(legacy.warp_rows(test, shift), warp_rows(test, shift))
    return {'DriftNet': Capture(original, legacy), args.name: Capture(candidate)}, audits


def bootstrap(reports, records, name, draws=20000):
    rng = np.random.default_rng(20261107)
    output = []
    for split, manifest in records.items():
        left = {r['id']: r for r in reports[name]['splits'][split]['samples']}
        right = {r['id']: r for r in reports['DriftNet']['splits'][split]['samples']}
        families = sorted({r['family'] for r in manifest})
        strata = {}
        for family in families:
            surfaces = sorted({r['surface_id'] for r in manifest if r['family'] == family})
            strata[family] = (surfaces, rng.integers(0, len(surfaces), (draws, len(surfaces))))
        for metric in ('dx_mae_px', 'image_rmse_nm'):
            arrays, deltas = [], []
            for family in families:
                surfaces, indices = strata[family]
                differences = np.array([
                    np.mean([left[r['id']][metric] - right[r['id']][metric]
                             for r in manifest if r['surface_id'] == surface])
                    for surface in surfaces])
                arrays.append(differences[indices].mean(1))
                deltas.append(differences.mean())
            distribution = np.mean(arrays, axis=0)
            output.append({'split': split, 'metric': metric,
                           'comparison': f'{name} - DriftNet', 'delta': float(np.mean(deltas)),
                           'lower_95': float(np.percentile(distribution, 2.5)),
                           'upper_95': float(np.percentile(distribution, 97.5)),
                           'draws': draws, 'surfaces': sum(len(v[0]) for v in strata.values())})
    return output


def figures(args, reports, stats, records, predictions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ('DriftNet', args.name)
    colors = ('#D47735', '#168B80')
    splits = list(records)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, title in zip(axes, ('macro_mae_px', 'rmse_nm'), ('Lateral dx MAE (px)', 'Height image RMSE (nm)')):
        x = np.arange(len(splits))
        for offset, name, color in zip((-.18, .18), names, colors):
            values = [stats[name][s][metric] for s in splits]
            bars = ax.bar(x+offset, values, width=.36, label=name, color=color)
            ax.bar_label(bars, fmt='%.3f', fontsize=8)
        ax.set_xticks(x, ['ID', 'Drift OOD', 'Zero'])
        ax.set_title(title); ax.legend(); ax.set_ylim(0, ax.get_ylim()[1]*1.15)
    fig.tight_layout(); fig.savefig(args.output/'01_metrics.png', dpi=170); plt.close(fig)

    split = 'test_drift_ood'
    samples = {n: {r['id']: r for r in reports[n]['splits'][split]['samples']} for n in names}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, title in zip(axes, ('dx_mae_px', 'image_rmse_nm'), ('OOD dx MAE by family (px)', 'OOD image RMSE by family (nm)')):
        families = sorted({r['family'] for r in records[split]})
        for offset, name, color in zip((-.18, .18), names, colors):
            vals = [np.mean([r[metric] for r in samples[name].values() if r['family']==f]) for f in families]
            ax.bar(np.arange(len(families))+offset, vals, width=.36, label=name, color=color)
        ax.set_xticks(np.arange(len(families)), families, rotation=55, ha='right', fontsize=8)
        ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(args.output/'02_ood_families.png', dpi=170); plt.close(fig)

    chosen = []
    # Per drift type, choose the median paired MAE difference; also show largest
    # candidate regression and strongest zero-drift disturbance, not just wins.
    for kind in ('jump', 'chirp', 'piecewise'):
        pool = [r for r in records[split] if r['drift_kind'] == kind]
        pool.sort(key=lambda r: samples[args.name][r['id']]['dx_mae_px']-samples['DriftNet'][r['id']]['dx_mae_px'])
        chosen.append((split, pool[len(pool)//2], f'{kind}: median paired MAE difference'))
    worst = max(records[split], key=lambda r: samples[args.name][r['id']]['dx_mae_px']-samples['DriftNet'][r['id']]['dx_mae_px'])
    chosen.append((split, worst, 'OOD: largest candidate MAE regression'))
    zero = {r['id']: r for r in reports[args.name]['splits']['test_zero']['samples']}
    worst_zero = max(records['test_zero'], key=lambda r: zero[r['id']]['image_rmse_nm']-zero[r['id']]['no_correction_image_rmse_nm'])
    chosen.append(('test_zero', worst_zero, 'Zero: largest candidate height disturbance'))
    fig, axes = plt.subplots(len(chosen), 5, figsize=(17, 3.2*len(chosen)))
    selections = []
    for row, (split, record, reason) in enumerate(chosen):
        index = next(i for i, r in enumerate(records[split]) if r['id'] == record['id'])
        with np.load(args.data/record['npz'], allow_pickle=False) as z:
            clean, raw, dx = z['clean'], z['raw'], z['dx']
            corrected = [warp_rows(torch.tensor(raw)[None,None], torch.tensor(predictions[n][split][index])[None])[0,0].numpy() for n in names]
        lo, hi = np.percentile(clean, (.5, 99.5))
        for ax, img, title in zip(axes[row,:4], (clean, raw, *corrected), ('Clean GT', 'Raw', *names)):
            ax.imshow(img, cmap='afmhot', vmin=lo, vmax=hi, aspect='auto')
            ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        axes[row,0].set_ylabel(f'{reason}\n{record["family"]}', fontsize=9)
        ax = axes[row,4]
        ax.plot(dx, np.arange(len(dx)), color='black', label='GT')
        for n, c in zip(names, colors): ax.plot(predictions[n][split][index], np.arange(len(dx)), color=c, label=n)
        ax.invert_yaxis(); ax.set_xlabel('dx (px)'); ax.legend(fontsize=8)
        selections.append({'split': split, 'sample_id': record['id'], 'reason': reason})
    fig.tight_layout(); fig.savefig(args.output/'03_correction_examples.png', dpi=160); plt.close(fig)
    (args.output/'figure_samples.json').write_text(json.dumps(selections, indent=2)+'\n')


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(map(str, r))+' |' for r in rows]])


def write_report(args, reports, stats, audits, ci, subsets, wins, audit):
    names = ('DriftNet', args.name)
    output_rel = args.output.relative_to(args.report.parent).as_posix()
    def img(file, label): return f'![{label}]({output_rel}/{file})'
    def gain(split, metric): return 100*(1-stats[args.name][split][metric]/stats['DriftNet'][split][metric])
    prior_diff = audit['candidate_prior_max_abs_difference']
    prior_text = '未找到同权重的历史留档，未执行历史数值核对。' if prior_diff is None else (
        f'候选当前复测与上次 GPU 留档逐样本数值指标最大绝对差为 **{prior_diff:.8g}**；'
        f'按上轮容差 atol=0.002、rtol=0.001，有 **{len(audit["candidate_prior_tolerance_exceedances"])}** 个字段超出，'
        '逐项列在 comparison.json 的 audit 中。CPU/GPU 计算差异需结合具体指标审阅；本报告两模型均使用当前 CPU 实测值比较。')
    lines = [f'# {args.name} 与 DriftNet 冻结模型对比报告', '',
             f'生成时间：{datetime.now(ZoneInfo("Asia/Singapore")).isoformat(timespec="seconds")}。', '',
             '**基线约定：从本次起，后续新实验统一以原版 DriftNet 为主 baseline，具体为 '
             '`DriftNet/out/driftnet_x.pt` 加 `DriftNet/scripts/model.py`。第四轮历史配置中的 '
             '`baseline` 仍保留原名与结果，但不再作为今后默认主基线。**', '',
             '## 1. 本次结论', '',
             f'在相同的 64 幅未见漂移测试图上，{args.name} 相对 DriftNet 的 dx MAE 降低 '
             f'**{gain("test_drift_ood", "macro_mae_px"):.1f}%**，校正后高度图 RMSE 降低 '
             f'**{gain("test_drift_ood", "rmse_nm"):.1f}%**（负值表示变差）。这是两份现有冻结权重的实测差异。', '',
             '**这不是控制变量的结构消融：两者训练生成器、漂移先验、训练预算和选模规则均不同。'
             '因此不能把全部差异归因于 gated 匹配模块，也不能据此宣布模型在真实 AFM 上优于另一方。**', '',
             '## 2. 模型与测试口径', '',
             table(['项目', 'DriftNet（今后主基线）', args.name], [
                 ['权重', f'`{audits[names[0]]["checkpoint"]}`', f'`{audits[names[1]]["checkpoint"]}`'],
                 ['checkpoint 步数', audits[names[0]]['step'], audits[names[1]]['step']],
                 ['参数量', f'{audits[names[0]]["parameters"]:,}', f'{audits[names[1]]["parameters"]:,}'],
                 ['输入', '原生 prep：逐行去均值后按整图标准差归一化，1 通道', '全局高度、行归一化高度、X 梯度，3 通道'],
                 ['编码器', '32 通道，沿 X 的行卷积', '24 通道，3×5 二维上下文卷积'],
                 ['匹配', '特征通道归一化的 FFT 相关', '行 NCC + 多尺度固定梯度 NCC，15 个静态可学习混合权重'],
                 ['搜索半径 / 最大行间隔', '6 px / 64 行', '8 px / 32 行'],
                 ['回归头 / 细化', '96 通道，3 阶段', '64 通道，3 阶段'],
                 ['训练来源', '六类程序形貌和真实校正裁片；实测 classical 漂移曲线的 PCA/参数采样', '八类独立程序形貌；creep/shear/wander 合成漂移'],
                 ['选模依据', '原文档/日志：68 幅真实扫描上与 classical 的一致度', '独立合成 val、val 漂移探针、identity 的加权指标'],
             ]), '',
             f'{args.name} 参数量减少 **{100*(1-audits[names[1]]["parameters"]/audits[names[0]]["parameters"]):.1f}%**。'
             '固定分支也有计算开销，本报告没有做速度基准，参数量不等同于推理耗时。', '',
             '- 范围：八类已知形貌，test_id 64 幅/32 个表面，test_drift_ood 64 幅/32 个表面，test_zero 32 幅/32 个表面，共 160 幅。未见形貌不纳入主结论。',
             '- 分辨率 180×384，X 像素间距 1 nm/px；dx MAE 是横向位移误差，高度 RMSE 是另一物理量。',
             '- 两模型均按各自原生输入预处理整幅推理，使用最后一阶段 dx；统一由当前 warp_rows 重采样原始高度，统一使用 GT valid_mask。',
             '- 不对 GT 或校正输出逐行减均值，不用预测位移裁剪评分区域，不额外搜索对齐位移。这样评估的是保留高度的几何纠偏能力。',
             '- 原版 deshear_np 会逐行减去输出高度均值并裁剪；旧的真实数据评分还会搜索整体列偏移。未复用这些后处理，因此不能与原 README 的 1.092 nm 真实数据 RMSE 横向混表。',
             '- 原 predict 包装器对宽度小于默认 tile=512 的输入存在额外负起点切片分支。本次 384 列统一走 prep + 整幅 forward，避免对两份宽度不同的切片做额外平均；保持核心网络和权重不变。',
             '- 本次为 FP32 冻结推理，无参数更新、无测试集选 checkpoint、无重新训练。使用 CPU，避免干扰正在占用两张 GPU 的任务。',
             '- 对 gated_hybrid，jump/chirp/piecewise 未参与其训练或选模；原 DriftNet 的训练先验不同，无法证明这些扫描对它具有同样的“未见漂移类型”含义。这里沿用固定测试集名称进行共同外部评估。', '',
             '## 3. 总体结果', '',
             table(['划分', '模型', 'dx MAE (px) ↓', '非仿射 MAE (px) ↓', '高度 RMSE (nm) ↓', 'MAE>2px 幅数', 'RMSE 优于原图幅数'],
                   [[s, n, f'{stats[n][s]["macro_mae_px"]:.4f}', f'{stats[n][s]["nonaffine_mae_px"]:.4f}',
                     f'{stats[n][s]["rmse_nm"]:.4f}', f'{stats[n][s]["failures_over_2px"]}/{stats[n][s]["n"]}',
                     f'{stats[n][s]["image_improved_count"]}/{stats[n][s]["n"]}'] for s in stats[names[0]] for n in names]), '',
             table(['划分', f'{args.name} 相对 DriftNet：MAE 降低', '高度 RMSE 降低', '逐图 MAE 更小 / 更大 / 相同'],
                   [[s, f'{gain(s,"macro_mae_px"):.1f}%', f'{gain(s,"rmse_nm"):.1f}%',
                     f'{wins[s]["better"]} / {wins[s]["worse"]} / {wins[s]["ties"]}'] for s in stats[names[0]]]), '',
             img('01_metrics.png', '总体指标对比'), '',
             '说明：MAE 先在每幅图内按行平均，再按形貌宏平均；当前各形貌样本数相同，等于逐图均值。'
             '高度 RMSE 为逐幅图 RMSE 的平均，未将所有像素混合后重新开方。', '',
             '## 4. 未见漂移类型与形貌', '',
             table(['漂移类型', '样本数', 'DriftNet MAE', f'{args.name} MAE', 'MAE 降低', 'DriftNet 高度 RMSE', f'{args.name} 高度 RMSE'],
                   [[k, reports[names[0]]['splits']['test_drift_ood']['by_drift_kind'][k]['n'],
                     f'{reports[names[0]]["splits"]["test_drift_ood"]["by_drift_kind"][k]["mean_dx_mae_px"]:.4f}',
                     f'{reports[names[1]]["splits"]["test_drift_ood"]["by_drift_kind"][k]["mean_dx_mae_px"]:.4f}',
                     f'{100*(1-reports[names[1]]["splits"]["test_drift_ood"]["by_drift_kind"][k]["mean_dx_mae_px"]/reports[names[0]]["splits"]["test_drift_ood"]["by_drift_kind"][k]["mean_dx_mae_px"]):.1f}%',
                     f'{reports[names[0]]["splits"]["test_drift_ood"]["by_drift_kind"][k]["image_rmse_nm"]:.4f}',
                     f'{reports[names[1]]["splits"]["test_drift_ood"]["by_drift_kind"][k]["image_rmse_nm"]:.4f}'] for k in ('jump','chirp','piecewise')]), '',
             table(['形貌', 'DriftNet OOD MAE', f'{args.name} OOD MAE', 'MAE 降低'],
                   [[f, f'{reports[names[0]]["splits"]["test_drift_ood"]["by_family"][f]["dx_mae_px"]:.4f}',
                     f'{reports[names[1]]["splits"]["test_drift_ood"]["by_family"][f]["dx_mae_px"]:.4f}',
                     f'{100*(1-reports[names[1]]["splits"]["test_drift_ood"]["by_family"][f]["dx_mae_px"]/reports[names[0]]["splits"]["test_drift_ood"]["by_family"][f]["dx_mae_px"]):.1f}%']
                    for f in reports[names[0]]['splits']['test_drift_ood']['by_family']]), '',
             img('02_ood_families.png', '分形貌结果'), '',
             '**共同形貌族敏感性分析。** 原版训练脚本显式包含六个程序形貌族，新模型还训练了 curved_lines 和 particles。'
             '下面仅保留前六族（每个非零划分 48 幅、零漂移 24 幅），减轻族覆盖不对称影响；两套生成器的几何分布仍不同，不能据此视为训练匹配。', '',
             table(['划分', '模型', '六族 dx MAE', '六族高度 RMSE'],
                   [[s,n,f'{subsets[n][s]["macro_mae_px"]:.4f}',f'{subsets[n][s]["rmse_nm"]:.4f}'] for s in stats[names[0]] for n in names]), '',
             '## 5. 零漂移保护与误校正', '',
             table(['模型', '零漂移 dx MAE', '原图 RMSE', '校正 RMSE', '校正/原图 RMSE', '误改幅数'],
                   [[n, f'{stats[n]["test_zero"]["macro_mae_px"]:.4f}', f'{stats[n]["test_zero"]["before_rmse_nm"]:.4f}',
                     f'{stats[n]["test_zero"]["rmse_nm"]:.4f}', f'{stats[n]["test_zero"]["rmse_nm"]/stats[n]["test_zero"]["before_rmse_nm"]:.2f}×',
                     f'{stats[n]["test_zero"]["image_harmed_count"]}/32'] for n in names]), '',
             '误改按校正后高度 RMSE 高于原图超过 1e-6 nm 计数。零漂移图最优行为应接近不做变换；'
             '即使平均 dx 误差小于 1 px，边缘处的错误重采样也可能明显破坏高度。', '',
             '## 6. 配对不确定性与复测校验', '',
             '以下为候选模型减 DriftNet，负值表示候选更好。按形貌分层、按独立干净表面成组配对 bootstrap，'
             '每个表面的两条漂移一起重采样，共 20,000 次。区间仅反映固定模型和当前合成表面抽样的不确定性，'
             '不包含训练随机种子、模型选择或真实域差异，也没有多重比较校正。', '',
             table(['划分', '指标', '差值', '95% 区间'],
                   [[r['split'], r['metric'], f'{r["delta"]:.4f}', f'[{r["lower_95"]:.4f}, {r["upper_95"]:.4f}]'] for r in ci]), '',
             prior_text, '',
             '两份权重推理前后 SHA256 一致；所有指标有限，样本 ID 完整且配对一致。'
             '此外，以原仓库 demo 的相同种子、相同生成函数重现了六个原版 DriftNet 样本，'
             '结果均吻合 README（四舍五入值允许 0.015 px 误差）。这是兼容性校验，不是新增统计评测；'
             '具体数据见 driftnet_reference_check.json，可运行 `python verify_driftnet_reference.py` 复现。', '',
             '## 7. 纠偏前后可视化', '',
             '每行依次为 clean GT、raw、DriftNet 纠偏、候选纠偏、GT/预测 dx 曲线。每行高度图使用同一色标；'
             '显示数组比例，未按 X/Y 物理像素间距拉伸。前三行取每个漂移类型的配对 MAE 差中位样本，'
             '第四行取候选相对基线的最大 MAE 退步，第五行取候选对零漂移的最大高度扰动。'
             '这些是明确规则选择的诊断图，不代表独立随机抽样，具体 ID 见 figure_samples.json。', '',
             img('03_correction_examples.png', '纠偏前后与位移曲线'), '',
             '## 8. 后续实验约定与建议', '',
             '1. 主 baseline 固定为本报告的原版 DriftNet。每次新模型都在相同 manifest、形貌范围、GT 有效掩膜和后处理上与其配对比较，记录权重/代码/数据哈希。历史 v4 baseline 可作为内部消融参照。',
             '2. 保留“原版冻结权重”比较；若要说明结构收益，另设 DriftNet 同数据重训对照，统一在线样本序列、训练预算、损失与验证选模，不能用原版权重替代控制变量实验。至少补多种子。',
             '3. 优先检查分漂移和分形貌的退步、零漂移误改。是否继续使用 gated_hybrid 应依据主任务与保护指标共同决定，不能仅引用它相对第四轮旧 baseline 的 29.8% 提升。',
             '4. 本地 DriftNet/data 只有说明文件，缺少原始真实 AFM 数据，本次未实测真实图。README 的历史真实结果只用于解释训练来源，不能证明候选真实域性能。现有测试也已多轮查看；下一轮应另冻结独立审计集。', '',
             '默认约定保存于 `configs/benchmark_baseline.json`。重新执行本次对比：', '',
             '```bash',
             'conda activate afm-exp1',
             'PYTHONPATH=/tmp/afm_comparison_plotting python compare_driftnet.py --device cpu --threads 4',
             '# 新候选（空闲 GPU 时可改为 --device cuda:0）：',
             '# python compare_driftnet.py --candidate runs/your_run/best.pt --name your_model \\',
             '#   --output reports/your_comparison --report reports/your_comparison.md --device cuda:0',
             '```', '',
             '绘图需要 matplotlib；上面的 PYTHONPATH 指向本机已有临时绘图依赖目录，其他环境请安装 matplotlib 后省略。', '',
             '## 9. 复现文件与审计', '',
             f'- [{args.output.name}/comparison.json]({output_rel}/comparison.json)：完整逐样本指标、聚合指标、bootstrap 与审计。',
             f'- [sample_metrics.csv]({output_rel}/sample_metrics.csv)、[summary.csv]({output_rel}/summary.csv)、[bootstrap.csv]({output_rel}/bootstrap.csv)：可进一步统计的原始表。',
             f'- [predictions.npz]({output_rel}/predictions.npz)：按 comparison.json 中 sample_ids 顺序存储的最终 dx。',
             f'- [input_hashes.json]({output_rel}/input_hashes.json)：所用 manifest、NPZ、模型与评分代码哈希。', '',
             table(['模型', '权重 SHA256'], [[n, f'`{audits[n]["sha256"]}`'] for n in names]), '',
             '代码依据：`DriftNet/README.md`、`DriftNet/scripts/model.py`、`DriftNet/scripts/train.py`、'
             '`afm_exp/model.py`、`afm_exp/objectives.py`、候选 checkpoint 内保存的训练配置。'
             '原 DriftNet 权重只保存 step、mae 和 model，未保存完整训练配置或数据指纹；旧训练细节来自随包文档与脚本，不能完成与第四轮同等级的训练溯源审计。', '']
    args.report.write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=ROOT/'runs/drift_v4/gated_hybrid_seed20261104/best.pt')
    parser.add_argument('--name', default='gated_hybrid')
    parser.add_argument('--baseline-config', type=Path, default=ROOT/'configs/benchmark_baseline.json')
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/gated_hybrid_vs_driftnet_20261107')
    parser.add_argument('--report', type=Path, default=ROOT/'reports/gated_hybrid与DriftNet对比报告_20261107.md')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--reuse-inference', action='store_true', help='Reuse only exact input/code/checkpoint hash matches')
    args = parser.parse_args()
    if args.name == 'DriftNet': parser.error('Candidate name cannot be DriftNet')
    args.output = args.output.resolve(); args.report = args.report.resolve()
    args.output.mkdir(parents=True, exist_ok=True); args.report.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    baseline = json.loads(args.baseline_config.read_text())
    families = json.loads((args.data/'generation_config.json').read_text())['train_families']
    records = {s: [r for r in read_manifest(args.data, s) if r['family'] in families] for s in baseline['splits']}
    for s, rows in records.items():
        if len(rows) != len({r['id'] for r in rows}): raise ValueError('Duplicate sample ID')
    input_paths = [args.baseline_config, args.data/'generation_config.json', ROOT/'compare_driftnet.py',
                   ROOT/baseline['implementation'], ROOT/'DriftNet/scripts/train.py', ROOT/'afm_exp/model.py',
                   ROOT/'afm_exp/objectives.py', ROOT/'afm_exp/dataset.py', ROOT/'make_v4_training_report.py',
                   *[args.data/'manifests'/f'{s}.jsonl' for s in records],
                   *[args.data/r['npz'] for rows in records.values() for r in rows]]
    hashes = {str(p.resolve().relative_to(ROOT)): sha(p) for p in input_paths}
    (args.output/'input_hashes.json').write_text(json.dumps(hashes, indent=2)+'\n')
    models, audits = build_models(args, baseline)
    signature = hashlib.sha256(json.dumps({'hashes': hashes, 'models': audits, 'device': args.device,
                                          'batch_size': args.batch_size, 'torch': torch.__version__}, sort_keys=True).encode()).hexdigest()
    reports, predictions = {}, {}
    for name, wrapped in models.items():
        print(f'Frozen inference: {name}, {audits[name]["parameters"]:,} parameters', flush=True)
        wrapped.to(args.device).eval()
        reports[name] = {'splits': {}}; predictions[name] = {}
        with torch.inference_mode():
            for split in records:
                wrapped.predictions = []
                cache_json = args.output/f'{name}__{split}.json'
                cache_npz = args.output/f'{name}__{split}.npz'
                if args.reuse_inference and cache_json.exists() and cache_npz.exists():
                    cached = json.loads(cache_json.read_text())
                    if cached['signature'] != signature or cached['prediction_sha256'] != sha(cache_npz):
                        raise ValueError('Inference cache does not match inputs/code/weights')
                    value = cached['report']
                    with np.load(cache_npz, allow_pickle=False) as z: predicted = z['dx'].copy()
                else:
                    loader = DataLoader(FixedDataset(args.data, split, families), batch_size=args.batch_size, num_workers=0)
                    value = evaluate_loader(wrapped, loader, args.device)
                    predicted = np.concatenate(wrapped.predictions)
                    np.savez_compressed(cache_npz, dx=predicted)
                    cache_json.write_text(json.dumps({'signature': signature, 'report': value,
                                                     'prediction_sha256': sha(cache_npz)}, indent=2, allow_nan=False)+'\n')
                if [r['id'] for r in value['samples']] != [r['id'] for r in records[split]]:
                    raise ValueError('Sample pairing/order mismatch')
                predictions[name][split] = predicted
                reports[name]['splits'][split] = value
                print(f'  {split}: n={len(value["samples"])} dxMAE={value["macro_dx_mae_px"]:.6f}', flush=True)
        wrapped.cpu()
    for a in audits.values():
        if sha(ROOT/a['checkpoint']) != a['sha256']: raise ValueError('Checkpoint mutated')
    for key, value in hashes.items():
        if sha(ROOT/key) != value: raise ValueError(f'Input changed during evaluation: {key}')
    stats, subsets, wins, summaries, sample_rows = {}, {}, {}, [], []
    for name in models:
        stats[name], subsets[name] = {}, {}
        for split, value in reports[name]['splits'].items():
            stats[name][split] = summarize_samples(value['samples'])
            subsets[name][split] = summarize_samples([r for r in value['samples'] if r['family'] in SHARED])
            summaries.append({'model': name, 'split': split, **stats[name][split]})
            sample_rows.extend({'model': name, 'split': split, **r} for r in value['samples'])
    for split in records:
        differences = np.array([a['dx_mae_px']-b['dx_mae_px'] for a,b in zip(reports[args.name]['splits'][split]['samples'], reports['DriftNet']['splits'][split]['samples'])])
        wins[split] = {'better': int((differences < -1e-6).sum()), 'worse': int((differences > 1e-6).sum()), 'ties': int((np.abs(differences)<=1e-6).sum())}
    prior = ROOT/f'reports/drift_v4_summary_20261107/retest/{args.name}_metrics.json'
    max_diff = None
    exceedances = []
    if prior.exists():
        previous = json.loads(prior.read_text())
        if previous['best_sha256'] == audits[args.name]['sha256']:
            differences = []
            for s in records:
                old = {r['id']: r for r in previous['splits'][s]['samples']}
                for r in reports[args.name]['splits'][s]['samples']:
                    for k,v in r.items():
                        if isinstance(v, (int,float)):
                            differences.append(abs(v-old[r['id']][k]))
                            if not np.isclose(v,old[r['id']][k], atol=.002, rtol=.001):
                                exceedances.append({'split': s, 'id': r['id'], 'metric': k,
                                                    'previous_gpu': old[r['id']][k], 'current_cpu': v,
                                                    'absolute_difference': abs(v-old[r['id']][k])})
            max_diff = max(differences)
    ci = bootstrap(reports, records, args.name)
    audit = {'candidate_prior_max_abs_difference': max_diff, 'device': args.device,
             'candidate_prior_tolerance_exceedances': exceedances,
             'torch': torch.__version__, 'threads': args.threads, 'no_optimizer_updates': True,
             'checkpoint_and_input_hashes_unchanged': True}
    result = {'baseline': baseline, 'models': audits, 'reports': reports, 'stats': stats,
              'shared_six_families': subsets, 'paired_wins': wins, 'bootstrap': ci, 'audit': audit,
              'sample_ids': {s: [r['id'] for r in rs] for s,rs in records.items()}}
    # Reject nonfinite output rather than serializing NaN/Infinity silently.
    serialized = json.dumps(result, indent=2, allow_nan=False)
    (args.output/'comparison.json').write_text(serialized+'\n')
    write_csv(args.output/'summary.csv', summaries); write_csv(args.output/'sample_metrics.csv', sample_rows)
    write_csv(args.output/'bootstrap.csv', ci)
    np.savez_compressed(args.output/'predictions.npz', **{f'{n}__{s}': p for n, values in predictions.items() for s,p in values.items()})
    figures(args, reports, stats, records, predictions)
    write_report(args, reports, stats, audits, ci, subsets, wins, audit)
    print(f'Report: {args.report}', flush=True)


if __name__ == '__main__':
    main()
