"""Export saved pretraining loss curves: python plot_run_losses.py."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/synthetic-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures' / 'loss_comparisons'
COLORS = {'real': '#2563eb', 'random15': '#dc6027', 'synth30': '#168579',
          'synth50': '#9257b0', 'synth70': '#bd8c16'}
LABELS = {'real': 'Real-only', 'random15': 'RR 15%', 'synth30': '70/30 real/synthetic',
          'synth50': '50/50 real/synthetic', 'synth70': '30/70 real/synthetic'}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def export_derivative(groups, title, filename):
    """Backward finite differences, located at the ending epoch; no smoothing."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for path, label, color, style in groups:
        rows = read(path)
        epochs = [r['epoch'] for r in rows]
        losses = [r['real_dev_loss'] for r in rows]
        changes = [(b - a) / (eb - ea) for a, b, ea, eb in
                   zip(losses, losses[1:], epochs, epochs[1:])]
        options = dict(label=label, color=color, linestyle=style, linewidth=1.7)
        axes[0].plot(epochs, losses, **options)
        axes[1].plot(epochs[1:], changes, **options)
        late = [(e, d) for e, d in zip(epochs[1:], changes) if e >= 10]
        if late:
            axes[2].plot(*zip(*late), marker='o', markersize=3, **options)
    for ax, subtitle in zip(axes, ['Development loss', 'Change per epoch · full run', 'Change per epoch · epochs 10+']):
        ax.set(title=subtitle, xlabel='Epoch')
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_ylabel('Real-text loss (nats/token)')
    for ax in axes[1:]:
        ax.set_ylabel('Δ development loss / Δ epoch')
        ax.axhline(0, color='#555555', linewidth=1, linestyle=':')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=15, fontweight='bold')
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .065), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .02, 'Finite difference: [L(e) − L(previous epoch)] / elapsed epochs. No smoothing. Negative = improving; positive = worsening.',
             ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, .20, 1, .94))
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'{filename}_dev_derivative.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def export(groups, title, filename, note):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    manifest = []
    for path, label, color, style in groups:
        rows = read(path)
        epochs = [r['epoch'] for r in rows]
        assert epochs == sorted(set(epochs)), path
        for ax, key in zip(axes, ['train_loss', 'real_dev_loss']):
            ax.plot(epochs, [r[key] for r in rows], label=label, color=color,
                    linestyle=style, linewidth=1.9)
        manifest.append(str(path.relative_to(ROOT)))
    for ax, subtitle in zip(axes, ['Training loss (condition-specific inputs)', 'Development loss (clean real text)']):
        ax.set(title=subtitle, xlabel='Epoch', ylabel='Next-token loss (nats/token)')
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=15, fontweight='bold')
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .065), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .02, note, ha='center', fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, .20, 1, .94))
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'{filename}.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    export_derivative(groups, title, filename)
    return manifest


def main():
    manifest = {}
    base = ROOT / 'gpt2LM/results/width256'
    groups = [(base / f'{c}/seed{s}/pretrain/metrics.jsonl', f'{LABELS[c]} · seed {s}', COLORS[c], style)
              for s, style in [(11, '-'), (22, '--'), (33, ':')] for c in ['real', 'random15']]
    manifest['width256_real_rr'] = export(groups, 'Width 256 · real-only vs random replacement', 'width256_real_rr',
        'All three seeds; training loss is measured during optimization, development loss after each epoch.')
    groups = []
    for path in sorted((ROOT / 'gpt2LM/results/width320').glob('*/seed*/pretrain/metrics.jsonl')):
        condition, seed = path.parts[-4:-2]
        groups.append((path, f'{LABELS[condition]} · {seed.replace("seed", "seed ")}', COLORS[condition], '-' if seed == 'seed11' else '--'))
    manifest['width320_all_conditions'] = export(groups, 'Width 320 · all uploaded pretraining runs', 'width320_all_conditions',
        'Seed 11: all five conditions. Seed 33: real-only. Other seed/condition pretraining logs are not uploaded.')
    groups = []
    paths = sorted((ROOT / 'gpt2LM/research/learning_rates').glob('width320*/metrics.jsonl'))
    for path, color in zip(paths, plt.cm.tab10.colors):
        cfg = json.loads((path.parent / 'config.json').read_text())
        groups.append((path, f'Peak LR {cfg["training"]["learning_rate"]:g}', color, '-'))
    manifest['width320_learning_rates'] = export(groups, 'Width 320 · learning-rate study (real-only, seed 11)', 'width320_learning_rates',
        'Separate tuning runs; the retained width320_seed11 results duplicate the 0.0025 learning-rate run.')
    (OUT / 'sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Exported six PNG/PDF pairs (losses and development derivatives) to {OUT}')


if __name__ == '__main__':
    main()
