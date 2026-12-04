"""Export PNG/PDF figures from a completed run, without reading test gold."""
import argparse
import ast
import csv
import json
from pathlib import Path
import re


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--dev-gold', type=Path, help='optional labeled DEV TSV for rank distribution')
    args = ap.parse_args()
    run = args.run_dir
    selected = json.loads((run / 'selection.json').read_text())
    metrics = selected['dev_metrics']
    plots = run / 'plots'
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(plots / f'{name}.png', dpi=180, bbox_inches='tight')
        fig.savefig(plots / f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)

    points = {}
    log_path = run / 'training.log'
    for line in log_path.read_text().splitlines() if log_path.exists() else []:
        try:
            value = json.loads(line)
            if isinstance(value, dict) and 'step' in value and 'mean_loss' in value:
                points[value['step']] = value
        except ValueError:
            pass
    csv_path = plots / 'training_loss.csv'
    if not points and csv_path.exists():
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                step = int(row['step'])
                points[step] = dict(step=step, mean_loss=float(row['mean_loss']),
                                    elapsed_seconds=float(row['elapsed_seconds']))
    if points:
        ordered = [points[k] for k in sorted(points)]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot([p['step'] for p in ordered], [p['mean_loss'] for p in ordered], color='#176b87', lw=2)
        ax.set(xlabel='Optimizer step', ylabel='Mean contrastive loss (last 25 steps)',
               title='E5-base training on the train split')
        ax.grid(alpha=0.2)
        save(fig, 'training_loss')
        with (plots / 'training_loss.csv').open('w') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['step', 'mean_loss', 'elapsed_seconds'])
            writer.writerows((p['step'], p['mean_loss'], p['elapsed_seconds']) for p in ordered)

    names = ['bm25', 'dense_zero_shot', 'hybrid_zero_shot', 'dense_trained', 'hybrid_trained', selected['method']]
    names = list(dict.fromkeys(names))
    labels = {'bm25': 'BM25', 'dense_zero_shot': 'E5 pretrained', 'hybrid_zero_shot': 'BM25 + pretrained E5',
              'dense_trained': 'E5 trained', 'hybrid_trained': 'BM25 + trained E5',
              selected['method']: 'Selected BGE blend' if selected['rerank_variant'] else selected['method']}
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(names))
    for offset, key, label, color in [(-0.18, 'mrr_at_1', 'MRR@1', '#8cb9c9'),
                                     (0.18, 'mrr_at_5', 'MRR@5', '#176b87')]:
        values = [metrics[n][key] for n in names]
        bars = ax.barh(y + offset, values, height=0.34, label=label, color=color)
        ax.bar_label(bars, fmt='%.4f', padding=4, fontsize=9)
    ax.set_yticks(y, [labels[n] for n in names])
    ax.invert_yaxis()
    ax.set(xlabel='Mean reciprocal rank', xlim=(0, 0.81), title='Development ablations (1,400 tweets)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax.grid(axis='x', alpha=0.15)
    save(fig, 'dev_ablations')

    pattern = re.compile(r'_rerank_d(\d+)_w([\d.]+)$')
    entries = [(n, pattern.search(n)) for n in metrics]
    entries = [(n, m) for n, m in entries if m]
    if entries:
        depths = sorted({int(m[1]) for _, m in entries})
        weights = sorted({float(m[2]) for _, m in entries})
        matrix = np.full((len(weights), len(depths)), np.nan)
        for name, match in entries:
            matrix[weights.index(float(match[2])), depths.index(int(match[1]))] = metrics[name]['mrr_at_5']
        fig, ax = plt.subplots(figsize=(7, 3.6))
        view = ax.imshow(matrix, cmap='Blues', aspect='auto', vmin=np.nanmin(matrix) - 0.006,
                         vmax=np.nanmax(matrix) + 0.006)
        for row in range(len(weights)):
            for col in range(len(depths)):
                ax.text(col, row, f'{matrix[row,col]:.4f}', ha='center', va='center', color='#102d3a')
        ax.set_xticks(range(len(depths)), depths)
        ax.set_yticks(range(len(weights)), [f'{w:g}' for w in weights])
        ax.set(xlabel='BGE reranking depth', ylabel='BGE rank weight', title='Dev MRR@5: reranking choices')
        fig.colorbar(view, ax=ax, label='MRR@5')
        save(fig, 'reranking_grid')

    if args.dev_gold:
        with args.dev_gold.open() as f:
            gold = {r['post_id']: r['cord_uid'] for r in csv.DictReader(f, delimiter='\t')}
        groups = ['bm25', 'hybrid_trained', selected['method']]
        groups = list(dict.fromkeys(groups))
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(6)
        width = 0.8 / len(groups)
        for idx, name in enumerate(groups):
            with (run / f'dev_{name}.tsv').open() as f:
                predictions = {r['post_id']: ast.literal_eval(r['preds']) for r in csv.DictReader(f, delimiter='\t')}
            if set(predictions) != set(gold):
                raise ValueError('Prediction IDs do not match dev gold')
            counts = [0] * 6
            for pid, uid in gold.items():
                ranking = predictions[pid][:5]
                rank = ranking.index(uid) if uid in ranking else 5
                counts[rank] += 1
            ax.bar(x + (idx - (len(groups)-1)/2) * width, np.array(counts) / len(gold) * 100,
                   width=width, label=labels.get(name, name))
        ax.set_xticks(x, ['1', '2', '3', '4', '5', 'Outside top 5'])
        ax.set(xlabel='Correct paper rank', ylabel='Dev tweets (%)', title='Where the correct paper appears on dev')
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.15)
        save(fig, 'dev_rank_distribution')

    with (plots / 'dev_metrics.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['method', 'mrr_at_1', 'mrr_at_5'])
        writer.writerows((n, s['mrr_at_1'], s['mrr_at_5']) for n, s in metrics.items())
    test_path = run / 'test_metrics.json'
    if test_path.exists():
        test = json.loads(test_path.read_text())
        dev = metrics[selected['method']]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        x = np.arange(2)
        for offset, scores, label, color in [(-0.18, dev, 'Dev (1,400 tweets)', '#176b87'),
                                              (0.18, test, 'Test (1,446 tweets)', '#d88a4b')]:
            bars = ax.bar(x + offset, [scores['mrr_at_1'], scores['mrr_at_5']],
                          width=0.34, label=label, color=color)
            ax.bar_label(bars, fmt='%.4f', padding=4)
        ax.set_xticks(x, ['MRR@1', 'MRR@5'])
        ax.set(ylim=(0, 0.82), ylabel='Mean reciprocal rank',
               title='Frozen E5 + BM25 + BGE system')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
        ax.grid(axis='y', alpha=0.15)
        save(fig, 'selected_dev_test')
    print(f'Plots saved to {plots}')


if __name__ == '__main__':
    main()
