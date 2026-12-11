"""Export 44 figures and six supplementary tables from saved results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization import (
    FINAL_DIR, TUNING_DIR, FIGURE_DIR, MODELS, METHODS, SCENARIOS,
    load_results, load_tuning_summary, save_figure,
    plot_baseline_vs_tuned, plot_cv_auc, plot_train_vs_cv, plot_train_cv_gap,
    plot_roc_curve, plot_precision_recall, plot_confusion_matrices,
    plot_all_confusion_matrices, calculate_confusion_summary,
    plot_metric_comparison, plot_reliability_diagram,
    plot_probability_distribution, plot_total_cost, plot_cost_policy_comparison,
    plot_cost_saving, plot_threshold_cost, plot_fp_fn, plot_brier_vs_cost,
)


def export_figure(fig, output_dir, filename, dpi=300):
    try:
        path = save_figure(fig, Path(output_dir) / filename, dpi=dpi)
        print(f'[SAVED] {path.name}')
        return path
    finally:
        plt.close(fig)


def generate_model_figures(results, tuning, output_dir, dpi=300):
    metrics = results['metrics']
    predictions = results['test_predictions']
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Verify and export all nine matrices at the fixed evaluation threshold.
    summary = calculate_confusion_summary(predictions, threshold=0.5)
    check = summary.merge(metrics[['model', 'calibration', 'f1']],
                          on=['model', 'calibration'], suffixes=('_cm', '_csv'),
                          validate='one_to_one', how='outer', indicator=True)
    if len(check) != 9 or not check['_merge'].eq('both').all():
        raise ValueError('Confusion matrix variants do not match metrics.csv')
    np.testing.assert_allclose(check.f1_cm, check.f1_csv, rtol=1e-10, atol=1e-12)
    summary.to_csv(output_dir / 'confusion_matrices_summary.csv', index=False)
    print('[SAVED] confusion_matrices_summary.csv')

    jobs = [
        ('baseline_vs_tuned.png', lambda: plot_baseline_vs_tuned(tuning)),
        ('cv_auc.png', lambda: plot_cv_auc(tuning)),
        ('train_vs_cv.png', lambda: plot_train_vs_cv(tuning)),
        ('train_cv_gap.png', lambda: plot_train_cv_gap(tuning)),
        ('roc_curve.png', lambda: plot_roc_curve(predictions)),
        ('precision_recall.png', lambda: plot_precision_recall(predictions)),
        ('confusion_matrices.png', lambda: plot_confusion_matrices(predictions)),
        ('confusion_matrices_sigmoid.png',
         lambda: plot_confusion_matrices(predictions, method='sigmoid')),
        ('confusion_matrices_isotonic.png',
         lambda: plot_confusion_matrices(predictions, method='isotonic')),
        ('confusion_matrices_all_9.png',
         lambda: plot_all_confusion_matrices(predictions)),
        ('f1_comparison.png', lambda: plot_metric_comparison(metrics, 'f1')),
        ('test_auc_comparison.png', lambda: plot_metric_comparison(metrics, 'auc')),
    ]
    return [export_figure(draw(), output_dir, name, dpi) for name, draw in jobs]


def calculate_calibration_summary(predictions):
    """Use the same 10 uniform bins as the calibration notebook."""
    edges = np.linspace(0.0, 1.0, 11)
    summary_rows, bin_frames = [], []
    for (model, method), group in predictions.groupby(['model', 'calibration'], sort=False):
        bin_id = np.searchsorted(edges[1:-1], group.y_proba, side='left')
        bins = group.assign(bin=bin_id).groupby('bin').agg(
            n=('y_true', 'size'), mean_probability=('y_proba', 'mean'),
            observed_rate=('y_true', 'mean')
        ).reindex(range(10))
        bins['n'] = bins['n'].fillna(0).astype(int)
        bins['absolute_gap'] = (bins.mean_probability - bins.observed_rate).abs()
        bins['ece_contribution'] = bins.n / len(group) * bins.absolute_gap.fillna(0)
        if bins.n.sum() != len(group):
            raise ValueError('Bin count mismatch')
        summary_rows.append({
            'model': model, 'calibration': method,
            'ece_10_uniform': bins.ece_contribution.sum(),
            'mean_probability': group.y_proba.mean(),
            'observed_rate': group.y_true.mean(),
            'unique_probabilities': group.y_proba.nunique(),
            'occupied_bins': int((bins.n > 0).sum()),
        })
        bin_frames.append(bins.reset_index().assign(model=model, calibration=method))
    return pd.DataFrame(summary_rows), pd.concat(bin_frames, ignore_index=True)


def generate_calibration_figures(results, output_dir, dpi=300):
    metrics = results['metrics']
    predictions = results['test_predictions']
    reliability = results['reliability_data']
    paths = [export_figure(plot_metric_comparison(metrics, 'brier_score'),
                           output_dir, 'brier_comparison.png', dpi)]
    for model in MODELS:
        paths.append(export_figure(plot_reliability_diagram(reliability, model),
                                   output_dir, f'reliability_{model}.png', dpi))
        paths.append(export_figure(plot_probability_distribution(predictions, model),
                                   output_dir, f'probability_distribution_{model}.png', dpi))
    summary, bins = calculate_calibration_summary(predictions)
    summary.to_csv(Path(output_dir) / 'calibration_summary.csv', index=False)
    bins.to_csv(Path(output_dir) / 'calibration_bin_details.csv', index=False)
    wide = summary.pivot(index='model', columns='calibration', values='ece_10_uniform').reindex(
        index=MODELS, columns=METHODS)
    fig, ax = plt.subplots(figsize=(9, 5))
    wide.plot.bar(ax=ax, rot=0)
    ax.set(title='Test ECE (10 uniform bins; exploratory)', ylabel='ECE (lower is better)',
           xlabel='', ylim=(0, max(0.03, wide.max().max()*1.2)))
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    paths.append(export_figure(fig, output_dir, 'ece_comparison.png', dpi))
    return paths


def export_cost_tables(metrics, comparison, output_dir):
    keys = ['model', 'calibration', 'c_fp', 'c_fn']
    policy = comparison.pivot(index=keys, columns='policy', values='total_cost').reset_index()
    policy.columns.name = None
    policy['cost_reduction'] = policy['default'] - policy['cost_sensitive']
    policy['saving_pct'] = 100 * policy.cost_reduction / policy['default'].replace(0, np.nan)
    tradeoff = comparison.copy()
    tradeoff['fp_cost'] = tradeoff.fp * tradeoff.c_fp
    tradeoff['fn_cost'] = tradeoff.fn * tradeoff.c_fn
    np.testing.assert_allclose(tradeoff.fp_cost + tradeoff.fn_cost, tradeoff.total_cost)
    sensitive = comparison.loc[comparison.policy == 'cost_sensitive']
    joint = sensitive.merge(metrics[['model', 'calibration', 'auc', 'brier_score']],
                            on=['model', 'calibration'], validate='many_to_one')
    base = joint.loc[joint.calibration == 'uncalibrated',
                     ['model', 'c_fp', 'c_fn', 'brier_score', 'total_cost']].rename(
                         columns={'brier_score': 'raw_brier', 'total_cost': 'raw_cost'})
    impact = joint.loc[joint.calibration != 'uncalibrated'].merge(
        base, on=['model', 'c_fp', 'c_fn'], validate='many_to_one')
    impact['delta_brier'] = impact.brier_score - impact.raw_brier
    impact['delta_cost'] = impact.total_cost - impact.raw_cost
    cols = ['model', 'calibration', 'c_fp', 'c_fn', 'raw_brier', 'brier_score',
            'delta_brier', 'raw_cost', 'total_cost', 'delta_cost']
    output_dir = Path(output_dir)
    policy.to_csv(output_dir / 'cost_saving_summary.csv', index=False)
    tradeoff.to_csv(output_dir / 'fp_fn_cost_breakdown.csv', index=False)
    impact[cols].to_csv(output_dir / 'calibration_cost_impact.csv', index=False)


def generate_cost_figures(results, output_dir, dpi=300):
    metrics = results['metrics']
    comparison = results['cost_comparison']
    threshold_results = results['calibration_threshold_results']
    paths = []
    for c_fp, c_fn in SCENARIOS:
        suffix = f'{c_fp}_{c_fn}.png'
        paths.append(export_figure(plot_total_cost(comparison, c_fp, c_fn),
                                   output_dir, f'total_cost_{suffix}', dpi))
        paths.append(export_figure(plot_cost_policy_comparison(comparison, c_fp, c_fn),
                                   output_dir, f'cost_policy_{suffix}', dpi))
        paths.append(export_figure(plot_cost_saving(comparison, c_fp, c_fn),
                                   output_dir, f'cost_saving_{suffix}', dpi))
        for model in MODELS:
            paths.append(export_figure(plot_threshold_cost(threshold_results, model, c_fp, c_fn),
                                       output_dir, f'threshold_cost_{model}_{suffix}', dpi))
        paths.append(export_figure(plot_brier_vs_cost(metrics, comparison, c_fp, c_fn),
                                   output_dir, f'brier_vs_cost_{suffix}', dpi))
    for model in MODELS:
        paths.append(export_figure(plot_fp_fn(comparison, model, method='uncalibrated'),
                                   output_dir, f'fp_fn_{model}.png', dpi))
    export_cost_tables(metrics, comparison, output_dir)
    return paths


def generate_all_figures(final_dir=FINAL_DIR, tuning_dir=TUNING_DIR,
                         figure_dir=FIGURE_DIR, dpi=300, group='all'):
    if group not in ('all', 'models', 'calibration', 'cost'):
        raise ValueError(f'Unknown group: {group}')
    if dpi <= 0:
        raise ValueError('DPI must be positive')
    results = load_results(final_dir)
    figure_dir = Path(figure_dir)
    counts = {}
    if group in ('all', 'models'):
        print('\nMODEL COMPARISON')
        tuning = load_tuning_summary(tuning_dir)
        counts['models'] = len(generate_model_figures(results, tuning, figure_dir / 'models', dpi))
    if group in ('all', 'calibration'):
        print('\nPROBABILITY CALIBRATION')
        counts['calibration'] = len(generate_calibration_figures(results, figure_dir / 'calibration', dpi))
    if group in ('all', 'cost'):
        print('\nCOST ANALYSIS')
        counts['cost'] = len(generate_cost_figures(results, figure_dir / 'cost', dpi))
    print('\nFIGURE GENERATION COMPLETED')
    for name, count in counts.items():
        print(f'{name}: {count} PNG files')
    print(f'Total: {sum(counts.values())} PNG files')
    print(f'Output directory: {figure_dir.resolve()}')
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('all', 'models', 'calibration', 'cost'), default='all')
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--final-dir', type=Path, default=FINAL_DIR)
    parser.add_argument('--tuning-dir', type=Path, default=TUNING_DIR)
    parser.add_argument('--figure-dir', type=Path, default=FIGURE_DIR)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error('--dpi must be positive')
    try:
        generate_all_figures(args.final_dir, args.tuning_dir, args.figure_dir, args.dpi, args.group)
    except FileNotFoundError as exc:
        parser.exit(1, f'[ERROR] Missing input file: {exc}\nCheck results/final and results/tuning.\n')


if __name__ == '__main__':
    main()
