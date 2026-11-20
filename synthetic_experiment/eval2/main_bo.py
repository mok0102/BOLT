"""Mean heldout best score versus BO calls after initialization."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import style
from data import task_curves
from synthetic_experiment.ackley import Ackley50Task, Ackley53Task
from synthetic_experiment.quadratic import QuadraticTask
from synthetic_experiment.metabo_branin import MetaBOBraninTask


PAPER_COLORS = {
    'BOLT-50': '#3C5488', 'ORPT-50': '#E64B35',
    'POGPE-5': '#E6E0D7', 'POGPE-10': '#C9BCAE', 'POGPE-20': '#A9927B',
    'POGPE-50': '#6E5846',
    'SGPE-5': '#D8EFEA', 'SGPE-10': '#A4DCCF', 'SGPE-20': '#71C8B4',
    'SGPE-50': '#267C6A',
    'MTBO': '#4DBBD5', 'OptFormer': '#7E6148', 'STBO': '#00A087',
}


def _arm_milestone(label: str, default_milestone: int) -> tuple[str, int]:
    arm, sep, number = label.rpartition('-')
    return (arm, int(number)) if sep and number.isdigit() else (label, default_milestone)


def _broken_ackley_figure(series, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(3057 / 300, 1501 / 300), dpi=300)
    upper = fig.add_axes([0.11, 0.63, 0.666, 0.24])
    lower = fig.add_axes([0.11, 0.13, 0.666, 0.42], sharex=upper)
    top_values, bottom_values, lines = [], [], []
    for label, arm, xs, ys, _ in series:
        panel = upper if arm in {'BOLT', 'ORPT'} else lower
        line, = panel.plot(xs, ys, color=PAPER_COLORS.get(label, style.arm_color(arm)),
                           linewidth=style.LINEWIDTH, label=label)
        lines.append(line)
        (top_values if panel is upper else bottom_values).extend(ys.to_numpy())
    for panel, values in ((upper, top_values), (lower, bottom_values)):
        style.style_axis(panel)
        low, high = min(values), max(values)
        pad = max((high - low) * 0.08, 0.02)
        panel.set_ylim(low - pad, high + pad)
        panel.set_xlim(0, max(float(series[0][2][-1]), 1))
        panel.tick_params(axis='both', labelsize=13)
    upper.spines['bottom'].set_visible(False)
    lower.spines['top'].set_visible(False)
    upper.tick_params(axis='x', bottom=False, labelbottom=False)
    lower.set_xlabel('Oracle calls after initialization', fontsize=18)
    fig.text(0.035, 0.50, 'Best objective found (↑)', rotation=90,
             va='center', ha='center', fontsize=18)
    d = 0.009
    for panel, y in ((upper, 0), (lower, 1)):
        for x in (0, 1):
            panel.plot((x - d, x + d), (y - d, y + d),
                       transform=panel.transAxes, color='#777777',
                       linewidth=1.3, clip_on=False)
    fig.legend(handles=lines, loc='center left', bbox_to_anchor=(0.78, 0.5),
               frameon=False, fontsize=14)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'main_bo_synthetic_new.png'
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f'[eval2] wrote {path}')
    return path


def generate(cfg, milestone: int, run_dirs: dict[str, Path], out_dir: Path, *, inset: bool = False,
             break_y: bool = False) -> Path | None:
    style.apply_rcparams()
    show_detail = cfg.objective != 'ackley53'
    series = []
    for label, run_dir in run_dirs.items():
        arm, arm_milestone = _arm_milestone(label, milestone)
        curves = task_curves(run_dir, arm, arm_milestone, cfg.num_heldout_tasks, cfg.init_size, cfg.oracle_budget)
        if curves.empty:
            print(f'[eval2.main_bo] {label}: no heldout trajectories, skipping')
            continue
        mean = curves.mean(axis=1)
        # Remove variation in score level due to task_t before estimating
        # uncertainty across tasks.
        adjusted = curves.copy()
        for task_index in adjusted.columns:
            task_t = cfg.heldout_task_values[task_index]
            optimum = (Ackley53Task(task_t).optimum_value if cfg.objective == 'ackley53' else
                       Ackley50Task(task_t).optimum_value if cfg.objective == 'ackley50' else
                       QuadraticTask(task_t).optimum_value if cfg.objective == 'quadratic' else
                       MetaBOBraninTask(task_t).optimum_value if cfg.objective == 'metabo_branin' else
                       10 * task_t)
            adjusted[task_index] += optimum
        half_width = adjusted.sem(axis=1)
        series.append((label, arm, curves.index, mean, half_width))
        print(f'[eval2.main_bo] {label}: {curves.shape[1]} tasks')
    if not series:
        return None
    if break_y:
        if cfg.objective != 'ackley53' or not inset:
            raise ValueError('broken y-axis is currently supported for the Ackley-53 paper layout')
        return _broken_ackley_figure(series, out_dir)

    if inset:
        fig = plt.figure(figsize=(3057 / 300, 1501 / 300), dpi=300)
        ax = fig.add_axes([0.11, 0.13, 0.666, 0.78])
        detail = (fig.add_axes([0.49, 0.295, 0.26, 0.34], facecolor='white', zorder=5)
                  if show_detail else None)
    else:
        if show_detail:
            fig, (ax, detail) = plt.subplots(
                1, 2, figsize=(10.8, 3.25), gridspec_kw={'width_ratios': [1.15, 1]}
            )
        else:
            fig, ax = plt.subplots(figsize=(10.8, 3.25))
            detail = None
    markers = {
        'BOLT': 'o', 'ORPT': '*', 'STBO': '^', 'MTBO': 'v',
        'POGPE': 'D', 'SGPE': 's', 'OptFormer': 'P', 'LLAMBO': 'X',
    }
    lines = []
    for label, arm, xs, ys, half_width in series:
        color = PAPER_COLORS.get(label, style.arm_color(arm))
        kwargs = dict(color=color, linewidth=style.LINEWIDTH, label=label)
        if not inset:
            kwargs.update(marker=markers[arm], markersize=4.2, markevery=5, markeredgewidth=0.35)
        line, = ax.plot(xs, ys, **kwargs)
        if detail is not None and (not inset or cfg.objective not in {'quadratic', 'ackley53'} or arm in {'BOLT', 'ORPT'}):
            detail.plot(xs, ys, **kwargs)
        if not inset:
            for panel in (ax, detail) if detail is not None else (ax,):
                panel.fill_between(xs, ys - half_width, ys + half_width,
                                   color=color, alpha=0.10, linewidth=0)
        lines.append(line)

    style.style_axis(ax)
    ax.set_title('' if inset else 'All methods')
    ax.set_xlabel('Oracle calls after initialization')
    ax.set_ylabel('Best objective found (↑)')
    if inset:
        ax.title.set_fontsize(18)
        ax.xaxis.label.set_fontsize(18)
        ax.yaxis.label.set_fontsize(18)
        ax.tick_params(axis='both', labelsize=13)

    if detail is not None:
        style.style_axis(detail)
        detail.set_title('BOLT / ORPT detail' if inset and cfg.objective in {'quadratic', 'ackley53'}
                         else 'Score detail', fontsize=12 if inset else None)
        if inset:
            detail.tick_params(axis='both', labelsize=10, length=2)
            for spine in detail.spines.values():
                spine.set_visible(True)
                spine.set_color('#bcbcbc')
        else:
            detail.set_xlabel('Oracle calls after initialization')
            detail.set_ylabel('Score')
        if cfg.objective == 'branin':
            detail.set_ylim(-4.783, -4.752)
        elif inset and cfg.objective in {'quadratic', 'ackley53'}:
            focus = [ys for _, arm, _, ys, _ in series if arm in {'BOLT', 'ORPT'}]
            low = min(float(ys.min()) for ys in focus)
            high = max(float(ys.max()) for ys in focus)
            pad = max((high - low) * 0.08, 0.01)
            detail.set_ylim(low - pad, high + pad)
            detail.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        else:
            final_scores = [float(ys.iloc[-1]) for _, _, _, ys, _ in series]
            low, high = min(final_scores), max(final_scores)
            pad = max((high - low) * 0.15, 0.05)
            detail.set_ylim(low - pad, high + pad)
        if not (inset and cfg.objective in {'quadratic', 'ackley53'}):
            detail.ticklabel_format(axis='y', style='plain', useOffset=False)
    if inset:
        fig.legend(handles=lines, loc='center left', bbox_to_anchor=(0.78, 0.5), frameon=False, fontsize=14)
    else:
        fig.subplots_adjust(left=0.075, right=0.84, bottom=0.18, top=0.89, wspace=0.18)
        fig.legend(handles=lines, loc='center left', bbox_to_anchor=(0.855, 0.5), frameon=False)
    name = 'main_bo_synthetic_new' if inset else 'main_bo_synthetic'
    if inset:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f'{name}.png'
        with plt.rc_context({'savefig.bbox': None}):
            fig.savefig(path, dpi=300)
        plt.close(fig)
        print(f'[eval2] wrote {path}')
        return path
    return style.savefig(fig, out_dir, name)
