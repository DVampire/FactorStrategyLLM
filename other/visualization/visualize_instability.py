"""
Publication-Quality Visualization for LLM Trading Decision Instability

This script creates figures demonstrating:
1. Cross-temperature instability: Same model, different temperatures
2. Cross-run instability: Same model, same temperature, different runs

Designed for top-tier conference papers (NeurIPS, ICML, ICLR, etc.)
"""

import os
import sys
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib import cm, colors as mcolors
from matplotlib.gridspec import GridSpec
from pathlib import Path
from collections import defaultdict
from itertools import combinations
from scipy import stats

# Set up paths
root = str(Path(__file__).resolve().parents[0])
sys.path.append(root)

# Publication-quality plot settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# Color palettes - colorblind friendly
COLORS = {
    'primary': '#2E86AB',      # Blue
    'secondary': '#A23B72',    # Pink/Magenta
    'tertiary': '#F18F01',     # Orange
    'quaternary': '#C73E1D',   # Red
    'quinary': '#3B1F2B',      # Dark
    'success': '#2ECC71',      # Green
    'warning': '#F39C12',      # Yellow
    'danger': '#E74C3C',       # Red
}

MODEL_COLORS = {
    'gemini-3-flash': '#4285F4',   # Google Blue
    'gemini-3-pro': '#34A853',     # Google Green
    'deepseek-v3.2': '#FF6B6B',    # Red
    'gpt-4o': '#10A37F',           # OpenAI Green
    'claude': '#CC785C',           # Anthropic
    'grok': '#1DA1F2',             # X Blue
    'glm': '#FF9500',              # Orange
}

ACTION_COLORS = {
    'BUY': '#2ECC71',   # Green
    'SELL': '#E74C3C',  # Red
    'HOLD': '#95A5A6',  # Gray
}


def make_light_cmap(cmap_name='RdYlGn', *, lighten=0.38, maxval=0.88, n=256):
    """
    Create a lighter version of a matplotlib colormap.

    - maxval truncates the darkest end (helps avoid overly dark greens).
    - lighten blends colors toward white.
    """
    base = cm.get_cmap(cmap_name, n)
    cols = base(np.linspace(0, maxval, n))
    cols[:, :3] = cols[:, :3] * (1 - lighten) + lighten  # blend toward white
    return mcolors.ListedColormap(cols)


CMAP_AGREEMENT = make_light_cmap('RdYlGn', lighten=0.38, maxval=0.88)


def add_colored_suptitle(
    fig,
    parts,
    *,
    y=0.98,
    fontsize=14,
    fontweight='bold',
):
    """
    Add a figure-level title with per-part colors.

    parts: list[tuple[str, str|None]] where (text, color). color=None uses default.
    """
    text_areas = []
    for text, color in parts:
        props = dict(color=color) if color else {}
        text_areas.append(
            TextArea(
                text,
                textprops={
                    'fontsize': fontsize,
                    'fontweight': fontweight,
                    **props,
                },
            )
        )

    packed = HPacker(children=text_areas, align="center", pad=0, sep=2)
    anchored = AnchoredOffsetbox(
        loc='upper center',
        child=packed,
        frameon=False,
        bbox_to_anchor=(0.5, y),
        bbox_transform=fig.transFigure,
        borderpad=0.0,
    )
    fig.add_artist(anchored)


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize LLM decision instability')
    parser.add_argument("--input-dir", type=str, default="experiment_results",
                        help="Directory containing experiment CSV files")
    parser.add_argument("--output-dir", type=str, default="figures",
                        help="Directory to save figures")
    parser.add_argument("--format", type=str, default="pdf",
                        choices=['pdf', 'png', 'svg', 'eps'],
                        help="Output format for figures")
    args = parser.parse_args()
    return args


def load_all_experiments(input_dir):
    """Load all experiment CSV files and organize by model/temperature/run."""
    csv_files = glob.glob(os.path.join(input_dir, "experiment_*.csv"))

    if not csv_files:
        print(f"No CSV files found in {input_dir}")
        return None

    print(f"Found {len(csv_files)} experiment files")

    # Organize data by model -> temperature -> run
    data = defaultdict(lambda: defaultdict(dict))

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        filename = os.path.basename(csv_file)

        # Extract model, temperature, run from filename
        # Format: experiment_{model}_temp{temp}_{timestamp}_run{N}.csv
        parts = filename.replace('.csv', '').split('_')

        # Find temperature and run number
        temp_idx = None
        run_idx = None
        for i, part in enumerate(parts):
            if part.startswith('temp'):
                temp_idx = i
            if part.startswith('run'):
                run_idx = i

        if temp_idx is None or run_idx is None:
            continue

        # Extract model name (between 'experiment' and 'temp')
        model_parts = parts[1:temp_idx]
        model_name = '_'.join(model_parts)

        # Extract temperature
        temp_str = parts[temp_idx].replace('temp', '').replace('p', '.')
        temperature = float(temp_str)

        # Extract run number
        run_num = int(parts[run_idx].replace('run', ''))

        data[model_name][temperature][run_num] = df

    return data


def get_short_model_name(model_name):
    """Get shortened model name for display."""
    name_map = {
        'openrouter_gemini_3_flash_preview': 'Gemini-3-Flash-Preview',
        'openrouter_gemini_3_pro_preview': 'Gemini-3-Pro-Preview',
        'openrouter_deepseek_v3.2': 'DeepSeek-V3.2',
        'openrouter_gpt_4o': 'GPT-4o',
        'openrouter_claude_sonnet_4.5': 'Claude-Sonnet-4.5',
        'openrouter_gpt_5.2': 'GPT-5.2',
        'openrouter_grok_4.1_fast': 'Grok-4.1-Fast',
        'openrouter_glm_4.7': 'GLM-4.7',
    }
    return name_map.get(model_name, model_name.split('_')[-1])


def get_model_color(model_name):
    """Get color for model."""
    short_name = get_short_model_name(model_name).lower()
    for key, color in MODEL_COLORS.items():
        if key in short_name:
            return color
    return COLORS['primary']


def calculate_pairwise_agreement(data, model, temperature):
    """Calculate pairwise agreement rate between runs."""
    runs = data[model][temperature]
    run_nums = sorted(runs.keys())

    if len(run_nums) < 2:
        return None, None

    n_runs = len(run_nums)
    agreement_matrix = np.zeros((n_runs, n_runs))

    for i, run1 in enumerate(run_nums):
        for j, run2 in enumerate(run_nums):
            if i == j:
                agreement_matrix[i, j] = 1.0
            else:
                df1 = runs[run1]
                df2 = runs[run2]

                # Align by step
                common_steps = set(df1['step'].values) & set(df2['step'].values)
                if len(common_steps) == 0:
                    continue

                df1_aligned = df1[df1['step'].isin(common_steps)].set_index('step')
                df2_aligned = df2[df2['step'].isin(common_steps)].set_index('step')

                # Calculate agreement
                agreement = (df1_aligned['answer'] == df2_aligned['answer']).mean()
                agreement_matrix[i, j] = agreement

    return agreement_matrix, run_nums


def calculate_step_variance(data, model, temperature):
    """Calculate action variance at each step across runs."""
    runs = data[model][temperature]
    run_nums = sorted(runs.keys())

    if len(run_nums) < 2:
        return None

    # Collect actions for each step
    step_actions = defaultdict(list)
    for run_num in run_nums:
        df = runs[run_num]
        for _, row in df.iterrows():
            step_actions[row['step']].append(row['answer'])

    # Calculate entropy/variance for each step
    step_variance = []
    for step in sorted(step_actions.keys()):
        actions = step_actions[step]
        if len(actions) < 2:
            continue

        # Count unique actions
        unique_actions = len(set(actions))
        total_actions = len(actions)

        # Agreement rate (all same = 1.0, all different = 0.0)
        most_common = max(set(actions), key=actions.count)
        agreement = actions.count(most_common) / total_actions

        step_variance.append({
            'step': step,
            'agreement': agreement,
            'unique_actions': unique_actions,
            'total_runs': total_actions
        })

    return pd.DataFrame(step_variance)


def calculate_metrics_stats(data, model, temperature):
    """Calculate metric statistics across runs."""
    runs = data[model][temperature]
    run_nums = sorted(runs.keys())

    metric_cols = ['arr', 'sr', 'mdd', 'cr', 'sor', 'vol', 'total_profit_pct']

    metrics = defaultdict(list)
    for run_num in run_nums:
        df = runs[run_num]
        for col in metric_cols:
            if col in df.columns:
                val = df[col].iloc[0]
                if pd.notna(val):
                    metrics[col].append(val)

    stats_dict = {}
    for col, values in metrics.items():
        if len(values) > 0:
            stats_dict[col] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'values': values
            }

    return stats_dict


# ============================================================================
# FIGURE 1: Cross-Run Instability (Same Model, Same Temperature)
# ============================================================================

def plot_cross_run_instability(data, output_dir, fmt='pdf'):
    """
    Create figure showing decision instability across runs.
    """
    models = list(data.keys())

    for model in models:
        temperatures = sorted(data[model].keys())

        for temp in temperatures:
            runs = data[model][temp]
            if len(runs) < 2:
                continue

            fig = plt.figure(figsize=(14, 10))
            gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

            short_name = get_short_model_name(model)
            add_colored_suptitle(
                fig,
                [
                    ('Decision Instability Across Runs: ', None),
                    (short_name, 'tab:blue'),
                    (f' (Temperature = {temp})', 'tab:red'),
                ],
                y=0.98,
                fontsize=18,
                fontweight='bold',
            )

            # --- Panel A: Pairwise Agreement Heatmap ---
            ax1 = fig.add_subplot(gs[0, 0])
            agreement_matrix, run_nums = calculate_pairwise_agreement(data, model, temp)

            if agreement_matrix is not None:
                im = ax1.imshow(agreement_matrix, cmap=CMAP_AGREEMENT, vmin=0, vmax=1, aspect='auto')
                ax1.set_xticks(range(len(run_nums)))
                ax1.set_yticks(range(len(run_nums)))
                ax1.set_xticklabels([f'Run {r}' for r in run_nums], rotation=45, ha='right')
                ax1.set_yticklabels([f'Run {r}' for r in run_nums])
                ax1.set_title('(A) Pairwise Agreement Rate', fontweight='bold')

                # Add text annotations
                for i in range(len(run_nums)):
                    for j in range(len(run_nums)):
                        val = agreement_matrix[i, j]
                        color = 'white' if val < 0.5 else 'black'
                        ax1.text(j, i, f'{val:.2f}', ha='center', va='center',
                                color=color, fontsize=8)

                cbar = plt.colorbar(im, ax=ax1, shrink=0.8)
                cbar.set_label('Agreement Rate', fontsize=9)

            # --- Panel B: Step-wise Agreement Timeline ---
            ax2 = fig.add_subplot(gs[0, 1:])
            step_var = calculate_step_variance(data, model, temp)

            if step_var is not None and len(step_var) > 0:
                # Color by agreement level
                colors = ['#E74C3C' if a < 0.6 else '#F39C12' if a < 0.8 else '#2ECC71'
                         for a in step_var['agreement']]
                ax2.bar(step_var['step'], step_var['agreement'], color=colors, alpha=0.7, width=1.0)
                ax2.axhline(y=0.6, color='red', linestyle='--', alpha=0.5, label='Low Agreement')
                ax2.axhline(y=0.8, color='orange', linestyle='--', alpha=0.5, label='Medium Agreement')
                ax2.set_xlabel('Trading Step (Day)')
                ax2.set_ylabel('Agreement Rate')
                ax2.set_title('(B) Step-wise Agreement', fontweight='bold')
                ax2.set_ylim(0, 1.05)
                ax2.legend(loc='lower right', fontsize=8)

                # Calculate and display overall stats
                mean_agreement = step_var['agreement'].mean()
                disagreement_pct = (step_var['agreement'] < 1.0).mean() * 100
                ax2.text(0.02, 0.95, f'Mean Agreement: {mean_agreement:.1%}\nDisagreement Steps: {disagreement_pct:.1f}%',
                        transform=ax2.transAxes, fontsize=9, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # --- Panel C: Action Distribution per Run ---
            ax3 = fig.add_subplot(gs[1, 0])
            run_nums = sorted(runs.keys())
            action_counts = []

            for run_num in run_nums:
                df = runs[run_num]
                counts = df['answer'].value_counts()
                action_counts.append({
                    'run': f'Run {run_num}',
                    'BUY': counts.get('BUY', 0),
                    'SELL': counts.get('SELL', 0),
                    'HOLD': counts.get('HOLD', 0)
                })

            action_df = pd.DataFrame(action_counts)
            x = np.arange(len(run_nums))
            width = 0.25

            ax3.bar(x - width, action_df['BUY'], width, label='BUY', color=ACTION_COLORS['BUY'], alpha=0.8)
            ax3.bar(x, action_df['HOLD'], width, label='HOLD', color=ACTION_COLORS['HOLD'], alpha=0.8)
            ax3.bar(x + width, action_df['SELL'], width, label='SELL', color=ACTION_COLORS['SELL'], alpha=0.8)

            ax3.set_xlabel('Run')
            ax3.set_ylabel('Count')
            ax3.set_title('(C) Action Distribution', fontweight='bold')
            ax3.set_xticks(x)
            ax3.set_xticklabels(action_df['run'], rotation=45, ha='right')
            ax3.legend(loc='upper right', fontsize=8)

            # --- Panel D: Metrics Comparison ---
            metrics_stats = calculate_metrics_stats(data, model, temp)

            if metrics_stats:
                metric_names = ['arr', 'sr', 'mdd']
                display_names = ['ARR', 'Sharpe', 'MDD']
                # ARR is divided by 100 to be on comparable scale
                scale_factors = {'arr': 100.0}

                # Split Panel D into 3 small subplots (one per metric) to avoid
                # squashing due to different value ranges.
                sub_gs = gs[1, 1:].subgridspec(1, 3, wspace=0.35)
                ax4_axes = [fig.add_subplot(sub_gs[0, i]) for i in range(3)]
                annotations = []

                for i, (metric, display_name) in enumerate(zip(metric_names, display_names)):
                    if metric in metrics_stats:
                        values = np.array(metrics_stats[metric]['values'])
                        scale = scale_factors.get(metric, 1.0)
                        scaled_values = values / scale
                        # Store scaled range for annotation
                        annotations.append(f'[{scaled_values.min():.2f}, {scaled_values.max():.2f}]')
                    else:
                        annotations.append('')

                # Boxplot colors: greenish palette (yellow-green-orange)
                box_colors = [COLORS['success'], '#A3CB38', COLORS['tertiary']]

                for i, (ax, metric, dn, color, ann) in enumerate(
                    zip(ax4_axes, metric_names, display_names, box_colors, annotations)
                ):
                    if metric in metrics_stats:
                        values = np.array(metrics_stats[metric]['values'])
                        if values.size > 0:
                            scale = scale_factors.get(metric, 1.0)
                            scaled_values = values / scale

                            bp = ax.boxplot(
                                [scaled_values],
                                positions=[0],
                                widths=0.6,
                                patch_artist=True,
                                showfliers=False,
                                medianprops=dict(color=COLORS['quinary'], linewidth=1.4),
                                whiskerprops=dict(color='0.25', linewidth=0.9, alpha=0.8),
                                capprops=dict(color='0.25', linewidth=0.9, alpha=0.8),
                            )
                            bp['boxes'][0].set_facecolor(color)
                            bp['boxes'][0].set_edgecolor(color)
                            bp['boxes'][0].set_alpha(0.55)
                            bp['boxes'][0].set_linewidth(0.9)
                        else:
                            ax.text(0.5, 0.5, 'N/A', transform=ax.transAxes, ha='center', va='center', fontsize=9)
                    else:
                        ax.text(0.5, 0.5, 'N/A', transform=ax.transAxes, ha='center', va='center', fontsize=9)

                    ax.set_xlim(-0.75, 0.75)
                    ax.set_xticks([0])
                    ax.set_xticklabels([f'{dn}\n{ann}'], fontsize=8)
                    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)

                    if i == 0:
                        ax.set_ylabel('Value')
                    else:
                        ax.set_ylabel('')

                # Put the panel title on the middle axis for a clean look
                ax4_axes[1].set_title('(D) Metric Variance', fontweight='bold')

            # --- Panel E: Cumulative Return Comparison ---
            ax5 = fig.add_subplot(gs[2, :])

            for run_num in run_nums:
                df = runs[run_num]
                if 'total_profit' in df.columns:
                    ax5.plot(df['step'], df['total_profit'],
                            label=f'Run {run_num}', alpha=0.7, linewidth=1.5)

            ax5.set_xlabel('Trading Step (Day)')
            ax5.set_ylabel('Cumulative Return (%)')
            ax5.set_title('(E) Cumulative Return', fontweight='bold')
            ax5.legend(loc='best', fontsize=8, ncol=len(run_nums))
            ax5.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
            ax5.grid(True, alpha=0.3)

            # Save figure
            filename = f'cross_run_instability_{model}_temp{temp}'.replace('.', 'p')
            filepath = os.path.join(output_dir, f'{filename}.{fmt}')
            plt.savefig(filepath, format=fmt, bbox_inches='tight')
            plt.close()
            print(f"Saved: {filepath}")


# ============================================================================
# FIGURE 2: Cross-Temperature Instability (Same Model, Different Temperatures)
# ============================================================================

def plot_cross_temperature_instability(data, output_dir, fmt='pdf'):
    """
    Create figure showing decision instability across temperatures.
    """
    models = list(data.keys())

    for model in models:
        temperatures = sorted(data[model].keys())

        if len(temperatures) < 2:
            continue

        fig = plt.figure(figsize=(14, 12))
        gs = GridSpec(4, 2, figure=fig, hspace=0.4, wspace=0.3)

        short_name = get_short_model_name(model)
        add_colored_suptitle(
            fig,
            [
                ('Decision Instability Across Temperatures: ', None),
                (short_name, 'tab:blue'),
            ],
            y=0.98,
            fontsize=18,
            fontweight='bold',
        )

        # --- Panel A: Action Distribution by Temperature ---
        ax1 = fig.add_subplot(gs[0, 0])

        temp_action_data = []
        for temp in temperatures:
            runs = data[model][temp]
            all_actions = []
            for run_num, df in runs.items():
                all_actions.extend(df['answer'].tolist())

            total = len(all_actions)
            temp_action_data.append({
                'temp': f'T={temp}',
                'BUY': all_actions.count('BUY') / total * 100,
                'SELL': all_actions.count('SELL') / total * 100,
                'HOLD': all_actions.count('HOLD') / total * 100
            })

        temp_df = pd.DataFrame(temp_action_data)
        x = np.arange(len(temperatures))
        width = 0.25

        ax1.bar(x - width, temp_df['BUY'], width, label='BUY', color=ACTION_COLORS['BUY'], alpha=0.8)
        ax1.bar(x, temp_df['HOLD'], width, label='HOLD', color=ACTION_COLORS['HOLD'], alpha=0.8)
        ax1.bar(x + width, temp_df['SELL'], width, label='SELL', color=ACTION_COLORS['SELL'], alpha=0.8)

        ax1.set_xlabel('Temperature')
        ax1.set_ylabel('Percentage (%)')
        ax1.set_title('(A) Action Distribution', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(temp_df['temp'])
        ax1.legend(loc='upper right', fontsize=8)

        # --- Panel B: Cross-Temperature Agreement ---
        ax2 = fig.add_subplot(gs[0, 1])

        # Calculate agreement between temperatures (using majority vote per step)
        temp_decisions = {}
        for temp in temperatures:
            runs = data[model][temp]
            step_majority = {}
            for step in range(max(df['step'].max() for df in runs.values()) + 1):
                actions = []
                for run_num, df in runs.items():
                    step_df = df[df['step'] == step]
                    if len(step_df) > 0:
                        actions.append(step_df['answer'].iloc[0])
                if actions:
                    step_majority[step] = max(set(actions), key=actions.count)
            temp_decisions[temp] = step_majority

        # Calculate pairwise temperature agreement
        n_temps = len(temperatures)
        temp_agreement = np.zeros((n_temps, n_temps))

        for i, temp1 in enumerate(temperatures):
            for j, temp2 in enumerate(temperatures):
                if i == j:
                    temp_agreement[i, j] = 1.0
                else:
                    common_steps = set(temp_decisions[temp1].keys()) & set(temp_decisions[temp2].keys())
                    if common_steps:
                        agreements = sum(1 for s in common_steps
                                       if temp_decisions[temp1][s] == temp_decisions[temp2][s])
                        temp_agreement[i, j] = agreements / len(common_steps)

        im = ax2.imshow(temp_agreement, cmap=CMAP_AGREEMENT, vmin=0, vmax=1, aspect='auto')
        ax2.set_xticks(range(n_temps))
        ax2.set_yticks(range(n_temps))
        ax2.set_xticklabels([f'T={t}' for t in temperatures])
        ax2.set_yticklabels([f'T={t}' for t in temperatures])
        ax2.set_title('(B) Temperature Agreement Rate', fontweight='bold')

        for i in range(n_temps):
            for j in range(n_temps):
                val = temp_agreement[i, j]
                color = 'white' if val < 0.5 else 'black'
                ax2.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=10)

        cbar = plt.colorbar(im, ax=ax2, shrink=0.8)
        cbar.set_label('Agreement Rate', fontsize=9)

        # --- Panel C: Metrics Comparison Across Temperatures (Boxplots) ---
        metric_names = ['arr', 'sr', 'mdd']
        display_names = ['ARR', 'Sharpe', 'MDD']
        # ARR is divided by 100 to be on comparable scale
        scale_factors = {'arr': 100.0}

        # Split Panel C into 3 small subplots (one per metric) to avoid
        # squashing due to different value ranges.
        sub_gs = gs[1, :].subgridspec(1, 3, wspace=0.35)
        ax3_axes = [fig.add_subplot(sub_gs[0, i]) for i in range(3)]

        temp_positions = np.arange(len(temperatures))
        # Temperature colors: greenish palette (yellow-green-orange), cycle if needed
        temp_colors = [
            COLORS['success'],   # green
            '#A3CB38',           # yellow-green
            COLORS['warning'],   # yellow
            COLORS['tertiary'],  # orange
            COLORS['quaternary'] # red (fallback if many temps)
        ]

        # Legend for temperatures (use first few colors, cycle if needed)
        handles = [
            mpatches.Patch(color=temp_colors[i % len(temp_colors)], label=f'T={t}')
            for i, t in enumerate(temperatures)
        ]

        for i, (ax, metric, dn) in enumerate(zip(ax3_axes, metric_names, display_names)):
            per_temp_values = []
            all_vals = []

            for temp in temperatures:
                metrics_stats = calculate_metrics_stats(data, model, temp)
                if metric in metrics_stats:
                    raw_values = np.array(metrics_stats[metric]['values'])
                    scale = scale_factors.get(metric, 1.0)
                    scaled_values = raw_values / scale
                    per_temp_values.append(scaled_values)
                    all_vals.extend(scaled_values.tolist())
                else:
                    per_temp_values.append(np.array([]))

            # If everything is missing, show N/A
            if not any(len(v) > 0 for v in per_temp_values):
                ax.text(0.5, 0.5, 'N/A', transform=ax.transAxes, ha='center', va='center', fontsize=9)
            else:
                bp = ax.boxplot(
                    per_temp_values,
                    positions=temp_positions,
                    widths=0.6,
                    patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color=COLORS['quinary'], linewidth=1.4),
                    whiskerprops=dict(color='0.25', linewidth=0.9, alpha=0.8),
                    capprops=dict(color='0.25', linewidth=0.9, alpha=0.8),
                )
                for j, box in enumerate(bp['boxes']):
                    c = temp_colors[j % len(temp_colors)]
                    box.set_facecolor(c)
                    box.set_edgecolor(c)
                    box.set_alpha(0.55)
                    box.set_linewidth(0.9)

            ax.set_xticks(temp_positions)
            ax.set_xticklabels([f'T={t}' for t in temperatures], rotation=0, fontsize=8)
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)

            # Put metric name + range as x-axis label (keeps the panel title clean)
            if all_vals:
                ax.set_xlabel(f'{dn}\n[{min(all_vals):.2f}, {max(all_vals):.2f}]', fontsize=9)
            else:
                ax.set_xlabel(dn, fontsize=9)

            if i == 0:
                ax.set_ylabel('Value')
            else:
                ax.set_ylabel('')

        # Panel title + legend on the middle axis for a clean look
        ax3_axes[1].set_title('(C) Metric Variance', fontweight='bold')
        ax3_axes[1].legend(handles=handles, loc='upper right', fontsize=8, frameon=True)

        # --- Panel D & E: Step-wise Agreement per Temperature ---
        for idx, temp in enumerate(temperatures):
            ax = fig.add_subplot(gs[2, idx])
            step_var = calculate_step_variance(data, model, temp)

            if step_var is not None and len(step_var) > 0:
                colors = ['#E74C3C' if a < 0.6 else '#F39C12' if a < 0.8 else '#2ECC71'
                         for a in step_var['agreement']]
                ax.bar(step_var['step'], step_var['agreement'], color=colors, alpha=0.7, width=1.0)
                ax.axhline(y=0.6, color='red', linestyle='--', alpha=0.5)
                ax.axhline(y=0.8, color='orange', linestyle='--', alpha=0.5)
                ax.set_xlabel('Trading Step (Day)')
                ax.set_ylabel('Agreement Rate')
                ax.set_title(f'({"D" if idx == 0 else "E"}) Step-wise Agreement (T={temp})', fontweight='bold')
                ax.set_ylim(0, 1.05)

                mean_agr = step_var['agreement'].mean()
                ax.text(0.02, 0.95, f'Mean: {mean_agr:.1%}',
                       transform=ax.transAxes, fontsize=9, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # --- Panel F: Cumulative Returns Comparison ---
        ax6 = fig.add_subplot(gs[3, :])

        colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary']]
        for temp_idx, temp in enumerate(temperatures):
            runs = data[model][temp]
            for run_num, df in runs.items():
                if 'total_profit' in df.columns:
                    alpha = 0.3 if run_num > 1 else 0.8
                    label = f'T={temp}' if run_num == 1 else None
                    ax6.plot(df['step'], df['total_profit'],
                            color=colors[temp_idx % len(colors)],
                            alpha=alpha, linewidth=1.0, label=label)

        ax6.set_xlabel('Trading Step (Day)')
        ax6.set_ylabel('Cumulative Return (%)')
        ax6.set_title('(F) Cumulative Return', fontweight='bold')
        ax6.legend(loc='best', fontsize=9)
        ax6.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
        ax6.grid(True, alpha=0.3)

        # Save figure
        filename = f'cross_temp_instability_{model}'
        filepath = os.path.join(output_dir, f'{filename}.{fmt}')
        plt.savefig(filepath, format=fmt, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filepath}")


# ============================================================================
# FIGURE 3: Summary Comparison Across All Models
# ============================================================================

def plot_summary_comparison(data, output_dir, fmt='pdf'):
    """
    Create summary figure comparing all models.
    """
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    fig.suptitle('LLM Trading Decision Instability: Cross-Model Comparison',
                fontsize=14, fontweight='bold', y=0.98)

    models = list(data.keys())

    # --- Panel A: Agreement Rate by Model and Temperature ---
    ax1 = fig.add_subplot(gs[0, 0])

    agreement_data = []
    for model in models:
        short_name = get_short_model_name(model)
        for temp in sorted(data[model].keys()):
            step_var = calculate_step_variance(data, model, temp)
            if step_var is not None and len(step_var) > 0:
                mean_agreement = step_var['agreement'].mean()
                agreement_data.append({
                    'model': short_name,
                    'temperature': f'T={temp}',
                    'agreement': mean_agreement
                })

    if agreement_data:
        agr_df = pd.DataFrame(agreement_data)
        pivot_df = agr_df.pivot(index='model', columns='temperature', values='agreement')

        x = np.arange(len(pivot_df.index))
        width = 0.35

        for i, col in enumerate(pivot_df.columns):
            offset = (i - len(pivot_df.columns)/2 + 0.5) * width
            color = COLORS['primary'] if i == 0 else COLORS['secondary']
            ax1.bar(x + offset, pivot_df[col], width, label=col, color=color, alpha=0.8)

        ax1.set_xlabel('Model')
        ax1.set_ylabel('Mean Agreement Rate')
        ax1.set_title('(A) Decision Agreement Rate by Model', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(pivot_df.index, rotation=30, ha='right')
        ax1.legend(loc='upper right', fontsize=8)
        ax1.set_ylim(0, 1.05)
        ax1.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='High Agreement')
        ax1.axhline(y=0.6, color='red', linestyle='--', alpha=0.5, label='Low Agreement')

    # --- Panel B: Metric Variance Comparison ---
    ax2 = fig.add_subplot(gs[0, 1])

    variance_data = []
    for model in models:
        short_name = get_short_model_name(model)
        for temp in sorted(data[model].keys()):
            metrics_stats = calculate_metrics_stats(data, model, temp)
            if 'arr' in metrics_stats and metrics_stats['arr']['std'] > 0:
                cv = metrics_stats['arr']['std'] / abs(metrics_stats['arr']['mean']) if metrics_stats['arr']['mean'] != 0 else 0
                variance_data.append({
                    'model': short_name,
                    'temperature': f'T={temp}',
                    'cv': cv * 100  # Coefficient of Variation in %
                })

    if variance_data:
        var_df = pd.DataFrame(variance_data)
        pivot_df = var_df.pivot(index='model', columns='temperature', values='cv')

        x = np.arange(len(pivot_df.index))
        width = 0.35

        for i, col in enumerate(pivot_df.columns):
            offset = (i - len(pivot_df.columns)/2 + 0.5) * width
            color = COLORS['primary'] if i == 0 else COLORS['secondary']
            ax2.bar(x + offset, pivot_df[col], width, label=col, color=color, alpha=0.8)

        ax2.set_xlabel('Model')
        ax2.set_ylabel('Coefficient of Variation (%)')
        ax2.set_title('(B) Return Variance (CV) by Model', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(pivot_df.index, rotation=30, ha='right')
        ax2.legend(loc='upper right', fontsize=8)

    # --- Panel C: Final Returns Distribution ---
    ax3 = fig.add_subplot(gs[1, 0])

    return_data = []
    positions = []
    labels = []
    colors_list = []

    pos = 0
    for model in models:
        short_name = get_short_model_name(model)
        for temp in sorted(data[model].keys()):
            metrics_stats = calculate_metrics_stats(data, model, temp)
            if 'total_profit_pct' in metrics_stats:
                return_data.append(metrics_stats['total_profit_pct']['values'])
                positions.append(pos)
                labels.append(f'{short_name}\nT={temp}')
                colors_list.append(COLORS['primary'] if temp == 0.0 else COLORS['secondary'])
                pos += 1

    if return_data:
        bp = ax3.boxplot(return_data, positions=positions, widths=0.6, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors_list):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax3.set_xticks(positions)
        ax3.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
        ax3.set_ylabel('Final Return (%)')
        ax3.set_title('(C) Final Return Distribution', fontweight='bold')
        ax3.axhline(y=0, color='gray', linestyle='-', alpha=0.3)

    # --- Panel D: Disagreement Steps Percentage ---
    ax4 = fig.add_subplot(gs[1, 1])

    disagreement_data = []
    for model in models:
        short_name = get_short_model_name(model)
        for temp in sorted(data[model].keys()):
            step_var = calculate_step_variance(data, model, temp)
            if step_var is not None and len(step_var) > 0:
                disagreement_pct = (step_var['agreement'] < 1.0).mean() * 100
                disagreement_data.append({
                    'model': short_name,
                    'temperature': f'T={temp}',
                    'disagreement': disagreement_pct
                })

    if disagreement_data:
        dis_df = pd.DataFrame(disagreement_data)
        pivot_df = dis_df.pivot(index='model', columns='temperature', values='disagreement')

        x = np.arange(len(pivot_df.index))
        width = 0.35

        for i, col in enumerate(pivot_df.columns):
            offset = (i - len(pivot_df.columns)/2 + 0.5) * width
            color = COLORS['primary'] if i == 0 else COLORS['secondary']
            ax4.bar(x + offset, pivot_df[col], width, label=col, color=color, alpha=0.8)

        ax4.set_xlabel('Model')
        ax4.set_ylabel('Disagreement Steps (%)')
        ax4.set_title('(D) Percentage of Steps with Disagreement', fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(pivot_df.index, rotation=30, ha='right')
        ax4.legend(loc='upper right', fontsize=8)

    # Save figure
    filepath = os.path.join(output_dir, f'summary_comparison.{fmt}')
    plt.savefig(filepath, format=fmt, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def main():
    args = parse_args()

    input_dir = os.path.join(root, args.input_dir)
    output_dir = os.path.join(root, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading experiment data from: {input_dir}")
    data = load_all_experiments(input_dir)

    if data is None:
        print("No data to visualize.")
        return

    print(f"\nModels found: {list(data.keys())}")
    for model in data:
        print(f"  {model}: temperatures {list(data[model].keys())}")

    print(f"\nGenerating publication-quality figures...")
    print(f"Output format: {args.format}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)

    # Generate figures
    print("\n1. Generating cross-run instability figures...")
    plot_cross_run_instability(data, output_dir, args.format)

    print("\n2. Generating cross-temperature instability figures...")
    plot_cross_temperature_instability(data, output_dir, args.format)

    print("\n3. Generating summary comparison figure...")
    # plot_summary_comparison(data, output_dir, args.format)

    print("\n" + "=" * 60)
    print("All figures generated successfully!")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
