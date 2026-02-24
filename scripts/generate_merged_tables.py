#!/usr/bin/env python3
"""
生成合并T=0和T=0.7的LaTeX表格
每个指标下分两列，竖线隔开，用resizebox控制宽度
"""
import json

# 读取数据
with open('/home/zhaomingxuan/FactorStrategyLLM/latex/figures/appendix/bench_result/t=0/summary_metrics_result_pass_5_20260205_203032.json', 'r') as f:
    data_t0 = json.load(f)

with open('/home/zhaomingxuan/FactorStrategyLLM/latex/figures/appendix/bench_result/t=0.7/summary_metrics_result_pass_5_20260205_132930.json', 'r') as f:
    data_t07 = json.load(f)

model_order = [
    'claude-sonnet-4.5', 'deepseek-v3.2', 'gpt-5.2',
    'gemini-3-flash-preview', 'gemini-3-pro-preview', 'grok-4.1-fast'
]
model_names = {
    'claude-sonnet-4.5': 'Claude Sonnet 4.5',
    'deepseek-v3.2': 'DeepSeek V3.2',
    'gpt-5.2': 'GPT-5.2',
    'gemini-3-flash-preview': 'Gemini 3 Flash',
    'gemini-3-pro-preview': 'Gemini 3 Pro',
    'grok-4.1-fast': 'Grok 4.1 Fast'
}

TOLERANCE = 0.00001

def fmt(val, std):
    return f"{val:.3f}{{\\scriptsize$\\pm${std:.3f}}}"

def bold(s):
    return f"\\textbf{{{s}}}"

def get_metrics(data, key, table_type):
    """提取某个模型在某个level/asset下的指标"""
    result = {}
    for model in model_order:
        if table_type == 'level':
            d = data['by_level'][key][model]['AVG']
        else:
            d = data['overall'][model][key]
        result[model] = {
            'sr': d['sr']['mean'], 'sr_std': d['sr']['std'],
            'arr': d['arr']['mean'], 'arr_std': d['arr']['std'],
            'mdd': abs(d['mdd']['mean']), 'mdd_std': d['mdd']['std'],
            'cr': d['cr']['mean'], 'cr_std': d['cr']['std'],
            'sor': d['sor']['mean'], 'sor_std': d['sor']['std'],
            'vol': d['vol']['mean'], 'vol_std': d['vol']['std'],
        }
    return result

def find_best(metrics_dict, metric, direction='max'):
    vals = [m[metric] for m in metrics_dict.values()]
    return min(vals) if direction == 'min' else max(vals)

def generate_merged_table(key, table_type):
    """生成合并的T=0/T=0.7表格"""
    m_t0 = get_metrics(data_t0, key, table_type)
    m_t07 = get_metrics(data_t07, key, table_type)

    # 找每列的最优值
    metrics_info = [
        ('sr', 'max'), ('arr', 'max'), ('mdd', 'min'),
        ('cr', 'max'), ('sor', 'max'), ('vol', 'min')
    ]
    best_t0 = {m: find_best(m_t0, m, d) for m, d in metrics_info}
    best_t07 = {m: find_best(m_t07, m, d) for m, d in metrics_info}

    # 找SR最优的模型（用于模型名加粗）
    sr_best_model_t0 = max(model_order, key=lambda x: m_t0[x]['sr'])
    sr_best_model_t07 = max(model_order, key=lambda x: m_t07[x]['sr'])

    if table_type == 'level':
        caption = f"Model performance on \\textbf{{{key}}} tasks (mean $\\pm$ std across all assets)."
        label = f"tab:{key.lower()}_performance"
    else:
        caption = f"Model performance on \\textbf{{{key}}} (mean $\\pm$ std across 270 queries)."
        label = f"tab:{key.lower()}"

    lines = []
    lines.append("\\begin{table*}[h]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{l|cc|cc|cc|cc|cc|cc}")
    lines.append("\\toprule")

    # 表头第一行：指标名
    lines.append(
        "\\textbf{Model}"
        " & \\multicolumn{2}{c|}{\\textbf{SR}$\\uparrow$}"
        " & \\multicolumn{2}{c|}{\\textbf{ARR}$\\uparrow$}"
        " & \\multicolumn{2}{c|}{\\textbf{MDD}$\\downarrow$}"
        " & \\multicolumn{2}{c|}{\\textbf{CR}$\\uparrow$}"
        " & \\multicolumn{2}{c|}{\\textbf{SOR}$\\uparrow$}"
        " & \\multicolumn{2}{c}{\\textbf{VOL}$\\downarrow$} \\\\"
    )

    # 表头第二行：T=0 / T=0.7
    temp_row = "& T=0 & T=0.7 " * 6 + "\\\\"
    lines.append(temp_row)
    lines.append("\\midrule")

    # 数据行
    for model in model_order:
        name = model_names[model]

        # 判断模型名是否需要加粗（SR最优）
        if abs(m_t0[model]['sr'] - best_t0['sr']) < TOLERANCE or \
           abs(m_t07[model]['sr'] - best_t07['sr']) < TOLERANCE:
            name = bold(name)

        cells = [name]
        for metric, direction in metrics_info:
            for temp_data, best_dict in [(m_t0, best_t0), (m_t07, best_t07)]:
                val = temp_data[model][metric]
                std = temp_data[model][f'{metric}_std']
                cell = fmt(val, std)
                if abs(val - best_dict[metric]) < TOLERANCE:
                    cell = bold(cell)
                cells.append(cell)

        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table*}")

    return "\n".join(lines)


# 生成所有合并表格
output_parts = []

# Overall表格单独处理
def generate_overall_merged():
    m_t0 = {}
    m_t07 = {}
    for model in model_order:
        d0 = data_t0['overall'][model]['AVG']
        d7 = data_t07['overall'][model]['AVG']
        m_t0[model] = {
            'sr': d0['sr']['mean'], 'sr_std': d0['sr']['std'],
            'arr': d0['arr']['mean'], 'arr_std': d0['arr']['std'],
            'mdd': abs(d0['mdd']['mean']), 'mdd_std': d0['mdd']['std'],
            'cr': d0['cr']['mean'], 'cr_std': d0['cr']['std'],
            'sor': d0['sor']['mean'], 'sor_std': d0['sor']['std'],
            'vol': d0['vol']['mean'], 'vol_std': d0['vol']['std'],
        }
        m_t07[model] = {
            'sr': d7['sr']['mean'], 'sr_std': d7['sr']['std'],
            'arr': d7['arr']['mean'], 'arr_std': d7['arr']['std'],
            'mdd': abs(d7['mdd']['mean']), 'mdd_std': d7['mdd']['std'],
            'cr': d7['cr']['mean'], 'cr_std': d7['cr']['std'],
            'sor': d7['sor']['mean'], 'sor_std': d7['sor']['std'],
            'vol': d7['vol']['mean'], 'vol_std': d7['vol']['std'],
        }

    metrics_info = [
        ('sr', 'max'), ('arr', 'max'), ('mdd', 'min'),
        ('cr', 'max'), ('sor', 'max'), ('vol', 'min')
    ]
    best_t0 = {m: find_best(m_t0, m, d) for m, d in metrics_info}
    best_t07 = {m: find_best(m_t07, m, d) for m, d in metrics_info}

    lines = []
    lines.append("\\begin{table*}[h]")
    lines.append("\\centering")
    lines.append("\\caption{Overall model performance across all 270 queries and 7 assets (mean $\\pm$ std).}")
    lines.append("\\label{tab:overall_performance}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{l|cc|cc|cc|cc|cc|cc}")
    lines.append("\\toprule")
    lines.append(
        "\\textbf{Model}"
        " & \\multicolumn{2}{c|}{\\textbf{SR}$\\uparrow$}"
        " & \\multicolumn{2}{c|}{\\textbf{ARR}$\\uparrow$}"
        " & \\multicolumn{2}{c|}{\\textbf{MDD}$\\downarrow$}"
        " & \\multicolumn{2}{c|}{\\textbf{CR}$\\uparrow$}"
        " & \\multicolumn{2}{c|}{\\textbf{SOR}$\\uparrow$}"
        " & \\multicolumn{2}{c}{\\textbf{VOL}$\\downarrow$} \\\\"
    )
    lines.append("& T=0 & T=0.7 " * 6 + "\\\\")
    lines.append("\\midrule")

    for model in model_order:
        name = model_names[model]
        if abs(m_t0[model]['sr'] - best_t0['sr']) < TOLERANCE or \
           abs(m_t07[model]['sr'] - best_t07['sr']) < TOLERANCE:
            name = bold(name)

        cells = [name]
        for metric, direction in metrics_info:
            for temp_data, best_dict in [(m_t0, best_t0), (m_t07, best_t07)]:
                val = temp_data[model][metric]
                std = temp_data[model][f'{metric}_std']
                cell = fmt(val, std)
                if abs(val - best_dict[metric]) < TOLERANCE:
                    cell = bold(cell)
                cells.append(cell)
        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


# Overall
output_parts.append("% ===== Overall Table =====\n")
output_parts.append(generate_overall_merged())

# L1/L2/L3
for level in ['L1', 'L2', 'L3']:
    output_parts.append(f"\n\n% ===== {level} Table =====\n")
    output_parts.append(generate_merged_table(level, 'level'))

# Assets
for asset in ['BTCUSDT', 'ETHUSDT', 'AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA']:
    output_parts.append(f"\n\n% ===== {asset} Table =====\n")
    output_parts.append(generate_merged_table(asset, 'asset'))

with open('/home/zhaomingxuan/FactorStrategyLLM/latex/generated_merged_tables.tex', 'w') as f:
    f.write("\n".join(output_parts))

print("Done! Generated 11 merged tables.")
