#!/usr/bin/env python3
"""
生成所有LaTeX表格的完整脚本 - 修复标粗逻辑
"""
import json

# 读取数据
with open('/home/zhaomingxuan/FactorStrategyLLM/latex/figures/appendix/bench_result/t=0/summary_metrics_result_pass_5_20260205_203032.json', 'r') as f:
    data_t0 = json.load(f)

with open('/home/zhaomingxuan/FactorStrategyLLM/latex/figures/appendix/bench_result/t=0.7/summary_metrics_result_pass_5_20260205_132930.json', 'r') as f:
    data_t07 = json.load(f)

model_order = ['claude-sonnet-4.5', 'deepseek-v3.2', 'gpt-5.2', 'gemini-3-flash-preview', 'gemini-3-pro-preview', 'grok-4.1-fast']
model_names = {
    'claude-sonnet-4.5': 'Claude Sonnet 4.5',
    'deepseek-v3.2': 'DeepSeek V3.2',
    'gpt-5.2': 'GPT-5.2',
    'gemini-3-flash-preview': 'Gemini 3 Flash',
    'gemini-3-pro-preview': 'Gemini 3 Pro',
    'grok-4.1-fast': 'Grok 4.1 Fast'
}

def format_value(val, std):
    """格式化数值"""
    return f"{val:.3f}{{\\scriptsize$\\pm${std:.3f}}}"

def generate_table(data, level_or_asset, temp_label, table_type='level'):
    """生成表格"""
    lines = []
    lines.append("\\begin{table*}[h]")
    lines.append("\\centering")

    if table_type == 'level':
        caption = f"Model performance on \\textbf{{{level_or_asset}}} tasks at {temp_label} (mean $\\pm$ std across all assets)."
        label = f"tab:{level_or_asset.lower()}_performance_{temp_label.replace('.', '_').replace('=', '')}"
    else:
        caption = f"Model performance on \\textbf{{{level_or_asset}}} at {temp_label} (mean $\\pm$ std across 270 queries)."
        label = f"tab:{level_or_asset.lower()}_{temp_label.replace('.', '_').replace('=', '')}"

    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Model} & \\textbf{SR}$\\uparrow$ & \\textbf{ARR}$\\uparrow$ & \\textbf{MDD}$\\downarrow$ & \\textbf{CR}$\\uparrow$ & \\textbf{SOR}$\\uparrow$ & \\textbf{VOL}$\\downarrow$ \\\\")
    lines.append("\\midrule")

    # 收集数据
    all_data = {}
    for model in model_order:
        if table_type == 'level':
            avg_data = data['by_level'][level_or_asset][model]['AVG']
        else:
            avg_data = data['overall'][model][level_or_asset]

        all_data[model] = {
            'sr': avg_data['sr']['mean'],
            'arr': avg_data['arr']['mean'],
            'mdd': abs(avg_data['mdd']['mean']),
            'cr': avg_data['cr']['mean'],
            'sor': avg_data['sor']['mean'],
            'vol': avg_data['vol']['mean']
        }

    # 找最优值（使用原始精确值）
    best = {
        'sr': max(all_data.values(), key=lambda x: x['sr'])['sr'],
        'arr': max(all_data.values(), key=lambda x: x['arr'])['arr'],
        'mdd': min(all_data.values(), key=lambda x: x['mdd'])['mdd'],
        'cr': max(all_data.values(), key=lambda x: x['cr'])['cr'],
        'sor': max(all_data.values(), key=lambda x: x['sor'])['sor'],
        'vol': min(all_data.values(), key=lambda x: x['vol'])['vol']
    }

    # 生成每行
    for model in model_order:
        if table_type == 'level':
            avg_data = data['by_level'][level_or_asset][model]['AVG']
        else:
            avg_data = data['overall'][model][level_or_asset]

        model_name = model_names[model]

        sr_val = format_value(avg_data['sr']['mean'], avg_data['sr']['std'])
        arr_val = format_value(avg_data['arr']['mean'], avg_data['arr']['std'])
        mdd_val = format_value(abs(avg_data['mdd']['mean']), avg_data['mdd']['std'])
        cr_val = format_value(avg_data['cr']['mean'], avg_data['cr']['std'])
        sor_val = format_value(avg_data['sor']['mean'], avg_data['sor']['std'])
        vol_val = format_value(avg_data['vol']['mean'], avg_data['vol']['std'])

        # 标记最优值 - 使用更严格的容差 0.00001
        TOLERANCE = 0.00001
        if abs(avg_data['sr']['mean'] - best['sr']) < TOLERANCE:
            sr_val = f"\\textbf{{{sr_val}}}"
            model_name = f"\\textbf{{{model_name}}}"
        if abs(avg_data['arr']['mean'] - best['arr']) < TOLERANCE:
            arr_val = f"\\textbf{{{arr_val}}}"
        if abs(abs(avg_data['mdd']['mean']) - best['mdd']) < TOLERANCE:
            mdd_val = f"\\textbf{{{mdd_val}}}"
        if abs(avg_data['cr']['mean'] - best['cr']) < TOLERANCE:
            cr_val = f"\\textbf{{{cr_val}}}"
        if abs(avg_data['sor']['mean'] - best['sor']) < TOLERANCE:
            sor_val = f"\\textbf{{{sor_val}}}"
        if abs(avg_data['vol']['mean'] - best['vol']) < TOLERANCE:
            vol_val = f"\\textbf{{{vol_val}}}"

        line = f"{model_name} & {sr_val} & {arr_val} & {mdd_val} & {cr_val} & {sor_val} & {vol_val} \\\\"
        lines.append(line)

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")

    return "\n".join(lines)

# 生成所有表格并保存
output = []

# L1/L2/L3表格
for level in ['L1', 'L2', 'L3']:
    output.append(f"\n% ===== {level} Tables =====\n")
    output.append(generate_table(data_t0, level, "T=0.0", 'level'))
    output.append("\n")
    output.append(generate_table(data_t07, level, "T=0.7", 'level'))
    output.append("\n")

# 资产表格
assets = ['BTCUSDT', 'ETHUSDT', 'AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA']
for asset in assets:
    output.append(f"\n% ===== {asset} Tables =====\n")
    output.append(generate_table(data_t0, asset, "T=0.0", 'asset'))
    output.append("\n")
    output.append(generate_table(data_t07, asset, "T=0.7", 'asset'))
    output.append("\n")

# 保存到文件
with open('/home/zhaomingxuan/FactorStrategyLLM/latex/generated_tables_fixed.tex', 'w') as f:
    f.write("\n".join(output))

print("✅ 所有表格已生成并保存到: latex/generated_tables_fixed.tex")
print(f"✅ 共生成 {len([x for x in output if 'begin{table' in x])} 个表格")
print("\n修复说明：")
print("  • 将标粗容差从 0.001 改为 0.00001")
print("  • 这样只有真正的最优值才会被标粗")
print("  • 避免了接近但不是最优的值被错误标粗")
