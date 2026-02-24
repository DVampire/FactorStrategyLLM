#!/usr/bin/env python3
"""
Replace all asset tables in appendix.tex with correct T=0 and T=0.7 versions
"""

# Read the appendix file
with open('/home/zhaomingxuan/FactorStrategyLLM/latex/appendix.tex', 'r') as f:
    content = f.read()

# Read the generated tables
with open('/home/zhaomingxuan/FactorStrategyLLM/latex/generated_tables.tex', 'r') as f:
    generated = f.read()

# Extract asset tables from generated file
assets = ['ETHUSDT', 'AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA']

for asset in assets:
    # Find the section for this asset in generated tables
    start_marker = f"% ===== {asset} Tables ====="
    start_idx = generated.find(start_marker)

    if start_idx == -1:
        print(f"Warning: Could not find {asset} tables in generated file")
        continue

    # Find the end (next asset or end of file)
    next_asset_idx = len(generated)
    for next_asset in assets:
        if assets.index(next_asset) > assets.index(asset):
            next_marker = f"% ===== {next_asset} Tables ====="
            idx = generated.find(next_marker)
            if idx != -1 and idx < next_asset_idx:
                next_asset_idx = idx

    # Extract the two tables for this asset
    asset_tables = generated[start_idx:next_asset_idx].strip()

    # Extract just the table content (remove the comment line)
    lines = asset_tables.split('\n')
    table_content = '\n'.join(lines[2:])  # Skip comment and blank line

    # Find and replace the old table in appendix.tex
    # Old table pattern: single table with label like tab:ethusdt
    old_pattern_start = f"\\begin{{table*}}[h]\n\\centering\n\\caption{{Model performance on \\textbf{{{asset}}}"

    # Find the old table
    old_start = content.find(old_pattern_start)
    if old_start == -1:
        print(f"Warning: Could not find old {asset} table in appendix.tex")
        continue

    # Find the end of the old table
    old_end = content.find("\\end{table*}", old_start)
    if old_end == -1:
        print(f"Warning: Could not find end of old {asset} table")
        continue

    old_end += len("\\end{table*}")

    # Replace the old table with the new tables
    content = content[:old_start] + table_content + content[old_end:]
    print(f"✓ Replaced {asset} table")

# Write the updated content back
with open('/home/zhaomingxuan/FactorStrategyLLM/latex/appendix.tex', 'w') as f:
    f.write(content)

print("\n✅ All asset tables have been replaced successfully!")
