#!/usr/bin/env python3
"""
将appendix.tex中的22个分离表格替换为11个合并表格
"""

# 读取文件
with open('/home/zhaomingxuan/FactorStrategyLLM/latex/appendix.tex', 'r') as f:
    content = f.read()

with open('/home/zhaomingxuan/FactorStrategyLLM/latex/generated_merged_tables.tex', 'r') as f:
    merged = f.read()

# 提取各个合并表格
def extract_table(text, marker):
    start = text.find(marker)
    if start == -1:
        return None
    # 找到marker后的第一个 \begin{table*}
    tbl_start = text.find("\\begin{table*}", start)
    tbl_end = text.find("\\end{table*}", tbl_start) + len("\\end{table*}")
    return text[tbl_start:tbl_end]

merged_tables = {
    'overall': extract_table(merged, "% ===== Overall Table ====="),
    'L1': extract_table(merged, "% ===== L1 Table ====="),
    'L2': extract_table(merged, "% ===== L2 Table ====="),
    'L3': extract_table(merged, "% ===== L3 Table ====="),
    'BTCUSDT': extract_table(merged, "% ===== BTCUSDT Table ====="),
    'ETHUSDT': extract_table(merged, "% ===== ETHUSDT Table ====="),
    'AAPL': extract_table(merged, "% ===== AAPL Table ====="),
    'GOOGL': extract_table(merged, "% ===== GOOGL Table ====="),
    'MSFT': extract_table(merged, "% ===== MSFT Table ====="),
    'NVDA': extract_table(merged, "% ===== NVDA Table ====="),
    'TSLA': extract_table(merged, "% ===== TSLA Table ====="),
}

def find_table_range(text, caption_fragment):
    """找到包含某caption的table*的起止位置"""
    idx = text.find(caption_fragment)
    if idx == -1:
        return None, None
    # 向前找 \begin{table*}
    start = text.rfind("\\begin{table*}", 0, idx)
    # 向后找 \end{table*}
    end = text.find("\\end{table*}", idx) + len("\\end{table*}")
    return start, end

# 替换策略：从后往前替换，避免偏移量问题
replacements = []

# Overall: 两个表 -> 一个合并表
s1, e1 = find_table_range(content, "Overall model performance across all 270 queries and 7 assets at T=0.0")
s2, e2 = find_table_range(content, "Overall model performance across all 270 queries and 7 assets at T=0.7")
if s1 is not None and s2 is not None:
    replacements.append((s1, e2, merged_tables['overall']))
    print(f"✓ Overall: lines {content[:s1].count(chr(10))+1}-{content[:e2].count(chr(10))+1}")

# L1
s1, e1 = find_table_range(content, "\\textbf{L1} tasks at T=0.0")
s2, e2 = find_table_range(content, "\\textbf{L1} tasks at T=0.7")
if s1 is not None and s2 is not None:
    replacements.append((s1, e2, merged_tables['L1']))
    print(f"✓ L1: lines {content[:s1].count(chr(10))+1}-{content[:e2].count(chr(10))+1}")

# L2
s1, e1 = find_table_range(content, "\\textbf{L2} tasks at T=0.0")
s2, e2 = find_table_range(content, "\\textbf{L2} tasks at T=0.7")
if s1 is not None and s2 is not None:
    replacements.append((s1, e2, merged_tables['L2']))
    print(f"✓ L2: lines {content[:s1].count(chr(10))+1}-{content[:e2].count(chr(10))+1}")

# L3
s1, e1 = find_table_range(content, "\\textbf{L3} tasks at T=0.0")
s2, e2 = find_table_range(content, "\\textbf{L3} tasks at T=0.7")
if s1 is not None and s2 is not None:
    replacements.append((s1, e2, merged_tables['L3']))
    print(f"✓ L3: lines {content[:s1].count(chr(10))+1}-{content[:e2].count(chr(10))+1}")

# Assets
for asset in ['BTCUSDT', 'ETHUSDT', 'AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA']:
    s1, e1 = find_table_range(content, f"\\textbf{{{asset}}} at T=0.0")
    s2, e2 = find_table_range(content, f"\\textbf{{{asset}}} at T=0.7")
    if s1 is not None and s2 is not None:
        replacements.append((s1, e2, merged_tables[asset]))
        print(f"✓ {asset}: lines {content[:s1].count(chr(10))+1}-{content[:e2].count(chr(10))+1}")

# 从后往前替换
replacements.sort(key=lambda x: x[0], reverse=True)
for start, end, new_text in replacements:
    content = content[:start] + new_text + content[end:]

with open('/home/zhaomingxuan/FactorStrategyLLM/latex/appendix.tex', 'w') as f:
    f.write(content)

print(f"\n✅ 完成！共替换 {len(replacements)} 对表格为合并表格")
