#!/usr/bin/env python3
"""
替换 benchmark samples 中不重叠的 query。

将 sampled_30 中不在 filtered_top30 中的 query 替换为 filtered_top30 中对应位置的 query，
并将 success 设为 false，以便后续使用 --retry-failed 重新生成。
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Set


def load_queries(base_dir: Path) -> tuple:
    """加载三个 query 文件"""
    with open(base_dir / "generated_queries.json") as f:
        original = json.load(f)
    with open(base_dir / "generated_queries_sampled_30.json") as f:
        sampled = json.load(f)
    with open(base_dir / "generated_queries_filtered_top30.json") as f:
        filtered = json.load(f)
    return original, sampled, filtered


def get_original_indices(orig_list: List, selected_list: List) -> List[int]:
    """获取 selected_list 中每个 query 在 orig_list 中的原始索引"""
    indices = []
    for sq in selected_list:
        key = str(sq)[:150]
        for i, oq in enumerate(orig_list):
            if str(oq)[:150] == key:
                indices.append(i)
                break
    return indices


def compute_overlap_and_replace(original, sampled, filtered) -> Dict[str, Dict]:
    """计算每个 level 的重叠和需要替换的位置"""
    result = {}

    for level in sorted(original.keys()):
        sampled_orig_idx = get_original_indices(original[level], sampled[level])
        filtered_orig_idx = get_original_indices(original[level], filtered[level])

        # 原始索引 -> filtered 位置
        filtered_orig_to_pos = {orig_idx: pos for pos, orig_idx in enumerate(filtered_orig_idx)}

        overlap_pos = set()
        replace_pos = set()

        for pos, orig_idx in enumerate(sampled_orig_idx):
            if orig_idx in filtered_orig_to_pos:
                overlap_pos.add(pos)
            else:
                replace_pos.add(pos)

        result[level] = {
            'overlap_pos': overlap_pos,
            'replace_pos': replace_pos,
        }

    return result


def parse_sample_filename(filename: str) -> tuple:
    """解析 sample 文件名，返回 (model, level, query_idx, sample_id)"""
    # openrouter_claude-sonnet-4.5_L1_easy_0_0.json
    pattern = r"openrouter_(.+)_(L\d+_\w+)_(\d+)_(\d+)\.json"
    match = re.match(pattern, filename)
    if match:
        model = match.group(1)
        level = match.group(2)
        query_idx = int(match.group(3))
        sample_id = int(match.group(4))
        return model, level, query_idx, sample_id
    return None


def process_benchmark_dir(
    benchmark_dir: Path,
    overlap_map: Dict[str, Dict],
    filtered: Dict[str, List],
    dry_run: bool = False
) -> tuple:
    """处理一个 benchmark 目录"""
    samples_dir = benchmark_dir / "samples"
    if not samples_dir.exists():
        print(f"  警告: samples 目录不存在: {samples_dir}")
        return 0, 0

    modified_count = 0
    skipped_count = 0

    for sample_file in samples_dir.glob("*.json"):
        parsed = parse_sample_filename(sample_file.name)
        if not parsed:
            continue

        model, level, query_idx, sample_id = parsed

        if level not in overlap_map:
            continue

        # 检查是否需要替换
        if query_idx in overlap_map[level]['overlap_pos']:
            skipped_count += 1
            continue

        if query_idx in overlap_map[level]['replace_pos']:
            # 需要替换
            if not dry_run:
                with open(sample_file, 'r') as f:
                    sample = json.load(f)

                # 替换 query_text
                new_query = filtered[level][query_idx]
                sample['query_text'] = new_query['query']
                sample['success'] = False
                sample['response'] = ""
                sample['error'] = None

                with open(sample_file, 'w') as f:
                    json.dump(sample, f, indent=2, ensure_ascii=False)

            modified_count += 1

    return modified_count, skipped_count


def update_benchmark_config(benchmark_dir: Path, dry_run: bool = False):
    """更新 benchmark_config.json 中的 query_file"""
    config_file = benchmark_dir / "benchmark_config.json"
    if not config_file.exists():
        print(f"  警告: 配置文件不存在: {config_file}")
        return

    with open(config_file, 'r') as f:
        config = json.load(f)

    old_query_file = config.get('query_file', '')
    new_query_file = old_query_file.replace(
        'generated_queries_sampled_30.json',
        'generated_queries_filtered_top30.json'
    )

    if old_query_file != new_query_file:
        config['query_file'] = new_query_file
        if not dry_run:
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"  更新 query_file: {old_query_file} -> {new_query_file}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="替换 benchmark samples 中不重叠的 query")
    parser.add_argument("--dry-run", action="store_true", help="只显示将要修改的内容，不实际修改")
    args = parser.parse_args()

    # 路径配置
    query_base = Path(".mingxuan/generated_queries/openai-gpt-5.2_20260131_175518")
    benchmark_dirs = [
        Path(".mingxuan/benchmark_results/bench_20260201_152750_t=0.7"),
        Path(".mingxuan/benchmark_results/bench_20260203_153851_t=0"),
    ]

    print("加载 query 文件...")
    original, sampled, filtered = load_queries(query_base)

    print("\n计算重叠和替换映射...")
    overlap_map = compute_overlap_and_replace(original, sampled, filtered)

    for level, info in sorted(overlap_map.items()):
        print(f"  {level}: 保留 {len(info['overlap_pos'])}, 替换 {len(info['replace_pos'])}")

    total_overlap = sum(len(info['overlap_pos']) for info in overlap_map.values())
    total_replace = sum(len(info['replace_pos']) for info in overlap_map.values())
    print(f"\n总计: 保留 {total_overlap}, 替换 {total_replace}")

    if args.dry_run:
        print("\n[DRY RUN] 以下是将要执行的操作:")

    # 处理每个 benchmark 目录
    for benchmark_dir in benchmark_dirs:
        print(f"\n处理: {benchmark_dir}")

        modified, skipped = process_benchmark_dir(
            benchmark_dir, overlap_map, filtered, dry_run=args.dry_run
        )
        print(f"  修改: {modified} 个文件, 跳过: {skipped} 个文件")

        update_benchmark_config(benchmark_dir, dry_run=args.dry_run)

    print("\n完成!")


if __name__ == "__main__":
    main()
