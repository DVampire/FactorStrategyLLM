"""
将规范化后的Excel数据导出为JSON格式
按策略分组，每个策略包含多个因子
"""
import pandas as pd
import json
from pathlib import Path


def export_to_json(input_excel: Path, output_json: Path):
    """将规范化后的Excel导出为JSON"""
    df = pd.read_excel(input_excel)

    # 按策略分组
    strategies = []
    for strategy_name, group in df.groupby("策略名称", sort=False):
        # 策略级别的信息（取第一行）
        first_row = group.iloc[0]

        strategy_data = {
            "strategy_name": strategy_name,
            "strategy_logic": str(first_row.get("策略逻辑", "")) if pd.notna(first_row.get("策略逻辑")) else "",
            "strategy_design_reason": str(first_row.get("策略设计理由", "")) if pd.notna(first_row.get("策略设计理由")) else "",
            # "source": str(first_row.get("来源", "")) if pd.notna(first_row.get("来源")) else "",  # 移除source字段
            "is_deep_learning": str(first_row.get("是否深度学习", "")) if pd.notna(first_row.get("是否深度学习")) else "",
            "is_multi_stock": str(first_row.get("是否多股策略", "")) if pd.notna(first_row.get("是否多股策略")) else "",
            "factors": []
        }

        # 因子列表
        for _, row in group.iterrows():
            factor = {
                "factor_name": str(row.get("因子", "")) if pd.notna(row.get("因子")) else "",
                "factor_definition": str(row.get("因子或因子策略定义", "")) if pd.notna(row.get("因子或因子策略定义")) else ""
            }
            strategy_data["factors"].append(factor)

        strategies.append(strategy_data)

    # 保存JSON
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(strategies, f, ensure_ascii=False, indent=2)

    print(f"[OK] JSON已保存: {output_json}")
    print(f"策略数量: {len(strategies)}")

    # 统计
    total_factors = sum(len(s["factors"]) for s in strategies)
    single_factor = sum(1 for s in strategies if len(s["factors"]) == 1)
    multi_factor = sum(1 for s in strategies if len(s["factors"]) > 1)

    print(f"因子总数: {total_factors}")
    print(f"单因子策略: {single_factor}")
    print(f"多因子策略: {multi_factor}")

    # 显示示例
    if strategies:
        print("\n示例（第1个策略）:")
        print(json.dumps(strategies[0], ensure_ascii=False, indent=2)[:500] + "...")


if __name__ == "__main__":
    input_file = Path(__file__).parent.parent / "data/SFT/processed/factor_classified_normalized.xlsx"
    output_file = Path(__file__).parent.parent / "data/SFT/processed/factor_classified_normalized.json"

    export_to_json(input_file, output_file)
