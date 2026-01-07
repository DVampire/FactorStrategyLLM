"""
将补全理由后的Excel数据导出为JSON格式
适配 20251224-SFT-因子策略_reason_filled.xlsx 的列名
并从 factor_classified.xlsx 合并"是否多股策略"列

列名映射：
- 策略名称 -> strategy_name
- 因子 -> factor_name
- 因子或因子策略定义 -> factor_definition
- 策略设计理由 -> strategy_design_reason
- 策略逻辑 -> strategy_logic
- 策略代码 -> strategy_code (新增)
- 来源 -> source
- 是否多股策略 -> is_multi_stock (从 factor_classified.xlsx 合并)
"""
import pandas as pd
import json
from pathlib import Path


def export_to_json(input_excel: Path, output_json: Path, classified_excel: Path = None):
    """将补全理由后的Excel导出为JSON，合并分类信息"""
    df = pd.read_excel(input_excel)

    print(f"原始列名: {list(df.columns)}")
    print(f"原始行数: {len(df)}")

    # 如果缺少"是否多股策略"列，从 classified_excel 合并
    if "是否多股策略" not in df.columns and classified_excel and classified_excel.exists():
        print(f"\n合并分类信息从: {classified_excel}")
        df_classified = pd.read_excel(classified_excel)

        # 按(策略名称, 因子)合并
        if "是否多股策略" in df_classified.columns:
            merge_cols = ["策略名称", "因子"]
            df_classified_subset = df_classified[merge_cols + ["是否多股策略", "是否深度学习"]].drop_duplicates()
            df = df.merge(df_classified_subset, on=merge_cols, how="left")
            print(f"合并后列名: {list(df.columns)}")

            # 统计
            if "是否多股策略" in df.columns:
                print(f"是否多股策略分布: {df['是否多股策略'].value_counts(dropna=False).to_dict()}")

    # 按策略分组
    strategies = []
    for strategy_name, group in df.groupby("策略名称", sort=False):
        # 策略级别的信息（取第一行）
        first_row = group.iloc[0]

        strategy_data = {
            "strategy_name": str(strategy_name) if pd.notna(strategy_name) else "",
            "strategy_logic": str(first_row.get("策略逻辑", "")) if pd.notna(first_row.get("策略逻辑")) else "",
            "strategy_design_reason": str(first_row.get("策略设计理由", "")) if pd.notna(first_row.get("策略设计理由")) else "",
            "strategy_code": str(first_row.get("策略代码", "")) if pd.notna(first_row.get("策略代码")) else "",
            "source": str(first_row.get("来源", "")) if pd.notna(first_row.get("来源")) else "",
            "is_deep_learning": str(first_row.get("是否深度学习", "")) if pd.notna(first_row.get("是否深度学习")) else "",
            "is_multi_stock": str(first_row.get("是否多股策略", "")) if pd.notna(first_row.get("是否多股策略")) else "",
            "factors": []
        }

        # 因子列表
        for _, row in group.iterrows():
            factor = {
                "factor_name": str(row.get("因子", "")) if pd.notna(row.get("因子")) else "",
                "factor_definition": str(row.get("因子或因子策略定义", "")) if pd.notna(row.get("因子或因子策略定义")) else "",
                "reason": str(row.get("策略设计理由", "")) if pd.notna(row.get("策略设计理由")) else ""
            }
            strategy_data["factors"].append(factor)

        strategies.append(strategy_data)

    # 保存JSON
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(strategies, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] JSON已保存: {output_json}")
    print(f"策略数量: {len(strategies)}")

    # 统计
    total_factors = sum(len(s["factors"]) for s in strategies)
    single_factor = sum(1 for s in strategies if len(s["factors"]) == 1)
    multi_factor = sum(1 for s in strategies if len(s["factors"]) > 1)
    with_reason = sum(1 for s in strategies if s["strategy_design_reason"])
    single_stock = sum(1 for s in strategies if s["is_multi_stock"] == "否")
    multi_stock = sum(1 for s in strategies if s["is_multi_stock"] == "是")

    print(f"因子总数: {total_factors}")
    print(f"单因子策略: {single_factor}")
    print(f"多因子策略: {multi_factor}")
    print(f"有设计理由: {with_reason} / {len(strategies)}")
    print(f"单股策略: {single_stock}")
    print(f"多股策略: {multi_stock}")

    # 显示示例
    if strategies:
        print("\n示例（第1个策略）:")
        example = json.dumps(strategies[0], ensure_ascii=False, indent=2)
        print(example[:800] + "..." if len(example) > 800 else example)


if __name__ == "__main__":
    input_file = Path(__file__).parent.parent / "data/SFT/processed/20251224-SFT-因子策略_reason_filled.xlsx"
    output_file = Path(__file__).parent.parent / "data/SFT/processed/20251224-SFT-因子策略_reason_filled.json"
    classified_file = Path(__file__).parent.parent / "data/SFT/processed/factor_classified.xlsx"

    if not input_file.exists():
        print(f"[ERROR] 输入文件不存在: {input_file}")
        exit(1)

    export_to_json(input_file, output_file, classified_file)
