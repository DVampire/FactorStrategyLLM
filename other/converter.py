import numpy as np
import pandas as pd
import json
import os

def process_jquant():
    # 处理json文件
    with open("strategies_merged.json", "r") as f:
        data = json.load(f)
    
    result = {
        "策略名称": [],
        "因子": [],
        "因子或因子策略定义": [],
        "策略设计理由": [],
        "策略逻辑": [],
        "策略代码": [],
        "来源": [],
    }
    
    for key, item in data.items():
        name = item["name"]
        factor = item["factor"]
        definition = item["definition"]
        reason = "None"
        logic = item["logic"]
        code = item["joinquant_code"]
        source = "JQuant"
        
        result["策略名称"].append(name)
        result["因子"].append(factor)
        result["因子或因子策略定义"].append(definition)
        result["策略设计理由"].append(reason)
        result["策略逻辑"].append(logic)
        result["策略代码"].append(code)
        result["来源"].append(source)
        
    df = pd.DataFrame(result)
    df.to_excel("JQuant.xlsx", index=False)
    print(f"数据已保存到 strategies_merged.xlsx，共 {len(df)} 条记录")
    

def process_llm():
    xlsx_files = [
        "sft-data/cc_sonnet_45.xlsx",
        "sft-data/cc-opus-45.xlsx",
        "sft-data/deepseek-v3.2.xlsx",
        "sft-data/gemini-3-pro-preview.xlsx",
        "sft-data/gemini3_flash.xlsx",
        "sft-data/glm-4.6.xlsx",
        "sft-data/gpt_5.xlsx",
        "sft-data/gpt-5.1-codex-max.xlsx",
        "sft-data/grok4.xlsx",
        "sft-data/kimi-k2-thinking.xlsx",
        "sft-data/mimo-v2-flash.xlsx",
        "sft-data/qwen3-max.xlsx",
    ]
    
    name_map = {
        "cc_sonnet_45": "claude-sonnet-4.5",
        "cc-opus-45": "claude-opus-4.5",
        "deepseek-v3.2": "deepseek-v3.2",
        "gemini-3-pro-preview": "gemini-3-pro-preview",
        "gemini3_flash": "gemini-3-flash-preview",
        "glm-4.6": "glm-4.6",
        "gpt_5": "gpt-5",
        "gpt-5.1-codex-max": "gpt-5.1-codex-max",
        "grok4": "grok-4",
        "kimi-k2-thinking": "kimi-k2-thinking",
        "mimo-v2-flash": "mimo-v2-flash",
        "qwen3-max": "qwen3-max",
    }
    
    result = {
        "策略名称": [],
        "因子": [],
        "因子或因子策略定义": [],
        "策略设计理由": [],
        "策略逻辑": [],
        "策略代码": [],
        "来源": [],
    }
    
    # 读取xlsx文件
    for xlsx_file in xlsx_files:
        df = pd.read_excel(xlsx_file)
        
        for index, row in df.iterrows():
            name = row["名称"]
            factor = row["因子"]
            definition = row["定义"]
            strategy = row["策略"]
            reason = "None"
            code = row["策略代码"]
            source = name_map[xlsx_file.split("/")[-1].replace(".xlsx", "")]
            
            result["策略名称"].append(name)
            result["因子"].append(factor)
            result["因子或因子策略定义"].append(definition)
            result["策略设计理由"].append(reason)
            result["策略逻辑"].append(strategy)
            result["策略代码"].append(code)
            result["来源"].append(source)
    
    df = pd.DataFrame(result)
    df.to_excel("llm.xlsx", index=False)
    print(f"数据已保存到 llm.xlsx，共 {len(df)} 条记录")

if __name__ == "__main__":
    process_jquant()
    process_llm()