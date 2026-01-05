# Scripts

数据处理脚本目录

## 脚本说明

### preprocess_factors.py

因子数据预处理脚本。使用 LLM 将一行多因子拆分为标准格式（每行一个因子）。

- **输入**: `data/SFT/processed/factor_classified.xlsx`
- **输出**: `data/SFT/processed/factor_classified_normalized.json`
- **功能**:
  - 自动识别并拆分多因子行
  - 使用 OpenRouter API 调用 Gemini 模型进行智能拆分
  - 支持断点续传

### export_to_json.py

Excel 转 JSON 导出脚本。将规范化后的 Excel 数据按策略分组导出为 JSON 格式。

- **输入**: `data/SFT/processed/factor_classified_normalized.xlsx`
- **输出**: `data/SFT/processed/factor_classified_normalized.json`
- **功能**:
  - 按策略名称分组
  - 每个策略包含多个因子
  - 统计单因子/多因子策略数量

### sft_code_generator_v2.py

SFT 代码生成器 V2。一次 API 调用同时生成因子代码和策略代码。

- **输入**: `data/SFT/processed/factor_classified_normalized.json` (优先) 或 `.xlsx` 文件
- **输出**: `data/SFT/processed/output/sft_data_v2_{timestamp}.json` 和 `.xlsx`
- **功能**:
  - 调用 Claude API 生成因子和策略的 Python 代码
  - 自动校验代码规范（禁用 pandas 时间序列方法等）
  - 支持断点续传和错误重试
  - 输出结构化的 SFT 训练数据

## 数据文件说明

### data/SFT/processed/strategy_code_single_20260105_015331.json

单股票策略代码数据集，包含基于单资产 OHLCV 数据的因子和策略代码。
