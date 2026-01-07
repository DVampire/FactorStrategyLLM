# Scripts

数据处理脚本目录

## 主要脚本

### preprocess_full_pipeline.py

因子数据预处理完整流水线。

- **输入**: `data/SFT/processed/factor_classified.xlsx`
- **输出**: `data/SFT/processed/factor_normalized.json`
- **功能**:
  - 自动识别并拆分多因子行
  - 使用 LLM 进行智能拆分
  - 支持断点续传

### reason_completer.py

策略设计理由生成器。

- **输入**: `data/SFT/processed/factor_normalized.json`
- **输出**: `data/SFT/processed/factor_normalized_with_reason.json`
- **功能**:
  - 为每个策略生成设计理由（策略级别）
  - 使用 Gemini Flash 模型
  - 支持断点续传

### sft_code_generator_v3.py

SFT 代码生成器 V3（当前版本）。

- **输入**: `data/SFT/processed/factor_normalized_with_reason.json`
- **输出**: `data/SFT/processed/output/sft_data_v3_{timestamp}.json/.xlsx`
- **功能**:
  - 只处理单股策略（允许深度学习因子近似实现）
  - 扩展可用数据：OHLCV + 市场指数 + 宏观数据 + 北向资金 + 期货期权
  - 自动校验代码规范（禁用 pandas 时间序列方法等）
  - 支持断点续传和错误重试

## 处理流程

```
factor_classified.xlsx
        ↓
preprocess_full_pipeline.py
        ↓
factor_normalized.json
        ↓
reason_completer.py
        ↓
factor_normalized_with_reason.json
        ↓
sft_code_generator_v3.py
        ↓
sft_data_v3_*.json / .xlsx
```

## _archive/ 文件夹

存放旧版和辅助脚本：

| 文件 | 说明 |
|------|------|
| `sft_code_generator_v2.py` | V2版本代码生成器 |
| `factor_classifier.py` | 旧版因子分类器 |
| `preprocess_factors.py` | 旧版因子预处理 |
| `export_to_json.py` | 旧版JSON导出 |
| `export_reason_filled_to_json.py` | 旧版带理由JSON导出 |
| `pdf_extractor.py` | PDF提取器 |
| `pdf_extractor_factor.py` | PDF因子提取器 |
| `pdf_explain_factor.py` | PDF因子解释器 |
| `json_extractor.py` | JSON提取器 |
