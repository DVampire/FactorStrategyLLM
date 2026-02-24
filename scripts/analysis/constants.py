"""
分析脚本共享常量：模型颜色、显示名称等。

所有分析脚本应从此模块导入，确保颜色和名称一致。
"""

# 模型短名 -> 显示名称
MODEL_DISPLAY_NAMES = {
    'gemini-3-flash-preview': 'Gemini 3 Flash Preview',
    'gemini-3-pro-preview': 'Gemini 3 Pro Preview',
    'grok-4.1-fast': 'Grok 4.1 Fast',
    'deepseek-v3.2': 'DeepSeek V3.2',
    'gpt-5.2': 'GPT-5.2',
    'claude-sonnet-4.5': 'Claude Sonnet 4.5',
}

# 模型短名 -> 颜色（6 个模型各一个固定色）
MODEL_COLORS = {
    'gemini-3-flash-preview': '#A23B72',
    'gemini-3-pro-preview': '#F18F01',
    'grok-4.1-fast': '#27AE60',
    'deepseek-v3.2': '#2E86AB',
    'gpt-5.2': '#C73E1D',
    'claude-sonnet-4.5': '#9B59B6',
}

# openrouter/ 前缀版本（部分脚本使用完整 model id）
MODEL_DISPLAY_NAMES_FULL = {
    f'openrouter/{k}': v for k, v in MODEL_DISPLAY_NAMES.items()
}

MODEL_COLORS_FULL = {
    f'openrouter/{k}': v for k, v in MODEL_COLORS.items()
}


def get_model_color(model: str) -> str:
    """获取模型颜色，兼容短名和 openrouter/ 前缀"""
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    if model in MODEL_COLORS_FULL:
        return MODEL_COLORS_FULL[model]
    # 尝试去掉前缀
    short = model.split('/')[-1] if '/' in model else model
    return MODEL_COLORS.get(short, '#888888')


def get_model_display_name(model: str) -> str:
    """获取模型显示名称，兼容短名和 openrouter/ 前缀"""
    if model in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[model]
    if model in MODEL_DISPLAY_NAMES_FULL:
        return MODEL_DISPLAY_NAMES_FULL[model]
    short = model.split('/')[-1] if '/' in model else model
    return MODEL_DISPLAY_NAMES.get(short, short)
