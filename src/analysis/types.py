"""
Shared utilities and abstract base class for factor analysis reports.

Provides:
  - Dark-theme colour palette and matplotlib helpers
  - Data loading / factor computation pipeline
  - LLM analysis helper
  - FactorAnalysis ABC that every strategy analysis class must subclass
"""

from __future__ import annotations

import asyncio
import math
import os
import sys
from abc import ABC, abstractmethod
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Coroutine, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Dark-theme colour palette (matches run_fast_backtest generate_report)
# ---------------------------------------------------------------------------
COLORS = dict(
    bg="#0d1117",
    panel="#161b22",
    grid="#21262d",
    border="#30363d",
    text="#e6edf3",
    subtext="#8b949e",
    price="#c9d1d9",
    long_mk="#3fb950",
    short_mk="#f85149",
    close_mk="#d29922",
    fill_l="#238636",
    fill_s="#da3633",
    eq_line="#58a6ff",
    eq_pos="#1f6feb",
    eq_neg="#da3633",
    pnl_pos="#3fb950",
    pnl_neg="#f85149",
    init_ln="#6e7681",
    accent1="#d2a8ff",
    accent2="#79c0ff",
    accent3="#ffa657",
    accent4="#ff7b72",
    accent5="#7ee787",
    heatmap_lo="#0d1117",
    heatmap_hi="#58a6ff",
)

PALETTE = [
    COLORS["eq_line"], COLORS["accent1"], COLORS["accent3"],
    COLORS["long_mk"], COLORS["short_mk"], COLORS["accent2"],
    COLORS["close_mk"], COLORS["accent4"], COLORS["accent5"],
]

# ---------------------------------------------------------------------------
# CJK font configuration — must run before any chart is drawn
# ---------------------------------------------------------------------------
def _configure_cjk_font() -> None:
    import matplotlib
    import matplotlib.font_manager as fm

    # Fonts to try in preference order (macOS built-ins first, then Linux/Windows)
    candidates = [
        "PingFang SC", "PingFang TC",
        "Arial Unicode MS",
        "STHeiti", "Heiti SC",
        "Songti SC",
        "SimHei", "Microsoft YaHei",
        "WenQuanYi Micro Hei",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.family"] = "sans-serif"
            matplotlib.rcParams["font.sans-serif"] = [name] + matplotlib.rcParams["font.sans-serif"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return
    # No CJK font found — suppress the per-glyph warnings to keep logs clean
    import warnings
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")

_configure_cjk_font()


def style_ax(ax, C: dict = COLORS) -> None:
    """Apply the standard dark-theme style to a matplotlib Axes."""
    ax.set_facecolor(C["panel"])
    ax.tick_params(colors=C["subtext"], labelsize=8, length=3)
    ax.xaxis.label.set_color(C["subtext"])
    ax.yaxis.label.set_color(C["subtext"])
    for spine in ax.spines.values():
        spine.set_edgecolor(C["border"])
        spine.set_linewidth(0.6)
    ax.grid(True, color=C["grid"], linewidth=0.5, linestyle="-", alpha=1.0)
    ax.set_axisbelow(True)


def save_chart(fig, report_dir: Path, name: str, dpi: int = 180) -> Path:
    """Save a figure with the standard dark background and return its path."""
    path = report_dir / f"{name}.png"
    fig.patch.set_facecolor(COLORS["bg"])
    fig.savefig(path, dpi=dpi, bbox_inches="tight",
                facecolor=COLORS["bg"], edgecolor="none")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Report directory creation
# ---------------------------------------------------------------------------

def create_report_dir(strategy_name: str, symbol: str, start: str = "", end: str = "") -> Path:
    s_tag = start[:10].replace("-", "") if start else ""
    e_tag = end[:10].replace("-", "") if end else ""
    range_tag = f"_{s_tag}_{e_tag}" if s_tag and e_tag else ""
    ts_str = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    d = ROOT / "workdir" / "factor_analysis_reports" / f"{strategy_name}_{symbol}{range_tag}_{ts_str}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Markdown report assembly
# ---------------------------------------------------------------------------

def build_report_md(
    strategy_name: str,
    symbol: str,
    interval: str,
    start: str,
    end: str,
    sections: List[Dict[str, Any]],
) -> str:
    """Assemble a full Markdown report from a list of section dicts.

    Each section dict:
      {"title": str, "body": str}
    where body is raw markdown (may reference images by filename).
    """
    lines: List[str] = []
    lines.append(f"# 因子分析报告 — {strategy_name}")
    lines.append("")
    lines.append(f"- **策略**: `{strategy_name}`")
    lines.append(f"- **交易对**: `{symbol}`")
    lines.append(f"- **K线周期**: `{interval}`")
    lines.append(f"- **分析区间**: `{start}` → `{end}`")
    lines.append(f"- **生成时间**: `{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC`")
    lines.append("")

    for sec in sections:
        lines.append(f"## {sec['title']}")
        lines.append("")
        lines.append(sec["body"])
        lines.append("")

    return "\n".join(lines)


def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Data loading + factor computation
# ---------------------------------------------------------------------------

FACTOR_NAMES_ALL = [
    "adx", "atr", "atr_percentile", "bb", "bb_width", "beta", "candle_shape",
    "cci", "chop", "cnt", "cord", "corr", "ema", "er", "funding_percentile",
    "funding_volatility", "hurst", "imax", "imin", "imxd", "kc", "kdj",
    "klen", "klow", "kmid", "ksft", "kup", "logvol", "ma", "macd", "max",
    "mfi", "min", "obv", "price_acceleration", "qtld", "qtlu", "rank", "roc",
    "rsi", "rsv", "sma", "std", "stoch_rsi", "sum", "ttm_squeeze", "vma",
    "vstd", "vsum", "vwap", "wvma", "zscore_price", "kama", "hma", "supertrend",
]


async def _init_factors(factor_names: List[str]) -> None:
    """Initialise logger + factor_manager (idempotent)."""
    from argparse import Namespace
    from src.logger import logger
    from src.factor import factor_manager

    log_dir = ROOT / "workdir" / "factor_analysis_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.initialize(config=Namespace(log_path=str(log_dir / "analysis.log")))
    await factor_manager.initialize(factor_names=factor_names)


def load_bars(
    symbol: str,
    start: datetime,
    end: datetime,
    interval: str = "1m",
    data_source: str = "binance",
    db_path: str = "",
) -> List[dict]:
    """Download / load OHLCV bars (same as run_fast_backtest)."""
    from src.api.binance.fast_simulated_client import (
        download_bars,
        load_bars_from_sqlite,
    )

    if data_source == "sqlite":
        _db = db_path or str(ROOT / "workdir" / "binance_backtest_data" / "shared.db")
        return load_bars_from_sqlite(
            _db, symbol,
            start.strftime("%Y-%m-%d %H:%M:%S"),
            end.strftime("%Y-%m-%d %H:%M:%S"),
        )
    return download_bars(symbol, start, end, interval)


async def compute_factors_on_df(
    df: pd.DataFrame,
    factor_calls: List[Tuple[str, dict]],
) -> pd.DataFrame:
    """Run a list of (factor_name, kwargs) through factor_manager on *df*.

    Modifies *df* in-place (factors append columns) and returns it.
    """
    from src.factor import factor_manager

    for name, kw in factor_calls:
        await factor_manager(name, df, **kw)
    return df


async def load_and_compute(
    symbol: str,
    start: datetime,
    end: datetime,
    interval: str,
    factor_names: List[str],
    factor_calls: List[Tuple[str, dict]],
    data_source: str = "binance",
    db_path: str = "",
    window: int = 400,
) -> pd.DataFrame:
    """Full pipeline: download bars → init factors → compute → return DataFrame.

    Uses a rolling window approach identical to the backtest: for each bar *i*
    we pass a window of the most recent *window* bars to factor_manager so
    that warm-up is handled naturally.  The returned DataFrame contains the
    factor values from the **last evaluation** (full history available).
    """
    bars = load_bars(symbol, start, end, interval, data_source, db_path)
    if not bars:
        raise RuntimeError("No bars loaded – check symbol / date range / network.")

    await _init_factors(factor_names)

    df = pd.DataFrame(bars)
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    await compute_factors_on_df(df, factor_calls)
    return df


# ---------------------------------------------------------------------------
# LLM analysis helpers
# ---------------------------------------------------------------------------

_model_initialized = False


async def init_model_manager() -> None:
    """Initialize model_manager (idempotent)."""
    global _model_initialized
    if _model_initialized:
        return
    from src.model.manager import model_manager
    await model_manager.initialize()
    _model_initialized = True


SYSTEM_PROMPT_ZH = (
    "你是一位专业的加密货币永续合约量化策略分析师。"
    "你正在对策略所使用的技术因子进行历史统计分析。"
    "请用中文给出专业、详细、结构化的分析。"
    "分析应包含：关键发现、对策略的影响、潜在风险、优化建议。"
    "直接输出分析内容，不要输出标题。"
)


async def llm_analyze(
    model: str,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT_ZH,
    image_paths: Optional[List[Path]] = None,
) -> str:
    """Call the LLM to produce a Chinese analysis paragraph.

    When *image_paths* are supplied the chart images are sent as multimodal
    content so the model can analyse the visuals directly.

    Returns the LLM text on success, or a fallback note on failure.
    """
    from src.model.manager import model_manager
    from src.message.types import (
        SystemMessage, HumanMessage,
        ContentPartText, ContentPartImage, ImageURL,
    )
    from src.utils import make_file_url

    try:
        await init_model_manager()

        if image_paths:
            parts: list = [ContentPartText(text=user_prompt)]
            for img in image_paths:
                url = make_file_url(str(img))
                parts.append(
                    ContentPartImage(image_url=ImageURL(url=url, detail="high"))
                )
            human_msg = HumanMessage(content=parts)
        else:
            human_msg = HumanMessage(content=user_prompt)

        response = await model_manager(
            model,
            messages=[
                SystemMessage(content=system_prompt),
                human_msg,
            ],
        )
        if response.success and response.message:
            return response.message.strip()
        return f"*LLM 分析失败: {response.message}*"
    except Exception as e:
        return f"*LLM 分析异常: {e}*"


# ---------------------------------------------------------------------------
# Regime chart helpers (shared across strategies that define market regimes)
# ---------------------------------------------------------------------------

import matplotlib.patches as mpatches  # noqa: E402  (placed here for optional import)

REGIME_COLORS: Dict[str, str] = {
    "trend":      COLORS["long_mk"],
    "range":      COLORS["accent1"],
    "transition": COLORS["close_mk"],
}


def shade_regimes(ax, ts, regime, alpha: float = 0.08) -> None:
    """Fill *ax* background with regime colours from *regime* (pd.Series of str)."""
    seg_start = 0
    for i in range(1, len(regime)):
        if regime.iloc[i] != regime.iloc[seg_start]:
            clr = REGIME_COLORS.get(regime.iloc[seg_start], COLORS["grid"])
            ax.axvspan(ts.iloc[seg_start], ts.iloc[i - 1], color=clr, alpha=alpha, linewidth=0)
            seg_start = i
    clr = REGIME_COLORS.get(regime.iloc[seg_start], COLORS["grid"])
    ax.axvspan(ts.iloc[seg_start], ts.iloc[-1], color=clr, alpha=alpha, linewidth=0)


def regime_legend(fontsize: int = 7) -> list:
    """Return legend patch list for the three standard regime colours."""
    return [mpatches.Patch(color=v, alpha=0.35, label=k) for k, v in REGIME_COLORS.items()]


def first_of_runs_mask(mask) -> "pd.Series":
    """Return a boolean mask that is True only at the *first* bar of each True run."""
    import pandas as _pd
    mask = _pd.Series(mask) if not hasattr(mask, "shift") else mask
    return mask & (~mask.shift(1, fill_value=False))


# ---------------------------------------------------------------------------
# FactorAnalysis — Abstract Base Class
# ---------------------------------------------------------------------------

class FactorAnalysis(ABC):
    """Abstract base class for per-strategy factor-analysis report generators.

    Sub-classes must implement all ``@abstractmethod`` methods and properties.
    Two concrete section methods are provided and inherited for free:

    * ``sec_factor_appendix()`` — factor distribution histograms + correlation matrix
    * ``sec_volatility()``      — tradability analysis (ATR threshold + fee breakeven)

    Analysis-specific factor period multipliers
    -------------------------------------------
    These class attributes control how long-period variants of factors are
    computed for regime detection / visualisation.  Subclasses (or instances)
    can override them without touching ``get_factor_calls``:

        class MyAnalysis(FactorAnalysis):
            regime_chop_mult = 30   # use CHOP-period × 30 for regime shading

    Usage
    -----
    Instantiate with an ``argparse.Namespace`` and await ``run()``:

        report_dir = await AdaptiveTrendFusionAnalysis(args).run()
    """

    # ------------------------------------------------------------------
    # Analysis-specific factor period defaults (subclasses may override)
    # ------------------------------------------------------------------
    # Long-period CHOP used only for regime shading in charts.
    # First value is used as the regime-detection period; add more for comparison.
    # e.g. CHOP-280 ≈ 4.7 h on 1-minute bars.
    regime_chop_periods: List[int] = [280]

    def __init__(self, args: Namespace) -> None:
        self.args = args
        self.model_name: str = getattr(args, "model", "openrouter/gemini-2.5-flash")
        self.use_llm: bool = not getattr(args, "no_llm", False)
        # Populated inside run() before get_sections() is called:
        self.c: Dict[str, Any] = {}
        self.df: "pd.DataFrame" = None      # type: ignore[assignment]
        self.report_dir: Path = Path()

    # ── Sub-classes must implement ─────────────────────────────────────────

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Unique snake_case name used for directory naming and the report header."""

    @abstractmethod
    def get_cfg(self) -> Dict[str, Any]:
        """Return the strategy's default parameter dict (read-only; no live trading)."""

    @abstractmethod
    def get_factor_calls(self) -> List[Tuple[str, dict]]:
        """Return the list of ``(factor_name, kwargs)`` calls for factor computation."""

    @abstractmethod
    def get_factor_names(self) -> List[str]:
        """Return the list of factor names required by ``factor_manager.initialize``."""

    @abstractmethod
    def get_sections(self) -> List[Coroutine]:
        """Return an ordered list of section coroutines for ``asyncio.gather``.

        This method is called **after** ``self.c``, ``self.df``, and
        ``self.report_dir`` have been populated by ``run()``.  Synchronous
        pre-processing (e.g. score / regime computation) should happen here
        before returning the coroutine list.
        """

    @abstractmethod
    def get_appendix_factor_info(self) -> List[Tuple[str, str, List[Tuple[float, str]]]]:
        """Return factor info for ``sec_factor_appendix``.

        Format: ``[(col_name, label, [(threshold_value, threshold_name), ...]), ...]``
        """

    @abstractmethod
    def get_atr_info(self) -> Tuple[str, float, float]:
        """Return ``(atr_col, atr_min_usdt, fee_rate)`` for ``sec_volatility``."""

    # ── Concrete shared sections ───────────────────────────────────────────

    async def sec_factor_appendix(self) -> Dict[str, str]:
        """Generic factor distribution histograms + correlation matrix (附录)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap

        df = self.df
        d = self.report_dir
        cols_info = self.get_appendix_factor_info()

        # Histograms
        n = len(cols_info)
        ncols = min(n, 4)
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows), facecolor=COLORS["bg"])
        ax_list = list(axes.flat) if hasattr(axes, "flat") else [axes]
        for ax, (col, label, thresholds) in zip(ax_list, cols_info):
            style_ax(ax)
            data = df[col].dropna() if col in df.columns else None
            if data is not None and len(data):
                ax.hist(data, bins=80, color=COLORS["eq_line"], alpha=0.75, edgecolor="none")
                for val, name in thresholds:
                    ax.axvline(val, color=COLORS["accent3"], linewidth=1.2, linestyle="--")
                    ax.text(val, ax.get_ylim()[1] * 0.92, f" {name}={val}", fontsize=7,
                            color=COLORS["accent3"], va="top")
            ax.set_title(label, color=COLORS["text"], fontsize=10, fontweight="bold")
        for ax in ax_list[n:]:
            ax.set_visible(False)
        fig.suptitle("因子分布（附录）", color=COLORS["text"], fontsize=12, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        save_chart(fig, d, "factor_distributions")

        # Correlation matrix
        factor_cols = [col for col, _, _ in cols_info if col in df.columns]
        labels_corr = [lbl for col, lbl, _ in cols_info if col in df.columns]
        body = ""
        rows_tbl: List[List[str]] = []
        chart_path_corr: Optional[Path] = None
        if len(factor_cols) >= 2:
            sub = df[factor_cols].dropna()
            import numpy as _np
            corr = sub.corr().values
            fig2, ax2 = plt.subplots(figsize=(max(6, len(factor_cols)), max(5, len(factor_cols) - 1)),
                                     facecolor=COLORS["bg"])
            style_ax(ax2)
            cmap = LinearSegmentedColormap.from_list(
                "corr", [COLORS["short_mk"], COLORS["panel"], COLORS["eq_line"]])
            im = ax2.imshow(corr, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
            ax2.set_xticks(range(len(labels_corr)))
            ax2.set_yticks(range(len(labels_corr)))
            ax2.set_xticklabels(labels_corr, fontsize=8, color=COLORS["text"], rotation=30, ha="right")
            ax2.set_yticklabels(labels_corr, fontsize=8, color=COLORS["text"])
            for i in range(len(labels_corr)):
                for j in range(len(labels_corr)):
                    ax2.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                             fontsize=8, color=COLORS["text"], fontweight="bold")
            cb = fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
            cb.ax.tick_params(colors=COLORS["subtext"], labelsize=7)
            ax2.set_title("因子相关性矩阵", color=COLORS["text"], fontsize=11, fontweight="bold")
            fig2.tight_layout()
            chart_path_corr = save_chart(fig2, d, "factor_correlation")

            corr_summary = ", ".join(
                f"{labels_corr[i]}-{labels_corr[j]}={corr[i, j]:.2f}"
                for i in range(len(labels_corr))
                for j in range(i + 1, len(labels_corr))
                if abs(corr[i, j]) > 0.5
            )
        else:
            corr_summary = ""

        # Stats table
        for col, label, _ in cols_info:
            s = df[col].dropna() if col in df.columns else None
            if s is None or s.empty:
                continue
            rows_tbl.append([
                label,
                f"{s.mean():.2f}", f"{s.median():.2f}", f"{s.std():.2f}",
                f"{s.quantile(0.05):.2f}", f"{s.quantile(0.25):.2f}",
                f"{s.quantile(0.75):.2f}", f"{s.quantile(0.95):.2f}",
            ])
        body = md_table(["因子", "均值", "中位数", "标准差", "P5", "P25", "P75", "P95"], rows_tbl)
        body += "\n\n![因子分布](factor_distributions.png)"
        if chart_path_corr:
            body += "\n\n![因子相关性](factor_correlation.png)"

        if self.use_llm and self.model_name and chart_path_corr:
            prompt = (
                f"以下是因子统计附录数据：\n\n{body}\n\n"
                f"高相关因子对(|r|>0.5)：{corr_summary or '无'}\n\n"
                "请简要总结：1) 各因子分布特征 2) 因子间的相关性问题 3) 策略阈值与分布的匹配度"
            )
            analysis = await llm_analyze(self.model_name, prompt, image_paths=[chart_path_corr])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "因子统计附录", "body": body}

    async def sec_volatility(self) -> Dict[str, str]:
        """Generic volatility & tradability analysis (波动率与可交易性)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        df = self.df
        d = self.report_dir
        atr_col, atr_min, fee_rate = self.get_atr_info()

        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)
        atr = df[atr_col].astype(float) if atr_col in df.columns else pd.Series(float("nan"), index=df.index)
        atr_ratio = atr / price * 100

        tradable = atr >= atr_min

        fig = plt.figure(figsize=(16, 8), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.06, height_ratios=[2, 1])

        ax_p = fig.add_subplot(gs[0])
        style_ax(ax_p)
        ax_p.fill_between(ts, price.min(), price.max(),
                          where=tradable, color=COLORS["long_mk"], alpha=0.05, step="mid")
        ax_p.fill_between(ts, price.min(), price.max(),
                          where=~tradable, color=COLORS["short_mk"], alpha=0.08, step="mid")
        ax_p.plot(ts, price, linewidth=0.8, color=COLORS["price"], zorder=2)
        handles = [
            mpatches.Patch(color=COLORS["long_mk"], alpha=0.25, label=f"可交易 (ATR≥{atr_min})"),
            mpatches.Patch(color=COLORS["short_mk"], alpha=0.25, label=f"不可交易 (ATR<{atr_min})"),
        ]
        ax_p.legend(handles=handles, fontsize=7, loc="upper right",
                    facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        ax_p.set_title("波动率与可交易性", color=COLORS["text"], fontsize=11, fontweight="bold")
        ax_p.set_ylabel("价格", fontsize=9)
        ax_p.xaxis.set_visible(False)

        ax_r = fig.add_subplot(gs[1], sharex=ax_p)
        style_ax(ax_r)
        ax_r.plot(ts, atr_ratio, linewidth=0.5, color=COLORS["accent2"], alpha=0.9)
        fee_breakeven_pct = fee_rate * 2 * 100
        ax_r.axhline(fee_breakeven_pct, color=COLORS["short_mk"], linewidth=0.7, linestyle=":",
                     label=f"手续费盈亏平衡 ({fee_breakeven_pct:.3f}%)")
        min_ratio_line = atr_min / price.median() * 100
        ax_r.axhline(min_ratio_line, color=COLORS["accent3"], linewidth=0.7, linestyle="--",
                     label=f"atr_min/median_price ({min_ratio_line:.3f}%)")
        ax_r.set_ylabel("ATR/价格(%)", fontsize=8)
        ax_r.legend(fontsize=7, loc="upper right",
                    facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])

        fig.autofmt_xdate(rotation=0)
        chart_path = save_chart(fig, d, "volatility")

        pct_tradable = tradable.mean() * 100
        atr_tradable = atr[tradable].dropna()
        atr_not = atr[~tradable].dropna()
        rows: List[List[str]] = [
            ["可交易时间占比", f"{pct_tradable:.1f}%"],
            ["ATR(可交易)均值", f"{atr_tradable.mean():.2f}" if len(atr_tradable) else "N/A"],
            ["ATR(不可交易)均值", f"{atr_not.mean():.2f}" if len(atr_not) else "N/A"],
            ["ATR 均值", f"{atr.mean():.2f}"],
            ["ATR 中位数", f"{atr.median():.2f}"],
            ["ATR/价格(%) 均值", f"{atr_ratio.mean():.4f}%"],
            ["手续费盈亏平衡 ATR", f"{price.median() * fee_rate * 2:.2f} USDT"],
            ["ATR P5", f"{atr.quantile(0.05):.2f}"],
            ["ATR P95", f"{atr.quantile(0.95):.2f}"],
        ]
        body = md_table(["指标", "值"], rows)
        body += "\n\n![波动率与可交易性](volatility.png)"

        if self.use_llm and self.model_name:
            prompt = (
                f"以下是波动率与可交易性分析数据：\n\n{body}\n\n"
                f"atr_min_usdt={atr_min}, fee_rate={fee_rate}\n"
                "图表上方：价格+不可交易区域红色底色。下方：ATR/Price%时间序列+手续费盈亏平衡线。\n\n"
                "请分析：1) 可交易时间占比是否充足 "
                "2) ATR绝对值阈值的非平稳性风险（随价格变化漂移） "
                "3) 是否应改用ATR/Price相对阈值 "
                "4) 低波动率期的特征和策略应对建议"
            )
            analysis = await llm_analyze(self.model_name, prompt, image_paths=[chart_path])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "波动率与可交易性", "body": body}

    # ── Concrete entry point ───────────────────────────────────────────────

    async def run(self) -> str:
        """Full pipeline: load data → compute factors → generate sections → write report.

        Returns the path to the report directory as a string.
        """
        self.c = self.get_cfg()
        args = self.args
        start_dt = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
        end_dt = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)

        print(f"  Loading data: {args.symbol} {args.start} → {args.end} ({args.interval}) ...")
        self.df = await load_and_compute(
            symbol=args.symbol,
            start=start_dt,
            end=end_dt,
            interval=args.interval,
            factor_names=self.get_factor_names(),
            factor_calls=self.get_factor_calls(),
            data_source=getattr(args, "data_source", "binance"),
            db_path=getattr(args, "db_path", ""),
            window=getattr(args, "window", 400),
        )
        print(f"  Loaded {len(self.df)} bars, {len(self.df.columns)} columns.")

        self.report_dir = create_report_dir(
            self.strategy_name, args.symbol, args.start, args.end
        )
        print("  Computing scores & regime ...")
        section_coros = self.get_sections()

        llm_tag = f" (LLM: {self.model_name})" if self.use_llm else " (no LLM)"
        print(f"  Generating sections{llm_tag} ...")
        sections = list(await asyncio.gather(*section_coros))

        md = build_report_md(
            strategy_name=self.strategy_name,
            symbol=args.symbol,
            interval=args.interval,
            start=args.start,
            end=args.end,
            sections=sections,
        )
        (self.report_dir / "report.md").write_text(md, encoding="utf-8")
        print(f"\n  Report → {self.report_dir}")
        print(f"    report.md + {sum(1 for f in self.report_dir.glob('*.png'))} charts")
        return str(self.report_dir)
