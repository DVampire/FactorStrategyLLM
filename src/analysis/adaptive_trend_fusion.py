"""
Factor analysis for the Adaptive Trend Fusion strategy.

Market-state-centric report: all charts overlay factors on price to explain
market conditions visually.

Sections:
  1. 市场状态全景图        — 6-panel factor×price time-aligned panorama
  2. 市场状态分类与特征    — per-regime factor box-plots & return stats
  3. 因子评分热力图        — time×factor score heatmap
  4. 趋势跟踪路径分析      — trend-follow entries with score breakdown
  5. 均值回归路径分析      — MR entries with RSI/dist context
  6. 状态转换与因子驱动    — regime transitions annotated on price
  7. 多时间框架方向一致性  — MTF + price overlay + return stats
  8. 波动率与可交易性      — inherited from FactorAnalysis base
  9. 因子统计附录          — inherited from FactorAnalysis base
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.analysis.types import (
    COLORS, PALETTE, ROOT,
    REGIME_COLORS,
    FactorAnalysis,
    build_report_md, 
    create_report_dir, 
    llm_analyze, 
    load_and_compute,
    md_table, 
    save_chart,
    style_ax,
    shade_regimes, 
    regime_legend, 
    first_of_runs_mask,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.dates
from matplotlib.colors import LinearSegmentedColormap


# ========================================================================
# Module-level helpers (pure functions, no class state needed)
# ========================================================================

def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def shade_supertrend(ax, ts: "pd.Series", st_dir: "pd.Series", alpha: float = 0.08) -> None:
    """Shade full-height background by Supertrend direction (Binance-like blocks)."""
    if st_dir is None or (not st_dir.notna().any()):
        return
    ts = pd.to_datetime(ts, errors="coerce")
    sd = st_dir.astype(float).ffill()
    # normalize direction to -1 / 0 / +1
    sd = sd.apply(lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0))

    vals = sd.values
    if len(vals) == 0:
        return
    seg_start = 0
    for i in range(1, len(vals)):
        if vals[i] != vals[seg_start]:
            d = vals[seg_start]
            if d != 0.0:
                clr = COLORS["fill_l"] if d > 0 else COLORS["fill_s"]
                ax.axvspan(ts.iloc[seg_start], ts.iloc[i - 1], color=clr, alpha=alpha, linewidth=0, zorder=0)
            seg_start = i
    # tail
    d = vals[seg_start]
    if d != 0.0:
        clr = COLORS["fill_l"] if d > 0 else COLORS["fill_s"]
        ax.axvspan(ts.iloc[seg_start], ts.iloc[-1], color=clr, alpha=alpha, linewidth=0, zorder=0)




# ========================================================================
# AdaptiveTrendFusionAnalysis — FactorAnalysis subclass
# ========================================================================

class AdaptiveTrendFusionAnalysis(FactorAnalysis):
    """Factor analysis report for the Adaptive Trend Fusion strategy."""

    strategy_name = "adaptive_trend_fusion"

    # Longer-period Supertrend used only for panorama visualization (direction fill).
    # period=50 on 1-minute bars ≈ ~50-bar smoothing, producing stable direction blocks.
    panorama_st_period: int = 50
    panorama_st_mult: float = 3.0
    regime_chop_periods: List[int] = [280]

    # ── Regime classification thresholds (analysis-only, independent of strategy) ──
    # Use a hysteresis state machine so regimes don't flicker around thresholds.
    # Enter/exit thresholds are different (like Schmitt trigger).
    # Restore classic regime semantics:
    # - trend: CHOP low + ADX strong (directional, tradable trend)
    # - range: CHOP high (choppy). We add a DI alternation confirmation to avoid
    #          labeling one-direction strong moves as range.
    # - transition: in-between / cooling-off
    regime_chop_trend_enter: float = 45.0
    regime_chop_trend_exit: float = 47.0
    # Strong-direction override: when directionality is very strong, allow trend even
    # if CHOP_280 hasn't cooled down yet (CHOP is smooth & laggy on sharp moves).
    regime_chop_trend_override_max: float = 52.0
    regime_trend_override_adx_min: float = 35.0
    regime_trend_override_di_spread_min: float = 18.0
    regime_trend_override_flip_max: float = 0.03
    regime_trend_override_confirm_bars: int = 20
    # Loosen range CHOP gate so low-ADX range is not too rare (CHOP_280 is smooth).
    regime_chop_range_enter: float = 47.0
    regime_chop_range_exit: float = 45.0
    # Trend strength gate
    regime_adx_enter: float = 25.0
    regime_adx_exit: float = 23.0
    # DI alternation confirmation for range (based on +DI/-DI flips)
    regime_di_smooth: int = 15
    regime_flip_window: int = 120
    regime_flip_range_enter: float = 0.06   # flips per bar in window
    regime_flip_range_exit: float = 0.04
    # Sideways confirmation for range: low ADX and/or low DI spread (directionality weak).
    regime_range_adx_enter: float = 24.0
    regime_range_adx_exit: float = 27.0
    regime_di_spread_range_enter: float = 8.0
    regime_di_spread_range_exit: float = 10.0
    # Smoothing: median-filter window applied to CHOP_280 / ADX before thresholding.
    # This is used only for regime coloring in charts (analysis), not strategy trading.
    regime_smooth_window: int = 60     # ~1 hour on 1-min bars
    # Minimum dwell: states shorter than this are merged into the previous state.
    regime_min_dwell: int = 60         # default for trend/transition
    # Keep range blocks long (~200–300 bars typical) without deleting them completely.
    regime_min_dwell_range: int = 150
    # Bridge small transition gaps between range blocks to form longer “sideways” regimes.
    regime_range_gap_fill: int = 60
    # Also allow range → (short trend) → range to be merged into range, when the
    # short trend segment still looks choppy (high CHOP / non-low flip_rate).
    regime_range_trend_gap_fill: int = 240
    # Merge short trend bursts into transition (avoid tiny green flickers).
    regime_min_dwell_trend: int = 120

    # ── Abstract method implementations ─────────────────────────────────

    def get_cfg(self) -> Dict[str, Any]:
        from src.strategy.futures.adaptive_trend_fusion import AdaptiveTrendFusionStrategy
        s = AdaptiveTrendFusionStrategy()
        return {k: getattr(s, k) for k in s.model_fields}

    def get_factor_calls(self) -> List[Tuple[str, dict]]:
        c = self.c
        return [
            ("ema",        {"periods": [c["ema_entry_period"], c["ema_slow_period"]]}),
            ("rsi",        {}),
            ("atr",        {}),
            ("adx",        {}),
            ("chop",       {"periods": [c["chop_period"]] + self.regime_chop_periods}),
            ("roc",        {"windows": [c["chase_mom_window"]]}),
            ("supertrend", {
                "periods":     sorted({c["supertrend_period"], self.panorama_st_period}),
                "multipliers": sorted({c["supertrend_mult"],   self.panorama_st_mult}),
            }),
        ]

    def get_factor_names(self) -> List[str]:
        return ["ema", "rsi", "adx", "atr", "supertrend", "chop", "roc"]

    def get_appendix_factor_info(self) -> List[Tuple[str, str, List[Tuple[float, str]]]]:
        c = self.c
        return [
            (f"adx_{c['adx_period']}", "ADX",
             [(c["adx_gate_min"], "gate"), (c["adx_threshold"], "thr")]),
            (f"atr_{c['atr_period']}", "ATR",
             [(c["atr_min_usdt"], "min")]),
            (f"rsi_{c['rsi_period']}", "RSI",
             [(c["rsi_long_min"], "L_min"), (c["rsi_long_max"], "L_max"),
              (c["rsi_short_min"], "S_min"), (c["rsi_short_max"], "S_max")]),
            (f"chop_{c['chop_period']}", "CHOP",
             [(c["chop_trend_max"], "trend"), (c["chop_range_min"], "range")]),
        ]

    def get_atr_info(self) -> Tuple[str, float, float]:
        c = self.c
        return (f"atr_{c['atr_period']}", c["atr_min_usdt"], c.get("fee_rate", 0.0004))

    def _compute_scores(self) -> pd.DataFrame:
        """Vectorised per-bar factor scoring, regime classification, and forward returns."""
        df, c = self.df, self.c
        ema_entry_col = f"ema_{c['ema_entry_period']}"
        adx_col = f"adx_{c['adx_period']}"
        rsi_col = f"rsi_{c['rsi_period']}"
        atr_col = f"atr_{c['atr_period']}"
        chop_col = f"chop_{c['chop_period']}"

        adx = df[adx_col].astype(float)
        rsi = df[rsi_col].astype(float)
        atr = df[atr_col].astype(float).clip(lower=1e-12)
        chop = df[chop_col].astype(float)
        price = df["close"].astype(float)
        ema_entry = df[ema_entry_col].astype(float)

        dist_atr = (price - ema_entry).abs() / atr

        # --- Regime classification ------------------------------------------------
        # CHOP_280-based regime with hysteresis (enter/exit thresholds) plus smoothing
        # and minimum-dwell post-processing to avoid flicker.
        regime_chop_col = f"chop_{self.regime_chop_periods[0]}"
        chop_raw = df[regime_chop_col].astype(float)
        sw = max(1, int(self.regime_smooth_window))
        chop_regime = chop_raw.rolling(sw, min_periods=1, center=True).median()
        adx_smooth = adx.rolling(sw, min_periods=1, center=True).median()

        # Direction/alternation diagnostics from +DI/-DI (same ADX period)
        di_sw = max(1, int(self.regime_di_smooth))
        pdi = df.get(f"plus_di_{c['adx_period']}", pd.Series(np.nan, index=df.index)).astype(float)
        mdi = df.get(f"minus_di_{c['adx_period']}", pd.Series(np.nan, index=df.index)).astype(float)
        pdi_s = pdi.rolling(di_sw, min_periods=1).median()
        mdi_s = mdi.rolling(di_sw, min_periods=1).median()
        di_signed = (pdi_s - mdi_s)
        di_spread = di_signed.abs()
        di_dir = np.sign(di_signed).replace(0.0, np.nan).ffill().fillna(0.0)

        # Flip rate: how often DI direction alternates (higher => choppy)
        flip_w = max(10, int(self.regime_flip_window))
        flips = (di_dir != di_dir.shift(1)).astype(float).fillna(0.0)
        flip_rate = flips.rolling(flip_w, min_periods=1).mean()

        # Hysteresis state machine for regime (more persistent "range" blocks)
        n = len(df)
        regime_arr = np.empty(n, dtype=object)
        state = "transition"
        dir_run = 0
        prev_dir = 0.0
        for i in range(n):
            cr = float(chop_regime.iloc[i]) if not np.isnan(chop_regime.iloc[i]) else np.nan
            ar = float(adx_smooth.iloc[i]) if not np.isnan(adx_smooth.iloc[i]) else np.nan
            fr = float(flip_rate.iloc[i]) if not np.isnan(flip_rate.iloc[i]) else 0.0
            ds = float(di_spread.iloc[i]) if not np.isnan(di_spread.iloc[i]) else np.nan

            range_confirm_enter = (fr >= self.regime_flip_range_enter) or (
                (not np.isnan(ar) and ar <= self.regime_range_adx_enter)
            ) or ((not np.isnan(ds) and ds <= self.regime_di_spread_range_enter))
            range_confirm_exit_ok = (fr <= self.regime_flip_range_exit) or (
                (not np.isnan(ar) and ar >= self.regime_range_adx_exit)
                and (not np.isnan(ds) and ds >= self.regime_di_spread_range_exit)
            )

            ddir = float(di_dir.iloc[i]) if not np.isnan(di_dir.iloc[i]) else 0.0
            if ddir != 0.0 and ddir == prev_dir:
                dir_run += 1
            elif ddir != 0.0:
                dir_run = 1
            else:
                dir_run = 0
            prev_dir = ddir

            trend_override = (
                (not np.isnan(cr) and cr <= self.regime_chop_trend_override_max)
                and (not np.isnan(ar) and ar >= self.regime_trend_override_adx_min)
                and (not np.isnan(ds) and ds >= self.regime_trend_override_di_spread_min)
                and (fr <= self.regime_trend_override_flip_max)
                and (dir_run >= max(1, int(self.regime_trend_override_confirm_bars)))
            )

            if state == "trend":
                # trend → range when CHOP is high AND sideways confirmation holds
                if (not trend_override) and (not np.isnan(cr) and cr >= self.regime_chop_range_enter) and range_confirm_enter:
                    state = "range"
                # exit trend when CHOP rises or ADX weakens
                elif (not trend_override) and (
                    (not np.isnan(cr) and cr >= self.regime_chop_trend_exit)
                    or (not np.isnan(ar) and ar < self.regime_adx_exit)
                ):
                    state = "transition"
            elif state == "range":
                # stay range until CHOP cools and sideways confirmation no longer holds
                if (not np.isnan(cr) and cr <= self.regime_chop_range_exit) and range_confirm_exit_ok:
                    state = "transition"
            else:
                # transition → range
                if trend_override:
                    state = "trend"
                elif (not np.isnan(cr) and cr >= self.regime_chop_range_enter) and range_confirm_enter:
                    state = "range"
                # transition → trend
                elif (not np.isnan(cr) and cr <= self.regime_chop_trend_enter) and (
                    not np.isnan(ar) and ar >= self.regime_adx_enter
                ):
                    state = "trend"
                else:
                    state = "transition"

            # allow direct range → trend when both are very strong
            if state == "transition":
                if (not np.isnan(cr) and cr <= self.regime_chop_trend_enter) and (
                    not np.isnan(ar) and ar >= self.regime_adx_enter
                ):
                    state = "trend"

            regime_arr[i] = state

        regime = pd.Series(regime_arr, index=df.index)

        # Bridge short gaps between range blocks (morphological closing):
        # - range → (short transition) → range  => fill to range
        # - range → (short trend) → range       => fill to range when that short
        #   trend still looks choppy (CHOP not low, flip_rate not low)
        gap_fill = max(0, int(getattr(self, "regime_range_gap_fill", 0)))
        trend_gap_fill = max(0, int(getattr(self, "regime_range_trend_gap_fill", 0)))
        if gap_fill > 0 or trend_gap_fill > 0:
            arr = regime.values.copy()
            changed = True
            while changed:
                changed = False
                seg_start = 0
                segs = []
                for i in range(1, len(arr)):
                    if arr[i] != arr[seg_start]:
                        segs.append((arr[seg_start], seg_start, i))
                        seg_start = i
                segs.append((arr[seg_start], seg_start, len(arr)))

                for k in range(1, len(segs) - 1):
                    reg_k, a, b = segs[k]
                    if segs[k - 1][0] == "range" and segs[k + 1][0] == "range":
                        seg_len = b - a
                        # fill short transition gaps
                        if reg_k == "transition" and seg_len <= gap_fill:
                            arr[a:b] = "range"
                            changed = True
                        # fill short trend gaps if they still look choppy
                        elif reg_k == "trend" and seg_len <= trend_gap_fill:
                            chop_med = float(chop_regime.iloc[a:b].median())
                            flip_med = float(flip_rate.iloc[a:b].median())
                            adx_med = float(adx_smooth.iloc[a:b].median())
                            dis_med = float(di_spread.iloc[a:b].median())
                            sideways_ok = (flip_med >= self.regime_flip_range_exit) or (
                                adx_med <= self.regime_range_adx_exit
                            ) or (dis_med <= self.regime_di_spread_range_exit)
                            if (chop_med >= self.regime_chop_range_exit) and sideways_ok:
                                arr[a:b] = "range"
                                changed = True
            regime = pd.Series(arr, index=df.index)

        # Minimum-dwell defaults (used by post-processing rules below)
        min_dwell = max(1, int(self.regime_min_dwell))
        min_dwell_range = max(1, int(getattr(self, "regime_min_dwell_range", min_dwell)))

        # Merge short trend bursts into transition (reduce tiny green segments).
        t_dwell = max(1, int(getattr(self, "regime_min_dwell_trend", min_dwell)))
        arr = regime.values.copy()
        seg_start = 0
        for i in range(1, len(arr)):
            if arr[i] != arr[seg_start]:
                if arr[seg_start] == "trend" and (i - seg_start) < t_dwell:
                    left = arr[seg_start - 1] if seg_start > 0 else None
                    right = arr[i]  # state after this segment
                    arr[seg_start:i] = "range" if (left == "range" and right == "range") else "transition"
                seg_start = i
        # tail segment
        if arr[seg_start] == "trend" and (len(arr) - seg_start) < t_dwell:
            left = arr[seg_start - 1] if seg_start > 0 else None
            arr[seg_start:] = "range" if left == "range" else "transition"
        regime = pd.Series(arr, index=df.index)

        # Minimum-dwell: merge short-lived segments into predecessor
        regime_arr = regime.values.copy()
        changed = True
        while changed:
            changed = False
            seg_start = 0
            for i in range(1, len(regime_arr)):
                if regime_arr[i] != regime_arr[seg_start]:
                    seg_len = i - seg_start
                    dwell = min_dwell_range if regime_arr[seg_start] == "range" else min_dwell
                    if seg_len < dwell and seg_start > 0:
                        prev = regime_arr[seg_start - 1]
                        regime_arr[seg_start:i] = prev
                        changed = True
                    seg_start = i
            tail_len = len(regime_arr) - seg_start
            dwell = min_dwell_range if regime_arr[seg_start] == "range" else min_dwell
            if tail_len < dwell and seg_start > 0:
                prev = regime_arr[seg_start - 1]
                regime_arr[seg_start:] = prev
                changed = True
        regime = pd.Series(regime_arr, index=df.index)

        # --- Factor scores (§5) ---------------------------------------------------
        # 5a ADX
        adx_gate = c["adx_gate_min"]
        adx_thr = c["adx_threshold"]
        adx_span = max(1e-9, c["adx_score_span"])
        s_adx = pd.Series(0.0, index=df.index)
        mask_mid = (adx >= adx_gate) & (adx < adx_thr)
        s_adx[mask_mid] = 0.5 * (adx[mask_mid] - adx_gate) / max(1e-9, adx_thr - adx_gate)
        mask_hi = adx >= adx_thr
        s_adx[mask_hi] = _clip01(0.5 + 0.5 * (adx[mask_hi] - adx_thr) / adx_span)

        # 5b ATR
        atr_min = c["atr_min_usdt"]
        s_atr = pd.Series(0.0, index=df.index)
        m1 = (atr >= atr_min * 0.5) & (atr < atr_min)
        s_atr[m1] = 0.5 * (atr[m1] - atr_min * 0.5) / max(1e-9, atr_min * 0.5)
        m2 = atr >= atr_min
        s_atr[m2] = _clip01(0.5 + 0.5 * (atr[m2] - atr_min) / max(1e-9, atr_min))

        # 5c CHOP
        chop_lo, chop_hi = c["chop_trend_max"], c["chop_range_min"]
        s_chop = pd.Series(0.0, index=df.index)
        s_chop[chop <= chop_lo] = 1.0
        mid_mask = (chop > chop_lo) & (chop < chop_hi)
        s_chop[mid_mask] = _clip01(1.0 - (chop[mid_mask] - chop_lo) / max(1e-9, chop_hi - chop_lo))

        # 5f EMA distance sweetspot
        dist_lo = 0.3
        dist_max = c["max_ema_dist_atr"]
        dist_mid = dist_max * 0.5
        s_dist = pd.Series(0.3, index=df.index)
        m_rise = (dist_atr >= dist_lo) & (dist_atr <= dist_mid)
        s_dist[m_rise] = _clip01(0.3 + 0.7 * (dist_atr[m_rise] - dist_lo) / max(1e-9, dist_mid - dist_lo))
        m_sweet = (dist_atr > dist_mid) & (dist_atr <= dist_max)
        s_dist[m_sweet] = 1.0
        m_far = dist_atr > dist_max
        s_dist[m_far] = _clip01(1.0 - (dist_atr[m_far] - dist_max) / max(1e-9, dist_max))

        # 5g RSI health
        center = c["rsi_score_center_long"]
        span = max(1e-9, c["rsi_score_span"])
        s_rsi = _clip01(1.0 - (rsi - center).abs() / span)
        bypass = adx >= c["adx_rsi_bypass_min"]
        s_rsi[bypass] = 0.8

        # Placeholders for MTF / EMA-pos (need rolling window, too expensive)
        s_mtf = pd.Series(0.6, index=df.index)
        s_ema_pos = pd.Series(0.5, index=df.index)

        # --- Weighted total score (§6) --------------------------------------------
        w = {k: c[f"score_w_{k}"] for k in ["adx", "atr", "chop", "mtf", "ema_pos", "dist", "rsi"]}
        w_total = max(1e-9, sum(w.values()))
        score_total = (
            w["adx"] * s_adx + w["atr"] * s_atr + w["chop"] * s_chop +
            w["mtf"] * s_mtf + w["ema_pos"] * s_ema_pos +
            w["dist"] * s_dist + w["rsi"] * s_rsi
        ) / w_total

        # --- Forward returns ------------------------------------------------------
        ret_1 = price.shift(-1) / price - 1.0
        ret_30 = price.shift(-30) / price - 1.0
        ret_60 = price.shift(-60) / price - 1.0
        ret_120 = price.shift(-120) / price - 1.0

        return pd.DataFrame({
            "s_adx": s_adx, "s_atr": s_atr, "s_chop": s_chop,
            "s_dist": s_dist, "s_rsi": s_rsi,
            "s_mtf": s_mtf, "s_ema_pos": s_ema_pos,
            "score_total": score_total,
            "dist_atr": dist_atr,
            # regime debug columns (for CSV / diagnosis)
            "chop_regime": chop_regime,
            "adx_regime": adx_smooth,
            "di_spread_regime": di_spread,
            "flip_rate_regime": flip_rate,
            "regime": regime,
            "ret_1": ret_1,
            "ret_30": ret_30, "ret_60": ret_60, "ret_120": ret_120,
        }, index=df.index)

    def get_sections(self) -> list:
        scores_df = self._compute_scores()
        # Optional: save factor df + scores/regime into a single CSV for diagnosis
        if getattr(self.args, "save_csv", True):
            try:
                debug_df = self.df.copy()
                for col in scores_df.columns:
                    debug_df[col] = scores_df[col].values
                debug_df.to_csv(self.report_dir / "factors_and_scores.csv", index=False)
            except Exception:
                # Don't fail report generation on debug dump
                pass
        kw = dict(model_name=self.model_name, use_llm=self.use_llm)
        return [
            self.sec_panorama(scores_df, **kw),
            self.sec_state_classification(scores_df, **kw),
            self.sec_supertrend(scores_df, **kw),
            self.sec_score_heatmap(scores_df, **kw),
            self.sec_trend_follow(scores_df, **kw),
            self.sec_mean_reversion(scores_df, **kw),
            self.sec_transitions(scores_df, **kw),
            self.sec_mtf(scores_df, **kw),
            self.sec_volatility(),          # inherited from FactorAnalysis
            self.sec_factor_appendix(),     # inherited from FactorAnalysis
        ]

    # ── ATF-specific section methods ─────────────────────────────────────

    async def sec_panorama(
        self, scores_df: pd.DataFrame,
        model_name: str = "", use_llm: bool = True,
    ) -> dict:
        df, c, d = self.df, self.c, self.report_dir
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)
        regime = scores_df["regime"]
        adx = df[f"adx_{c['adx_period']}"].astype(float)
        chop = df[f"chop_{c['chop_period']}"].astype(float)
        atr = df[f"atr_{c['atr_period']}"].astype(float)
        rsi = df[f"rsi_{c['rsi_period']}"].astype(float)
        score = scores_df["score_total"]

        ema_entry = df[f"ema_{c['ema_entry_period']}"].astype(float)
        ema_slow = df[f"ema_{c['ema_slow_period']}"].astype(float)
        # Long-period Supertrend for panorama visualization (stable direction blocks)
        pst_tag = f"{self.panorama_st_period}_{int(self.panorama_st_mult * 10)}"
        pst_val = (df[f"supertrend_{pst_tag}"].astype(float)
                   if f"supertrend_{pst_tag}" in df.columns else pd.Series(np.nan, index=df.index))
        pst_dir = (df[f"supertrend_dir_{pst_tag}"].astype(float)
                   if f"supertrend_dir_{pst_tag}" in df.columns else pd.Series(np.nan, index=df.index))

        fig = plt.figure(figsize=(18, 18), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(6, 1, figure=fig, hspace=0.04,
                               height_ratios=[3, 1, 1, 1, 1, 1])
        axes = [fig.add_subplot(gs[i]) for i in range(6)]
        for ax in axes:
            style_ax(ax)

        # Panel 0 — Price (regime-colored line) + EMA + Supertrend(long) Binance-style fill
        ax = axes[0]
        # Supertrend(long): band line + fill between price and band (green/red)
        if pst_val.notna().any() and pst_dir.notna().any():
            pst_dir_ff = pst_dir.ffill()
            pst_val_ff = pst_val.ffill()
            for bull, clr_fill, clr_line in [
                (True,  COLORS["long_mk"],  COLORS["long_mk"]),
                (False, COLORS["short_mk"], COLORS["short_mk"]),
            ]:
                mask = pst_dir_ff == (1.0 if bull else -1.0)
                ax.fill_between(ts, price, pst_val_ff, where=mask,
                                color=clr_fill, alpha=0.12, linewidth=0, zorder=1)
            # Supertrend band line: color changes with direction
            seg_start = 0
            pst_dir_vals = pst_dir_ff.values
            pst_val_vals = pst_val_ff.values
            ts_vals_pst = ts.values
            for i in range(1, len(pst_dir_vals)):
                if pst_dir_vals[i] != pst_dir_vals[seg_start]:
                    clr = COLORS["long_mk"] if pst_dir_vals[seg_start] == 1.0 else COLORS["short_mk"]
                    ax.plot(ts_vals_pst[seg_start:i + 1], pst_val_vals[seg_start:i + 1],
                            linewidth=0.9, color=clr, alpha=0.8, zorder=2)
                    seg_start = i
            clr = COLORS["long_mk"] if pst_dir_vals[seg_start] == 1.0 else COLORS["short_mk"]
            ax.plot(ts_vals_pst[seg_start:], pst_val_vals[seg_start:],
                    linewidth=0.9, color=clr, alpha=0.8, zorder=2)
        # Price line colored by regime
        ts_vals = ts.values
        price_vals = price.values
        regime_vals = regime.values
        seg_start = 0
        for i in range(1, len(regime_vals)):
            if regime_vals[i] != regime_vals[seg_start]:
                clr = REGIME_COLORS.get(str(regime_vals[seg_start]), COLORS["price"])
                ax.plot(ts_vals[seg_start:i + 1], price_vals[seg_start:i + 1],
                        linewidth=1.0, color=clr, solid_capstyle="round", zorder=3)
                seg_start = i
        clr = REGIME_COLORS.get(str(regime_vals[seg_start]), COLORS["price"])
        ax.plot(ts_vals[seg_start:], price_vals[seg_start:],
                linewidth=1.0, color=clr, solid_capstyle="round", zorder=3)
        ax.plot(ts, ema_entry, linewidth=0.6, color=COLORS["accent2"], alpha=0.7,
                label=f"EMA {c['ema_entry_period']}")
        ax.plot(ts, ema_slow, linewidth=0.6, color=COLORS["accent3"], alpha=0.7,
                label=f"EMA {c['ema_slow_period']}")
        ax.set_ylabel("价格", fontsize=9, color=COLORS["text"])
        ax.set_title("市场状态全景图 — 因子 × 价格联动",
                     color=COLORS["text"], fontsize=12, fontweight="bold")
        price_handles = [
            mlines.Line2D([], [], color=COLORS["accent2"], linewidth=0.8, alpha=0.7,
                          label=f"EMA {c['ema_entry_period']}"),
            mlines.Line2D([], [], color=COLORS["accent3"], linewidth=0.8, alpha=0.7,
                          label=f"EMA {c['ema_slow_period']}"),
            mlines.Line2D([], [], color=COLORS["long_mk"], linewidth=0.9,
                          label=f"ST({self.panorama_st_period},{self.panorama_st_mult}) ↑"),
            mlines.Line2D([], [], color=COLORS["short_mk"], linewidth=0.9,
                          label=f"ST({self.panorama_st_period},{self.panorama_st_mult}) ↓"),
        ]
        ax.legend(handles=price_handles + regime_legend(), fontsize=7, loc="upper left", ncol=7,
                  facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        ax.xaxis.set_visible(False)

        # Panel 1 — ADX
        ax = axes[1]
        shade_regimes(ax, ts, regime, alpha=0.06)
        ax.plot(ts, adx, linewidth=0.6, color=COLORS["eq_line"])
        ax.axhline(c["adx_gate_min"], color=COLORS["accent3"], linewidth=0.8, linestyle="--", alpha=0.6)
        ax.axhline(c["adx_threshold"], color=COLORS["accent3"], linewidth=0.8, linestyle="-", alpha=0.8)
        ax.text(ts.iloc[0], c["adx_gate_min"], f" gate={c['adx_gate_min']}", fontsize=6,
                color=COLORS["accent3"], va="bottom")
        ax.text(ts.iloc[0], c["adx_threshold"], f" thr={c['adx_threshold']}", fontsize=6,
                color=COLORS["accent3"], va="bottom")
        ax.set_ylabel("ADX", fontsize=8, color=COLORS["text"])
        ax.xaxis.set_visible(False)

        # Panel 2 — CHOP with regime bands
        ax = axes[2]
        shade_regimes(ax, ts, regime, alpha=0.06)
        ax.plot(ts, chop, linewidth=0.6, color=COLORS["accent1"])
        ax.axhline(c["chop_trend_max"], color=COLORS["long_mk"], linewidth=0.8, linestyle="--", alpha=0.6)
        ax.axhline(c["chop_range_min"], color=COLORS["accent1"], linewidth=0.8, linestyle="--", alpha=0.6)
        ax.fill_between(ts, 0, c["chop_trend_max"], color=COLORS["long_mk"], alpha=0.04)
        ax.fill_between(ts, c["chop_range_min"], 100, color=COLORS["accent1"], alpha=0.04)
        ax.set_ylabel("CHOP", fontsize=8, color=COLORS["text"])
        ax.set_ylim(chop.quantile(0.01) - 2, chop.quantile(0.99) + 2)
        ax.xaxis.set_visible(False)

        # Panel 3 — ATR with min threshold
        ax = axes[3]
        shade_regimes(ax, ts, regime, alpha=0.06)
        ax.plot(ts, atr, linewidth=0.6, color=COLORS["accent2"])
        ax.axhline(c["atr_min_usdt"], color=COLORS["short_mk"], linewidth=0.8, linestyle="--")
        ax.fill_between(ts, atr, c["atr_min_usdt"],
                        where=(atr < c["atr_min_usdt"]), color=COLORS["short_mk"], alpha=0.12)
        ax.set_ylabel("ATR", fontsize=8, color=COLORS["text"])
        ax.xaxis.set_visible(False)

        # Panel 4 — RSI with zones
        ax = axes[4]
        shade_regimes(ax, ts, regime, alpha=0.06)
        ax.plot(ts, rsi, linewidth=0.5, color=COLORS["accent5"])
        ax.axhline(30, color=COLORS["short_mk"], linewidth=0.6, linestyle=":", alpha=0.5)
        ax.axhline(70, color=COLORS["long_mk"], linewidth=0.6, linestyle=":", alpha=0.5)
        for y in [c["rsi_long_min"], c["rsi_long_max"], c["rsi_short_min"], c["rsi_short_max"]]:
            ax.axhline(y, color=COLORS["accent3"], linewidth=0.6, linestyle="--", alpha=0.45)
        ax.axhline(50, color=COLORS["subtext"], linewidth=0.4, linestyle="-", alpha=0.3)
        ax.fill_between(ts, rsi, 30, where=(rsi <= 30), color=COLORS["short_mk"], alpha=0.10)
        ax.fill_between(ts, rsi, 70, where=(rsi >= 70), color=COLORS["long_mk"], alpha=0.10)
        ax.set_ylabel("RSI", fontsize=8, color=COLORS["text"])
        ax.set_ylim(10, 90)
        ax.xaxis.set_visible(False)

        # Panel 5 — Entry score
        ax = axes[5]
        thr = c["entry_score_threshold"]
        shade_regimes(ax, ts, regime, alpha=0.06)
        ax.plot(ts, score, linewidth=0.5, color=COLORS["accent1"])
        ax.axhline(thr, color=COLORS["accent3"], linewidth=0.8, linestyle="--")
        ax.fill_between(ts, score, thr, where=(score >= thr), color=COLORS["long_mk"], alpha=0.15)
        ax.set_ylabel("总评分", fontsize=8, color=COLORS["text"])
        ax.set_ylim(-0.05, 1.05)

        axes[5].legend(handles=regime_legend(), fontsize=6, loc="upper right", ncol=3,
                       facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])

        fig.autofmt_xdate(rotation=0)
        chart_path = save_chart(fig, d, "panorama")

        body = "![市场状态全景图](panorama.png)"
        if use_llm and model_name:
            prompt = (
                "以下是自适应趋势融合策略的市场状态全景图，包含6个面板（自上而下）："
                "价格+EMA、ADX趋势强度、CHOP趋势纯净度、ATR波动率、RSI动量、入场评分。"
                "背景色表示市场状态：绿色=趋势、橙色=过渡、紫色=震荡。\n\n"
                f"关键阈值：ADX gate={c['adx_gate_min']}/thr={c['adx_threshold']}; "
                f"CHOP trend<={c['chop_trend_max']}/range>={c['chop_range_min']}; "
                f"ATR min={c['atr_min_usdt']}; 入场阈值={c['entry_score_threshold']}\n\n"
                "请结合图表分析：1) 在不同市场状态下各因子如何联动 "
                "2) 因子之间的领先/滞后关系 3) 因子矛盾（如ADX高但CHOP也高）出现的时段及其含义 "
                "4) 入场评分高分段是否与趋势明确段吻合"
            )
            analysis = await llm_analyze(model_name, prompt, image_paths=[chart_path])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "市场状态全景图", "body": body}

    async def sec_state_classification(
        self, scores_df: pd.DataFrame,
        model_name: str = "", use_llm: bool = True,
    ) -> dict:
        df, c, d = self.df, self.c, self.report_dir
        regime = scores_df["regime"]
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)

        # Chart A: price line colored by regime (no separate timeline bar)
        fig_a, ax_a = plt.subplots(figsize=(16, 5), facecolor=COLORS["bg"])
        fig_a.patch.set_facecolor(COLORS["bg"])
        style_ax(ax_a)

        shade_regimes(ax_a, ts, regime, alpha=0.10)

        ts_vals = ts.values
        price_vals = price.values
        regime_vals = regime.values
        seg_start = 0
        for i in range(1, len(regime_vals)):
            if regime_vals[i] != regime_vals[seg_start]:
                clr = REGIME_COLORS.get(str(regime_vals[seg_start]), COLORS["price"])
                ax_a.plot(ts_vals[seg_start:i + 1], price_vals[seg_start:i + 1],
                          linewidth=1.4, color=clr, solid_capstyle="round")
                seg_start = i
        clr = REGIME_COLORS.get(str(regime_vals[seg_start]), COLORS["price"])
        ax_a.plot(ts_vals[seg_start:], price_vals[seg_start:],
                  linewidth=1.4, color=clr, solid_capstyle="round")

        ax_a.legend(handles=regime_legend(), fontsize=7, loc="upper right",
                    facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        ax_a.set_title("价格 × 市场状态", color=COLORS["text"], fontsize=11, fontweight="bold")
        ax_a.set_ylabel("价格", fontsize=9)
        fig_a.autofmt_xdate(rotation=0)
        save_chart(fig_a, d, "state_timeline")

        # Chart B: per-regime factor box plots
        factor_cols = [
            (f"adx_{c['adx_period']}", "ADX"),
            (f"atr_{c['atr_period']}", "ATR"),
            (f"chop_{c['chop_period']}", "CHOP"),
            (f"rsi_{c['rsi_period']}", "RSI"),
        ]
        fig_b, axes_b = plt.subplots(1, 4, figsize=(16, 5), facecolor=COLORS["bg"])
        regime_order = ["trend", "transition", "range"]
        bp_colors = [REGIME_COLORS[r] for r in regime_order]

        for ax, (col, label) in zip(axes_b, factor_cols):
            style_ax(ax)
            data = [df.loc[regime == r, col].dropna().values for r in regime_order]
            bp = ax.boxplot(data, labels=regime_order, patch_artist=True, widths=0.6,
                            medianprops=dict(color=COLORS["text"], linewidth=1.2),
                            whiskerprops=dict(color=COLORS["subtext"]),
                            capprops=dict(color=COLORS["subtext"]),
                            flierprops=dict(marker=".", markersize=2, markerfacecolor=COLORS["subtext"],
                                            markeredgecolor="none"))
            for patch, clr in zip(bp["boxes"], bp_colors):
                patch.set_facecolor(clr)
                patch.set_alpha(0.5)
                patch.set_edgecolor(COLORS["border"])
            ax.set_title(label, color=COLORS["text"], fontsize=10, fontweight="bold")
            ax.tick_params(axis="x", labelsize=7, colors=COLORS["text"])

        fig_b.suptitle("各因子在不同市场状态下的分布",
                       color=COLORS["text"], fontsize=11, fontweight="bold", y=0.98)
        fig_b.tight_layout(rect=[0, 0, 1, 0.94])
        chart_path_b = save_chart(fig_b, d, "state_boxplots")

        # Table: per-regime return stats
        runs = (regime != regime.shift()).cumsum()
        durations = regime.groupby(runs).agg(["first", "count"])
        durations.columns = ["regime_name", "bars"]
        avg_dur = durations.groupby("regime_name")["bars"].mean()

        ret_1 = price.pct_change()
        dt = ts.diff().dropna()
        bars_per_day = 86400.0 / max(1.0, float(dt.median().total_seconds())) if len(dt) else 1440.0
        sharpe_scale = math.sqrt(bars_per_day)
        rows = []
        for r in regime_order:
            mask = regime == r
            n = int(mask.sum())
            pct = n / max(1, len(regime)) * 100
            r_ret = ret_1[mask]
            avg_ret = r_ret.mean() * 100 if not r_ret.empty else 0
            vol = r_ret.std() * 100 if not r_ret.empty else 0
            sharpe = (r_ret.mean() / max(1e-12, r_ret.std())) * sharpe_scale if (not r_ret.empty and r_ret.std() > 0) else 0
            ad = avg_dur.get(r, 0)
            rows.append([r, f"{pct:.1f}%", f"{ad:.0f}", f"{avg_ret:.4f}%", f"{vol:.3f}%", f"{sharpe:.2f}"])

        body = md_table(["状态", "时间占比", "平均持续(bars)", "平均收益率", "波动率(1bar)", "Sharpe(≈日化)"], rows)

        # Table: per-regime average factor values
        rows_f = []
        for r in regime_order:
            mask = regime == r
            row = [r]
            for col, _lbl in factor_cols:
                s = df.loc[mask, col].dropna()
                if len(s):
                    row.append(f"{s.mean():.2f}")
                    row.append(f"{s.median():.2f}")
                else:
                    row.append("N/A")
                    row.append("N/A")
            rows_f.append(row)
        headers_f = ["状态"]
        for _col, lbl in factor_cols:
            headers_f.extend([f"{lbl}-均值", f"{lbl}-中位数"])
        body += "\n\n" + md_table(headers_f, rows_f)
        body += "\n\n![价格 × 市场状态](state_timeline.png)"
        body += "\n\n![分状态因子分布](state_boxplots.png)"

        if use_llm and model_name:
            prompt = (
                f"以下是市场状态分类与特征分析数据：\n\n{body}\n\n"
                "图表包括：1) 价格叠加状态底色+时间轴状态条 2) 各因子在 trend/transition/range 三种状态下的箱线图分布。\n\n"
                "请分析：1) 各状态下因子值的特征差异是否显著 "
                "2) 策略阈值是否有效区分了不同市场状态 "
                "3) 各状态下的收益率/波动率特征对策略的影响 "
                "4) 优化建议"
            )
            analysis = await llm_analyze(model_name, prompt, image_paths=[d / "state_timeline.png", chart_path_b])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "市场状态分类与特征", "body": body}

    def _draw_st_chart(
        self,
        ts: "pd.Series",
        price: "pd.Series",
        st_val: "pd.Series",
        st_dir: "pd.Series",
        title: str,
        chart_name: str,
    ) -> "Path":
        """Draw a Binance-style Supertrend chart: price + ST band + green/red fill."""
        d = self.report_dir
        fig, ax = plt.subplots(figsize=(16, 5), facecolor=COLORS["bg"])
        fig.patch.set_facecolor(COLORS["bg"])
        style_ax(ax)

        ts = pd.to_datetime(ts, errors="coerce")
        p = pd.Series(price).astype(float)

        # Background blocks like state_timeline (no vertical striping)
        shade_supertrend(ax, ts, st_dir, alpha=0.10)

        if st_dir.notna().any():
            sd_ff = st_dir.astype(float).ffill().values
            sv_ff = st_val.astype(float).ffill().values
            ts_vals = ts.values
            # ST band line colored by direction
            seg = 0
            for i in range(1, len(sd_ff)):
                if sd_ff[i] != sd_ff[seg]:
                    if np.isfinite(sd_ff[seg]) and sd_ff[seg] != 0.0:
                        clr = COLORS["long_mk"] if sd_ff[seg] > 0 else COLORS["short_mk"]
                        ax.plot(ts_vals[seg:i + 1], sv_ff[seg:i + 1],
                                linewidth=1.6, color=clr, alpha=0.95, zorder=2)
                    seg = i
            if np.isfinite(sd_ff[seg]) and sd_ff[seg] != 0.0:
                clr = COLORS["long_mk"] if sd_ff[seg] > 0 else COLORS["short_mk"]
                ax.plot(ts_vals[seg:], sv_ff[seg:],
                        linewidth=1.6, color=clr, alpha=0.95, zorder=2)

        ax.set_title(title, color=COLORS["text"], fontsize=11, fontweight="bold")
        ax.set_ylabel("价格", fontsize=9, color=COLORS["text"])
        handles = [
            mpatches.Patch(color=COLORS["fill_l"],  alpha=0.35, label="多头区域 ↑"),
            mpatches.Patch(color=COLORS["fill_s"], alpha=0.35, label="空头区域 ↓"),
        ]
        ax.legend(handles=handles, fontsize=7, loc="upper left",
                  facecolor=COLORS["panel"], edgecolor=COLORS["border"],
                  labelcolor=COLORS["text"])
        fig.autofmt_xdate(rotation=0)
        return save_chart(fig, d, chart_name)

    async def sec_supertrend(
        self, scores_df: pd.DataFrame,
        model_name: str = "", use_llm: bool = True,
    ) -> dict:
        """Binance-style Supertrend direction: two separate charts (short + long period)."""
        df, c, d = self.df, self.c, self.report_dir
        ts    = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)

        st_tag  = f"{c['supertrend_period']}_{int(c['supertrend_mult'] * 10)}"
        pst_tag = f"{self.panorama_st_period}_{int(self.panorama_st_mult * 10)}"

        def _load(tag: str):
            val = (df[f"supertrend_{tag}"].astype(float)
                   if f"supertrend_{tag}" in df.columns
                   else pd.Series(np.nan, index=df.index))
            drc = (df[f"supertrend_dir_{tag}"].astype(float)
                   if f"supertrend_dir_{tag}" in df.columns
                   else pd.Series(np.nan, index=df.index))
            return val, drc

        st_val,  st_dir  = _load(st_tag)
        pst_val, pst_dir = _load(pst_tag)

        path_short = self._draw_st_chart(
            ts, price, st_val, st_dir,
            title=f"Supertrend({c['supertrend_period']}, {c['supertrend_mult']})  —  策略实盘使用",
            chart_name="supertrend_short",
        )
        path_long = self._draw_st_chart(
            ts, price, pst_val, pst_dir,
            title=f"Supertrend({self.panorama_st_period}, {self.panorama_st_mult})  —  长周期趋势过滤",
            chart_name="supertrend_long",
        )

        body = (
            f"![ST({c['supertrend_period']},{c['supertrend_mult']}) 短周期](supertrend_short.png)\n\n"
            f"![ST({self.panorama_st_period},{self.panorama_st_mult}) 长周期](supertrend_long.png)"
        )
        if use_llm and model_name:
            prompt = (
                f"以下是两张独立的 Supertrend 方向图。\n"
                f"图1：短周期 ST({c['supertrend_period']},{c['supertrend_mult']})（策略实盘使用）\n"
                f"图2：长周期 ST({self.panorama_st_period},{self.panorama_st_mult})（趋势过滤）\n"
                "绿色区域=多头（价格在ST上方），红色区域=空头（价格在ST下方），绿/红线为ST本身。\n\n"
                "请分析：1) 短期与长周期 ST 方向一致性（两者同向时趋势信号更可靠，分歧时更需谨慎）"
                " 2) 方向切换的典型价格行为（切换前后的价格结构/波动特征）"
                " 3) 长周期 ST 可以过滤哪些短周期 ST 的假信号"
            )
            analysis = await llm_analyze(model_name, prompt,
                                         image_paths=[path_short, path_long])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "Supertrend 方向分析", "body": body}

    async def sec_score_heatmap(
        self, scores_df: pd.DataFrame,
        model_name: str = "", use_llm: bool = True,
    ) -> dict:
        df, c, d = self.df, self.c, self.report_dir
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        thr = c["entry_score_threshold"]

        score_cols = ["s_adx", "s_atr", "s_chop", "s_dist", "s_rsi", "s_mtf", "s_ema_pos"]
        labels = ["ADX", "ATR", "CHOP", "EMA距离", "RSI", "MTF", "EMA位置"]

        step = max(1, len(df) // 1500)
        idx = list(range(0, len(df), step))
        ts_s = ts.iloc[idx]
        score_s = scores_df["score_total"].iloc[idx]
        matrix = scores_df[score_cols].iloc[idx].values.T

        fig = plt.figure(figsize=(18, 7), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.08, height_ratios=[1, 2])

        ax_score = fig.add_subplot(gs[0])
        style_ax(ax_score)
        ax_score.plot(ts_s, score_s, linewidth=0.7, color=COLORS["accent1"])
        ax_score.axhline(thr, color=COLORS["accent3"], linewidth=0.8, linestyle="--")
        above_mask = score_s >= thr
        ax_score.fill_between(ts_s, score_s, thr, where=above_mask,
                              color=COLORS["long_mk"], alpha=0.2)
        entry_ts = ts_s[above_mask]
        if len(entry_ts):
            step_e = max(1, len(entry_ts) // 200)
            ax_score.scatter(entry_ts.iloc[::step_e],
                             score_s[above_mask].iloc[::step_e],
                             marker="D", color=COLORS["accent3"], s=12, zorder=5, alpha=0.7)
        ax_score.set_ylabel("总评分", fontsize=8, color=COLORS["text"])
        ax_score.set_ylim(-0.05, 1.05)
        ax_score.set_title("因子评分热力图", color=COLORS["text"], fontsize=11, fontweight="bold")
        ax_score.xaxis.set_visible(False)

        ax_hm = fig.add_subplot(gs[1], sharex=ax_score)
        style_ax(ax_hm)
        cmap = LinearSegmentedColormap.from_list("score",
            [COLORS["short_mk"], COLORS["close_mk"], COLORS["long_mk"]])
        extent = [matplotlib.dates.date2num(ts_s.iloc[0]),
                  matplotlib.dates.date2num(ts_s.iloc[-1]),
                  -0.5, len(score_cols) - 0.5]
        ax_hm.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1,
                     extent=extent, origin="lower", interpolation="nearest")
        ax_hm.xaxis_date()
        ax_hm.set_yticks(range(len(labels)))
        ax_hm.set_yticklabels(labels, fontsize=8, color=COLORS["text"])
        fig.autofmt_xdate(rotation=0)

        cb = fig.colorbar(ax_hm.images[0], ax=[ax_score, ax_hm], fraction=0.015, pad=0.02)
        cb.ax.tick_params(colors=COLORS["subtext"], labelsize=7)
        cb.set_label("Score (0-1)", fontsize=8, color=COLORS["text"])

        chart_path = save_chart(fig, d, "score_heatmap")

        min_factor = scores_df[score_cols].idxmin(axis=1)
        bottleneck_counts = min_factor.value_counts()
        rows = []
        for col, label in zip(score_cols, labels):
            cnt = bottleneck_counts.get(col, 0)
            pct = cnt / max(1, len(df)) * 100
            mean_s = scores_df[col].mean()
            rows.append([label, f"{mean_s:.3f}", f"{cnt}", f"{pct:.1f}%"])

        body = md_table(["因子", "平均得分", "瓶颈次数", "瓶颈占比"], rows)
        body += "\n\n![因子评分热力图](score_heatmap.png)"

        if use_llm and model_name:
            prompt = (
                f"以下是因子评分热力图分析数据：\n\n{body}\n\n"
                "热力图上方是入场总评分曲线（菱形标记=达到阈值的入场点），下方是各因子得分随时间的热力图。\n\n"
                "请分析：1) 哪些因子经常是'瓶颈'（得分最低）阻止入场 "
                "2) 因子得分的时间模式——是否有周期性高/低分段 "
                "3) 所有因子同时高分的窗口是否与明确趋势段吻合 "
                "4) 权重或阈值的优化建议"
            )
            analysis = await llm_analyze(model_name, prompt, image_paths=[chart_path])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "因子评分热力图", "body": body}

    async def sec_trend_follow(
        self, scores_df: pd.DataFrame,
        model_name: str = "", use_llm: bool = True,
    ) -> dict:
        df, c, d = self.df, self.c, self.report_dir
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)
        regime = scores_df["regime"]
        score = scores_df["score_total"]
        thr = c["entry_score_threshold"]
        st_tag = f"{c['supertrend_period']}_{int(c['supertrend_mult'] * 10)}"
        st_col = f"supertrend_dir_{st_tag}"
        st = df[st_col].astype(float) if st_col in df.columns else pd.Series(np.nan, index=df.index)

        trend_mask = regime == "trend"
        entry_mask = trend_mask & (score >= thr) & st.notna()
        long_entry = entry_mask & (st == 1.0)
        short_entry = entry_mask & (st == -1.0)
        long_first = first_of_runs_mask(long_entry)
        short_first = first_of_runs_mask(short_entry)

        fig = plt.figure(figsize=(16, 9), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.06, height_ratios=[2, 1])

        ax_p = fig.add_subplot(gs[0])
        style_ax(ax_p)
        seg_start = 0
        for i in range(1, len(st)):
            if st.iloc[i] != st.iloc[seg_start]:
                if not np.isnan(st.iloc[seg_start]):
                    clr = COLORS["long_mk"] if st.iloc[seg_start] == 1.0 else COLORS["short_mk"]
                    ax_p.axvspan(ts.iloc[seg_start], ts.iloc[i - 1], color=clr, alpha=0.06, linewidth=0)
                seg_start = i
        if not np.isnan(st.iloc[seg_start]):
            clr = COLORS["long_mk"] if st.iloc[seg_start] == 1.0 else COLORS["short_mk"]
            ax_p.axvspan(ts.iloc[seg_start], ts.iloc[-1], color=clr, alpha=0.06, linewidth=0)

        ax_p.plot(ts, price, linewidth=0.8, color=COLORS["price"], zorder=2)
        n_long = int(long_first.sum())
        n_short = int(short_first.sum())
        if n_long:
            li = df.index[long_first]
            ax_p.scatter(ts.iloc[li], price.iloc[li], marker="^", color=COLORS["long_mk"],
                         s=30, zorder=5, alpha=0.8, label=f"做多入场 ({n_long})")
        if n_short:
            si = df.index[short_first]
            ax_p.scatter(ts.iloc[si], price.iloc[si], marker="v", color=COLORS["short_mk"],
                         s=30, zorder=5, alpha=0.8, label=f"做空入场 ({n_short})")

        ax_p.set_title("趋势跟踪路径 — 入场信号叠加价格",
                        color=COLORS["text"], fontsize=11, fontweight="bold")
        ax_p.set_ylabel("价格", fontsize=9)
        ax_p.legend(fontsize=7, loc="upper right",
                    facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        ax_p.xaxis.set_visible(False)

        ax_s = fig.add_subplot(gs[1], sharex=ax_p)
        style_ax(ax_s)
        w = {k: c[f"score_w_{k}"] for k in ["adx", "atr", "chop", "mtf", "ema_pos", "dist", "rsi"]}
        w_total = max(1e-9, sum(w.values()))
        weighted = pd.DataFrame({
            "ADX": w["adx"] * scores_df["s_adx"] / w_total,
            "ATR": w["atr"] * scores_df["s_atr"] / w_total,
            "CHOP": w["chop"] * scores_df["s_chop"] / w_total,
            "MTF": w["mtf"] * scores_df["s_mtf"] / w_total,
            "EMA pos": w["ema_pos"] * scores_df["s_ema_pos"] / w_total,
            "EMA dist": w["dist"] * scores_df["s_dist"] / w_total,
            "RSI": w["rsi"] * scores_df["s_rsi"] / w_total,
        }, index=df.index)

        all_first = long_first | short_first
        entry_indices = df.index[all_first]
        if len(entry_indices):
            max_entries_plot = 60
            take = entry_indices if len(entry_indices) <= max_entries_plot else entry_indices[
                np.linspace(0, len(entry_indices) - 1, max_entries_plot).astype(int)
            ]
            x_ts = ts.iloc[take]
            dt = ts.diff().dropna()
            bar_w = (float(dt.median().total_seconds()) / 86400.0) * 0.8 if len(dt) else (1.0 / 1440.0) * 0.8
            bottom = np.zeros(len(take))
            colors = PALETTE[:len(weighted.columns)]
            for col, clr in zip(weighted.columns, colors):
                vals = weighted.loc[take, col].values
                ax_s.bar(x_ts, vals, bottom=bottom, width=bar_w, color=clr, alpha=0.75, label=col)
                bottom = bottom + np.nan_to_num(vals, nan=0.0)
            ax_s.axhline(thr, color=COLORS["accent3"], linewidth=0.8, linestyle="--", alpha=0.8)
            tick_i = np.linspace(0, len(take) - 1, min(10, len(take))).astype(int)
            ax_s.set_xticks(x_ts.iloc[tick_i])
            ax_s.set_xticklabels([x_ts.iloc[i].strftime("%m-%d %H:%M") for i in tick_i],
                                 fontsize=7, color=COLORS["subtext"], rotation=0)
            ax_s.set_ylabel("加权得分", fontsize=8)
            ax_s.set_ylim(0, 1.05)
            ax_s.legend(fontsize=6, loc="upper left", ncol=4,
                        facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        else:
            ax_s.text(0.5, 0.5, "无趋势入场信号（trend + score>=thr）",
                      transform=ax_s.transAxes, ha="center", va="center", color=COLORS["subtext"])
            ax_s.set_yticks([])
            ax_s.set_xticks([])

        fig.autofmt_xdate(rotation=0)
        chart_path = save_chart(fig, d, "trend_follow")

        entry_indices = df.index[all_first]
        rows = [
            ["趋势入场信号总数", str(n_long + n_short)],
            ["  做多", str(n_long)],
            ["  做空", str(n_short)],
        ]
        if len(entry_indices):
            s0 = scores_df.loc[entry_indices, "score_total"].dropna()
            if len(s0):
                rows.append(["入场评分均值", f"{s0.mean():.4f}"])
                rows.append(["入场评分中位数", f"{s0.median():.4f}"])
        for horizon, col in [(30, "ret_30"), (60, "ret_60"), (120, "ret_120")]:
            rets = scores_df.loc[entry_indices, col].dropna()
            if len(rets):
                avg = rets.mean() * 100
                win = (rets > 0).mean() * 100
                rows.append([f"{horizon}-bar 后平均收益", f"{avg:.3f}%"])
                rows.append([f"{horizon}-bar 胜率", f"{win:.1f}%"])

        score_cols = ["s_adx", "s_atr", "s_chop", "s_dist", "s_rsi"]
        if len(entry_indices):
            entry_scores = scores_df.loc[entry_indices, score_cols]
            min_at_entry = entry_scores.idxmin(axis=1).value_counts()
            bn_label = {f"s_{k}": k.upper() for k in ["adx", "atr", "chop", "dist", "rsi"]}
            bn_str = ", ".join(f"{bn_label.get(k, k)}({v})" for k, v in min_at_entry.head(3).items())
            rows.append(["入场时最弱因子 (Top 3)", bn_str])

        body = md_table(["指标", "值"], rows)
        body += "\n\n![趋势跟踪路径](trend_follow.png)"

        if use_llm and model_name:
            prompt = (
                f"以下是趋势跟踪路径分析数据：\n\n{body}\n\n"
                "图表上方：价格+Supertrend方向底色+入场标记（三角形）。"
                "下方：每个入场点的各因子'加权得分'堆叠条形图（虚线=入场阈值）。\n\n"
                "请分析：1) 入场信号的时空分布是否合理 "
                "2) 信号后收益和胜率如何 "
                "3) 哪些因子在入场时经常是瓶颈 "
                "4) 做多/做空信号的不对称性及原因"
            )
            analysis = await llm_analyze(model_name, prompt, image_paths=[chart_path])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "趋势跟踪路径分析", "body": body}

    async def sec_mean_reversion(
        self, scores_df: pd.DataFrame,
        model_name: str = "", use_llm: bool = True,
    ) -> dict:
        df, c, d = self.df, self.c, self.report_dir
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)
        regime = scores_df["regime"]
        rsi = df[f"rsi_{c['rsi_period']}"].astype(float)
        dist_atr = scores_df["dist_atr"]

        range_mask = regime == "range"
        mr_long = range_mask & (rsi <= c["mr_rsi_long_max"]) & (dist_atr >= c["mr_entry_dist_atr"])
        mr_short = range_mask & (rsi >= c["mr_rsi_short_min"]) & (dist_atr >= c["mr_entry_dist_atr"])
        mr_long_first = first_of_runs_mask(mr_long)
        mr_short_first = first_of_runs_mask(mr_short)
        mr_first = mr_long_first | mr_short_first

        fig = plt.figure(figsize=(16, 9), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.06, height_ratios=[2, 1, 1])

        ax_p = fig.add_subplot(gs[0])
        style_ax(ax_p)
        ax_p.fill_between(ts, price.min(), price.max(),
                          where=range_mask, color=COLORS["accent1"], alpha=0.06, step="mid")
        ax_p.plot(ts, price, linewidth=0.8, color=COLORS["price"], zorder=2)
        long_idx = df.index[mr_long_first]
        short_idx = df.index[mr_short_first]
        if len(long_idx):
            step_l = max(1, len(long_idx) // 500)
            ax_p.scatter(ts.iloc[long_idx[::step_l]], price.iloc[long_idx[::step_l]],
                         marker="^", color=COLORS["long_mk"], s=14, alpha=0.6, zorder=4,
                         label=f"MR 做多 ({len(long_idx)})")
        if len(short_idx):
            step_s = max(1, len(short_idx) // 500)
            ax_p.scatter(ts.iloc[short_idx[::step_s]], price.iloc[short_idx[::step_s]],
                         marker="v", color=COLORS["short_mk"], s=14, alpha=0.6, zorder=4,
                         label=f"MR 做空 ({len(short_idx)})")
        ax_p.set_title("均值回归路径 — RSI极端 + EMA偏离",
                        color=COLORS["text"], fontsize=11, fontweight="bold")
        ax_p.set_ylabel("价格", fontsize=9)
        ax_p.legend(fontsize=7, loc="upper right",
                    facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        ax_p.xaxis.set_visible(False)

        ax_r = fig.add_subplot(gs[1], sharex=ax_p)
        style_ax(ax_r)
        ax_r.plot(ts, rsi, linewidth=0.5, color=COLORS["accent5"])
        ax_r.axhline(c["mr_rsi_long_max"], color=COLORS["long_mk"], linewidth=0.7, linestyle="--")
        ax_r.axhline(c["mr_rsi_short_min"], color=COLORS["short_mk"], linewidth=0.7, linestyle="--")
        ax_r.fill_between(ts, rsi, c["mr_rsi_long_max"],
                          where=(rsi <= c["mr_rsi_long_max"]) & range_mask,
                          color=COLORS["long_mk"], alpha=0.15)
        ax_r.fill_between(ts, rsi, c["mr_rsi_short_min"],
                          where=(rsi >= c["mr_rsi_short_min"]) & range_mask,
                          color=COLORS["short_mk"], alpha=0.15)
        ax_r.set_ylabel("RSI", fontsize=8)
        ax_r.set_ylim(10, 90)
        ax_r.xaxis.set_visible(False)

        ax_d = fig.add_subplot(gs[2], sharex=ax_p)
        style_ax(ax_d)
        dist_plot = dist_atr.copy()
        dist_plot[~range_mask] = np.nan
        ax_d.plot(ts, dist_plot, linewidth=0.5, color=COLORS["accent2"])
        ax_d.axhline(c["mr_entry_dist_atr"], color=COLORS["accent3"], linewidth=0.7, linestyle="--")
        ax_d.set_ylabel("dist_atr", fontsize=8)

        fig.autofmt_xdate(rotation=0)
        chart_path = save_chart(fig, d, "mean_reversion")

        n_range = int(range_mask.sum())
        mr_indices = df.index[mr_first]
        rows = [
            ["震荡区K线", f"{n_range} ({n_range / max(1, len(df)) * 100:.1f}%)"],
            ["MR 做多机会(去重)", str(int(mr_long_first.sum()))],
            ["MR 做空机会(去重)", str(int(mr_short_first.sum()))],
        ]
        for hz, col in [(30, "ret_30"), (60, "ret_60")]:
            if len(mr_indices):
                rets_all = scores_df.loc[mr_indices, col].dropna()
                if len(rets_all):
                    rows.append([f"MR 机会后 {hz}-bar 平均收益(总体)", f"{rets_all.mean() * 100:.3f}%"])
                rets_long = scores_df.loc[df.index[mr_long_first], col].dropna()
                if len(rets_long):
                    rows.append([f"MR 做多后 {hz}-bar 平均收益", f"{rets_long.mean() * 100:.3f}%"])
                rets_short = scores_df.loc[df.index[mr_short_first], col].dropna()
                if len(rets_short):
                    rows.append([f"MR 做空后 {hz}-bar 平均收益", f"{rets_short.mean() * 100:.3f}%"])

        body = md_table(["指标", "值"], rows)
        body += "\n\n![均值回归路径](mean_reversion.png)"

        if use_llm and model_name:
            prompt = (
                f"以下是均值回归路径分析数据：\n\n{body}\n\n"
                "图表：价格+震荡区底色+MR入场标记 / RSI极端区域 / 震荡区dist_atr。\n\n"
                f"阈值：RSI long<={c['mr_rsi_long_max']}, short>={c['mr_rsi_short_min']}, "
                f"dist_atr>={c['mr_entry_dist_atr']}\n\n"
                "请分析：1) MR机会的频率和多空对称性 "
                "2) RSI极端与实际价格反转的吻合度 "
                "3) dist_atr阈值是否合理 "
                "4) 改进建议"
            )
            analysis = await llm_analyze(model_name, prompt, image_paths=[chart_path])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "均值回归路径分析", "body": body}

    async def sec_transitions(
        self, scores_df: pd.DataFrame,
        model_name: str = "", use_llm: bool = True,
    ) -> dict:
        df, c, d = self.df, self.c, self.report_dir
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)
        regime = scores_df["regime"]
        chop = df[f"chop_{c['chop_period']}"].astype(float)
        adx = df[f"adx_{c['adx_period']}"].astype(float)
        atr = df[f"atr_{c['atr_period']}"].astype(float)
        rsi = df[f"rsi_{c['rsi_period']}"].astype(float)
        score_total = scores_df["score_total"].astype(float)

        changed = regime != regime.shift()
        change_idx = df.index[changed & (df.index > df.index[0])]

        runs = (regime != regime.shift()).cumsum()
        durations = regime.groupby(runs).agg(["first", "count"])
        durations.columns = ["regime_name", "bars"]

        fig = plt.figure(figsize=(16, 10), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.06, height_ratios=[2, 1, 1])
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ax3 = fig.add_subplot(gs[2])
        style_ax(ax1)
        style_ax(ax2)
        style_ax(ax3)

        shade_regimes(ax1, ts, regime, alpha=0.10)
        ax1.plot(ts, price, linewidth=0.8, color=COLORS["price"], zorder=2)

        max_annotations = 40
        ann_step = max(1, len(change_idx) // max_annotations)
        for ci in change_idx[::ann_step]:
            prev_regime = regime.iloc[ci - 1] if ci > 0 else "?"
            curr_regime = regime.iloc[ci]
            ax1.axvline(ts.iloc[ci], color=COLORS["close_mk"], linewidth=0.5, alpha=0.5, zorder=1)
            ch0 = float(chop.iloc[ci - 1]) if ci > 0 else float("nan")
            ch1 = float(chop.iloc[ci])
            ax1.annotate(f"{prev_regime}→{curr_regime}\nCHOP {ch0:.1f}→{ch1:.1f}",
                         xy=(ts.iloc[ci], price.iloc[ci]),
                         fontsize=6, color=COLORS["accent3"], alpha=0.85,
                         rotation=90, va="bottom", ha="right")

        ax1.set_title("状态转换 — 因子驱动的市场状态变化",
                      color=COLORS["text"], fontsize=11, fontweight="bold")
        ax1.set_ylabel("价格", fontsize=9)

        ax2.plot(ts, chop, linewidth=0.5, color=COLORS["accent1"], alpha=0.8, label="CHOP")
        ax2.plot(ts, adx, linewidth=0.5, color=COLORS["eq_line"], alpha=0.8, label="ADX")
        ax2.axhline(c["chop_trend_max"], color=COLORS["long_mk"], linewidth=0.7, linestyle="--", alpha=0.5)
        ax2.axhline(c["chop_range_min"], color=COLORS["accent1"], linewidth=0.7, linestyle="--", alpha=0.5)
        ax2.axhline(c["adx_threshold"], color=COLORS["eq_line"], linewidth=0.7, linestyle="--", alpha=0.5)
        for ci in change_idx[::ann_step]:
            ax2.axvline(ts.iloc[ci], color=COLORS["close_mk"], linewidth=0.3, alpha=0.3)
        ax2.set_ylabel("CHOP / ADX", fontsize=8)
        ax2.legend(fontsize=7, loc="upper right",
                   facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])

        if len(change_idx):
            rows_delta = []
            trans_type = []
            for ci in change_idx:
                i0 = max(0, int(ci) - 5)
                i1 = min(len(df) - 1, int(ci) + 5)
                prev_r = regime.iloc[ci - 1] if ci > 0 else "?"
                curr_r = regime.iloc[ci]
                trans_type.append(f"{prev_r}→{curr_r}")
                rows_delta.append([
                    float(chop.iloc[i1] - chop.iloc[i0]),
                    float(adx.iloc[i1] - adx.iloc[i0]),
                    float(atr.iloc[i1] - atr.iloc[i0]),
                    float(rsi.iloc[i1] - rsi.iloc[i0]),
                    float(score_total.iloc[i1] - score_total.iloc[i0]),
                ])
            delta_df = pd.DataFrame(rows_delta, columns=["ΔCHOP", "ΔADX", "ΔATR", "ΔRSI", "ΔScore"])
            type_s = pd.Series(trans_type)
            top_types = type_s.value_counts().head(6).index.tolist()
            summary = delta_df.groupby(type_s).mean().loc[top_types]

            x = np.arange(len(top_types))
            width = 0.16
            for j, col in enumerate(summary.columns):
                ax3.bar(x + (j - 2) * width, summary[col].values, width=width,
                        color=PALETTE[j % len(PALETTE)], alpha=0.75, label=col)
            ax3.axhline(0, color=COLORS["border"], linewidth=0.8, alpha=0.8)
            ax3.set_xticks(x)
            ax3.set_xticklabels(top_types, fontsize=8, color=COLORS["text"], rotation=20, ha="right")
            ax3.set_ylabel("Δ (T+5 - T-5)", fontsize=8)
            ax3.set_title("转换点附近因子变化（按转换类型聚合）",
                          color=COLORS["text"], fontsize=10, fontweight="bold")
            ax3.legend(fontsize=7, ncol=3, loc="upper right",
                       facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        else:
            ax3.text(0.5, 0.5, "无状态转换点", transform=ax3.transAxes,
                     ha="center", va="center", color=COLORS["subtext"])
            ax3.set_xticks([])
            ax3.set_yticks([])

        fig.autofmt_xdate(rotation=0)
        chart_path = save_chart(fig, d, "transitions")

        avg_dur = durations.groupby("regime_name")["bars"].mean()
        short_lived = (durations["bars"] <= 30).sum()
        total_transitions = len(change_idx)

        pattern_counts: Dict[str, int] = {}
        for ci in change_idx:
            prev_r = regime.iloc[ci - 1] if ci > 0 else "?"
            curr_r = regime.iloc[ci]
            key = f"{prev_r}→{curr_r}"
            pattern_counts[key] = pattern_counts.get(key, 0) + 1
        top_patterns = sorted(pattern_counts.items(), key=lambda x: -x[1])[:5]

        rows = [
            ["总转换次数", str(total_transitions)],
            ["短命状态 (<=30 bars)", str(short_lived)],
        ]
        for r in ["trend", "transition", "range"]:
            rows.append([f"{r} 平均持续", f"{avg_dur.get(r, 0):.0f} bars"])
        for pat, cnt in top_patterns:
            rows.append([f"模式: {pat}", str(cnt)])

        body = md_table(["指标", "值"], rows)
        body += "\n\n![状态转换](transitions.png)"

        if use_llm and model_name:
            prompt = (
                f"以下是状态转换分析数据：\n\n{body}\n\n"
                "图表上方：价格+状态底色+转换竖线（标注包含 CHOP 变化）。"
                "中间：CHOP/ADX 时间序列+阈值线。"
                "下方：转换点附近因子Δ统计（T-5 vs T+5，按转换类型聚合）。\n\n"
                "请分析：1) 状态转换的频率是否过高（可能意味着阈值设置导致频繁切换） "
                "2) 短命状态的占比及对策略的影响 "
                "3) 最常见的转换模式说明了什么市场特征 "
                "4) 从Δ统计看，哪些因子最能解释转换驱动（尤其是 trend↔range 相关转换）"
            )
            analysis = await llm_analyze(model_name, prompt, image_paths=[chart_path])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "状态转换与因子驱动", "body": body}

    async def sec_mtf(
        self, scores_df: pd.DataFrame,
        model_name: str = "", use_llm: bool = True,
    ) -> dict:
        from src.strategy.futures.adaptive_trend_fusion import _compute_mtf_ema_dir

        df, c, d = self.df, self.c, self.report_dir
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)
        window = 400
        n = len(df)
        dirs_5m = np.full(n, np.nan)
        dirs_15m = np.full(n, np.nan)

        sample_step = max(1, n // 2000)
        for i in range(window, n, sample_step):
            sub = df.iloc[max(0, i - window):i + 1].copy()
            dirs_5m[i] = _compute_mtf_ema_dir(sub, "5min", c["mtf_5m_period"])
            dirs_15m[i] = _compute_mtf_ema_dir(sub, "15min", c["mtf_15m_period"])

        dirs_5m_s = pd.Series(dirs_5m, index=df.index).ffill()
        dirs_15m_s = pd.Series(dirs_15m, index=df.index).ffill()
        st_tag = f"{c['supertrend_period']}_{int(c['supertrend_mult'] * 10)}"
        st_col = f"supertrend_dir_{st_tag}"
        st = df[st_col].astype(float) if st_col in df.columns else pd.Series(np.nan, index=df.index)

        valid = dirs_5m_s.notna() & dirs_15m_s.notna() & st.notna()
        all_agree = valid & (dirs_5m_s == dirs_15m_s) & (dirs_5m_s == st)
        two_agree = valid & ((dirs_5m_s == dirs_15m_s) | (dirs_5m_s == st) | (dirs_15m_s == st))
        two_agree_only = two_agree & ~all_agree
        disagree = valid & ~two_agree
        n_valid = int(valid.sum())
        n_all = int(all_agree.sum())
        n_two_only = int(two_agree_only.sum())
        n_disagree = int(disagree.sum())

        agree_val = pd.Series(0, index=df.index, dtype=int)
        agree_val[two_agree & ~all_agree] = 1
        agree_val[all_agree] = 2
        agree_val[~valid] = -1

        fig = plt.figure(figsize=(16, 8), facecolor=COLORS["bg"])
        gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.06, height_ratios=[2, 1, 1])

        ax_p = fig.add_subplot(gs[0])
        style_ax(ax_p)
        colors_map = {-1: COLORS["grid"], 0: COLORS["short_mk"], 1: COLORS["close_mk"], 2: COLORS["long_mk"]}
        for val, clr in colors_map.items():
            mask = agree_val == val
            if mask.any():
                ax_p.fill_between(ts, price.min(), price.max(),
                                  where=mask, color=clr, alpha=0.08, linewidth=0, step="mid")
        ax_p.plot(ts, price, linewidth=0.8, color=COLORS["price"], zorder=2)
        ax_p.set_title("MTF 方向一致性 × 价格", color=COLORS["text"], fontsize=11, fontweight="bold")
        ax_p.set_ylabel("价格", fontsize=9)
        handles = [
            mpatches.Patch(color=COLORS["long_mk"], alpha=0.3, label="三框架一致"),
            mpatches.Patch(color=COLORS["close_mk"], alpha=0.3, label="两框架一致"),
            mpatches.Patch(color=COLORS["short_mk"], alpha=0.3, label="不一致"),
        ]
        ax_p.legend(handles=handles, fontsize=7, loc="upper right",
                    facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        ax_p.xaxis.set_visible(False)

        ax_d = fig.add_subplot(gs[1], sharex=ax_p)
        style_ax(ax_d)
        step_d = max(1, n // 3000)
        idx_d = list(range(0, n, step_d))
        ax_d.step(ts.iloc[idx_d], st.iloc[idx_d], linewidth=0.7, color=COLORS["eq_line"],
                  where="post", label="1m ST", alpha=0.8)
        ax_d.step(ts.iloc[idx_d], dirs_5m_s.iloc[idx_d], linewidth=0.7, color=COLORS["accent2"],
                  where="post", label="5m EMA", alpha=0.8)
        ax_d.step(ts.iloc[idx_d], dirs_15m_s.iloc[idx_d], linewidth=0.7, color=COLORS["accent3"],
                  where="post", label="15m EMA", alpha=0.8)
        ax_d.set_ylabel("方向", fontsize=8)
        ax_d.set_yticks([-1, 0, 1])
        ax_d.set_yticklabels(["空", "无", "多"], fontsize=7)
        ax_d.legend(fontsize=7, loc="upper right", ncol=3,
                    facecolor=COLORS["panel"], edgecolor=COLORS["border"], labelcolor=COLORS["text"])
        ax_d.xaxis.set_visible(False)

        ax_a = fig.add_subplot(gs[2], sharex=ax_p)
        style_ax(ax_a)
        for val, clr in colors_map.items():
            mask = agree_val == val
            if mask.any():
                ax_a.fill_between(ts, 0, 1, where=mask, color=clr, alpha=0.4, linewidth=0, step="mid")
        ax_a.set_yticks([])
        ax_a.set_ylabel("一致性", fontsize=8)

        fig.autofmt_xdate(rotation=0)
        chart_path = save_chart(fig, d, "mtf_consistency")

        ret_1 = price.pct_change()
        rows = [
            ["有效K线", str(n_valid)],
            ["三框架一致", f"{n_all} ({n_all / max(1, n_valid) * 100:.1f}%)"],
            ["两框架一致(非全一致)", f"{n_two_only} ({n_two_only / max(1, n_valid) * 100:.1f}%)"],
            ["不一致", f"{n_disagree} ({n_disagree / max(1, n_valid) * 100:.1f}%)"],
        ]
        for label, mask in [("三框架一致", all_agree), ("两框架一致(非全一致)", two_agree_only), ("不一致", disagree)]:
            r1 = ret_1[mask].dropna()
            if len(r1):
                rows.append([f"{label}时 1-bar 平均收益", f"{r1.mean() * 100:.4f}%"])
                rows.append([f"{label}时 1-bar 波动率", f"{r1.std() * 100:.3f}%"])
            r30 = scores_df.loc[mask, "ret_30"].dropna()
            if len(r30):
                rows.append([f"{label}时 30-bar 平均收益", f"{r30.mean() * 100:.3f}%"])

        body = md_table(["指标", "值"], rows)
        body += "\n\n![MTF 一致性](mtf_consistency.png)"

        if use_llm and model_name:
            prompt = (
                f"以下是多时间框架一致性分析数据：\n\n{body}\n\n"
                "图表：价格+一致性底色 / 1m/5m/15m方向阶梯线 / 一致性色带。\n\n"
                "请分析：1) 三框架一致时vs不一致时的收益率差异 "
                "2) 不一致期间价格的典型行为 "
                "3) MTF权重在总评分中的合理性"
            )
            analysis = await llm_analyze(model_name, prompt, image_paths=[chart_path])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "多时间框架方向一致性", "body": body}
