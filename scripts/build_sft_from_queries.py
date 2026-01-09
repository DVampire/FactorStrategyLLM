"""
Build SFT training jsonl by joining:
- Query jsonl (3 models, 3176 lines each)
- Code generation outputs:
  - V3 single (list, 633 items)
  - V4 multi_trading/portfolio (jsonl)
- Strategy base info (factor_normalized_with_strategy_type.json, 3176 items)

Default behavior:
- Keep only query intents: build_strategy, implement (to avoid intent/output mismatch)
- Include both implementable and non-implementable samples (teaches the model to refuse with reasons)
- Drop usage/cost fields from targets (avoid training on metadata)

Output format (jsonl, one example per line):
{
  "messages": [{"role":"user","content":...}, {"role":"assistant","content":...}],
  "meta": {...}
}

Supports a minimal schema (flat format) for training:
{
  "query": "...",
  "answer": {
    "factors": [{"name": "...", "code": "..."}],
    "strategy": {"name": "...", "content": "...", "reason": "...", "code": "..."}
    // if non-implementable:
    // "strategy": null, "rejection_reason": "..."
  }
}
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Literal


def make_strategy_key(strategy: dict) -> str:
    """
    Must match other/sft_query_gen.py:make_strategy_key.
    """
    base = (strategy.get("strategy_name", "") + "|" + (strategy.get("strategy_logic", "") or "")[:500])
    factors = sorted(
        [
            (f.get("factor_name", ""), (f.get("factor_definition", "") or "")[:200])
            for f in (strategy.get("factors") or [])
        ]
    )
    base += "|" + "|".join([f"{a}:{b}" for a, b in factors])
    return hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[dict]:
    out: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def latest_matching(pattern: str, root: Path) -> Optional[Path]:
    candidates = list(root.glob(pattern))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def compact_target(target: dict, drop_usage: bool) -> dict:
    if not drop_usage:
        return target
    if "usage" in target:
        target = dict(target)
        target.pop("usage", None)
    return target


def v3_single_to_unified(v3_item: dict) -> dict:
    """
    Convert V3 single output item to the unified schema used by V4 outputs.
    V3 item schema:
      {strategy_name, strategy_logic, factors:[{factor_name, definition, reason, generated:{...}}], strategy:{...}}
    """
    factors_out = []
    for f in v3_item.get("factors") or []:
        gen = f.get("generated") or {}
        factors_out.append(
            {
                "factor_name": f.get("factor_name", ""),
                "class_name": gen.get("class_name", ""),
                "factor_type": gen.get("factor_type", ""),
                "code": gen.get("code", ""),
                "can_implement": bool(gen.get("can_implement", False)),
                "reason": gen.get("gen_reason") or gen.get("reason") or "",
                "naming_pattern": gen.get("naming_pattern", ""),
                "params": gen.get("params") or {},
            }
        )

    strat = v3_item.get("strategy") or {}
    unified_strategy = {
        "class_name": strat.get("class_name", ""),
        "strategy_name": strat.get("strategy_name_gen") or strat.get("strategy_name") or "",
        "factor_names": strat.get("factor_names") or [],
        "code": strat.get("code", ""),
        "can_implement": bool(strat.get("can_implement", False)),
        "reason": strat.get("reason", ""),
    }

    can_implement = bool(unified_strategy.get("can_implement", False))
    return {
        "success": True,
        "strategy_name": v3_item.get("strategy_name", ""),
        "strategy_type": "single",
        "factors": factors_out,
        "strategy": unified_strategy,
        "can_implement": can_implement,
    }


@dataclass(frozen=True)
class QueryRecord:
    strategy_key: str
    strategy_name: str
    variant_id: str
    style_profile: dict
    llm: dict
    query_text: str
    query_intent: str


def iter_query_records(query_jsonl_path: Path) -> Iterable[QueryRecord]:
    with query_jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            queries = obj.get("queries") or []
            if len(queries) != 1:
                raise ValueError(
                    f"Expected exactly 1 query per record, got {len(queries)} in {query_jsonl_path}"
                )
            q = queries[0] or {}
            yield QueryRecord(
                strategy_key=obj.get("strategy_key", ""),
                strategy_name=obj.get("strategy_name", ""),
                variant_id=obj.get("variant_id", ""),
                style_profile=obj.get("style_profile") or {},
                llm=obj.get("llm") or {},
                query_text=q.get("text", ""),
                query_intent=q.get("intent", ""),
            )


def build_strategy_maps(
    base_strategies: List[dict],
    v3_single_items: List[dict],
    v4_portfolio_items: List[dict],
    v4_multi_items: List[dict],
) -> Tuple[Dict[str, dict], Dict[str, dict], Dict[str, dict]]:
    """
    Returns:
      - base_map: strategy_key -> base strategy info (name, logic, factors, type)
      - result_map: strategy_key -> unified generation target (success/..., factors/strategy)
      - diagnostics: summary counters
    """
    base_map: Dict[str, dict] = {}

    by_type: Dict[str, List[dict]] = {"single": [], "portfolio": [], "multi_trading": []}
    for s in base_strategies:
        st = s.get("strategy_type")
        if st not in by_type:
            continue
        by_type[st].append(s)
        key = make_strategy_key(s)
        base_map[key] = s

    # Validate lengths align (the pipelines wrote outputs in the same order as base per-type lists)
    if len(by_type["single"]) != len(v3_single_items):
        raise ValueError(
            f"single length mismatch: base={len(by_type['single'])} v3={len(v3_single_items)}"
        )
    if len(by_type["portfolio"]) != len(v4_portfolio_items):
        raise ValueError(
            f"portfolio length mismatch: base={len(by_type['portfolio'])} v4={len(v4_portfolio_items)}"
        )
    if len(by_type["multi_trading"]) != len(v4_multi_items):
        raise ValueError(
            f"multi_trading length mismatch: base={len(by_type['multi_trading'])} v4={len(v4_multi_items)}"
        )

    result_map: Dict[str, dict] = {}

    # single (V3)
    for base_s, v3 in zip(by_type["single"], v3_single_items, strict=True):
        if base_s.get("strategy_name") != v3.get("strategy_name"):
            raise ValueError(
                f"single order mismatch: base={base_s.get('strategy_name')} v3={v3.get('strategy_name')}"
            )
        key = make_strategy_key(base_s)
        result_map[key] = v3_single_to_unified(v3)

    # portfolio (V4)
    for base_s, r in zip(by_type["portfolio"], v4_portfolio_items, strict=True):
        if base_s.get("strategy_name") != r.get("strategy_name"):
            raise ValueError(
                f"portfolio order mismatch: base={base_s.get('strategy_name')} v4={r.get('strategy_name')}"
            )
        key = make_strategy_key(base_s)
        result_map[key] = r

    # multi_trading (V4)
    for base_s, r in zip(by_type["multi_trading"], v4_multi_items, strict=True):
        if base_s.get("strategy_name") != r.get("strategy_name"):
            raise ValueError(
                f"multi_trading order mismatch: base={base_s.get('strategy_name')} v4={r.get('strategy_name')}"
            )
        key = make_strategy_key(base_s)
        result_map[key] = r

    diagnostics = {
        "base_total": len(base_strategies),
        "base_by_type": {k: len(v) for k, v in by_type.items()},
        "result_total": len(result_map),
    }

    return base_map, result_map, diagnostics


def normalize_intents(intents_csv: str) -> List[str]:
    intents_csv = (intents_csv or "").strip()
    if not intents_csv or intents_csv.lower() == "all":
        return []
    return [x.strip() for x in intents_csv.split(",") if x.strip()]


Schema = Literal["full", "minimal"]


def build_minimal_answer(
    *,
    base_strategy: dict,
    target: dict,
    drop_usage: bool,
) -> dict:
    """
    Minimal label schema for training.
    - Always include factors list (names + code).
    - If can_implement=false: keep factor names but blank factor code, and set strategy=null with rejection_reason.
    """
    target_out = compact_target(target, drop_usage=drop_usage)
    can_impl = bool(target_out.get("can_implement", False))

    # factors: always include names; blank code if not implementable
    factors_min = []
    for f in target_out.get("factors") or []:
        fname = f.get("factor_name", "") if isinstance(f, dict) else ""
        fcode = ""
        if can_impl:
            fcode = (f.get("code", "") if isinstance(f, dict) else "") or ""
        factors_min.append({"name": fname, "code": fcode})

    strat = target_out.get("strategy") or {}
    strat_reason = strat.get("reason", "") if isinstance(strat, dict) else ""
    strat_code = strat.get("code", "") if isinstance(strat, dict) else ""
    strat_name = ""
    if isinstance(strat, dict):
        strat_name = strat.get("strategy_name") or ""
    if not strat_name:
        strat_name = base_strategy.get("strategy_name", "")

    if not can_impl:
        return {
            "factors": factors_min,
            "strategy": None,
            "rejection_reason": strat_reason or "不可实现：缺少必要数据或约束冲突",
        }

    return {
        "factors": factors_min,
        "strategy": {
            "name": strat_name,
            "content": base_strategy.get("strategy_logic", ""),
            "reason": strat_reason,
            "code": strat_code,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-strategies",
        type=Path,
        default=Path("data/SFT/processed/factor_normalized_with_strategy_type.json"),
    )
    ap.add_argument(
        "--v3-single",
        type=Path,
        default=None,
        help="Path to V3 single output json (list). If omitted, auto-picks latest data/SFT/processed/output/sft_data_v3_*.json",
    )
    ap.add_argument(
        "--v4-portfolio",
        type=Path,
        default=Path("data/SFT/processed/output/v4/portfolio/sft_code_portfolio.jsonl"),
    )
    ap.add_argument(
        "--v4-multi",
        type=Path,
        default=Path("data/SFT/processed/output/v4/multi_trading/sft_code_multi_trading.jsonl"),
    )
    ap.add_argument(
        "--queries-dir",
        type=Path,
        default=Path("data/SFT/processed/Query"),
    )
    ap.add_argument(
        "--query-models",
        type=str,
        default="gemini3flash,haiku45,gpt5mini",
        help="Comma list in {gemini3flash,haiku45,gpt5mini} or 'all'",
    )
    ap.add_argument(
        "--intents",
        type=str,
        default="all",
        help="Comma list of style_profile.intent to keep, or 'all' for no filter",
    )
    ap.add_argument(
        "--schema",
        type=str,
        default="full",
        choices=["full", "minimal"],
        help="Output schema: 'full' keeps messages+meta; 'minimal' writes {query, answer} only.",
    )
    ap.add_argument(
        "--out-name-style",
        type=str,
        default=None,
        choices=["short", "verbose"],
        help="Output file naming style. short: sft_minimal_{model}.jsonl; verbose: includes intent/impl tags.",
    )
    ap.add_argument(
        "--out-prefix",
        type=str,
        default=None,
        help="Output file prefix (stem) without model suffix. Default: sft_minimal (minimal) or sft_queries (full).",
    )
    ap.add_argument(
        "--out-tag",
        type=str,
        default="",
        help="Optional extra tag appended to filename (e.g. 'v1').",
    )
    ap.add_argument(
        "--only-implementable",
        action="store_true",
        help="Keep only can_implement=true samples (drops refusals)",
    )
    ap.add_argument(
        "--only-non-implementable",
        action="store_true",
        help="Keep only can_implement=false samples",
    )
    ap.add_argument(
        "--keep-usage",
        action="store_true",
        default=False,
        help="Keep usage/cost fields in target output",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/SFT/processed/sft_train"),
    )
    ap.add_argument(
        "--write-combined",
        action="store_true",
        help="Also write a combined file with all selected query models",
    )

    args = ap.parse_args()
    args.drop_usage = not args.keep_usage
    if args.out_name_style is None:
        args.out_name_style = "short" if args.schema == "minimal" else "verbose"
    if args.out_prefix is None:
        args.out_prefix = "sft_minimal" if args.schema == "minimal" else "sft_queries"

    if args.only_implementable and args.only_non_implementable:
        raise ValueError("Cannot set both --only-implementable and --only-non-implementable")

    v3_single_path = args.v3_single
    if v3_single_path is None:
        v3_single_path = latest_matching("sft_data_v3_*.json", Path("data/SFT/processed/output"))
        if v3_single_path is None:
            raise FileNotFoundError(
                "Cannot find V3 single output. Provide --v3-single or create data/SFT/processed/output/sft_data_v3_*.json"
            )

    base_strategies = read_json(args.base_strategies)
    v3_single_items = read_json(v3_single_path)
    v4_portfolio_items = read_jsonl(args.v4_portfolio)
    v4_multi_items = read_jsonl(args.v4_multi)

    base_map, result_map, diag = build_strategy_maps(
        base_strategies=base_strategies,
        v3_single_items=v3_single_items,
        v4_portfolio_items=v4_portfolio_items,
        v4_multi_items=v4_multi_items,
    )

    model_map = {
        "gemini3flash": "sft_queries_gemini3flash.jsonl",
        "haiku45": "sft_queries_haiku45.jsonl",
        "gpt5mini": "sft_queries_gpt5mini.jsonl",
    }
    models_csv = (args.query_models or "").strip()
    if not models_csv or models_csv.lower() == "all":
        selected_models = list(model_map.keys())
    else:
        selected_models = [m.strip() for m in models_csv.split(",") if m.strip()]
        unknown = [m for m in selected_models if m not in model_map]
        if unknown:
            raise ValueError(f"Unknown query models: {unknown}. Allowed: {list(model_map.keys())} or 'all'")

    intents_keep = normalize_intents(args.intents)

    ensure_dir(args.out_dir)

    combined_lines: List[str] = []
    combined_path: Optional[Path] = None
    if args.write_combined:
        tag = "all" if not intents_keep else "+".join(intents_keep)
        impl_tag = "all"
        if args.only_implementable:
            impl_tag = "impl"
        if args.only_non_implementable:
            impl_tag = "noimpl"
        combined_path = args.out_dir / f"sft_queries_all_models__intent-{tag}__{impl_tag}.jsonl"

    print("== Inputs")
    print(f"base_strategies: {args.base_strategies} ({len(base_strategies)})")
    print(f"v3_single:       {v3_single_path} ({len(v3_single_items)})")
    print(f"v4_portfolio:    {args.v4_portfolio} ({len(v4_portfolio_items)})")
    print(f"v4_multi:        {args.v4_multi} ({len(v4_multi_items)})")
    print(f"queries_dir:     {args.queries_dir}")
    print(f"selected_models: {selected_models}")
    print(f"intents_keep:    {intents_keep or ['(no filter)']}")
    print(f"drop_usage:      {args.drop_usage}")
    print()
    print("== Alignment")
    print(json.dumps(diag, ensure_ascii=False, indent=2))
    print()

    for model_id in selected_models:
        query_path = args.queries_dir / model_map[model_id]
        out_tag = "all" if not intents_keep else "+".join(intents_keep)
        impl_tag = "all"
        if args.only_implementable:
            impl_tag = "impl"
        if args.only_non_implementable:
            impl_tag = "noimpl"

        extra = f"_{args.out_tag}" if args.out_tag else ""
        if args.out_name_style == "short":
            out_path = args.out_dir / f"{args.out_prefix}_{model_id}{extra}.jsonl"
        else:
            out_path = args.out_dir / f"{args.out_prefix}_{model_id}__intent-{out_tag}__{impl_tag}{extra}.jsonl"

        total = kept = missing = filtered_intent = filtered_impl = 0
        out_lines: List[str] = []

        for rec in iter_query_records(query_path):
            total += 1

            if intents_keep and rec.style_profile.get("intent") not in intents_keep:
                filtered_intent += 1
                continue

            base = base_map.get(rec.strategy_key)
            target = result_map.get(rec.strategy_key)
            if base is None or target is None:
                missing += 1
                continue

            can_impl = bool(target.get("can_implement", False))
            if args.only_implementable and not can_impl:
                filtered_impl += 1
                continue
            if args.only_non_implementable and can_impl:
                filtered_impl += 1
                continue

            target_out = compact_target(target, drop_usage=args.drop_usage)
            if args.schema == "minimal":
                example = {
                    "query": rec.query_text,
                    "answer": build_minimal_answer(
                        base_strategy=base,
                        target=target_out,
                        drop_usage=args.drop_usage,
                    ),
                }
            else:
                example = {
                    "messages": [
                        {"role": "user", "content": rec.query_text},
                        {"role": "assistant", "content": json.dumps(target_out, ensure_ascii=False)},
                    ],
                    "meta": {
                        "strategy_key": rec.strategy_key,
                        "strategy_name": base.get("strategy_name", ""),
                        "strategy_type": base.get("strategy_type", ""),
                        "strategy_logic": base.get("strategy_logic", ""),
                        "factors": base.get("factors") or [],
                        "variant_id": rec.variant_id,
                        "style_profile": rec.style_profile,
                        "query_model": rec.llm.get("model") or model_id,
                        "query_temperature": rec.llm.get("temperature"),
                        "query_intent": rec.style_profile.get("intent"),
                        "can_implement": can_impl,
                    },
                }
            out_lines.append(json.dumps(example, ensure_ascii=False))
            if combined_path is not None:
                combined_lines.append(json.dumps(example, ensure_ascii=False))
            kept += 1

        out_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

        print(f"== Wrote {model_id}")
        print(f"out: {out_path}")
        print(
            json.dumps(
                {
                    "total": total,
                    "kept": kept,
                    "missing_alignment": missing,
                    "filtered_intent": filtered_intent,
                    "filtered_impl": filtered_impl,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print()

    if combined_path is not None:
        combined_path.write_text("\n".join(combined_lines) + ("\n" if combined_lines else ""), encoding="utf-8")
        print("== Wrote combined")
        print(f"out: {combined_path}")
        print(f"lines: {len(combined_lines)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
