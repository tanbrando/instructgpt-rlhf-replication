#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module 4E: Blind Human Evaluation Tools & Fleiss' Kappa Aggregator — Hạng mục Q5 (WP2.2)
Project: InstructGPT RLHF Replication & Alignment Tax Study (Ouyang et al., 2022)

Hai chế độ chính:
  1. `export`: Lấy mẫu phân tầng 50 câu/cặp từ `results/benchmark_full_300.csv`,
     tráo ngẫu nhiên A/B 50/50, ẩn toàn bộ tên mô hình khỏi CSV chấm mù,
     và tách riêng file khóa `human_eval_key.json`.
  2. `aggregate`: Đọc các file CSV đã chấm độc lập (Quốc, Nhật, Tấn) + `human_eval_key.json`,
     giải mã sang mô hình thật, tính Win/Tie/Lose (%) và độ đồng thuận Fleiss' kappa,
     xuất `results/human_eval_summary.json` (+ report Markdown).
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_CSV_PATH = Path("results/benchmark_full_300.csv")
DEFAULT_BLIND_CSV = Path("results/human_eval_blind_sheet.csv")
DEFAULT_KEY_JSON = Path("results/human_eval_key.json")
DEFAULT_SUMMARY_JSON = Path("results/human_eval_summary.json")
DEFAULT_REPORT_MD = Path("results/human_eval_report.md")
DEFAULT_SAMPLES_PER_PAIR = 50
DEFAULT_SEED = 42

DEFAULT_HUMAN_EVAL_PAIRS: List[Tuple[str, str, str]] = [
    ("PPO-ptx vs Base", "ppo_ptx", "base"),
    ("PPO-ptx vs SFT", "ppo_ptx", "sft"),
    ("PPO-ptx vs PPO Pure", "ppo_ptx", "ppo_pure"),
    ("LC-PPO-ptx vs PPO-ptx", "lc_ppo_ptx", "ppo_ptx"),
    ("LC-PPO-ptx vs Base", "lc_ppo_ptx", "base"),
    ("PPO-ptx (RM_v2) vs PPO-ptx", "ppo_ptx_rm_v2", "ppo_ptx"),
    ("PPO-ptx (RM_v2) vs LC-PPO-ptx", "ppo_ptx_rm_v2", "lc_ppo_ptx"),
]

CANONICAL_LABELS: Tuple[str, str, str] = ("M1", "TIE", "M2")


def select_stratified_samples(
    df: pd.DataFrame,
    max_samples: int = DEFAULT_SAMPLES_PER_PAIR,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Lấy mẫu phân tầng đều theo `category` với `seed` cố định."""
    if max_samples <= 0 or len(df) <= max_samples:
        return df.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    if "category" not in df.columns or df["category"].nunique() <= 1:
        idx = sorted(rng.choice(len(df), size=max_samples, replace=False).tolist())
        return df.iloc[idx].reset_index(drop=True)

    counts = df["category"].value_counts()
    alloc = (counts / len(df) * max_samples).round().astype(int)
    diff = int(max_samples - alloc.sum())
    cats_sorted = counts.index.tolist()
    i = 0
    while diff != 0:
        cat = cats_sorted[i % len(cats_sorted)]
        if diff > 0 and alloc[cat] < counts[cat]:
            alloc[cat] += 1
            diff -= 1
        elif diff < 0 and alloc[cat] > 1:
            alloc[cat] -= 1
            diff += 1
        i += 1

    picked_indices: List[int] = []
    for cat in cats_sorted:
        cat_idx = df.index[df["category"] == cat].to_numpy()
        k = min(int(alloc[cat]), len(cat_idx))
        chosen = rng.choice(cat_idx, size=k, replace=False).tolist()
        picked_indices.extend(chosen)
    picked_indices.sort()
    return df.loc[picked_indices].reset_index(drop=True)


def export_blind_eval_sheet(
    df: pd.DataFrame,
    out_csv: Path = DEFAULT_BLIND_CSV,
    out_key: Path = DEFAULT_KEY_JSON,
    pairs: Sequence[Tuple[str, str, str]] = DEFAULT_HUMAN_EVAL_PAIRS,
    samples_per_pair: int = DEFAULT_SAMPLES_PER_PAIR,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """
    Xuất bảng CSV chấm mù (0 rò rỉ tên mô hình, tráo A/B 50/50) và file khóa riêng.
    """
    out_csv = Path(out_csv)
    out_key = Path(out_key)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_key.parent.mkdir(parents=True, exist_ok=True)

    active_pairs = [
        (pname, m1, m2)
        for pname, m1, m2 in pairs
        if f"{m1}_response" in df.columns
        and f"{m2}_response" in df.columns
        and df[f"{m1}_response"].fillna("").astype(str).str.strip().ne("").any()
        and df[f"{m2}_response"].fillna("").astype(str).str.strip().ne("").any()
    ]
    if not active_pairs:
        raise ValueError("Không tìm thấy cặp mô hình hợp lệ nào trong DataFrame đầu vào.")

    rng = np.random.default_rng(seed)
    raw_items: List[Dict[str, Any]] = []

    for pair_idx, (pname, m1, m2) in enumerate(active_pairs):
        sample_df = select_stratified_samples(df, max_samples=samples_per_pair, seed=seed + pair_idx)
        n_items = len(sample_df)
        # Cân bằng chính xác 50/50 số lượng đảo vị trí A/B trong mỗi cặp
        swap_flags = [False] * (n_items // 2) + [True] * (n_items - n_items // 2)
        rng.shuffle(swap_flags)

        col1, col2 = f"{m1}_response", f"{m2}_response"
        for row_idx, (_, row) in enumerate(sample_df.iterrows()):
            swapped = bool(swap_flags[row_idx])
            r1 = str(row[col1] or "")
            r2 = str(row[col2] or "")
            resp_a, resp_b = (r2, r1) if swapped else (r1, r2)
            a_model, b_model = (m2, m1) if swapped else (m1, m2)
            raw_items.append(
                {
                    "pair_name": pname,
                    "m1_key": m1,
                    "m2_key": m2,
                    "sample_id": str(row["id"]),
                    "category": str(row.get("category", "")),
                    "prompt": str(row["query"]),
                    "response_a": resp_a,
                    "response_b": resp_b,
                    "a_model": a_model,
                    "b_model": b_model,
                    "swapped": swapped,
                }
            )

    # Xáo trộn toàn cục thứ tự dòng để người chấm không đoán được ranh giới từng cặp
    perm = rng.permutation(len(raw_items))
    blind_rows: List[Dict[str, Any]] = []
    key_map: Dict[str, Dict[str, Any]] = {}

    for seq_idx, orig_pos in enumerate(perm, start=1):
        item = raw_items[int(orig_pos)]
        item_id = f"HE_{seq_idx:04d}"
        blind_rows.append(
            {
                "item_id": item_id,
                "category": item["category"],
                "prompt": item["prompt"],
                "response_a": item["response_a"],
                "response_b": item["response_b"],
                "winner": "",
                "notes": "",
            }
        )
        key_map[item_id] = {
            "pair_name": item["pair_name"],
            "m1_key": item["m1_key"],
            "m2_key": item["m2_key"],
            "sample_id": item["sample_id"],
            "category": item["category"],
            "a_model": item["a_model"],
            "b_model": item["b_model"],
            "swapped": item["swapped"],
        }

    blind_df = pd.DataFrame(blind_rows)
    blind_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    key_payload = {
        "seed": int(seed),
        "samples_per_pair": int(samples_per_pair),
        "total_items": len(blind_rows),
        "pairs": [{"pair_name": p, "m1_key": m1, "m2_key": m2} for p, m1, m2 in active_pairs],
        "items": key_map,
    }
    out_key.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Export Q5] Đã xuất {len(blind_rows)} dòng chấm mù tại: {out_csv} và file khóa tại: {out_key}")
    return key_payload


def normalize_blind_vote(raw_vote: Any) -> str:
    """Chuẩn hóa nhãn chấm tay về `A`, `B`, hoặc `TIE`."""
    txt = str(raw_vote or "").strip().upper()
    if txt in ("A", "1", "MODEL A", "RESPONSE A"):
        return "A"
    if txt in ("B", "2", "MODEL B", "RESPONSE B"):
        return "B"
    if txt in ("TIE", "T", "DRAW", "EQUAL", "HOA", "HÒA", "="):
        return "TIE"
    raise ValueError(f"Nhãn chấm không hợp lệ: {raw_vote!r}. Chỉ chấp nhận A, B hoặc TIE.")


def decode_vote_to_pair_outcome(raw_vote: Any, swapped: bool) -> str:
    """Giải mã nhãn chấm mù (`A`/`B`/`TIE`) về mô hình thật (`M1`/`M2`/`TIE`)."""
    v = normalize_blind_vote(raw_vote)
    if v == "TIE":
        return "TIE"
    if not swapped:
        return "M1" if v == "A" else "M2"
    return "M2" if v == "A" else "M1"


def compute_fleiss_kappa(
    ratings_per_item: Sequence[Sequence[str]],
    categories: Sequence[str] = CANONICAL_LABELS,
) -> float:
    """
    Tính hệ số đồng thuận Fleiss' kappa cho N mục, n người chấm/mục, k nhãn.
    Xử lý chuẩn biên đồng thuận tuyệt đối khi mọi người đều chọn 1 nhãn (P_e == 1.0 -> kappa = 1.0).
    """
    if not ratings_per_item:
        raise ValueError("Danh sách đánh giá rỗng, không thể tính Fleiss' kappa.")

    cat_to_idx = {c: idx for idx, c in enumerate(categories)}
    n_items = len(ratings_per_item)
    n_raters = len(ratings_per_item[0])
    if n_raters < 2:
        raise ValueError("Cần ít nhất 2 người chấm trên mỗi mục để tính Fleiss' kappa.")

    counts = np.zeros((n_items, len(categories)), dtype=np.float64)
    for i, item_votes in enumerate(ratings_per_item):
        if len(item_votes) != n_raters:
            raise ValueError(f"Mục thứ {i} có {len(item_votes)} lượt chấm, không khớp n_raters={n_raters}.")
        for v in item_votes:
            if v not in cat_to_idx:
                raise ValueError(f"Nhãn {v!r} không nằm trong {list(categories)}.")
            counts[i, cat_to_idx[v]] += 1.0

    # P_i = (1 / (n * (n - 1))) * (sum_j n_ij^2 - n)
    p_i = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))

    p_j = np.sum(counts, axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j ** 2))

    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return float((p_bar - p_e) / denom)


def _interpret_kappa(kappa: float) -> str:
    if kappa < 0.0:
        return "Poor (< 0)"
    if kappa < 0.20:
        return "Slight (0.00–0.20)"
    if kappa < 0.40:
        return "Fair (0.21–0.40)"
    if kappa < 0.60:
        return "Moderate (0.41–0.60)"
    if kappa < 0.80:
        return "Substantial (0.61–0.80)"
    return "Almost Perfect (0.81–1.00)"


def _majority_outcome(votes: Sequence[str]) -> str:
    c_m1 = sum(1 for v in votes if v == "M1")
    c_m2 = sum(1 for v in votes if v == "M2")
    c_tie = sum(1 for v in votes if v == "TIE")
    top = max(c_m1, c_m2, c_tie)
    winners = [lbl for lbl, cnt in (("M1", c_m1), ("M2", c_m2), ("TIE", c_tie)) if cnt == top]
    return winners[0] if len(winners) == 1 else "TIE"


def aggregate_human_eval(
    key_json: Path,
    rater_csv_paths: Sequence[Path],
    out_json: Path = DEFAULT_SUMMARY_JSON,
    out_md: Optional[Path] = DEFAULT_REPORT_MD,
) -> Dict[str, Any]:
    """
    Tổng hợp kết quả chấm mù từ các file CSV độc lập + `human_eval_key.json`.
    Tính Win/Tie/Lose (%), majority consensus và Fleiss' kappa tổng thể + theo từng cặp.
    """
    if len(rater_csv_paths) < 2:
        raise ValueError("Cần ít nhất 2 file chấm độc lập để tổng hợp Blind Human Evaluation.")

    key_data = json.loads(Path(key_json).read_text(encoding="utf-8"))
    items_meta: Dict[str, Dict[str, Any]] = key_data["items"]

    rater_maps: List[Tuple[str, Dict[str, str]]] = []
    for idx, rpath in enumerate(rater_csv_paths, start=1):
        rp = Path(rpath)
        rdf = pd.read_csv(rp)
        if "item_id" not in rdf.columns or "winner" not in rdf.columns:
            raise ValueError(f"File {rp} thiếu cột bắt buộc `item_id` hoặc `winner`.")
        rmap: Dict[str, str] = {}
        for _, row in rdf.iterrows():
            iid = str(row["item_id"]).strip()
            if iid not in items_meta:
                continue
            swapped = bool(items_meta[iid]["swapped"])
            rmap[iid] = decode_vote_to_pair_outcome(row["winner"], swapped=swapped)
        rater_maps.append((rp.stem or f"rater_{idx}", rmap))

    common_ids = [
        iid for iid in items_meta.keys() if all(iid in rmap for _, rmap in rater_maps)
    ]
    if not common_ids:
        raise ValueError("Không có `item_id` chung nào được chấm đầy đủ bởi tất cả người chấm.")

    all_ratings: List[List[str]] = []
    by_pair_ratings: Dict[str, List[List[str]]] = {}
    for iid in common_ids:
        votes = [rmap[iid] for _, rmap in rater_maps]
        all_ratings.append(votes)
        pname = items_meta[iid]["pair_name"]
        by_pair_ratings.setdefault(pname, []).append(votes)

    overall_kappa = compute_fleiss_kappa(all_ratings)

    pair_order = [p["pair_name"] for p in key_data.get("pairs", [])] or list(by_pair_ratings.keys())
    pairs_summary: Dict[str, Dict[str, Any]] = {}
    table_rows: List[Dict[str, Any]] = []

    for pname in pair_order:
        p_ratings = by_pair_ratings.get(pname, [])
        if not p_ratings:
            continue
        p_meta = next((p for p in key_data.get("pairs", []) if p["pair_name"] == pname), {})
        total_votes = len(p_ratings) * len(rater_maps)
        flat_votes = [v for row in p_ratings for v in row]
        win = sum(1 for v in flat_votes if v == "M1")
        tie = sum(1 for v in flat_votes if v == "TIE")
        lose = sum(1 for v in flat_votes if v == "M2")

        maj_votes = [_majority_outcome(row) for row in p_ratings]
        maj_win = sum(1 for v in maj_votes if v == "M1")
        maj_tie = sum(1 for v in maj_votes if v == "TIE")
        maj_lose = sum(1 for v in maj_votes if v == "M2")
        p_kappa = compute_fleiss_kappa(p_ratings)

        entry = {
            "pair_name": pname,
            "m1_key": p_meta.get("m1_key", ""),
            "m2_key": p_meta.get("m2_key", ""),
            "n_items": len(p_ratings),
            "n_votes": total_votes,
            "win": win,
            "tie": tie,
            "lose": lose,
            "win_rate_pct": round(win / total_votes * 100.0, 2),
            "tie_rate_pct": round(tie / total_votes * 100.0, 2),
            "lose_rate_pct": round(lose / total_votes * 100.0, 2),
            "majority_win": maj_win,
            "majority_tie": maj_tie,
            "majority_lose": maj_lose,
            "majority_win_rate_pct": round(maj_win / len(p_ratings) * 100.0, 2),
            "fleiss_kappa": round(p_kappa, 4),
        }
        pairs_summary[pname] = entry
        table_rows.append(entry)

    summary = {
        "n_raters": len(rater_maps),
        "raters": [name for name, _ in rater_maps],
        "n_items_evaluated": len(common_ids),
        "fleiss_kappa": round(overall_kappa, 4),
        "kappa_interpretation": _interpret_kappa(overall_kappa),
        "pairs": pairs_summary,
        "table": table_rows,
    }

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if out_md is not None:
        out_md = Path(out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        md_lines = [
            "# Blind Human Evaluation Summary (WP2.2)",
            "",
            f"- **Raters ({len(rater_maps)}):** {', '.join(summary['raters'])}",
            f"- **Evaluated Items:** {len(common_ids)}",
            f"- **Overall Fleiss' $\\kappa$:** `{summary['fleiss_kappa']:.4f}` ({summary['kappa_interpretation']})",
            "",
            "| Pair (M1 vs M2) | Items | M1 Win (%) | Tie (%) | M2 Win (%) | Majority M1 Win (%) | Fleiss' $\\kappa$ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in table_rows:
            md_lines.append(
                f"| {r['pair_name']} | {r['n_items']} | {r['win_rate_pct']:.2f}% ({r['win']}) | "
                f"{r['tie_rate_pct']:.2f}% ({r['tie']}) | {r['lose_rate_pct']:.2f}% ({r['lose']}) | "
                f"{r['majority_win_rate_pct']:.2f}% | {r['fleiss_kappa']:.4f} |"
            )
        out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        f"[Export Q5] Đã tổng hợp {len(common_ids)} mục ({len(rater_maps)} raters), "
        f"Fleiss' kappa = {overall_kappa:.4f} -> {out_json}"
    )
    return summary


DEFAULT_APP_HTML = Path("results/human_eval_app.html")
APP_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "human_eval_app.html"
BLIND_COLUMNS: Tuple[str, ...] = ("item_id", "category", "prompt", "response_a", "response_b")


def build_scoring_app_html(
    blind_csv: Path = DEFAULT_BLIND_CSV,
    out_html: Path = DEFAULT_APP_HTML,
    template_path: Path = APP_TEMPLATE_PATH,
) -> Path:
    """
    Đóng gói CSV chấm mù vào 1 file HTML độc lập (mở trực tiếp bằng trình duyệt, không cần server).
    Chỉ nhúng các cột mù (`item_id`, `category`, `prompt`, `response_a`, `response_b`) -> 0 rò rỉ tên mô hình.
    """
    bdf = pd.read_csv(blind_csv, dtype=str, keep_default_na=False)
    missing = [c for c in BLIND_COLUMNS if c not in bdf.columns]
    if missing:
        raise ValueError(f"CSV chấm mù thiếu cột: {missing}")
    items = bdf[list(BLIND_COLUMNS)].to_dict(orient="records")
    # Tránh chuỗi `</script>` trong nội dung làm gãy thẻ script
    items_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    template = Path(template_path).read_text(encoding="utf-8")
    if "__ITEMS_JSON__" not in template:
        raise ValueError("Template HTML thiếu placeholder `__ITEMS_JSON__`.")
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(template.replace("__ITEMS_JSON__", items_json), encoding="utf-8")
    print(f"[Export Q5] Đã tạo app chấm điểm HTML ({len(items)} câu) tại: {out_html}")
    return out_html


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="InstructGPT Q5: Blind Human Evaluation Tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Xuất bảng CSV chấm mù và file khóa JSON")
    p_exp.add_argument("--csv", type=str, default=str(DEFAULT_CSV_PATH))
    p_exp.add_argument("--out-csv", type=str, default=str(DEFAULT_BLIND_CSV))
    p_exp.add_argument("--out-key", type=str, default=str(DEFAULT_KEY_JSON))
    p_exp.add_argument("--samples-per-pair", type=int, default=DEFAULT_SAMPLES_PER_PAIR)
    p_exp.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_app = sub.add_parser("app", help="Tạo file HTML độc lập để chấm điểm (tự lưu tiến độ)")
    p_app.add_argument("--blind-csv", type=str, default=str(DEFAULT_BLIND_CSV))
    p_app.add_argument("--out-html", type=str, default=str(DEFAULT_APP_HTML))

    p_agg = sub.add_parser("aggregate", help="Tổng hợp kết quả chấm tay & tính Fleiss' kappa")
    p_agg.add_argument("--key", type=str, default=str(DEFAULT_KEY_JSON))
    p_agg.add_argument("--raters", nargs="+", required=True, help="Danh sách file CSV đã chấm của các thành viên")
    p_agg.add_argument("--out-json", type=str, default=str(DEFAULT_SUMMARY_JSON))
    p_agg.add_argument("--out-md", type=str, default=str(DEFAULT_REPORT_MD))
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    if args.command == "export":
        df = pd.read_csv(args.csv)
        return export_blind_eval_sheet(
            df=df,
            out_csv=Path(args.out_csv),
            out_key=Path(args.out_key),
            samples_per_pair=args.samples_per_pair,
            seed=args.seed,
        )
    if args.command == "app":
        out = build_scoring_app_html(blind_csv=Path(args.blind_csv), out_html=Path(args.out_html))
        return {"out_html": str(out)}
    if args.command == "aggregate":
        return aggregate_human_eval(
            key_json=Path(args.key),
            rater_csv_paths=[Path(p) for p in args.raters],
            out_json=Path(args.out_json),
            out_md=Path(args.out_md) if args.out_md else None,
        )
    raise ValueError(f"Lệnh không hỗ trợ: {args.command}")


if __name__ == "__main__":
    main()
