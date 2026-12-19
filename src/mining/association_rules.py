"""Sparse invoice baskets, FP-Growth and deterministic rule exports.

Run: python -m src.mining.association_rules
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from scipy.sparse import csr_matrix

from src.data.preprocessing import PROJECT_ROOT, validate_processed_data

RULE_COLUMNS = ["antecedents", "consequents", "antecedent_names", "consequent_names",
                "antecedent_support", "consequent_support", "support", "confidence",
                "lift", "leverage", "conviction", "basket_count"]


def build_baskets(transactions: pd.DataFrame) -> pd.DataFrame:
    """All valid invoices remain in support's denominator, including singletons.

    A repeated item on the same invoice contributes one boolean presence only.
    Input must contain exclusively cleaned, valid purchase transactions.
    """
    required = ["invoice_id", "product_id"]
    if transactions.empty or transactions[required].isna().any().any():
        raise ValueError("Need nonempty transactions with non-null invoice/product IDs")
    pairs = transactions[required].drop_duplicates().sort_values(required)
    invoices = pd.Index(sorted(pairs.invoice_id.unique()), name="invoice_id")
    products = pd.Index(sorted(pairs.product_id.unique()), name="product_id")
    matrix = csr_matrix((np.ones(len(pairs), dtype=bool),
                         (invoices.get_indexer(pairs.invoice_id),
                          products.get_indexer(pairs.product_id))),
                        shape=(len(invoices), len(products)), dtype=bool)
    return pd.DataFrame.sparse.from_spmatrix(matrix, index=invoices, columns=products)


def basket_sizes(baskets: pd.DataFrame) -> np.ndarray:
    """Count distinct products per invoice without reducing sparse booleans in pandas."""
    return baskets.sparse.to_coo().getnnz(axis=1)


def mine_rules(baskets: pd.DataFrame, min_support: float = .01,
               min_confidence: float = .30, min_lift: float = 1., max_len: int = 3):
    if not 0 < min_support <= 1 or not 0 <= min_confidence <= 1:
        raise ValueError("Support must be in (0,1] and confidence in [0,1]")
    if max_len < 2 or min_lift < 0:
        raise ValueError("max_len must be >=2 and min_lift >=0")
    itemsets = fpgrowth(baskets, min_support=min_support, use_colnames=True, max_len=max_len)
    if itemsets.empty or not itemsets.itemsets.map(len).ge(2).any():
        return itemsets, pd.DataFrame(columns=["antecedents", "consequents", "antecedent support",
                                              "consequent support", "support", "confidence",
                                              "lift", "leverage", "conviction"])
    rules = association_rules(itemsets, num_itemsets=len(baskets),
                              metric="confidence", min_threshold=min_confidence)
    rules = rules.loc[rules.lift.gt(min_lift)].copy()
    return itemsets, rules


def serialize_items(items) -> str:
    """JSON arrays avoid ambiguous delimiters and unordered frozenset exports."""
    return json.dumps(sorted(str(item) for item in items), ensure_ascii=False)


def run_association_rules(root: Path = PROJECT_ROOT, min_support: float = .01,
                          min_confidence: float = .30, min_lift: float = 1.,
                          max_len: int = 3) -> dict:
    root = Path(root)
    transactions = pd.read_parquet(root / "data/processed/transactions.parquet")
    validate_processed_data(transactions)
    baskets = build_baskets(transactions)
    itemsets, rules = mine_rules(baskets, min_support, min_confidence, min_lift, max_len)
    # Descriptions are display metadata only; choose a deterministic modal name.
    names = (transactions.dropna(subset=["product_name"])
             .groupby(["product_id", "product_name"]).size().rename("rows").reset_index()
             .sort_values(["product_id", "rows", "product_name"], ascending=[True, False, True])
             .drop_duplicates("product_id").set_index("product_id").product_name.to_dict())
    exported = rules.rename(columns={"antecedent support": "antecedent_support",
                                     "consequent support": "consequent_support"}).copy()
    for side in ("antecedents", "consequents"):
        exported[side[:-1] + "_names"] = exported[side].map(
            lambda items: json.dumps([names.get(item, str(item)) for item in sorted(items)], ensure_ascii=False)
        )
        exported[side] = exported[side].map(serialize_items)
    exported["basket_count"] = np.rint(exported.support.astype(float) * len(baskets)).astype(int)
    exported = exported.reindex(columns=RULE_COLUMNS).sort_values(
        ["lift", "confidence", "support", "antecedents", "consequents"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)
    itemsets = itemsets.copy()
    itemsets["length"] = itemsets.itemsets.map(len)
    itemsets["itemsets"] = itemsets.itemsets.map(serialize_items)
    itemsets = itemsets.sort_values(["support", "itemsets"], ascending=[False, True])
    output, figures = root / "outputs", root / "reports/figures"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    exported.to_csv(output / "association_rules.csv", index=False)
    itemsets.to_csv(output / "frequent_itemsets.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(exported):
        dots = ax.scatter(exported.support, exported.confidence, c=exported.lift,
                          cmap="viridis", s=24, alpha=.65)
        fig.colorbar(dots, ax=ax, label="Lift")
    else:
        ax.text(.5, .5, "No rules at the configured thresholds", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Support (all purchase invoices)", ylabel="Confidence", title="FP-Growth association rules")
    fig.tight_layout()
    fig.savefig(figures / "dm_05_association_rules.png", dpi=150)
    plt.close(fig)
    sizes = basket_sizes(baskets)
    summary = {
        "scope": "descriptive full-period purchase baskets; not a held-out recommender evaluation",
        "start": str(transactions.invoice_date.min()), "end": str(transactions.invoice_date.max()),
        "transaction_rows": len(transactions), "baskets": len(baskets), "products": len(baskets.columns),
        "unique_invoice_product_pairs": int(sizes.sum()),
        "singleton_baskets": int((sizes == 1).sum()),
        "density": float(baskets.sparse.density),
        "min_support": min_support, "min_confidence": min_confidence,
        "lift_strictly_greater_than": min_lift, "max_len": max_len,
        "frequent_itemsets": len(itemsets), "rules": len(exported),
    }
    (root / "reports/association_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--min-support", type=float, default=.01)
    parser.add_argument("--min-confidence", type=float, default=.30)
    parser.add_argument("--min-lift", type=float, default=1.)
    parser.add_argument("--max-len", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run_association_rules(args.root, args.min_support,
                                          args.min_confidence, args.min_lift, args.max_len), indent=2))


if __name__ == "__main__":
    main()
