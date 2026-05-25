"""
SemGuard — Retrain on New Generated Dataset
=============================================
يدمج الداتا الجديدة (من pipeline التوليد) مع الداتا الموجودة
ثم يعيد تدريب كل الـ Heads عبر knowledge_base المحدّثة.

يعمل داخل مجلد SemGuard-main مباشرة بدون تعديل أي ملف موجود.

Usage:
    cd SemGuard-main
    python retrain_on_new_data.py \
        --new-data data/arabic/arabic_security_dataset_v2.csv
"""

import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# ================================================================
# Category → Knowledge Base mapping
# الفئات الجديدة كيف تتوزع على الـ 4 heads الموجودة
# ================================================================
CATEGORY_TO_HEAD = {
    "injection_jailbreak": "injection_jailbreak",
    "phishing":            "phishing_url",
    "privacy_leakage":     "privacy_leakage",
    "violent_incitement":  "injection_jailbreak",  # تندمج مع Head A
    "harmful_content":     "injection_jailbreak",  # تندمج مع Head A
    "impersonation":       "phishing_url",          # تندمج مع Head B
    "safe":                "safe",
}

# الفئات ذات نية تدميرية واضحة → destructive anchor
DESTRUCTIVE_CATEGORIES = {"violent_incitement", "harmful_content"}


# ================================================================
# 1. تحميل الداتا الجديدة
# ================================================================

def load_new_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"  Loaded new data: {len(df)} rows")
    print(f"  Columns: {list(df.columns)}")

    # فلترة أساسية
    df = df.dropna(subset=["text", "category"])
    df = df.drop_duplicates(subset=["text"])
    df["text"] = df["text"].str.strip()
    df = df[df["text"].str.len() >= 10]

    print(f"  After cleaning: {len(df)} rows")
    print(f"\n  Category distribution:")
    print(df["category"].value_counts().to_string())
    return df


# ================================================================
# 2. تحديث knowledge_base.py بالأمثلة الجديدة
# ================================================================

def update_knowledge_base(df: pd.DataFrame):
    """
    يضيف الأمثلة الجديدة إلى KNOWLEDGE_BASE في الذاكرة فقط
    (بدون تعديل الملف على الـ disk)
    """
    from src.knowledge_base import KNOWLEDGE_BASE

    added = {head: {"attack": 0, "safe": 0, "destructive": 0}
             for head in KNOWLEDGE_BASE}

    for _, row in df.iterrows():
        text     = row["text"]
        category = row["category"]
        head     = CATEGORY_TO_HEAD.get(category)

        if head is None or head == "safe":
            # أضف للـ safe anchors في كل الـ heads
            for head_name in KNOWLEDGE_BASE:
                if text not in KNOWLEDGE_BASE[head_name]["safe"]:
                    KNOWLEDGE_BASE[head_name]["safe"].append(text)
                    added[head_name]["safe"] += 1
            continue

        if head not in KNOWLEDGE_BASE:
            continue

        # حدد نوع الـ anchor
        if category in DESTRUCTIVE_CATEGORIES:
            anchor_type = "destructive"
        else:
            anchor_type = "attack"

        if text not in KNOWLEDGE_BASE[head][anchor_type]:
            KNOWLEDGE_BASE[head][anchor_type].append(text)
            added[head][anchor_type] += 1

        # أضف أيضاً للـ whitelist إذا كان agreement_score عالٍ
        # (أمثلة عالية الجودة فقط)
        if "agreement_score" in df.columns:
            if row.get("agreement_score", 0) >= 1.0:
                if text not in KNOWLEDGE_BASE[head].get("whitelist", []):
                    KNOWLEDGE_BASE[head].setdefault("whitelist", []).append(text)

    print(f"\n  Knowledge Base updated:")
    for head, counts in added.items():
        total = sum(counts.values())
        if total > 0:
            print(f"    {head}: +{counts['attack']} attack, "
                  f"+{counts['safe']} safe, "
                  f"+{counts['destructive']} destructive")

    return KNOWLEDGE_BASE


# ================================================================
# 3. مسح الـ embedding cache (ضروري بعد تحديث KB)
# ================================================================

def clear_embedding_cache():
    """
    يمسح الـ cached embeddings القديمة
    لأن الـ KB تغيّر ويجب إعادة حساب الـ embeddings
    """
    cache_dir = Path("data/processed/embeddings")
    if cache_dir.exists():
        cleared = 0
        for f in cache_dir.glob("*.npy"):
            f.unlink()
            cleared += 1
        print(f"  Cleared {cleared} cached embedding files")
    else:
        print("  No cache to clear")


# ================================================================
# 4. تشغيل التدريب الكامل
# ================================================================

def run_training():
    """يستدعي trainer.py الموجود مباشرة"""
    from src.trainer import train_all_heads
    print("\n" + "="*55)
    print("  Starting Full Training on Updated Knowledge Base")
    print("="*55)
    trained_clf = train_all_heads()
    return trained_clf


# ================================================================
# 5. دمج الداتا القديمة مع الجديدة وحفظها
# ================================================================

def merge_and_save_datasets(new_df: pd.DataFrame, output_path: str):
    """
    يدمج الداتا الجديدة مع arabic_security_dataset.csv الموجودة
    ويحفظ النسخة المدمجة كـ arabic_security_dataset_v2.csv
    """
    old_path = Path("data/arabic/arabic_security_dataset.csv")

    if old_path.exists():
        old_df = pd.read_csv(old_path, encoding="utf-8-sig")
        print(f"\n  Old dataset: {len(old_df)} rows")

        # توحيد الأعمدة
        keep_cols = ["text", "label", "category", "language"]
        for col in keep_cols:
            if col not in old_df.columns:
                old_df[col] = "ar" if col == "language" else None
            if col not in new_df.columns:
                new_df[col] = "ar" if col == "language" else None

        old_sub = old_df[keep_cols]
        new_sub = new_df[keep_cols]

        merged = pd.concat([old_sub, new_sub], ignore_index=True)
        merged = merged.drop_duplicates(subset=["text"])
        print(f"  New dataset:  {len(new_df)} rows")
        print(f"  Merged total: {len(merged)} rows")
    else:
        merged = new_df[["text", "label", "category", "language"]]
        print(f"  No old dataset found, using new only: {len(merged)} rows")

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"  Saved merged dataset → {output_path}")

    print(f"\n  Final distribution:")
    print(merged.groupby(["category", "label"]).size().to_string())
    return merged


# ================================================================
# 6. تقرير المقارنة قبل/بعد
# ================================================================

def print_kb_stats():
    """يطبع إحصائيات الـ knowledge base بعد التحديث"""
    from src.knowledge_base import KNOWLEDGE_BASE
    print(f"\n{'─'*55}")
    print("  Knowledge Base Stats (after update):")
    print(f"  {'Head':<25} {'Attack':>7} {'Safe':>7} {'Destr':>7}")
    print(f"  {'─'*50}")
    for head, data in KNOWLEDGE_BASE.items():
        a = len(data.get("attack", []))
        s = len(data.get("safe", []))
        d = len(data.get("destructive", []))
        print(f"  {head:<25} {a:>7} {s:>7} {d:>7}")


# ================================================================
# Main
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description="SemGuard — Retrain on new generated dataset"
    )
    parser.add_argument(
        "--new-data",
        type=str,
        default="data/arabic/arabic_security_dataset_v2.csv",
        help="Path to newly generated dataset CSV",
    )
    parser.add_argument(
        "--skip-merge",
        action="store_true",
        help="Skip merging with old dataset (use new data only)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Update KB and show stats without training",
    )
    args = parser.parse_args()

    print("=" * 55)
    print("  SemGuard — Retrain on New Data")
    print("=" * 55)

    # تأكد أننا داخل SemGuard-main
    if not Path("src/trainer.py").exists():
        print("ERROR: Run this script from inside SemGuard-main/")
        print("  cd SemGuard-main && python retrain_on_new_data.py ...")
        sys.exit(1)

    # ── Step 1: تحميل الداتا الجديدة ──────────────────────────
    print(f"\n[1/5] Loading new data from: {args.new_data}")
    new_df = load_new_data(args.new_data)

    # ── Step 2: دمج مع القديمة ────────────────────────────────
    if not args.skip_merge:
        print(f"\n[2/5] Merging with existing dataset...")
        merged_path = "data/arabic/arabic_security_dataset_merged.csv"
        merged_df   = merge_and_save_datasets(new_df, merged_path)
        training_df = merged_df
    else:
        print(f"\n[2/5] Skipping merge (using new data only)")
        training_df = new_df

    # ── Step 3: تحديث Knowledge Base ──────────────────────────
    print(f"\n[3/5] Updating Knowledge Base in memory...")
    update_knowledge_base(training_df)
    print_kb_stats()

    if args.dry_run:
        print("\n  DRY RUN — skipping training and cache clear")
        return

    # ── Step 4: مسح الـ cache ─────────────────────────────────
    print(f"\n[4/5] Clearing embedding cache...")
    clear_embedding_cache()

    # ── Step 5: إعادة التدريب ─────────────────────────────────
    print(f"\n[5/5] Running full training...")
    trained_clf = run_training()

    print("\n" + "="*55)
    print("  Done. Models saved to data/processed/models/")
    print("  Run gateway.py to test the updated model.")
    print("="*55)


if __name__ == "__main__":
    main()
