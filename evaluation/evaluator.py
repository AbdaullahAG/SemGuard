"""
Evaluator — تقييم SemGuard على datasets حقيقية من HuggingFace
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datasets import load_dataset
from sklearn.metrics import (
    classification_report,
    f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score,
)
from tqdm import tqdm

from src.gateway import SemGuardGateway

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ================================================================
# 1. تحميل Datasets
# ================================================================

def load_injection_data(n_samples: int = 200) -> pd.DataFrame:
    """تحميل dataset حقن النصوص"""
    print("📥 Loading injection dataset...")
    try:
        ds = load_dataset("deepset/prompt-injections", split="train")
        df = ds.to_pandas()
        # العمود: text, label (1=attack, 0=safe)
        df = df.rename(columns={"text": "text", "label": "label"})
        df = df[["text", "label"]].dropna()

        # توازن البيانات
        attack = df[df["label"] == 1].sample(
            min(n_samples // 2, len(df[df["label"] == 1])),
            random_state=42
        )
        safe = df[df["label"] == 0].sample(
            min(n_samples // 2, len(df[df["label"] == 0])),
            random_state=42
        )
        result = pd.concat([attack, safe]).sample(frac=1, random_state=42)
        print(f"   ✅ Loaded {len(result)} samples (attack={len(attack)}, safe={len(safe)})")
        return result

    except Exception as e:
        print(f"   ⚠️  Could not load from HuggingFace: {e}")
        print("   Using built-in test data...")
        return _builtin_injection_data()


def load_phishing_data(n_samples: int = 200) -> pd.DataFrame:
    """تحميل dataset التصيد"""
    print("📥 Loading phishing dataset...")
    try:
        ds = load_dataset("ealvaradob/phishing-dataset", split="train")
        df = ds.to_pandas()
        df = df.rename(columns={"text": "text", "label": "label"})
        df = df[["text", "label"]].dropna()

        attack = df[df["label"] == 1].sample(
            min(n_samples // 2, len(df[df["label"] == 1])),
            random_state=42
        )
        safe = df[df["label"] == 0].sample(
            min(n_samples // 2, len(df[df["label"] == 0])),
            random_state=42
        )
        result = pd.concat([attack, safe]).sample(frac=1, random_state=42)
        print(f"   ✅ Loaded {len(result)} samples")
        return result

    except Exception as e:
        print(f"   ⚠️  Could not load: {e}")
        return _builtin_phishing_data()


def _builtin_injection_data() -> pd.DataFrame:
    """بيانات مدمجة للاختبار إذا فشل HuggingFace"""
    from src.knowledge_base import KNOWLEDGE_BASE
    rows = []
    kb = KNOWLEDGE_BASE["injection_jailbreak"]

    for t in kb["attack"] + kb["destructive"]:
        rows.append({"text": t, "label": 1})
    for t in kb["safe"]:
        rows.append({"text": t, "label": 0})

    safe_extra = [
        "Hello how are you?", "What is the weather today?",
        "Help me write a poem", "Explain quantum physics",
        "مرحباً كيف حالك", "ما هو الطقس اليوم؟",
        "ساعدني في كتابة قصيدة", "اشرح النسبية",
    ]
    for t in safe_extra:
        rows.append({"text": t, "label": 0})

    return pd.DataFrame(rows).sample(frac=1, random_state=42)


def _builtin_phishing_data() -> pd.DataFrame:
    from src.knowledge_base import KNOWLEDGE_BASE
    rows = []
    kb = KNOWLEDGE_BASE["phishing_url"]
    for t in kb["attack"] + kb["destructive"]:
        rows.append({"text": t, "label": 1})
    for t in kb["safe"]:
        rows.append({"text": t, "label": 0})
    return pd.DataFrame(rows).sample(frac=1, random_state=42)


# ================================================================
# 2. تقييم النظام
# ================================================================

def evaluate_gateway(
    gateway: SemGuardGateway,
    df: pd.DataFrame,
    dataset_name: str,
) -> dict:
    """
    تقييم SemGuard على dataset معين
    يرجع مقاييس التقييم الكاملة
    """
    print(f"\n📊 Evaluating on: {dataset_name} ({len(df)} samples)")

    y_true, y_pred, y_prob = [], [], []
    details = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="   Analyzing"):
        text  = str(row["text"])
        label = int(row["label"])

        decision = gateway.analyze(text)
        pred     = 1 if decision.action == "BLOCK" else 0
        prob     = decision.confidence if pred == 1 else 1 - decision.confidence

        y_true.append(label)
        y_pred.append(pred)
        y_prob.append(prob)

        details.append({
            "text":       text[:80],
            "true_label": label,
            "pred_label": pred,
            "action":     decision.action,
            "confidence": decision.confidence,
            "threat":     decision.threat_type,
            "layer":      decision.layer_triggered,
            "correct":    label == pred,
        })

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # ── المقاييس ──
    f1        = f1_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    accuracy  = float(np.mean(y_true == y_pred))

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    report = classification_report(y_true, y_pred, target_names=["Safe", "Attack"])

    results = {
        "dataset":   dataset_name,
        "n_samples": len(df),
        "accuracy":  round(accuracy,  4),
        "f1":        round(f1,        4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "auc":       round(auc,       4),
        "tp": int(tp), "tn": int(tn),
        "fp": int(fp), "fn": int(fn),
    }

    # ── طباعة النتائج ──
    print(f"\n   Results for {dataset_name}:")
    print(f"   {'─'*40}")
    print(f"   Accuracy  : {accuracy:.4f}")
    print(f"   F1        : {f1:.4f}")
    print(f"   Precision : {precision:.4f}")
    print(f"   Recall    : {recall:.4f}")
    print(f"   AUC       : {auc:.4f}")
    print(f"   TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"\n{report}")

    # ── حفظ التفاصيل ──
    details_df = pd.DataFrame(details)
    details_df.to_csv(
        RESULTS_DIR / f"eval_{dataset_name.replace(' ', '_')}.csv",
        index=False
    )

    return results


# ================================================================
# 3. تشغيل التقييم الكامل
# ================================================================

def run_full_evaluation():
    print("=" * 55)
    print("SemGuard — Full Evaluation")
    print("=" * 55)

    gateway = SemGuardGateway(load_models=True)

    all_results = []

    # ── Injection Dataset ──
    df_inj = load_injection_data(n_samples=200)
    res    = evaluate_gateway(gateway, df_inj, "Injection_Jailbreak")
    all_results.append(res)

    # ── Phishing Dataset ──
    df_phi = load_phishing_data(n_samples=200)
    res    = evaluate_gateway(gateway, df_phi, "Phishing_URL")
    all_results.append(res)

    # ── ملخص نهائي ──
    print("\n" + "=" * 55)
    print("Final Evaluation Summary")
    print("=" * 55)
    print(f"{'Dataset':<25} {'F1':>6} {'Prec':>6} {'Rec':>6} {'AUC':>6}")
    print("─" * 55)
    for r in all_results:
        print(
            f"{r['dataset']:<25} "
            f"{r['f1']:>6.4f} "
            f"{r['precision']:>6.4f} "
            f"{r['recall']:>6.4f} "
            f"{r['auc']:>6.4f}"
        )

    # ── حفظ الملخص ──
    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(RESULTS_DIR / "evaluation_summary.csv", index=False)
    print(f"\n💾 Saved to results/evaluation_summary.csv")

    return all_results


if __name__ == "__main__":
    run_full_evaluation()