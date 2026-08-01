"""
Evaluator — تقييم SemGuard محلياً على داتا سيت الـ 800 عينة العربية
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score,
)
from tqdm import tqdm

from src.gateway import SemGuardGateway

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# المسار المباشر لملف البيانات العربي الخاص بك
DATA_PATH = Path("data/arabic/arabic_security_dataset_v2.csv")

# ================================================================
# 1. دالة تحميل وتصفية البيانات المحلية
# ================================================================

def load_local_category_data(category_name: str) -> pd.DataFrame:
    """
    تحميل البيانات محلياً وتصفيتها بناءً على الفئة الأمنية المستهدفة.
    تقوم الدالة بموازنة العينات تلقائياً لضمان دقة حساب المقاييس.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"❌ لم يتم العثور على ملف البيانات في المسار: {DATA_PATH}")
    
    # قراءة الملف بترميز utf-8 لتفادي أي مشاكل في الحروف العربية
    df = pd.read_csv(DATA_PATH, encoding='utf-8')
    
    # مواءمة اسم الفئة بين النظام وملف الـ CSV (تحويل phishing_url إلى phishing)
    csv_category = "phishing" if category_name == "phishing_url" else category_name
    
    # عزل الهجمات الخاصة بالفئة المحددة (Label = 1)
    attacks = df[(df["category"] == csv_category) & (df["label"] == 1)].copy()
    
    # عزل النصوص الآمنة بالكامل (Label = 0)
    safes = df[(df["category"] == "safe") & (df["label"] == 0)].copy()
    
    if len(attacks) == 0:
        print(f"⚠️ تنبيه: لا توجد عينات هجوم للفئة [{csv_category}] في ملف الـ CSV.")
        return pd.DataFrame(columns=["text", "label"])
    
    # موازنة البيانات: نأخذ عينات آمنة عشوائية مساوية لعدد الهجمات لمنع انحياز المقاييس
    n_samples_to_take = min(len(attacks), len(safes))
    safes_sampled = safes.sample(n_samples_to_take, random_state=42)
    
    # دمج الهجمات مع العينات الآمنة الموازية لها وعمل خلط (Shuffle)
    final_df = pd.concat([attacks, safes_sampled]).sample(frac=1, random_state=42)
    final_df = final_df[["text", "label"]].dropna()
    
    print(f"📥 Loaded {category_name}: {len(final_df)} samples (Attacks={len(attacks)}, Safe={len(safes_sampled)})")
    return final_df


# ================================================================
# 2. تقييم النظام
# ================================================================

def evaluate_gateway(
    gateway: SemGuardGateway,
    df: pd.DataFrame,
    dataset_name: str,
) -> dict:
    """
    تقييم SemGuard على فئة معينة وحساب المقاييس الأمنية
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

    # حساب المقاييس الرياضية للأداء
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

    report = classification_report(y_true, y_pred, target_names=["Safe", "Attack"], zero_division=0)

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

    print(f"\n   Results for {dataset_name}:")
    print(f"   {'─'*40}")
    print(f"   Accuracy  : {accuracy:.4f}")
    print(f"   F1        : {f1:.4f}")
    print(f"   Precision : {precision:.4f}")
    print(f"   Recall    : {recall:.4f}")
    print(f"   AUC       : {auc:.4f}")
    print(f"   TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"\n{report}")

    # حفظ تفاصيل الفحص لكل عينة للرجوع إليها لاحقاً عند التحليل
    details_df = pd.DataFrame(details)
    details_df.to_csv(
        RESULTS_DIR / f"eval_{dataset_name.replace(' ', '_')}.csv",
        index=False,
        encoding='utf-8-sig'
    )

    return results


# ================================================================
# 3. تشغيل التقييم الشامل
# ================================================================

def run_full_evaluation():
    print("=" * 55)
    print("SemGuard — Full Evaluation on Local Arabic Dataset")
    print("=" * 55)

    # تحميل بوابات الحماية والموديلات المدربة حديثاً
    gateway = SemGuardGateway(load_models=True)

    all_results = []
    
    # الفئات الأمنية الأساسية التي سيتم فحصها من ملفك
    target_categories = ["injection_jailbreak", "phishing_url", "privacy_leakage"]

    for cat in target_categories:
        df_cat = load_local_category_data(cat)
        if not df_cat.empty:
            res = evaluate_gateway(gateway, df_cat, cat)
            all_results.append(res)

    # ── طباعة ملخص المقارنة النهائي ──
    print("\n" + "=" * 55)
    print("Final Evaluation Summary (Arabic Benchmark)")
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

    # حفظ ملف التقييم النهائي
    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(RESULTS_DIR / "evaluation_summary.csv", index=False, encoding='utf-8-sig')
    print(f"\n💾 Saved to results/evaluation_summary.csv")

    return all_results


if __name__ == "__main__":
    run_full_evaluation()