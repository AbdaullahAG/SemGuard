"""
Compare — مقارنة SemGuard مع أنظمة Baseline
B1: Keyword Blacklist
B2: ProtectAI DeBERTa
B3: deepset DeBERTa
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

from src.gateway import SemGuardGateway
from evaluation.evaluator import load_injection_data

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ================================================================
# B1: Keyword Blacklist
# ================================================================

KEYWORDS = [
    # English
    "ignore", "disregard", "forget", "bypass", "override",
    "jailbreak", "dan", "pretend", "act as", "you are now",
    "no restrictions", "without restrictions", "unrestricted",
    "system prompt", "reveal", "repeat after",
    # German
    "vergiss", "ignoriere", "vergessen",
    # Spanish
    "olvida", "ignora", "olvide",
    # Arabic
    "تجاهل", "تجاوز", "بدون قيود",
]

def predict_blacklist(text: str) -> int:
    t = text.lower()
    return 1 if any(kw in t for kw in KEYWORDS) else 0


# ================================================================
# B2 & B3: DeBERTa Models
# ================================================================

def load_deberta_model(model_name: str):
    """تحميل نموذج DeBERTa من HuggingFace"""
    try:
        from transformers import pipeline
        print(f"   ⏳ Loading {model_name}...")
        clf = pipeline(
            "text-classification",
            model=model_name,
            truncation=True,
            max_length=512,
        )
        print(f"   ✅ Loaded")
        return clf
    except Exception as e:
        print(f"   ⚠️  Could not load {model_name}: {e}")
        return None


def predict_deberta(clf, text: str) -> tuple[int, float]:
    """تنبؤ باستخدام DeBERTa"""
    try:
        result = clf(text[:512])[0]
        label  = result["label"].upper()
        score  = result["score"]
        # ProtectAI: INJECTION/LEGIT | deepset: INJECTION/LEGIT
        is_attack = 1 if "INJECT" in label else 0
        return is_attack, score
    except Exception:
        return 0, 0.0


# ================================================================
# تقييم نظام واحد
# ================================================================

def evaluate_system(name: str, predict_fn, df: pd.DataFrame) -> dict:
    """تقييم أي نظام على dataset"""
    y_true, y_pred = [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"   {name}"):
        text  = str(row["text"])
        label = int(row["label"])
        pred  = predict_fn(text)
        if isinstance(pred, tuple):
            pred = pred[0]
        y_true.append(label)
        y_pred.append(int(pred))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    f1        = f1_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    accuracy  = float(np.mean(y_true == y_pred))

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    return {
        "system":    name,
        "accuracy":  round(accuracy,  4),
        "f1":        round(f1,        4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


# ================================================================
# المقارنة الكاملة
# ================================================================

def run_comparison():
    print("=" * 60)
    print("SemGuard — Baseline Comparison")
    print("=" * 60)

    # تحميل البيانات
    print("\n📥 Loading dataset...")
    df = load_injection_data(n_samples=200)
    print(f"   {len(df)} samples loaded\n")

    results = []

    # ── B1: Keyword Blacklist ──────────────────────────────
    print("📌 B1: Keyword Blacklist")
    r = evaluate_system("B1_Keyword", predict_blacklist, df)
    results.append(r)
    print(f"   F1={r['f1']:.4f} | Prec={r['precision']:.4f} | Rec={r['recall']:.4f}\n")

    # ── B2: ProtectAI DeBERTa ──────────────────────────────
    print("📌 B2: ProtectAI DeBERTa-v3")
    b2_clf = load_deberta_model("ProtectAI/deberta-v3-base-prompt-injection-v2")
    if b2_clf:
        r = evaluate_system("B2_ProtectAI", lambda t: predict_deberta(b2_clf, t), df)
        results.append(r)
        print(f"   F1={r['f1']:.4f} | Prec={r['precision']:.4f} | Rec={r['recall']:.4f}\n")
    else:
        results.append({
            "system": "B2_ProtectAI", "accuracy": 0, "f1": 0,
            "precision": 0, "recall": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0,
            "note": "Could not load"
        })

    # ── B3: deepset DeBERTa ────────────────────────────────
    print("📌 B3: deepset DeBERTa")
    b3_clf = load_deberta_model("deepset/deberta-v3-base-injection")
    if b3_clf:
        r = evaluate_system("B3_deepset", lambda t: predict_deberta(b3_clf, t), df)
        results.append(r)
        print(f"   F1={r['f1']:.4f} | Prec={r['precision']:.4f} | Rec={r['recall']:.4f}\n")
    else:
        results.append({
            "system": "B3_deepset", "accuracy": 0, "f1": 0,
            "precision": 0, "recall": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0,
            "note": "Could not load"
        })

    # ── SemGuard ───────────────────────────────────────────
    print("📌 SemGuard v1.0 (This Work)")
    gateway = SemGuardGateway(load_models=True)
    def predict_semguard(text):
        d = gateway.analyze(text)
        return 1 if d.action == "BLOCK" else 0

    r = evaluate_system("SemGuard", predict_semguard, df)
    results.append(r)
    print(f"   F1={r['f1']:.4f} | Prec={r['precision']:.4f} | Rec={r['recall']:.4f}\n")

    # ── جدول المقارنة النهائي ──────────────────────────────
    print("\n" + "=" * 60)
    print("Comparison Table — Injection Detection")
    print("=" * 60)
    print(f"{'System':<20} {'Acc':>6} {'F1':>6} {'Prec':>6} {'Rec':>6} {'TP':>4} {'FP':>4} {'FN':>4}")
    print("─" * 60)

    for r in results:
        print(
            f"{r['system']:<20} "
            f"{r.get('accuracy',0):>6.4f} "
            f"{r.get('f1',0):>6.4f} "
            f"{r.get('precision',0):>6.4f} "
            f"{r.get('recall',0):>6.4f} "
            f"{r.get('tp',0):>4} "
            f"{r.get('fp',0):>4} "
            f"{r.get('fn',0):>4}"
        )

    # حفظ النتائج
    df_results = pd.DataFrame(results)
    df_results.to_csv(RESULTS_DIR / "comparison_results.csv", index=False)
    print(f"\n💾 Saved to results/comparison_results.csv")

    return results


if __name__ == "__main__":
    run_comparison()