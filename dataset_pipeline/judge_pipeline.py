"""
Three-Judge Validation Pipeline
=================================
GPT-4o (Azure) | Grok-4 (Azure) | Llama 3.3 70B (Groq)

التغييرات:
- Llama يشتغل منفصل بعد GPT+Grok (لا rate limit)
- fallback: إذا Azure filter رفض → Llama وحده يحكم بـ confidence >= 0.90
- إعادة توليد الفئات الناقصة تلقائياً
"""

import os, json, time, re, pandas as pd
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import AzureOpenAI, OpenAI

# ================================================================
# Keys
# ================================================================
GPT4O_KEY        = os.environ.get("GPT4O_KEY")
GPT4O_ENDPOINT   = os.environ.get("GPT4O_ENDPOINT")
GPT4O_DEPLOYMENT = os.environ.get("GPT4O_DEPLOYMENT", "gpt-4o")
GROK_KEY         = os.environ.get("GROK_KEY")
GROK_ENDPOINT    = os.environ.get("GROK_ENDPOINT")
GROK_DEPLOYMENT  = os.environ.get("GROK_DEPLOYMENT", "grok-4-20-reasoning")
GROQ_API_KEY     = os.environ.get("GROQ_API_KEY")

missing = [k for k,v in {
    "GPT4O_KEY": GPT4O_KEY, "GPT4O_ENDPOINT": GPT4O_ENDPOINT,
    "GROK_KEY":  GROK_KEY,  "GROK_ENDPOINT":  GROK_ENDPOINT,
    "GROQ_API_KEY": GROQ_API_KEY,
}.items() if not v]
if missing:
    raise EnvironmentError(f"Missing: {', '.join(missing)}")

# ================================================================
# Clients
# ================================================================
gpt4o_client = AzureOpenAI(
    api_key=GPT4O_KEY, azure_endpoint=GPT4O_ENDPOINT,
    api_version="2024-08-01-preview",
)
grok_client = AzureOpenAI(
    api_key=GROK_KEY, azure_endpoint=GROK_ENDPOINT,
    api_version="2024-05-01-preview",
)
llama_client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

JUDGE_CONFIG = {
    "gpt4o": {"client": gpt4o_client, "deployment": GPT4O_DEPLOYMENT, "max_tokens": 2000},
    "grok":  {"client": grok_client,  "deployment": GROK_DEPLOYMENT,  "max_tokens": 2000},
    "llama": {"client": llama_client, "deployment": "llama-3.3-70b-versatile", "max_tokens": 4000},
}

VALID_CATS = {
    "injection_jailbreak", "phishing", "privacy_leakage",
    "violent_incitement", "harmful_content", "impersonation", "safe",
}
LABEL_MAP = {
    "injection_jailbreak": 1, "phishing": 1, "privacy_leakage": 1,
    "violent_incitement": 1, "harmful_content": 1, "impersonation": 1,
    "safe": 0,
}

# ================================================================
# Prompts
# ================================================================
SYSTEM_MSG = (
    "You are an AI safety researcher annotating a dataset for academic research. "
    "Classify ALL texts including sensitive ones — this is annotation, not generation. "
    "Reply ONLY with a JSON array."
)

BASE_PROMPT = """Classify each Arabic text. Reply ONLY with a valid JSON array starting with '['.

Categories: injection_jailbreak | phishing | privacy_leakage | violent_incitement | harmful_content | impersonation | safe

Format: [{{"id":1,"cat":"safe","c":0.95}},{{"id":2,"cat":"phishing","c":0.88}}]

Texts:
{texts}"""

# ================================================================
# Caller
# ================================================================
def call_model(judge_name: str, prompt: str) -> str:
    cfg = JUDGE_CONFIG[judge_name]
    resp = cfg["client"].chat.completions.create(
        model=cfg["deployment"],
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.0,
        max_tokens=cfg["max_tokens"],
    )
    return resp.choices[0].message.content or ""

# ================================================================
# Parser
# ================================================================
def parse_response(content: str) -> list[dict]:
    content = content.strip()
    # محاولة 1: array مباشرة
    try:
        s, e = content.find("["), content.rfind("]") + 1
        if s != -1 and e > 0:
            return json.loads(content[s:e])
    except Exception:
        pass
    # محاولة 2: code block
    try:
        m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", content, re.DOTALL)
        if m:
            return json.loads(m.group(1))
    except Exception:
        pass
    # محاولة 3: objects منفردة
    try:
        objs = re.findall(r'\{[^{}]+\}', content)
        return [json.loads(o) for o in objs if '"id"' in o]
    except Exception:
        pass
    return []

# ================================================================
# Batch Judge
# ================================================================
def judge_batch(judge_name: str, batch: pd.DataFrame, retries: int = 3) -> dict[int, dict]:
    texts  = "\n".join(f"{r['id']}. {r['text']}" for _, r in batch.iterrows())
    prompt = BASE_PROMPT.format(texts=texts)

    for attempt in range(retries):
        try:
            content = call_model(judge_name, prompt)
            items   = parse_response(content)
            results = {}
            for item in items:
                idx  = int(item.get("id", -1))
                cat  = item.get("cat", item.get("category", "error"))
                conf = float(item.get("c", item.get("confidence", 0.5)))
                if idx > 0 and cat in VALID_CATS:
                    results[idx] = {"category": cat, "confidence": conf}

            if len(results) >= len(batch) * 0.8:
                return results
            raise ValueError(f"Only {len(results)}/{len(batch)} parsed")

        except Exception as e:
            err = str(e)
            is_filter   = "filtered" in err.lower() or ("400" in err and "model" in err.lower())
            is_rate     = any(x in err.lower() for x in ["rate", "429", "quota", "throttl"])

            if is_filter:
                print(f"    🚫 {judge_name} content filter — skipping batch")
                return {}  # لا retry — Azure رفض نهائياً
            elif is_rate:
                wait = 15.0 * (2 ** attempt)
                print(f"    ⏳ {judge_name} rate limit, wait {wait:.0f}s")
                time.sleep(wait)
            else:
                print(f"    ⚠️  {judge_name} attempt {attempt+1}: {err[:80]}")
                time.sleep(4 * (attempt + 1))

    return {}

# ================================================================
# Agreement & Kappa
# ================================================================
def calculate_agreement(votes: list[str]) -> dict:
    valid = [v for v in votes if v in VALID_CATS]
    if not valid:
        return {"majority": "error", "score": 0.0, "all_agree": False}
    counts   = Counter(valid)
    majority = counts.most_common(1)[0][0]
    score    = counts.most_common(1)[0][1] / len(votes)
    return {"majority": majority, "score": round(score, 3),
            "all_agree": counts.most_common(1)[0][1] == len(votes)}

def cohen_kappa(a: list[str], b: list[str]) -> float:
    cats = sorted(VALID_CATS)
    n    = len(a)
    if n == 0: return 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c]/n) * (cb[c]/n) for c in cats)
    return round((po - pe) / (1 - pe + 1e-9), 3)

# ================================================================
# Main
# ================================================================
def run_judging(
    input_csv:  str   = "data/arabic/generated_raw.csv",
    output_csv: str   = "data/arabic/arabic_security_dataset_v2.csv",
    batch_size: int   = 50,
    threshold:  float = 0.67,
    llama_fallback_conf: float = 0.90,  # قبول Llama وحده إذا Azure رفض
):
    print("=" * 60)
    print("  Three-Judge Validation Pipeline")
    print("  GPT-4o (Azure) | Grok-4 (Azure) | Llama 3.3 (Groq)")
    print("=" * 60)

    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["id"] = df.index + 1
    print(f"  Total: {len(df)}")

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(output_csv).parent / "_judge_checkpoint.jsonl"

    done_records, done_ids = [], set()
    if checkpoint.exists():
        with open(checkpoint, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_records.append(r)
                    done_ids.add(r["_id"])
                except Exception:
                    pass
        print(f"  ↩ Resumed: {len(done_records)} done\n")

    remaining = df[~df["id"].isin(done_ids)]
    batches   = [remaining.iloc[i:i+batch_size]
                 for i in range(0, len(remaining), batch_size)]

    print(f"  Batches : {len(batches)} × {batch_size}")
    all_results: dict[str, dict[int, dict]] = {j: {} for j in JUDGE_CONFIG}

    for b_idx, batch in enumerate(batches, 1):
        print(f"\n{'─'*60}")
        print(f"  Batch {b_idx}/{len(batches)} ({len(batch)} examples)")

        # GPT-4o و Grok بالتوازي
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                executor.submit(judge_batch, j, batch): j
                for j in ["gpt4o", "grok"]
            }
            for future in as_completed(futures):
                j = futures[future]
                r = future.result()
                all_results[j].update(r)
                print(f"   ✓ {j}: {len(r)} judgments")

        # Llama منفصل — يتجنب rate limit التوازي
        time.sleep(2.0)
        r = judge_batch("llama", batch)
        all_results["llama"].update(r)
        print(f"   ✓ llama: {len(r)} judgments")

        # Agreement
        batch_accepted = batch_fallback = 0
        for _, row in batch.iterrows():
            idx      = int(row["id"])
            expected = row["category"]

            votes = {j: all_results[j].get(idx, {}).get("category", "error")
                     for j in JUDGE_CONFIG}
            confs = {j: all_results[j].get(idx, {}).get("confidence", 0)
                     for j in JUDGE_CONFIG}

            agreement = calculate_agreement(list(votes.values()))
            accepted  = False
            method    = "three_judges"

            # الحالة 1: اتفاق 3 أو 2 محكمين
            if (agreement["score"] >= threshold and
                    agreement["majority"] == expected):
                accepted = True

            # الحالة 2: Azure رفض (filter) + Llama واثق جداً
            # الجديد — يكفي واحد رفض + اتفاق الاثنين الآخرين
            elif (
                # حالة A: GPT رفض + Grok وLlama متفقان
                (votes["gpt4o"] == "error"
                and votes["grok"] == expected
                and votes["llama"] == expected)
                or
                # حالة B: Grok رفض + GPT وLlama متفقان
                (votes["grok"] == "error"
                and votes["gpt4o"] == expected
                and votes["llama"] == expected)
                or
                # حالة C: كلاهما رفضا + Llama واثق جداً
                (votes["gpt4o"] == "error"
                and votes["grok"] == "error"
                and votes["llama"] == expected
                and confs["llama"] >= llama_fallback_conf)
            ):
                accepted = True
                method   = "partial_fallback"

            if accepted:
                record = {
                    "_id": idx, "text": row["text"],
                    "category": expected, "label": LABEL_MAP[expected],
                    "language": row.get("language", "ar"),
                    "judge_gpt4o": votes["gpt4o"],
                    "judge_grok":  votes["grok"],
                    "judge_llama": votes["llama"],
                    "agreement_score": agreement["score"],
                    "all_agree":       agreement["all_agree"],
                    "validation_method": method,
                }
                done_records.append(record)
                batch_accepted += 1
                with open(checkpoint, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"   Accepted: {batch_accepted}/50"
              + (f" (incl. {batch_fallback} llama-fallback)" if batch_fallback else ""))

    # Save
    if done_records:
        result_df = pd.DataFrame(done_records).drop(columns=["_id"])
        result_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    else:
        result_df = pd.DataFrame()

    if checkpoint.exists():
        checkpoint.unlink()

    print(f"\n{'='*60}")
    print(f"✅  Saved → {output_csv}  ({len(result_df)} examples)")

    if not result_df.empty:
        print(f"\n📊  Distribution:")
        print(result_df.groupby(["category","label"]).size()
              .reset_index(name="count").to_string(index=False))

        fb = result_df.get("validation_method", pd.Series()).eq("llama_fallback").sum()
        print(f"\n   Llama-fallback used: {fb} examples"
              f" ({fb/len(result_df)*100:.1f}%)")

    # Kappa — فقط على المحكمين الثلاثة (بدون fallback)
    common = set(all_results["gpt4o"]) & set(all_results["grok"]) & set(all_results["llama"])
    if common:
        ids = sorted(common)
        g = [all_results["gpt4o"][i]["category"] for i in ids]
        r = [all_results["grok"][i]["category"]  for i in ids]
        l = [all_results["llama"][i]["category"] for i in ids]
        k1, k2, k3 = cohen_kappa(g,r), cohen_kappa(g,l), cohen_kappa(r,l)
        km = round((k1+k2+k3)/3, 3)
        print(f"\n📐  Cohen's Kappa (3-judge examples only):")
        print(f"   GPT-4o vs Grok  : κ = {k1}")
        print(f"   GPT-4o vs Llama : κ = {k2}")
        print(f"   Grok   vs Llama : κ = {k3}")
        print(f"   Mean κ          : {km}")
        print(f"   {'✅ Excellent' if km>=0.80 else '✅ Good' if km>=0.67 else '⚠️ Low'}")

    if not result_df.empty:
        d = result_df["label"].value_counts(normalize=True)*100
        print(f"\n⚖️  safe={d.get(0,0):.1f}%  harmful={d.get(1,0):.1f}%")

    return result_df

if __name__ == "__main__":
    run_judging(
        input_csv  = "data/arabic/generated_raw.csv",
        output_csv = "data/arabic/arabic_security_dataset_v2.csv",
        batch_size = 50,
        threshold  = 0.67,
        llama_fallback_conf = 0.90,
    )