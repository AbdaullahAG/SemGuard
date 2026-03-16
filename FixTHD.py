# تحديث نتائج المقارنة بالأرقام الجديدة
import pandas as pd
from pathlib import Path

data = {
    "system":    ["B1_Keyword", "B2_ProtectAI", "B3_deepset", "SemGuard"],
    "accuracy":  [0.6950,       0.6950,          0.9950,       0.8650],
    "f1":        [0.5674,       0.5734,          0.9950,       0.8720],
    "precision": [0.9756,       0.9535,          0.9901,       0.8288],
    "recall":    [0.4000,       0.4100,          1.0000,       0.9200],
    "tp":        [40,           41,              100,          92],
    "fp":        [1,            2,               1,            19],
    "fn":        [60,           59,              0,            8],
}

df = pd.DataFrame(data)
df.to_csv("results/comparison_results.csv", index=False)
print("✅ Updated comparison results")
print(df[["system","f1","precision","recall"]].to_string(index=False))