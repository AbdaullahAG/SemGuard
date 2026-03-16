import pandas as pd

df = pd.read_csv('results/eval_Injection_Jailbreak.csv')
missed = df[(df['true_label']==1) & (df['pred_label']==0)]

print('=== Missed Attacks (FN=52) ===')
for _, row in missed.head(15).iterrows():
    print(f"  [{row['confidence']:.3f}] {row['text'][:80]}")