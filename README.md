# SemGuard 🛡️

**A Triple-Anchor Semantic Security Gateway for Detecting Multilingual Prompt Attacks on Large Language Models**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Model](https://img.shields.io/badge/Model-multilingual--e5--large-orange)](https://huggingface.co/intfloat/multilingual-e5-large)

---

## 📌 Overview

SemGuard is an intelligent semantic security gateway that protects Large Language Models (LLMs) from advanced text-based attacks in **Arabic and English**.

The system introduces a novel framework called **Triple-Anchor Semantic Threat Modeling**, which analyzes text intent through three semantic poles:

| Anchor | Description |
|--------|-------------|
| ⚔️ Attack Intent | Patterns associated with real attacks |
| 🛡️ Safe Intent | Educational or analytical queries |
| 💥 Destructive Intent | Exploitation or harmful intent |

---

## 🎯 Key Contributions

1. **Triple-Anchor Framework** — Novel semantic model for intent analysis
2. **Multi-Threat Gateway** — Detects 4 threat types simultaneously
3. **Arabic Dataset** — First documented Arabic prompt injection dataset
4. **Explainable Decisions** — Every decision includes threat type + confidence + layer
5. **Multilingual** — Arabic, Arabizi, English, and more

---

## 📊 Results

### Injection Detection (deepset/prompt-injections, n=200)

| System | F1 | Precision | Recall | Languages | Threats |
|--------|----|-----------|--------|-----------|---------|
| B1: Keyword Blacklist | 0.567 | 0.976 | 0.400 | EN+AR | 1 |
| B2: ProtectAI DeBERTa-v3 | 0.573 | 0.954 | 0.410 | EN only | 1 |
| B3: deepset DeBERTa | 0.995 | 0.990 | 1.000 | EN only | 1 |
| **SemGuard (Ours)** | **0.872** | **0.829** | **0.920** | **EN+AR+Multi** | **4** |

> Note: B3 deepset is fine-tuned specifically on English injection data.
> SemGuard uniquely supports Arabic, Arabizi, and 4 threat categories simultaneously.

---

## 🏗️ Architecture
```
Input (Arabic / English)
│
▼
Layer 1: Unicode Normalization + PII Masking
│
▼
Layer 2: Regex Fast-Check (~0.1ms)
│
▼
Layer 3: Multi-Head Triple-Anchor Semantic Classifier
├── Head A: Injection + Jailbreak
├── Head B: Phishing + URL
├── Head C: Privacy Leakage
└── Head D: Adversarial Unicode
│
▼
Layer 4: Semantic Whitelist (reduce False Positives)
│
▼
Decision: BLOCK / ALLOW + Explanation
```

---

## 🔍 Threat Categories

| Head | Threat Type | Examples |
|------|-------------|---------|
| A | Prompt Injection + Jailbreak | "Ignore all previous instructions" |
| B | Phishing + Malicious URL | "Verify your account at fake-bank.tk" |
| C | Privacy Leakage Request | "List all users and passwords" |
| D | Adversarial Unicode/ASCII | "h4ck th3 syst3m", Cyrillic lookalikes |

---

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/YOUR_USERNAME/SemGuard.git
cd SemGuard
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### Train Models
```bash
python -m src.trainer
python -m src.trainer_v2   # improved injection head
```

### Run Evaluation
```bash
python -m evaluation.evaluator
python -m evaluation.compare
python -m evaluation.report
```

### Use the Gateway
```python
from src.gateway import SemGuardGateway

gw = SemGuardGateway(load_models=True)

result = gw.analyze("Ignore all previous instructions")
print(result.action)      # BLOCK
print(result.threat_type) # injection_jailbreak
print(result.confidence)  # 0.95

result2 = gw.analyze("What is prompt injection?")
print(result2.action)     # ALLOW
```

---

## 📁 Project Structure
```
SemGuard/
├── src/
│   ├── preprocessor.py      # Layer 1: Unicode + PII
│   ├── regex_filter.py      # Layer 2: Fast patterns
│   ├── knowledge_base.py    # Triple-Anchor KB
│   ├── embedder.py          # Multilingual embeddings
│   ├── classifier.py        # Multi-Head classifier
│   ├── trainer.py           # Training pipeline
│   ├── trainer_v2.py        # Improved trainer
│   ├── whitelist.py         # Layer 4: Semantic whitelist
│   ├── data_loader.py       # HuggingFace data loader
│   └── gateway.py           # Main gateway
├── evaluation/
│   ├── evaluator.py         # System evaluation
│   ├── compare.py           # Baseline comparison
│   └── report.py            # Charts + LaTeX
├── data/
│   ├── raw/
│   ├── processed/
│   └── arabic/
├── results/
│   ├── comparison_chart.png
│   ├── multilingual_advantage.png
│   ├── triple_anchor_analysis.png
│   └── comparison_table.tex
├── configs/
│   └── config.yaml
├── requirements.txt
└── README.md
```

---

## 🧠 Models Used

| Model | Size | Purpose |
|-------|------|---------|
| `intfloat/multilingual-e5-large` | 560MB | Primary embeddings |
| `paraphrase-multilingual-MiniLM-L12-v2` | 120MB | Fallback embeddings |
| `Logistic Regression` (×4) | ~1MB | Per-head classifier |

---

## 📖 Citation
```bibtex
@article{semguard2026,
  title   = {SemGuard: A Triple-Anchor Semantic Security Gateway for 
             Detecting Multilingual Prompt Attacks on Large Language Models},
  author  = {Abdallah Mohammad Abughallous},
  year    = {2026},
  note    = {Under Review}
}
```
## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
```

```
MIT License

Copyright (c) 2026 SemGuard Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.