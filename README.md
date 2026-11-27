# ⚖️ JudgeBERT: Legal Meaning Preservation (LMP) Evaluator

A multilingual AI evaluator built to check whether a simplified legal document retains the exact legal meaning, obligations, and intent of the original clause.

---

## 📌 What is This Project About?

Legal documents are full of complicated jargon that is hard for common citizens to understand. When lawyers or AI systems simplify legal text into plain English or Hindi, there is a serious risk: **what if an important legal condition or right gets lost in translation?**

**JudgeBERT** solves this problem. It acts as an automatic AI judge that compares an **original legal clause** with its **simplified version** and gives a **Legal Meaning Preservation (LMP) Score** from **1 to 5**:
- **Score 1–2 (Low):** Critical legal details were lost or changed.
- **Score 3 (Moderate):** Meaning is mostly preserved, but some minor points are missing.
- **Score 4–5 (High):** Meaning, rights, and obligations are fully and accurately preserved.

---

## 📁 Repository Structure

```text
├── dataset 4/
│   ├── raw/
│   │   └── merged_batches_v7.csv        # Raw dataset containing bilingual legal pairs
│   ├── processed/
│   │   └── lmp_dataset_processed.csv    # Cleaned, normalized dataset
│   ├── tokenized/                       # Pre-tokenized NumPy arrays for fast loading
│   │   ├── paired_encoding.npz
│   │   ├── original_encoding.npz
│   │   ├── simplified_encoding.npz
│   │   ├── tokenization_config.json
│   │   └── training_metadata.npz
│   └── xlmr_tf_base/                    # (Ignored in Git) Downloaded TensorFlow XLM-R weights
│
├── notebook 4/
│   ├── model.ipynb                      # Complete end-to-end training and evaluation notebook
│   └── lmp_checkpoints_v3/              # (Ignored in Git) Trained model weights and experiment logs
│
├── .gitignore                           # Excludes heavy model files (.h5) and checkpoints
└── README.md                            # Project documentation
```

> **Note:** The folders `dataset 4/xlmr_tf_base` and `notebook 4/lmp_checkpoints_v3` contain large model weight files (`.h5` files > 1 GB) and are intentionally excluded from GitHub via `.gitignore`. You can generate the base weights using the setup command below.

---

## ⚙️ Important Pre-Setup: Downloading Model Weights

When using Hugging Face's `transformers` with TensorFlow, loading `FacebookAI/xlm-roberta-base` directly inside a script often fails with PyTorch conversion errors or Keras 3 version conflicts. This happens because Hugging Face tries to convert PyTorch safetensors on the fly using PyTorch in the background.

To prevent this issue, pre-download and save native TensorFlow weights directly to `dataset 4/xlmr_tf_base` before running the notebook.

### Run this one-time command in your terminal:

**On Linux / macOS / Bash:**
```bash
USE_TORCH=0 USE_TF=1 TF_USE_LEGACY_KERAS=1 python -c "from transformers import TFXLMRobertaModel; m = TFXLMRobertaModel.from_pretrained('FacebookAI/xlm-roberta-base', use_safetensors=False); m.save_pretrained('dataset 4/xlmr_tf_base'); print('TF weights saved successfully!')"
```

**On Windows (PowerShell):**
```powershell
$env:USE_TORCH="0"; $env:USE_TF="1"; $env:TF_USE_LEGACY_KERAS="1"; python -c "from transformers import TFXLMRobertaModel; m = TFXLMRobertaModel.from_pretrained('FacebookAI/xlm-roberta-base', use_safetensors=False); m.save_pretrained('dataset 4/xlmr_tf_base'); print('TF weights saved successfully!')"
```

### Why does this help?
1. **No PyTorch Dependency:** Tells the environment to run in pure TensorFlow mode (`USE_TORCH=0`, `USE_TF=1`).
2. **Keras Compatibility:** Uses `TF_USE_LEGACY_KERAS=1` to ensure stable support with `tf_keras`.
3. **Instant Local Loading:** Saves `tf_model.h5` directly inside `dataset 4/xlmr_tf_base`, allowing the notebook to load the model offline with zero conversion errors.

---

## 🚀 How the Pipeline Works (`model.ipynb`)

The notebook is divided into clear, logical stages:

### Stage 1: Data Exploration & Inspection
- Reads raw legal pairs from `merged_batches_v7.csv` covering **Employment** and **Tenancy** laws in both **English** and **Hindi**.
- Verifies text length, checks for duplicate rows, and inspects score distributions.
- Filters out underrepresented categories (e.g., *Consumer Protection*) to keep training balanced.

### Stage 2: Data Cleaning & Preprocessing
- **Fixes Mojibake & Encoding Glitches:** Detects and cleans broken characters (like `à¤`, `à¥`, `â€`).
- **Unicode Normalization:** Applies Unicode NFC normalization so Hindi Devanagari characters render consistently.
- **Whitespace Stripping:** Removes redundant tabs, newlines, and double spaces.
- **Label Encoding:** Encodes `language` (English = 0, Hindi = 1) and `domain` (Employment = 0, Tenancy = 1) into numerical IDs.
- **Target Normalization:** Rescales target score from $[1.0, 5.0]$ to $[0.0, 1.0]$ for smoother neural network gradient descent:
  $$\text{score}_{\text{norm}} = \frac{\text{score} - 1.0}{4.0}$$

### Stage 3: Legal-Aware Splitting & Tokenization
- **Leakage Prevention (`family_id` split):** Simplified variations generated from the same legal root clause share a `family_id`. The data is split strictly by family (70% train, 15% validation, 15% test) so the model never sees clauses from the same family in both training and testing.
- **Legal Sentence Segmentation:** Uses a custom SpaCy rule-based component aware of Indian legal abbreviations (`sec.`, `art.`, `cl.`, `para.`, `v.`, `vs.`, `सं.`, `रु.`, etc.) so periods in abbreviations aren't treated as sentence ends.
- **Cross-Encoder Tokenization:** Pairs the original and simplified sentences using `FacebookAI/xlm-roberta-base`:
  `<s> Original Clause </s></s> Simplified Clause </s>`
  (Max token sequence length set to 288, covering >99% of all samples).

### Stage 4: Model Architecture & Experiments
Instead of reading each sentence separately, the model uses a **Cross-Encoder** architecture: both sentences enter XLM-RoBERTa together so the self-attention mechanism can compare every word of the simplified text directly against the original text.

In addition to text tokens, the model takes metadata embeddings for **Language** and **Domain** to adapt to legal nuances across English and Hindi.

---

## 🔬 Experiments & Progression

We performed 4 progressive experiments to achieve the best performance:

| Experiment | Architecture & Strategy | Loss / Optimizer | Description |
| :--- | :--- | :--- | :--- |
| **Exp 1: Frozen Baseline** | Frozen XLM-R + `[CLS]` token + Metadata | MSE / Adam ($1\times10^{-5}$) | Only trained the dense output layers while keeping XLM-RoBERTa frozen. |
| **Exp 2: Fine-Tuning Top 2** | Unfreeze last 2 layers of XLM-R + `[CLS]` | MSE / Adam ($2\times10^{-5}$) | Allowed top transformer layers to adapt to legal nuances. |
| **Exp 3: Fine-Tuning Top 4** | Unfreeze last 4 layers + **Mean Pooling** | MSE / Adam ($2\times10^{-5}$) | Combined `[CLS]` embedding with attention-masked mean pooling of all tokens. |
| **Exp 4: Fine-Tuning Top 6** *(Best)* | Unfreeze last 6 layers + Mean Pooling + Dropout | Huber ($\delta=0.1$) / AdamW ($1.5\times10^{-5}$) | Deeper fine-tuning with Huber loss to be robust against noisy scores. |

---

## 📊 Results Summary

Performance evaluated on the unseen **Test Set**:

| Experiment | MAE (1–5 scale) ⬇️ | RMSE ⬇️ | Pearson $r$ ⬆️ | Spearman $\rho$ ⬆️ | Accuracy ⬆️ | Macro F1 ⬆️ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1: Frozen Baseline** | 1.3038 | 1.4770 | 0.1565 | 0.1323 | 26.54% | 0.1398 |
| **Exp 2: Top 2 Layers** | 0.4587 | 0.6594 | 0.9028 | 0.8689 | 82.24% | 0.8090 |
| **Exp 3: Top 4 (Mean Pool)** | 0.3986 | 0.6353 | 0.9058 | 0.8868 | 89.91% | 0.8930 |
| **Exp 4: Top 6 (Mean Pool)** 🏆 | **0.3354** | **0.5075** | **0.9453** | **0.9112** | **92.98%** | **0.9240** |

### Key Takeaways:
- **Mean Absolute Error (MAE) of 0.3354**: On average, the model's predicted score is within just **~0.3 points** of human legal annotators on a 1 to 5 scale!
- **92.98% Classification Accuracy**: When converted into categories (*Low, Medium, High preservation*), the model classifies nearly 93 out of 100 clause pairs correctly.
- **Correlation > 0.94**: Extremely high agreement with human ground-truth rankings.

---

## 🛠️ Requirements & Installation

Make sure you have Python 3.10+ installed. Install the required libraries:

```bash
pip install -r requirements.txt
```

Download the English and Hindi language models for SpaCy if needed:
```bash
python -m spacy download en_core_web_sm
```

---

## 💻 How to Run the Notebook

1. Clone this repository:
   ```bash
   git clone https://github.com/Harshit-creator-dev/JudgeBERT-Research.git
   cd JudgeBERT-Research
   ```
2. Download the base XLM-RoBERTa TensorFlow weights as explained in [Important Pre-Setup](#️-important-pre-setup-downloading-model-weights).
3. Open `notebook 4/model.ipynb` in VS Code, JupyterLab, or Jupyter Notebook.
4. Run the cells sequentially from top to bottom.

---

## 📜 License
This project is open-source and intended for academic, research, and non-commercial development purposes.
