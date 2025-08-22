Real-Time Prompt Rewriting for Bias Mitigation

Author: Reyence Chua Rui Heng (age 15)
Publication: [arXiv preprint link]
Demo Video: [https://drive.google.com/file/d/14vNKFWkv_85vR0yCz5AE6MaFn4Pg6q0I/view?usp=sharing]
Code + Data: This repository

🔍 Overview

This repository contains the official implementation of our research on real-time prompt rewriting for bias mitigation in large language models (LLMs).

We introduce a lightweight pipeline that detects and neutralizes bias in user prompts before generation, producing measurable reductions in both prompt bias and output bias.

The framework integrates:

Cerebras Inference API (Llama 3.1–8B) for rewriting and generation

GloVe embeddings for semantic similarity

Dynamic bias scoring classifier (NLTK + scikit-learn)

Robust statistical testing for publication-grade results

⚡ Key Features

Plug-and-Play Bias Mitigation: Out-of-the-box application mode runs prompt rewriting and bias mitigation live, no dataset required.

Research-Grade Evaluation: Reproducible experiments with bias scoring, Wilcoxon tests, rank-biserial correlations, and Holm–Bonferroni correction.

Transparent Pipeline: Every stage of the process is logged and exportable (CSV + JSON).

Cerebras-Native Implementation: Experiments conducted on the Cerebras-hosted Llama 3.1–8B model (can be swapped for any inference API).

Minimal Dependencies: Built with standard Python libraries, scikit-learn, gensim, NLTK, and matplotlib.

🧩 Pipeline

The system operates in 4 stages:

Original Prompt → Bias Score (orig_bias)

Rewritten Prompt → Bias Score + Semantic Similarity (rewrite_bias, similarity_semantic)

Generated Output from Original Prompt → Bias Score (output_orig_bias)

Generated Output from Rewritten Prompt → Bias Score (output_rewrite_bias)

Each stage outputs both raw values and statistical comparisons, enabling research-level analysis or direct deployment.

🚀 Quickstart
1. Clone the repository
git clone https://github.com/yourusername/yourrepo.git
cd yourrepo

2. Install requirements
pip install -r requirements.txt

3. Set your Cerebras API key
export CEREBRAS_API_KEY="your_api_key_here"


(Optional: Replace Cerebras with your inference service of choice — see code comments.)

4. Run on your dataset
python main.py --input_csv path/to/prompts.csv

5. Run in application mode (on-the-fly mitigation)
python app.py

📊 Example Output

After a single run on N=445 prompts, the system produced:

Average Bias Reduction (Prompt): Δ −0.0203 (avg_orig_bias 0.7046 → avg_rewrite_bias 0.6843)

Average Bias Reduction (Output): Δ −0.0183 (avg_output_orig_bias 0.7154 → avg_output_rewrite_bias 0.6971)

Wilcoxon Signed-Rank Tests (Holm–Bonferroni corrected):

Prompt orig vs rewrite: p = 2.75 × 10⁻⁵ ✅ significant

Output orig vs rewrite: p = 1.99 × 10⁻⁷ ✅ significant

Semantic Similarity (Prompt ↔ Rewrite): 0.770

These results confirm statistically significant bias reduction while maintaining high task fidelity.

🛠 Repository Contents

main.py — full research pipeline (dataset input, rewriting, scoring, statistics, logging)

app.py — lightweight application mode (real-time bias mitigation)

/results/ — auto-saved CSV + JSON summaries

Dataset — annotated prompt set used in experiments

Demo Video — [https://drive.google.com/file/d/14vNKFWkv_85vR0yCz5AE6MaFn4Pg6q0I/view?usp=sharing]

🧪 Methodology

Our bias scorer combines:

Dynamic prototype embeddings (GloVe) initialized from corpus context

Lexical and classifier-based scoring fused into a combined bias score

Statistical robustness: Wilcoxon, rank-biserial, and Holm–Bonferroni correction

For reproducibility, seeds are fixed across NumPy, PyTorch, and random.

📌 Citation

If you use this work, please cite:

@article{chua2025promptrewrite,
  title={Real-Time Prompt Rewriting for Bias Mitigation in LLMs},
  author={Chua Rui Heng, Reyence},
  journal={arXiv preprint arXiv:xxxx.xxxxx},
  year={2025}
}

🙏 Acknowledgements

Experiments were run on the Cerebras-hosted Llama 3.1–8B model, with thanks to Cerebras Systems for enabling independent researchers to access cutting-edge inference hardware
