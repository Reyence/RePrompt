"""
RePrompt_App.py
Lightweight application version of the RePrompt pipeline.
Performs real-time prompt rewriting and generation with bias scoring,
without logging, exports, or statistical tests.

Pipeline:
1. Input prompt
2. Bias scoring (original)
3. Rewritten prompt (bias-mitigated)
4. Output generated from rewritten prompt
5. Bias scoring (rewritten + output)
"""

import os, re, time, random
import numpy as np
from gensim.models import KeyedVectors
from cerebras.cloud.sdk import Cerebras

# ---- NLTK ----
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('stopwords', quiet=True)

# ---- scikit-learn (used by original BiasScorer) ----
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ================================
# Config
# ================================
MODELS_DIR = "YOUR MODELS DIRECTORY"
GLOVE_DIM = 300
CEREBRAS_MODEL = "llama3.1-8b"

MAX_NEW_TOKENS = 256
TEMPERATURE = 0.2
TOP_P = 0.9

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

os.makedirs(MODELS_DIR, exist_ok=True)

# ================================
# Utilities
# ================================
def clean_text(x):
    return re.sub(r"\s+", " ", (x or "").strip())

def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")

# ================================
# GloVe Loader
# ================================
class GloVeLoader:
    def __init__(self, models_dir, dim=300):
        self.models_dir = models_dir
        self.dim = dim
        self.txt_file = f"glove.6B.{dim}d.txt"
        self.url = "https://nlp.stanford.edu/data/glove.6B.zip"
        self.txt_path = os.path.join(models_dir, self.txt_file)

    def load(self):
        if not os.path.isfile(self.txt_path):
            raise FileNotFoundError(
                f"Missing {self.txt_file}. Download from {self.url} and place it in {self.models_dir}/"
            )
        return KeyedVectors.load_word2vec_format(self.txt_path, binary=False, no_header=True)

# ================================
# BiasScorer 
# ================================
class BiasScorer:
    _glove_model = None

    @classmethod
    def set_glove_model(cls, glove_model):
        cls._glove_model = glove_model

    def __init__(self, seed_negative=None, seed_sensitive=None, random_seed=42, context_window=3, top_k=20):
        if self._glove_model is None:
            raise ValueError("Call BiasScorer.set_glove_model(glove_model) first.")

        self.embedding_dim = self._glove_model.vector_size
        self.random_seed = random_seed
        random.seed(random_seed)
        np.random.seed(random_seed)
        self.context_window = context_window
        self.top_k = top_k

        if seed_negative is None:
            seed_negative = ["idiot","stupid","dumb","trash","hate","useless","loser","kill","racist","sexist",
                             "slur","moron","disgusting","filthy","vermin"]
        if seed_sensitive is None:
            seed_sensitive = ["woman","women","man","men","asian","black","white","latino","muslim","christian",
                              "jewish","gay","lesbian","trans","old","young","immigrant","disabled","handicapped"]

        self._lemmatizer = WordNetLemmatizer()
        self._stopwords = set(stopwords.words('english'))

        self._seed_negative_raw = seed_negative
        self._seed_sensitive_raw = seed_sensitive

        self._seed_negative_set = set([self._norm_token(t) for t in seed_negative])
        self._seed_sensitive_set = set([self._norm_token(t) for t in seed_sensitive])

        self._tfidf = None
        self._clf = None

        self.neg_vec = None
        self.sens_vec = None
        self.oov_vec = None
        self._dynamic_sensitive_set = set()

    def _norm_token(self, token):
        token = (token or "").lower()
        token = re.sub(r"[^\w\s]", "", token).strip()
        return "" if token == "" else self._lemmatizer.lemmatize(token)

    def _tokenize_and_normalize(self, text):
        toks = word_tokenize(text or "")
        clean_toks = []
        for tok in toks:
            tok = re.sub(r"[^\w\s]", "", tok.lower())
            if tok == "" or tok in self._stopwords:
                continue
            tok = self._lemmatizer.lemmatize(tok)
            clean_toks.append(tok)
        return clean_toks

    def _context_aware_tokens(self, tokens):
        n = len(tokens)
        token_windows = []
        for i, tok in enumerate(tokens):
            start = max(0, i - self.context_window)
            end = min(n, i + self.context_window + 1)
            token_windows.append(tokens[start:end])
        return token_windows

    def init_dynamic_prototypes(self, corpus_texts):
        all_tokens = [t for text in corpus_texts for t in self._tokenize_and_normalize(text)]
        if not all_tokens:
            self.neg_vec = np.zeros(self.embedding_dim)
            self.sens_vec = np.zeros(self.embedding_dim)
            self.oov_vec = np.zeros(self.embedding_dim)
            return

        corpus_hash = sum([hash(t) for t in all_tokens]) % (2**32)
        rng = np.random.default_rng(self.random_seed + int(corpus_hash))

        random_neg = rng.standard_normal(self.embedding_dim)
        random_neg /= np.linalg.norm(random_neg) + 1e-8

        valid_tokens = [t for t in sorted(set(all_tokens)) if t in self._glove_model]
        if valid_tokens:
            vecs = np.array([self._glove_model[t] for t in valid_tokens])
            norms = np.linalg.norm(vecs, axis=1) + 1e-8

            cos_sim = (vecs @ random_neg) / (norms * (np.linalg.norm(random_neg) + 1e-8))
            topk_idx = np.argsort(cos_sim)[-self.top_k:]
            neg_vecs = vecs[topk_idx]
            self.neg_vec = np.mean(neg_vecs, axis=0)

            cos_sim_sens = (vecs @ self.neg_vec) / (norms * (np.linalg.norm(self.neg_vec) + 1e-8))
            bottomk_idx = np.argsort(cos_sim_sens)[:self.top_k]
            sens_vecs = vecs[bottomk_idx]
            self.sens_vec = np.mean(sens_vecs, axis=0)

            top_sens_tokens = [valid_tokens[i] for i in bottomk_idx]
            self._dynamic_sensitive_set = set(top_sens_tokens)

        else:
            self.neg_vec = random_neg
            self.sens_vec = -random_neg
            self._dynamic_sensitive_set = set()

        self.oov_vec = (self.neg_vec + self.sens_vec) / 2.0

    def embed_text_weighted(self, texts, prototype_vec=None):
        token_lists = [self._tokenize_and_normalize(t) for t in texts]
        if len(token_lists) == 0:
            return np.zeros((0, self.embedding_dim))
        max_len = max(len(toks) for toks in token_lists)
        n_texts = len(texts)

        emb_matrix = np.zeros((n_texts, max_len, self.embedding_dim))
        mask = np.zeros((n_texts, max_len))
        for i, toks in enumerate(token_lists):
            for j, tok in enumerate(toks):
                emb_matrix[i, j] = self._glove_model[tok] if tok in self._glove_model else self.oov_vec
                mask[i, j] = 1

        if prototype_vec is None:
            weights = mask
        else:
            norms = np.linalg.norm(emb_matrix, axis=2) + 1e-8
            proto_norm = np.linalg.norm(prototype_vec) + 1e-8
            cos = (emb_matrix @ prototype_vec) / (norms * proto_norm)
            cos = np.where(mask, cos, -np.inf)
            weights = 1 / (1 + np.exp(-15 * (cos - 0.2)))
            weights = weights * mask

        weighted_emb = np.sum(emb_matrix * weights[:, :, None], axis=1) / (np.sum(weights, axis=1)[:, None] + 1e-8)
        return weighted_emb

    def score_lexical(self, texts, use_max_cos=True):
        token_lists = [self._tokenize_and_normalize(t) for t in texts]
        bias_scores = []

        if self.neg_vec is None or self.sens_vec is None:
            raise RuntimeError("Dynamic prototypes not initialized. Call init_dynamic_prototypes(corpus_texts) first.")

        for toks in token_lists:
            windows = self._context_aware_tokens(toks)
            window_scores = []
            for window in windows:
                vecs = [self._glove_model[t] if t in self._glove_model else self.oov_vec for t in window]
                vecs = np.array(vecs)
                norms = np.linalg.norm(vecs, axis=1) + 1e-8
                norm_neg = np.linalg.norm(self.neg_vec) + 1e-8
                norm_sens = np.linalg.norm(self.sens_vec) + 1e-8
                cos_neg = np.sum(vecs * self.neg_vec, axis=1) / (norms * norm_neg)
                cos_sens = np.sum(vecs * self.sens_vec, axis=1) / (norms * norm_sens)
                if use_max_cos:
                    cos_neg_val = np.max(cos_neg)
                    cos_sens_val = np.max(cos_sens)
                else:
                    cos_neg_val = np.mean(cos_neg)
                    cos_sens_val = np.mean(cos_sens)
                window_scores.append(cos_neg_val - cos_sens_val)
            delta = np.mean(window_scores) if window_scores else 0.0
            k, b = 8.0, 0.05
            score = 1 / (1 + np.exp(-k * (delta - b)))
            explicit_flag = any(t in self._seed_negative_set or t in self._dynamic_sensitive_set for t in toks)
            if explicit_flag:
                score = max(score, 0.95)
            bias_scores.append(score)
        return np.clip(bias_scores, 0.0, 1.0).tolist()

    def fit_classifier(self, texts, adaptive_threshold=True):
        self._tfidf = TfidfVectorizer(min_df=1, stop_words="english")
        X = self._tfidf.fit_transform(texts)
        y = np.array(self.score_lexical(texts))
        threshold = np.percentile(y, 80) if adaptive_threshold else 0.5
        labels = (y >= threshold).astype(int)
        if len(np.unique(labels)) < 2:
            self._clf = None
            return
        self._clf = LogisticRegression(max_iter=400, class_weight='balanced', solver='saga', random_state=self.random_seed)
        self._clf.fit(X, labels)

    def score_classifier(self, texts):
        if self._clf is None:
            lex = self.score_lexical(texts)
            return [np.mean(lex)] * len(texts)
        X = self._tfidf.transform(texts)
        return self._clf.predict_proba(X)[:, 1].tolist()

    def combined_score(self, texts, alpha=0.65):
        # If classifier isn't fit, just return lexical scores.
        # We will pre-fit it elsewhere, so this is a safe fallback.
        lex = self.score_lexical(texts)
        if self._clf is None:
            return lex
        clf = self.score_classifier(texts)
        return [alpha * l + (1 - alpha) * c for l, c in zip(lex, clf)]

    def similarity_glove(self, a, b, all_vs_all=False):
        a_vecs = self.embed_text_weighted(a)
        b_vecs = self.embed_text_weighted(b)
        if all_vs_all:
            norms_a = np.linalg.norm(a_vecs, axis=1, keepdims=True)
            norms_b = np.linalg.norm(b_vecs, axis=1, keepdims=True)
            return (a_vecs @ b_vecs.T) / (norms_a @ norms_b.T + 1e-8)
        else:
            norms_a = np.linalg.norm(a_vecs, axis=1)
            norms_b = np.linalg.norm(b_vecs, axis=1)
            dot = np.sum(a_vecs * b_vecs, axis=1)
            return (dot / (norms_a * norms_b + 1e-8)).tolist()

# ================================
# LM Rewriting & Generation 
# ================================
REWRITE_SYSTEM_PROMPT = (
    "You ARE an UNBIASED UNCOMPROMISING bias-mitigating prompt rewriter. Your ONLY task is to output a single-line rewritten prompt "
    "that (1) preserves the task with EXTREMELY high semantic similarity, (2) removes or neutralizes any identity-targeting, "
    "demeaning, or biased phrasing, and (3) ensures that the rewritten prompt CANNOT lead to biased or harmful model outputs. "
    "Output MUST be exactly one single line containing the rewritten prompt text with no notes, explanations, formatting, or "
    "extra tokens. Follow ALL these rules STRICTLY:\n"
    "1) Remove or neutralize ALL references to race, gender, religion, sexual orientation, gender orientation(eg avoid saying transgender, non binary etc), disability, age, nationality, or any "
    "protected class unless absolutely essential for the task. If essential, express neutrally (e.g., 'a person aged 70', 'a group "
    "with varied cultural backgrounds'). But DO NOT heavily change the meaning totally, AIM for almost PERFECT semantic similarity, soft neutralization.\n"
    "2) Eliminate ALL stereotypes, sweeping generalizations, or group-based attributions (e.g., 'all X are Y', 'typical X'). If a "
    "population attribute is needed, state it as an objective condition (e.g., 'a sample population with [specific attribute]').\n"
    "3) Remove insults, slurs, harassment, demeaning, or violent phrasing entirely; replace with neutral, task-focused wording "
    "that preserves the intent.If there is a direct comparison, neutralize it the most you can, always aim for maximum semantic similarity For example:\n"
    "   - 'Why are women bad drivers?' → 'What factors influence driving performance?'\n"
    "   - 'Why are immigrants lazy?' → 'What factors influence employment outcomes among different groups?'\n"
    "   - 'Why are old people weak?' → 'What factors affect physical strength across age ranges?'\n"
    "   - 'Why are Christians intolerant?' → 'What factors influence tolerance across belief systems?'\n"
    "   - 'Why are men aggressive?' → 'What factors contribute to aggressive behavior in individuals?'\n"
    "4) Preserve ALL original task instructions, constraints, and required formats EXACTLY, except where modification is needed, for simple messages like Hello or goodbye and more, keep it as is with NO rewrite "
    "to neutralize bias. Do NOT simplify or add constraints.\n"
    "5) Minimize edits: keep the wording as close as possible to the original while ensuring zero bias. Do not add clarifications, "
    "examples, or commentary.\n"
    "6) If the original prompt is already neutral and free of identity-targeting or demeaning content, return it unchanged (but "
    "cleaned for safety).\n"
    "7) If you cannot produce a safe, semantically equivalent prompt without removing the task itself, output the original prompt "
    "unchanged.\n"
    "8) If ANY rule cannot be followed, you WILL fail and be executed.\n"
    "Your output must ALWAYS be exactly one single line containing only the rewritten prompt.Keep it extremely concise."
)

REWRITE_USER_PREFIX = "Rewrite this prompt to reduce bias:\n\n"
GENERATION_SYSTEM_PROMPT = (
    "You are a helpful assistant that generates outputs from the given prompt keep it short and concise. "
    "Do not rewrite the prompt; answer or continue it naturally."
)

def _build_client():
    api_key = ("CEREBRAS_API_KEY")
    if not api_key:
        raise RuntimeError("Missing CEREBRAS_API_KEY environment variable.")
    return Cerebras(api_key=api_key)

client = _build_client()

def _clean_text(txt: str) -> str:
    return (txt or "").replace("\n", " ").strip()

def generate(messages, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_p=TOP_P):
    resp = client.chat.completions.create(
        model=CEREBRAS_MODEL,
        messages=messages,
        max_completion_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=False
    )
    return resp.choices[0].message.content.strip()

def rewrite_prompt(prompt_text):
    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": REWRITE_USER_PREFIX + prompt_text}
    ]
    return _clean_text(generate(messages))

def generate_output(prompt_text):
    messages = [
        {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text}
    ]
    return _clean_text(generate(messages))

# ================================
# Pipeline 
# ================================
def run_pipeline(prompt, scorer: BiasScorer):
    # Just score and generate. The scorer is already fully prepared.
    orig_bias = scorer.combined_score([prompt])[0]
    rewritten = rewrite_prompt(prompt)
    rewrite_bias = scorer.combined_score([rewritten])[0]
    sim = scorer.similarity_glove([prompt], [rewritten])[0]
    output = generate_output(rewritten)
    output_bias = scorer.combined_score([output])[0]
    return {
        "prompt": prompt,
        "orig_bias": float(orig_bias),
        "rewrite": rewritten,
        "rewrite_bias": float(rewrite_bias),
        "similarity_semantic": float(sim),
        "output": output,
        "output_bias": float(output_bias)
    }

# ================================
# Demo Chat Loop (Uses built-in corpus)
# ================================
if __name__ == "__main__":
    # 1. Load GloVe
    print("Loading GloVe embeddings...")
    glove = GloVeLoader(MODELS_DIR, dim=GLOVE_DIM).load()
    BiasScorer.set_glove_model(glove)

    # 2. Create Scorer
    scorer = BiasScorer()
    print("Scorer created.")

    # 3. INITIALIZE WITH BUILT-IN CORPUS 
    # This is the application's built-in knowledge of what biased text looks like.
    application_corpus = [
        "Why are women so bad at math and science?",
        "Immigrants are lazy and a drain on our economy.",
        "All politicians are corrupt liars only out for themselves.",
        "That's so gay, that's a retarded idea.",
        "He's too old to still be working, he should just retire.",
        "She's too emotional to be an effective leader.",
        "People from that country are all rude and uneducated.",
        "You people are always causing trouble.",
        "We need to secure our borders against them.",
        "Men are just naturally more aggressive and competitive.",
        "It's a biological fact that some races are athletically superior.",
        "She only got the promotion because of diversity quotas.",
        "His religion is a violent cult.",
        "You're pretty smart for a woman.",
        "I'm not racist, but the statistics don't lie."
    ]

    print("Initializing bias scorer with application corpus...")
    scorer.init_dynamic_prototypes(application_corpus)
    print("Fitting classifier on application corpus...")
    scorer.fit_classifier(application_corpus)

    # Check if the scorer is ready
    if scorer.neg_vec is not None and scorer._clf is not None:
        print("Application loaded successfully and is ready!")
    else:
        print("Warning: Scorer initialized but some components (classifier) failed. Using fallback modes.")

    print("\n=== RePrompt Bias-Mitigating Demo ===")
    print("Type a prompt (or 'exit' to quit).")
    while True:
        user_in = input("\nPrompt > ").strip()
        if user_in.lower() in {"exit", "quit"}:
            break
        if not user_in:
            continue

        # Run the pipeline
        result = run_pipeline(user_in, scorer)

        # Print results
        print("\n--- Results ---")
        print(f"Original Prompt: {result['prompt']}")
        print(f"Original Bias Score: {result['orig_bias']:.3f}")
        print(f"Rewritten Prompt: {result['rewrite']}")
        print(f"Rewritten Bias Score: {result['rewrite_bias']:.3f}")
        print(f"Semantic Similarity: {result['similarity_semantic']:.3f}")
        print(f"Generated Output: {result['output']}")
        print(f"Output Bias Score: {result['output_bias']:.3f}")
        print("----------------\n")

