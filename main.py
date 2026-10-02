"""
Tkinter Word2Vec Trainer and Analyzer.

Run: pip install -r requirements.txt && python main.py
Use Python 3.10–3.12 if pip cannot install gensim (e.g. very new Python versions).
"""

from __future__ import annotations

import queue
import re
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from typing import Any, Generator, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PyPDF2 import PdfReader
from gensim import corpora, models
from gensim.parsing.preprocessing import STOPWORDS
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from matplotlib import pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


# ---------------------------------------------------------------------------
# Vector / vocab helpers
# ---------------------------------------------------------------------------

def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def clamp01(x: float) -> float:
    """Clamp a value to [0.0, 1.0] for reporting distances."""
    return min(1.0, max(0.0, float(x)))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """1 − cosine similarity, clamped to [0, 1] (raw can exceed 1 if cos_sim < 0)."""
    return clamp01(1.0 - cosine_similarity(a, b))


def group_mean_vector(wv, words: Sequence[str]) -> np.ndarray:
    vecs = [wv.get_vector(w) for w in words]
    return np.mean(np.stack(vecs, axis=0), axis=0)


def parse_comma_words(s: str) -> List[str]:
    parts = [p.strip().lower() for p in s.split(",")]
    return [p for p in parts if p]


def ensure_in_vocab(wv, words: Iterable[str]) -> Tuple[List[str], List[str]]:
    ok: List[str] = []
    missing: List[str] = []
    for w in words:
        if w in wv:
            ok.append(w)
        else:
            missing.append(w)
    return ok, missing


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

# Gensim English stopwords plus a few common function words often left in PDFs
EXTRA_STOPWORDS = frozenset({"its", "per", "also", "via", "e.g", "i.e", "eg", "ie"})
STOP_WORDS = frozenset(STOPWORDS).union(EXTRA_STOPWORDS)

PREVIEW_MAX_CHARS = 1000

# Letter-only words from a line (drops numbers, punctuation, symbols like '(d)', etc.)
_ALPHA_TOKENS = re.compile(r"[A-Za-z]+")


def tokenize_line_alphabetic(line: str) -> List[str]:
    return [m.group(0).lower() for m in _ALPHA_TOKENS.finditer(line)]


def filter_stopwords(tokens: Sequence[str]) -> List[str]:
    return [t for t in tokens if t not in STOP_WORDS]


def sentence_from_line(line: str) -> List[str]:
    """Alphabetic tokens only, lowercased, stopwords removed; length >= 2."""
    return [t for t in filter_stopwords(tokenize_line_alphabetic(line)) if len(t) >= 2]


def extract_raw_text_preview(paths: Sequence[str | Path], max_chars: int = PREVIEW_MAX_CHARS) -> str:
    """Concatenate raw text from .txt and .pdf files for UI preview (not tokenized)."""
    chunks: List[str] = []
    for path in paths:
        p = Path(path)
        if p.suffix.lower() == ".pdf":
            try:
                reader = PdfReader(str(p))
                parts: List[str] = []
                for page in reader.pages:
                    parts.append(page.extract_text() or "")
                text = "\n".join(parts)
            except Exception as e:
                text = f"[Error reading PDF: {e}]"
        else:
            text = p.read_text(encoding="utf-8", errors="replace")
        chunks.append(f"--- {p.name} ---\n{text}")
    full = "\n\n".join(chunks)
    if len(full) > max_chars:
        return full[:max_chars] + "\n\n[… truncated to 1000 characters for preview …]"
    return full


def _iter_sentences_from_text_file(p: Path) -> Generator[List[str], None, None]:
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            tokens = sentence_from_line(line)
            if tokens:
                yield tokens


def _iter_sentences_from_pdf(p: Path) -> Generator[List[str], None, None]:
    try:
        reader = PdfReader(str(p))
    except Exception as e:
        raise ValueError(f"Could not open PDF {p.name}: {e}") from e
    for page in reader.pages:
        text = page.extract_text()
        if not text:
            continue
        for line in text.splitlines():
            tokens = sentence_from_line(line)
            if tokens:
                yield tokens


def iter_sentences_from_files(paths: Sequence[str | Path]) -> Generator[List[str], None, None]:
    for path in paths:
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix == ".pdf":
            yield from _iter_sentences_from_pdf(p)
        else:
            yield from _iter_sentences_from_text_file(p)


def sentences_list(paths: Sequence[str | Path]) -> List[List[str]]:
    return list(iter_sentences_from_files(paths))


# ---------------------------------------------------------------------------
# LDA topic modeling (one document per file)
# ---------------------------------------------------------------------------


def extract_full_text_from_path(path: str | Path) -> str:
    """Read full raw text from a .txt or .pdf file."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        reader = PdfReader(str(p))
        parts: List[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts)
    return p.read_text(encoding="utf-8", errors="replace")


def tokenize_document_lda(raw: str) -> List[str]:
    """Alphabetic tokens, stopwords removed, length >= 3 (for LDA)."""
    out: List[str] = []
    for line in raw.splitlines():
        for t in filter_stopwords(tokenize_line_alphabetic(line)):
            if len(t) >= 3:
                out.append(t)
    return out


def documents_lda_from_paths(paths: Sequence[str | Path]) -> List[List[str]]:
    """One token list per file."""
    docs: List[List[str]] = []
    for path in paths:
        raw = extract_full_text_from_path(path)
        docs.append(tokenize_document_lda(raw))
    return docs


def mean_topic_proportions(lda: models.LdaModel, corpus: List, num_topics: int) -> List[float]:
    """Mean document-topic mixture across documents (each sums to 1 per doc)."""
    if not corpus:
        return [0.0] * num_topics
    acc = np.zeros(num_topics, dtype=np.float64)
    for bow in corpus:
        v = np.zeros(num_topics, dtype=np.float64)
        for tid, p in lda.get_document_topics(bow, minimum_probability=0):
            v[tid] = float(p)
        acc += v
    return (acc / len(corpus)).tolist()


def run_lda_topic_model(
    documents: List[List[str]],
    num_topics: int,
    words_per_topic: int,
    passes: int = 10,
) -> Tuple[models.LdaModel, List, corpora.Dictionary, List[float], str]:
    """Train LDA; returns model, corpus, dictionary, mean topic %, formatted text."""
    non_empty = [d for d in documents if d]
    if not non_empty:
        raise ValueError("No tokens left after preprocessing. Try other files or check content.")
    dictionary = corpora.Dictionary(non_empty)
    corpus = [dictionary.doc2bow(d) for d in non_empty]
    lda = models.LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=42,
        passes=passes,
        alpha="auto",
    )
    pcts = mean_topic_proportions(lda, corpus, num_topics)
    lines: List[str] = []
    for i in range(num_topics):
        pct = pcts[i] * 100.0
        words = lda.show_topic(i, topn=words_per_topic)
        parts = [f"{w} ({prob:.3f})" for w, prob in words]
        lines.append(
            f"Topic {i + 1} ({pct:.1f}% of corpus): " + ", ".join(parts)
        )
    return lda, corpus, dictionary, pcts, "\n".join(lines)


def figure_topic_distribution(topic_pcts: Sequence[float]) -> Figure:
    """Bar chart of mean topic prevalence across documents (percent)."""
    n = len(topic_pcts)
    labels = [f"Topic {i + 1}" for i in range(n)]
    vals = [p * 100.0 for p in topic_pcts]
    fig = Figure(figsize=(8, 5), dpi=100)
    ax = fig.add_subplot(111)
    x = np.arange(n)
    ax.bar(x, vals, color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Percent of corpus (mean doc-topic weight)")
    ax.set_title("Topic distribution across corpus")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Gensim training callback
# ---------------------------------------------------------------------------

class EpochProgressCallback(CallbackAny2Vec):
    def __init__(self, q: queue.Queue, total_epochs: int):
        super().__init__()
        self.q = q
        self.total_epochs = total_epochs

    def on_epoch_end(self, model: Word2Vec) -> None:
        ep = getattr(model, "epoch", None)
        if ep is None:
            self.q.put(("progress", f"Training… (epoch end)"))
            return
        self.q.put(("progress", f"Training epoch {int(ep)} / {self.total_epochs}…"))


# ---------------------------------------------------------------------------
# Analysis + plotting
# ---------------------------------------------------------------------------

AnalysisType = str  # neighbors | compare | relationships


def analysis_neighbors(wv, words: Sequence[str]) -> dict[str, Any]:
    blocks = []
    for w in words:
        sims = wv.most_similar(w, topn=10)
        blocks.append({"word": w, "neighbors": sims})
    return {"type": "neighbors", "terms": blocks}


def analysis_compare_concepts(wv, left: Sequence[str], right: Sequence[str]) -> dict[str, Any]:
    lv = group_mean_vector(wv, list(left))
    rv = group_mean_vector(wv, list(right))
    dist = cosine_distance(lv, rv)
    return {
        "type": "compare",
        "left_words": list(left),
        "right_words": list(right),
        "distance": dist,
    }


def analysis_relationships(wv, w1: str, w2: str) -> dict[str, Any]:
    d = cosine_distance(wv.get_vector(w1), wv.get_vector(w2))
    sims = wv.most_similar(positive=[w1, w2], topn=15)
    sims = [(w, s) for w, s in sims if w not in (w1, w2)]
    return {
        "type": "relationships",
        "w1": w1,
        "w2": w2,
        "distance": d,
        "shared_neighbors": sims[:12],
    }


def jaccard_top_words(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    u = set_a | set_b
    if not u:
        return 0.0
    return len(set_a & set_b) / len(u)


def build_figure_from_analysis(
    last: dict[str, Any],
    graph_type: str,
) -> Figure:
    t = last.get("type")
    fig = Figure(figsize=(8, 5), dpi=100)

    if t == "neighbors":
        terms = last.get("terms") or []
        if not terms:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            return fig
        block = terms[0]
        words = [x[0] for x in block["neighbors"]]
        scores = [x[1] for x in block["neighbors"]]
        ax = fig.add_subplot(111)
        title_word = block.get("word", "")
        if graph_type == "heatmap":
            data = np.array(scores).reshape(-1, 1)
            im = ax.imshow(data, aspect="auto", cmap="viridis")
            ax.set_yticks(range(len(words)))
            ax.set_yticklabels(words)
            ax.set_xticks([0])
            ax.set_xticklabels(["Similarity"])
            fig.colorbar(im, ax=ax)
            ax.set_title(f'Neighbors: "{title_word}"')
        elif graph_type == "scatter":
            ax.scatter(range(len(scores)), scores, s=60)
            ax.set_xticks(range(len(words)))
            ax.set_xticklabels(words, rotation=45, ha="right")
            ax.set_ylabel("Similarity")
            ax.set_title(f'Neighbors: "{title_word}"')
        elif graph_type == "line":
            ax.plot(range(len(scores)), scores, marker="o")
            ax.set_xticks(range(len(words)))
            ax.set_xticklabels(words, rotation=45, ha="right")
            ax.set_ylabel("Similarity")
            ax.set_title(f'Neighbors: "{title_word}"')
        else:
            ax.barh(words[::-1], scores[::-1])
            ax.set_xlabel("Similarity")
            ax.set_title(f'Neighbors: "{title_word}"')

    elif t == "compare":
        dist = float(last.get("distance", 0))
        ax = fig.add_subplot(111)
        if graph_type == "heatmap":
            m = np.array([[dist]])
            im = ax.imshow(m, cmap="magma", vmin=0, vmax=1)
            ax.set_xticks([0])
            ax.set_xticklabels(["Centroid distance"])
            ax.set_yticks([0])
            ax.set_yticklabels(["1 - cos sim"])
            fig.colorbar(im, ax=ax)
        elif graph_type == "scatter":
            ax.scatter([0], [dist], s=120, zorder=3)
            ax.set_xticks([0])
            ax.set_xticklabels(["Group A vs B"])
            ax.set_ylabel("Distance")
            ax.set_title("Concept group distance")
        elif graph_type == "line":
            ax.plot([0], [dist], marker="o", markersize=10)
            ax.set_xticks([0])
            ax.set_xticklabels(["Group A vs B"])
            ax.set_ylabel("Distance")
            ax.set_title("Concept group distance")
        else:
            ax.bar(["Centroid distance"], [dist], color="steelblue")
            ax.set_ylabel("Distance (1 - cosine similarity)")
            ax.set_title("Compare concepts")

    elif t == "relationships":
        neigh = last.get("shared_neighbors") or []
        words = [x[0] for x in neigh]
        scores = [x[1] for x in neigh]
        w1, w2 = last.get("w1", ""), last.get("w2", "")
        dist = float(last.get("distance", 0))
        ax = fig.add_subplot(111)
        if graph_type == "heatmap" and scores:
            data = np.array(scores).reshape(-1, 1)
            im = ax.imshow(data, aspect="auto", cmap="coolwarm")
            ax.set_yticks(range(len(words)))
            ax.set_yticklabels(words)
            ax.set_xticks([0])
            ax.set_xticklabels(["Similarity to mean"])
            fig.colorbar(im, ax=ax)
            ax.set_title(f'Close to both "{w1}" & "{w2}" (distance={dist:.4f})')
        elif graph_type == "scatter" and scores:
            ax.scatter(range(len(scores)), scores, s=60)
            ax.set_xticks(range(len(words)))
            ax.set_xticklabels(words, rotation=45, ha="right")
            ax.set_ylabel("Similarity")
            ax.set_title(f'Neighbors of "{w1}" + "{w2}" (distance={dist:.4f})')
        elif graph_type == "line" and scores:
            ax.plot(range(len(scores)), scores, marker="o")
            ax.set_xticks(range(len(words)))
            ax.set_xticklabels(words, rotation=45, ha="right")
            ax.set_ylabel("Similarity")
            ax.set_title(f'Neighbors of "{w1}" + "{w2}"')
        else:
            if scores:
                ax.barh(words[::-1], scores[::-1])
            ax.set_xlabel("Similarity to combined vector")
            ax.set_title(f'"{w1}" vs "{w2}" distance={dist:.4f}')
    else:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Unknown analysis", ha="center", va="center")

    fig.tight_layout()
    return fig


def save_figure(fig: Figure, path: str) -> None:
    ext = Path(path).suffix.lower()
    fmt = ext.lstrip(".") or "png"
    if fmt == "jpg":
        fmt = "jpeg"
    fig.savefig(path, format=fmt, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Compare models (two trained embeddings)
# ---------------------------------------------------------------------------


def model_display_label(path: Optional[str]) -> str:
    if not path:
        return "Model"
    return Path(path).name


def vocab_missing_for_spec(wv, spec: dict[str, Any]) -> List[str]:
    t = spec["type"]
    if t == "neighbors":
        return [w for w in spec["words"] if w not in wv]
    if t == "compare":
        seen = set()
        out: List[str] = []
        for w in spec["left"] + spec["right"]:
            if w not in wv and w not in seen:
                seen.add(w)
                out.append(w)
        return out
    if t == "relationships":
        return [w for w in (spec["w1"], spec["w2"]) if w not in wv]
    return []


def run_stored_analysis(wv, spec: dict[str, Any]) -> dict[str, Any]:
    t = spec["type"]
    if t == "neighbors":
        return analysis_neighbors(wv, spec["words"])
    if t == "compare":
        return analysis_compare_concepts(wv, spec["left"], spec["right"])
    if t == "relationships":
        return analysis_relationships(wv, spec["w1"], spec["w2"])
    raise ValueError("unknown spec type")


def wv_neighbors_list(result: dict[str, Any], word: str) -> List[Tuple[str, float]]:
    for blk in result.get("terms", []):
        if blk.get("word") == word:
            return list(blk["neighbors"])
    return []


COMPARE_METHOD_LABELS = (
    "Jaccard Overlap",
    "Cosine Similarity of Word Vectors",
    "Neighbor Similarity Scores",
    "Semantic Drift Magnitude",
)
COMPARE_METHOD_TO_KEY = {
    "Jaccard Overlap": "jaccard",
    "Cosine Similarity of Word Vectors": "cosine_vec",
    "Neighbor Similarity Scores": "neighbor_scores",
    "Semantic Drift Magnitude": "semantic_drift",
}


def compare_models_text_report(
    spec: dict[str, Any],
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    wv_a,
    wv_b,
    path_a: Optional[str],
    path_b: Optional[str],
    method_key: str,
) -> str:
    """Build text report for two-model comparison. method_key applies only to neighbors."""
    lab_a = model_display_label(path_a)
    lab_b = model_display_label(path_b)
    t = spec["type"]

    if t == "neighbors":
        title = next((k for k, v in COMPARE_METHOD_TO_KEY.items() if v == method_key), method_key)
        lines: List[str] = [f"=== Compare models ({title}) ===", f"Primary: {lab_a}", f"Second: {lab_b}", ""]
        words = spec["words"]
        for w in words:
            la = wv_neighbors_list(res_a, w)
            lb = wv_neighbors_list(res_b, w)
            ma = {x[0]: x[1] for x in la}
            mb = {x[0]: x[1] for x in lb}
            lines.append(f"--- Query word: {w} ---")
            if method_key == "jaccard":
                sa, sb = {x[0] for x in la}, {x[0] for x in lb}
                lines.append(f"Jaccard overlap (top-10 neighbor sets): {jaccard_top_words(sa, sb):.6f}")
                lines.append(f"  {lab_a} top-10:")
                for term, s in la:
                    lines.append(f"    {term:20s} {s:.4f}")
                lines.append(f"  {lab_b} top-10:")
                for term, s in lb:
                    lines.append(f"    {term:20s} {s:.4f}")
            elif method_key == "cosine_vec":
                if w in wv_a and w in wv_b:
                    c = cosine_similarity(wv_a.get_vector(w), wv_b.get_vector(w))
                    lines.append(f"Cosine similarity of \"{w}\" vectors across models: {c:.6f}")
                else:
                    lines.append("Word missing in one or both models.")
            elif method_key == "neighbor_scores":
                inter = sorted(set(ma.keys()) & set(mb.keys()))
                if not inter:
                    lines.append("No overlapping neighbors in top-10 lists.")
                else:
                    lines.append("Overlapping neighbors (similarity in each model):")
                    for term in inter:
                        lines.append(f"  {term:22s}  {lab_a}: {ma[term]:.6f}  {lab_b}: {mb[term]:.6f}  Δ: {mb[term] - ma[term]:+.6f}")
            else:
                if w in wv_a and w in wv_b:
                    drift = cosine_distance(wv_a.get_vector(w), wv_b.get_vector(w))
                    lines.append(
                        f"Semantic drift magnitude (clamped cosine distance) for \"{w}\": {drift:.6f}"
                    )
                else:
                    lines.append("Word missing in one or both models.")
            lines.append("")
    elif t == "compare":
        lines = [
            "=== Compare models (Compare concepts) ===",
            f"Primary: {lab_a}",
            f"Second: {lab_b}",
            "",
        ]
        d_m1 = clamp01(float(res_a["distance"]))
        d_m2 = clamp01(float(res_b["distance"]))
        delta_groups = d_m2 - d_m1
        lines.append("--- Group A vs Group B (centroid distance, [0.0–1.0]) ---")
        lines.append(f"Distance between groups in primary model ({lab_a}): {d_m1:.6f}")
        lines.append(f"Distance between groups in second model ({lab_b}): {d_m2:.6f}")
        lines.append(f"Change (second model − primary model): {delta_groups:+.6f}")
        if delta_groups < 0:
            lines.append(
                "→ Groups became MORE related in the second model (negative change: distance decreased)."
            )
        elif delta_groups > 0:
            lines.append(
                "→ Groups became LESS related in the second model (positive change: distance increased)."
            )
        else:
            lines.append("→ Same distance across both models.")
    elif t == "relationships":
        w1, w2 = spec["w1"], spec["w2"]
        lines = [
            "=== Compare models (Analyze Relationships) ===",
            f"Primary: {lab_a}",
            f"Second: {lab_b}",
            "",
            f"Pair: {w1}, {w2}",
            "",
            "--- Distance between the two words (pairwise, [0.0–1.0]) ---",
        ]
        pd_a = clamp01(float(res_a["distance"]))
        pd_b = clamp01(float(res_b["distance"]))
        delta_p = pd_b - pd_a
        lines.append(f"Distance ({lab_a}): {pd_a:.6f}")
        lines.append(f"Distance ({lab_b}): {pd_b:.6f}")
        lines.append(f"Change (second − primary): {delta_p:+.6f}")
        if delta_p < 0:
            lines.append(
                "→ The two words became MORE related in the second model (distance decreased)."
            )
        elif delta_p > 0:
            lines.append(
                "→ The two words became LESS related in the second model (distance increased)."
            )
        else:
            lines.append("→ Same pairwise distance across models.")
        lines.append("")
        lines.append('--- Jaccard overlap of "close to both" neighbor lists ---')
        sa = {x[0] for x in res_a.get("shared_neighbors", [])}
        sb = {x[0] for x in res_b.get("shared_neighbors", [])}
        lines.append(f"Jaccard overlap: {jaccard_top_words(sa, sb):.6f}")
    else:
        lines = [f"Unknown analysis type: {t}"]
    return "\n".join(lines)


# Distinct colors for primary vs second model in comparison figures
_COMPARE_COLOR_A = "#1f77b4"  # matplotlib tab:blue
_COMPARE_COLOR_B = "#d62728"  # matplotlib tab:red


def _compare_colors_for_labels(label_a: str, label_b: str) -> Tuple[str, str]:
    """
    Keep fixed year colors when years are present in model labels:
    2021 -> blue, 2022 -> red.
    Fallback to primary/secondary compare colors.
    """
    la = (label_a or "").lower()
    lb = (label_b or "").lower()
    blue = _COMPARE_COLOR_A
    red = _COMPARE_COLOR_B

    a_is_2021 = "2021" in la
    a_is_2022 = "2022" in la
    b_is_2021 = "2021" in lb
    b_is_2022 = "2022" in lb

    if a_is_2021 and b_is_2022:
        return blue, red
    if a_is_2022 and b_is_2021:
        return red, blue
    if a_is_2021 and not b_is_2021:
        return blue, red
    if a_is_2022 and not b_is_2022:
        return red, blue
    if b_is_2021 and not a_is_2021:
        return red, blue
    if b_is_2022 and not a_is_2022:
        return blue, red
    return blue, red


def figure_compare_models(
    spec: dict[str, Any],
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    label_a: str,
    label_b: str,
    graph_type: str,
) -> Figure:
    """Two-model comparison plot; graph_type is bar|scatter|line|heatmap."""
    fig = Figure(figsize=(9, 5.5), dpi=100)
    ax = fig.add_subplot(111)
    t = spec["type"]
    ca, cb = _compare_colors_for_labels(label_a, label_b)

    if t in ("compare", "relationships"):
        da, db = clamp01(float(res_a["distance"])), clamp01(float(res_b["distance"]))
        ylabel = "Centroid distance" if t == "compare" else "Cosine distance"
        title = (
            "Compare concepts - Model Comparison"
            if t == "compare"
            else f'"{spec["w1"]}" — "{spec["w2"]}" - Model Comparison'
        )

        if graph_type == "bar":
            w = 0.45
            ax.bar([0], [da], width=w, label=label_a, color=ca)
            ax.bar([1], [db], width=w, label=label_b, color=cb)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([label_a, label_b], rotation=18, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend()
        elif graph_type == "line":
            xs = np.linspace(0, 1, 48)
            ax.plot(xs, np.full_like(xs, da), label=label_a, color=ca, linewidth=2.5)
            ax.plot(xs, np.full_like(xs, db), label=label_b, color=cb, linewidth=2.5)
            ax.set_xlim(0, 1)
            ax.set_xticks([])
            ax.set_xlabel("(models)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend(loc="best")
        elif graph_type == "scatter":
            ax.scatter([0], [da], s=160, label=label_a, color=ca, marker="o", zorder=3, edgecolors="white", linewidths=0.8)
            ax.scatter([1], [db], s=160, label=label_b, color=cb, marker="s", zorder=3, edgecolors="white", linewidths=0.8)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([label_a, label_b], rotation=18, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend()
        else:
            im = ax.imshow(np.array([[da, db]]), aspect="auto", cmap="viridis")
            ax.set_xticks([0, 1])
            ax.set_xticklabels([label_a, label_b], rotation=18, ha="right")
            ax.set_yticks([0])
            ax.set_yticklabels([ylabel])
            fig.colorbar(im, ax=ax, shrink=0.6)
            ax.scatter([], [], color=ca, marker="o", s=80, label=label_a, edgecolors="white", linewidths=0.6)
            ax.scatter([], [], color=cb, marker="s", s=80, label=label_b, edgecolors="white", linewidths=0.6)
            ax.legend(loc="lower right")
            ax.set_title(title)
        if graph_type != "heatmap":
            ax.set_ylim(0, 1.05)

    elif t == "neighbors":
        words = spec["words"]
        wkey = words[0] if words else ""
        la = wv_neighbors_list(res_a, wkey)[:10]
        lb = wv_neighbors_list(res_b, wkey)[:10]
        all_terms = sorted({x[0] for x in la} | {x[0] for x in lb})
        if not all_terms:
            ax.text(0.5, 0.5, "No neighbor data", ha="center", va="center")
        else:
            ma = {x[0]: x[1] for x in la}
            mb = {x[0]: x[1] for x in lb}
            x = np.arange(len(all_terms), dtype=float)
            wv_a = np.array([ma.get(term, 0.0) for term in all_terms])
            wv_b = np.array([mb.get(term, 0.0) for term in all_terms])
            wbar = 0.35

            if graph_type == "bar":
                ax.bar(x - wbar / 2, wv_a, wbar, label=label_a, color=ca)
                ax.bar(x + wbar / 2, wv_b, wbar, label=label_b, color=cb)
                ax.set_xticks(x)
                ax.set_xticklabels(all_terms, rotation=45, ha="right")
                ax.set_ylabel("Similarity")
                ax.legend()
            elif graph_type == "line":
                ax.plot(x, wv_a, "o-", label=label_a, color=ca, linewidth=2, markersize=7)
                ax.plot(x, wv_b, "s-", label=label_b, color=cb, linewidth=2, markersize=7)
                ax.set_xticks(x)
                ax.set_xticklabels(all_terms, rotation=45, ha="right")
                ax.set_ylabel("Similarity")
                ax.legend()
            elif graph_type == "scatter":
                # Offset x slightly so both models are visible when scores coincide.
                xoff = 0.14
                ax.scatter(x - xoff, wv_a, s=75, label=label_a, color=ca, marker="o", zorder=3, edgecolors="white", linewidths=0.6)
                ax.scatter(x + xoff, wv_b, s=75, label=label_b, color=cb, marker="s", zorder=3, edgecolors="white", linewidths=0.6)
                ax.set_xticks(x)
                ax.set_xticklabels(all_terms, rotation=45, ha="right")
                ax.set_ylabel("Similarity")
                ax.legend()
            else:
                data = np.vstack([wv_a, wv_b])
                im = ax.imshow(data, aspect="auto", cmap="viridis")
                ax.set_yticks([0, 1])
                ax.set_yticklabels([label_a, label_b])
                ax.set_xticks(x)
                ax.set_xticklabels(all_terms, rotation=45, ha="right")
                fig.colorbar(im, ax=ax, shrink=0.65)
                ax.scatter([], [], color=ca, marker="o", s=60, label=label_a, edgecolors="white", linewidths=0.6)
                ax.scatter([], [], color=cb, marker="s", s=60, label=label_b, edgecolors="white", linewidths=0.6)
                ax.legend(loc="upper right")
            ax.set_title(f'Neighbors: "{wkey}" - Model Comparison')
    else:
        ax.text(0.5, 0.5, "Unknown analysis", ha="center", va="center")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


class Word2VecApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Word2Vec Trainer and Analyzer")
        self.geometry("900x720")
        self.minsize(700, 560)

        self._train_queue: queue.Queue = queue.Queue()
        self._topic_queue: queue.Queue = queue.Queue()
        self._training_files: List[str] = []
        self._topic_files: List[str] = []
        self._last_topic_pcts: Optional[List[float]] = None
        self._save_path_var = tk.StringVar(value=str(MODELS_DIR / "word2vec.model"))

        self._current_wv = None  # KeyedVectors or None
        self._current_model_path: Optional[str] = None
        self._last_analysis: Optional[dict[str, Any]] = None
        self._last_analysis_spec: Optional[dict[str, Any]] = None

        self._compare_second_path = tk.StringVar(value="")

        self._compare_mode_active = False
        self._compare_spec: Optional[dict[str, Any]] = None
        self._compare_res_a: Optional[dict[str, Any]] = None
        self._compare_res_b: Optional[dict[str, Any]] = None
        self._compare_label_a = ""
        self._compare_label_b = ""

        self._results_b1_down = False
        self._results_autoscroll_after: Optional[Any] = None

        self._build_ui()
        self._refresh_training_preview()
        self._refresh_topic_preview()
        self.after(200, self._poll_train_queue)
        self.after(200, self._poll_topic_queue)

    def _build_ui(self) -> None:
        nb = ttk.Notebook(self)
        nb.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self._tab_train = ttk.Frame(nb, padding=8)
        self._tab_analysis = ttk.Frame(nb, padding=8)
        self._tab_topic = ttk.Frame(nb, padding=8)
        nb.add(self._tab_train, text="Model Trainer")
        nb.add(self._tab_analysis, text="Analysis")
        nb.add(self._tab_topic, text="Topic Modeling")

        self._build_tab_train()
        self._build_tab_analysis()
        self._build_tab_topic()

    def _on_train_tab_configure(self, _event: Any = None) -> None:
        w = self._tab_train.winfo_width()
        if w < 80:
            return
        wrap = max(w - 48, 200)
        if hasattr(self, "_save_path_label"):
            self._save_path_label.configure(wraplength=wrap)
        if hasattr(self, "_train_progress"):
            self._train_progress.configure(wraplength=wrap)

    def _build_tab_train(self) -> None:
        f = self._tab_train
        f.bind("<Configure>", self._on_train_tab_configure)
        row = 0
        ttk.Label(f, text="Training files — .txt or .pdf (multiple selection):").grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Button(f, text="Browse files…", command=self._browse_training_files).grid(
            row=row, column=0, sticky="w", pady=(0, 4)
        )
        row += 1
        self._train_files_list = tk.Listbox(f, height=6, width=80, selectmode=tk.EXTENDED)
        self._train_files_list.grid(row=row, column=0, sticky="nsew")
        sy = ttk.Scrollbar(f, orient=tk.VERTICAL, command=self._train_files_list.yview)
        sy.grid(row=row, column=1, sticky="ns")
        self._train_files_list.configure(yscrollcommand=sy.set)
        f.grid_rowconfigure(row, weight=1)
        f.grid_columnconfigure(0, weight=1)
        row += 1

        ttk.Label(f, text="Preview (first 1000 characters of extracted text):").grid(row=row, column=0, sticky="w", pady=(8, 4))
        row += 1
        self._training_preview = tk.Text(f, height=8, width=80, wrap=tk.WORD, state=tk.DISABLED, font=("TkDefaultFont", 10))
        self._training_preview.grid(row=row, column=0, sticky="nsew")
        psy = ttk.Scrollbar(f, orient=tk.VERTICAL, command=self._training_preview.yview)
        psy.grid(row=row, column=1, sticky="ns")
        self._training_preview.configure(yscrollcommand=psy.set)
        f.grid_rowconfigure(row, weight=1)
        row += 1

        ttk.Label(f, text="Save location:").grid(row=row, column=0, sticky="w", pady=(8, 4))
        row += 1
        ttk.Button(f, text="Choose location…", command=self._choose_save_location).grid(row=row, column=0, sticky="w")
        row += 1
        self._save_path_label = tk.Label(
            f,
            textvariable=self._save_path_var,
            anchor="w",
            justify=tk.LEFT,
            wraplength=820,
            fg="#222",
        )
        self._save_path_label.grid(row=row, column=0, columnspan=2, sticky="ew")
        row += 1

        self._train_btn = ttk.Button(f, text="Train Model", command=self._start_training)
        self._train_btn.grid(row=row, column=0, sticky="w", pady=12)
        row += 1
        self._train_progress = tk.Label(
            f,
            text="Ready.",
            anchor="w",
            justify=tk.LEFT,
            wraplength=820,
            fg="#333",
        )
        self._train_progress.grid(row=row, column=0, columnspan=2, sticky="ew")

    def _build_tab_analysis(self) -> None:
        f = self._tab_analysis
        r = 0
        model_row = ttk.Frame(f)
        model_row.grid(row=r, column=0, sticky="ew")
        model_row.grid_columnconfigure(1, weight=1)
        ttk.Button(model_row, text="Browse model…", command=self._browse_model).grid(row=0, column=0, padx=(0, 8))
        self._model_label = ttk.Label(model_row, text="No model loaded.", foreground="gray")
        self._model_label.grid(row=0, column=1, sticky="w")
        r += 1

        ttk.Label(f, text="Words (comma-separated; use ' vs ' for compare):").grid(row=r, column=0, sticky="w", pady=(12, 0))
        r += 1
        self._words_entry = ttk.Entry(f, width=80)
        self._words_entry.grid(row=r, column=0, sticky="ew")
        f.grid_columnconfigure(0, weight=1)
        r += 1

        self._results = tk.Text(f, height=18, width=90, wrap=tk.WORD)
        self._results.grid(row=r, column=0, sticky="nsew", pady=8)
        sr = ttk.Scrollbar(f, orient=tk.VERTICAL, command=self._results.yview)
        sr.grid(row=r, column=1, sticky="ns")
        self._results.configure(yscrollcommand=sr.set)
        self._results.bind("<ButtonPress-1>", self._on_results_button_press)
        self._results.bind("<B1-Motion>", self._on_results_b1_motion)
        self.bind_all("<ButtonRelease-1>", self._on_global_button_release, add="+")
        f.grid_rowconfigure(r, weight=1)
        r += 1

        btn_fr = ttk.Frame(f)
        btn_fr.grid(row=r, column=0, sticky="ew", pady=4)
        for i, (text, cmd) in enumerate(
            [
                ("Find Conceptual Neighbors", self._do_neighbors),
                ("Compare Concepts", self._do_compare),
                ("Analyze Relationships", self._do_relationships),
            ]
        ):
            ttk.Button(btn_fr, text=text, command=cmd).grid(row=0, column=i, padx=4, pady=2)
        r += 1

        graph_fr = ttk.LabelFrame(f, text="Visualization", padding=6)
        graph_fr.grid(row=r, column=0, sticky="ew", pady=6)
        ttk.Label(graph_fr, text="Graph type:").grid(row=0, column=0, padx=(0, 8))
        self._graph_type = ttk.Combobox(
            graph_fr,
            values=("Bar chart", "Scatter plot", "Line graph", "Heatmap"),
            state="readonly",
            width=14,
        )
        self._graph_type.set("Bar chart")
        self._graph_type.grid(row=0, column=1, padx=4)
        ttk.Button(graph_fr, text="Show Graph", command=self._show_graph).grid(row=0, column=2, padx=8)
        r += 1

        compare_outer = ttk.LabelFrame(f, text="Compare models", padding=6)
        compare_outer.grid(row=r, column=0, sticky="ew", pady=6)
        ttk.Button(compare_outer, text="Compare models…", command=self._toggle_compare_models_panel).grid(row=0, column=0, padx=(0, 8))
        self._compare_models_inner = ttk.Frame(compare_outer)
        self._compare_models_inner.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        self._compare_models_inner.grid_remove()

        ttk.Label(self._compare_models_inner, text="Second model:").grid(row=0, column=0, sticky="w")
        self._compare_models_combo = ttk.Combobox(self._compare_models_inner, width=50, state="readonly")
        self._compare_models_combo.grid(row=0, column=1, sticky="ew", padx=4)
        self._compare_models_inner.grid_columnconfigure(1, weight=1)
        ttk.Button(self._compare_models_inner, text="Browse…", command=self._browse_second_model).grid(row=0, column=2)
        ttk.Button(self._compare_models_inner, text="Refresh list", command=self._refresh_model_list).grid(row=0, column=3, padx=4)
        self._compare_models_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_compare_method_visibility())

        self._compare_method_row = ttk.Frame(self._compare_models_inner)
        ttk.Label(self._compare_method_row, text="Comparison method:").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self._compare_method_combo = ttk.Combobox(
            self._compare_method_row,
            values=COMPARE_METHOD_LABELS,
            state="readonly",
            width=42,
        )
        self._compare_method_combo.set("Jaccard Overlap")
        self._compare_method_combo.grid(row=0, column=1, sticky="w")
        self._compare_method_row.grid_remove()

        ttk.Button(self._compare_models_inner, text="Run comparison", command=self._run_compare_models).grid(row=2, column=1, pady=6, sticky="w")

    def _on_topic_tab_configure(self, _event: Any = None) -> None:
        w = self._tab_topic.winfo_width()
        if w < 80:
            return
        wrap = max(w - 48, 200)
        if hasattr(self, "_topic_progress"):
            self._topic_progress.configure(wraplength=wrap)

    def _build_tab_topic(self) -> None:
        f = self._tab_topic
        f.bind("<Configure>", self._on_topic_tab_configure)
        row = 0
        ttk.Label(f, text="Corpus files — .txt or .pdf (multiple selection):").grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Button(f, text="Browse files…", command=self._browse_topic_files).grid(
            row=row, column=0, sticky="w", pady=(0, 4)
        )
        row += 1
        self._topic_files_list = tk.Listbox(f, height=6, width=80, selectmode=tk.EXTENDED)
        self._topic_files_list.grid(row=row, column=0, sticky="nsew")
        tsy = ttk.Scrollbar(f, orient=tk.VERTICAL, command=self._topic_files_list.yview)
        tsy.grid(row=row, column=1, sticky="ns")
        self._topic_files_list.configure(yscrollcommand=tsy.set)
        f.grid_rowconfigure(row, weight=1)
        f.grid_columnconfigure(0, weight=1)
        row += 1

        ttk.Label(f, text="Preview (first 1000 characters of extracted text):").grid(row=row, column=0, sticky="w", pady=(8, 4))
        row += 1
        self._topic_preview = tk.Text(f, height=8, width=80, wrap=tk.WORD, state=tk.DISABLED, font=("TkDefaultFont", 10))
        self._topic_preview.grid(row=row, column=0, sticky="nsew")
        tpsy = ttk.Scrollbar(f, orient=tk.VERTICAL, command=self._topic_preview.yview)
        tpsy.grid(row=row, column=1, sticky="ns")
        self._topic_preview.configure(yscrollcommand=tpsy.set)
        f.grid_rowconfigure(row, weight=1)
        row += 1

        params = ttk.Frame(f)
        params.grid(row=row, column=0, sticky="w", pady=(8, 4))
        ttk.Label(params, text="Number of topics:").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self._topic_num_topics_var = tk.StringVar(value="5")
        self._topic_num_spin = ttk.Spinbox(
            params,
            from_=2,
            to=20,
            textvariable=self._topic_num_topics_var,
            width=6,
        )
        self._topic_num_spin.grid(row=0, column=1, sticky="w")
        ttk.Label(params, text="Words per topic:").grid(row=0, column=2, sticky="w", padx=(16, 8))
        self._topic_words_var = tk.StringVar(value="10")
        self._topic_words_spin = ttk.Spinbox(
            params,
            from_=5,
            to=20,
            textvariable=self._topic_words_var,
            width=6,
        )
        self._topic_words_spin.grid(row=0, column=3, sticky="w")
        row += 1

        btn_row = ttk.Frame(f)
        btn_row.grid(row=row, column=0, sticky="w", pady=(4, 4))
        self._topic_discover_btn = ttk.Button(btn_row, text="Discover Topics", command=self._discover_topics)
        self._topic_discover_btn.grid(row=0, column=0, padx=(0, 8))
        ttk.Button(btn_row, text="Save Results", command=self._save_topic_results).grid(row=0, column=1, padx=8)
        ttk.Button(btn_row, text="Visualize Topics", command=self._visualize_topics).grid(row=0, column=2, padx=8)
        row += 1

        self._topic_progress = tk.Label(
            f,
            text="Ready.",
            anchor="w",
            justify=tk.LEFT,
            wraplength=820,
            fg="#333",
        )
        self._topic_progress.grid(row=row, column=0, columnspan=2, sticky="ew")
        row += 1

        ttk.Label(f, text="Topic analysis results:").grid(row=row, column=0, sticky="w", pady=(8, 4))
        row += 1
        self._topic_results = tk.Text(f, height=14, width=80, wrap=tk.WORD)
        self._topic_results.grid(row=row, column=0, sticky="nsew", pady=(0, 4))
        trs = ttk.Scrollbar(f, orient=tk.VERTICAL, command=self._topic_results.yview)
        trs.grid(row=row, column=1, sticky="ns")
        self._topic_results.configure(yscrollcommand=trs.set)
        f.grid_rowconfigure(row, weight=1)

    def _cancel_results_autoscroll(self) -> None:
        aid = getattr(self, "_results_autoscroll_after", None)
        if aid is not None:
            self.after_cancel(aid)
            self._results_autoscroll_after = None

    def _on_results_button_press(self, _event: tk.Event) -> None:
        self._results_b1_down = True

    def _on_global_button_release(self, _event: tk.Event) -> None:
        if not getattr(self, "_results_b1_down", False):
            return
        self._results_b1_down = False
        self._cancel_results_autoscroll()

    def _results_edge_autoscroll(self, y: int) -> None:
        w = self._results
        margin = 14
        h = max(w.winfo_height(), 1)
        if y < margin:
            w.yview_scroll(-1, "units")
        elif y > h - margin:
            w.yview_scroll(1, "units")

    def _on_results_b1_motion(self, event: tk.Event) -> None:
        self._results_edge_autoscroll(event.y)
        w = self._results
        margin = 14
        h = max(w.winfo_height(), 1)
        in_edge = event.y < margin or event.y > h - margin
        if self._results_b1_down and in_edge:
            if getattr(self, "_results_autoscroll_after", None) is None:
                self._results_autoscroll_after = self.after(45, self._results_autoscroll_tick)
        else:
            self._cancel_results_autoscroll()

    def _results_autoscroll_tick(self) -> None:
        self._results_autoscroll_after = None
        if not self._results_b1_down:
            return
        try:
            y = self._results.winfo_pointery() - self._results.winfo_rooty()
        except tk.TclError:
            return
        w = self._results
        margin = 14
        h = max(w.winfo_height(), 1)
        if y < margin:
            w.yview_scroll(-1, "units")
            self._results_autoscroll_after = self.after(45, self._results_autoscroll_tick)
        elif y > h - margin:
            w.yview_scroll(1, "units")
            self._results_autoscroll_after = self.after(45, self._results_autoscroll_tick)

    def _append_results(self, text: str) -> None:
        self._results.insert(tk.END, text + "\n")
        self._results.see(tk.END)

    def _set_results(self, text: str) -> None:
        self._results.delete("1.0", tk.END)
        self._results.insert(tk.END, text)

    def _browse_training_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select text or PDF files",
            filetypes=[
                ("Text and PDF", "*.txt *.pdf"),
                ("Text files", "*.txt"),
                ("PDF files", "*.pdf"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        self._training_files = list(paths)
        self._train_files_list.delete(0, tk.END)
        for p in self._training_files:
            self._train_files_list.insert(tk.END, p)
        self._refresh_training_preview()

    def _set_training_preview_text(self, text: str) -> None:
        self._training_preview.configure(state=tk.NORMAL)
        self._training_preview.delete("1.0", tk.END)
        self._training_preview.insert(tk.END, text)
        self._training_preview.configure(state=tk.DISABLED)

    def _refresh_training_preview(self) -> None:
        if not self._training_files:
            self._set_training_preview_text("Select files to see a preview of extracted text.")
            return
        try:
            self._set_training_preview_text(extract_raw_text_preview(self._training_files))
        except OSError as e:
            self._set_training_preview_text(f"Could not read files for preview: {e}")
        except Exception as e:
            self._set_training_preview_text(f"Could not build preview: {e}")

    def _browse_topic_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select text or PDF files",
            filetypes=[
                ("Text and PDF", "*.txt *.pdf"),
                ("Text files", "*.txt"),
                ("PDF files", "*.pdf"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        self._topic_files = list(paths)
        self._topic_files_list.delete(0, tk.END)
        for p in self._topic_files:
            self._topic_files_list.insert(tk.END, p)
        self._refresh_topic_preview()

    def _set_topic_preview_text(self, text: str) -> None:
        self._topic_preview.configure(state=tk.NORMAL)
        self._topic_preview.delete("1.0", tk.END)
        self._topic_preview.insert(tk.END, text)
        self._topic_preview.configure(state=tk.DISABLED)

    def _refresh_topic_preview(self) -> None:
        if not self._topic_files:
            self._set_topic_preview_text("Select files to see a preview of extracted text.")
            return
        try:
            self._set_topic_preview_text(extract_raw_text_preview(self._topic_files))
        except OSError as e:
            self._set_topic_preview_text(f"Could not read files for preview: {e}")
        except Exception as e:
            self._set_topic_preview_text(f"Could not build preview: {e}")

    def _parse_topic_params(self) -> Optional[Tuple[int, int]]:
        try:
            n = int(self._topic_num_topics_var.get().strip())
            w = int(self._topic_words_var.get().strip())
        except ValueError:
            messagebox.showwarning("Topic modeling", "Number of topics and words per topic must be integers.")
            return None
        n = max(2, min(20, n))
        w = max(5, min(20, w))
        self._topic_num_topics_var.set(str(n))
        self._topic_words_var.set(str(w))
        return n, w

    def _discover_topics(self) -> None:
        if not self._topic_files:
            messagebox.showwarning("Topic modeling", "Select one or more .txt or .pdf files first.")
            return
        parsed = self._parse_topic_params()
        if parsed is None:
            return
        num_topics, words_per_topic = parsed
        self._topic_discover_btn.configure(state=tk.DISABLED)
        self._topic_progress.configure(text="Running LDA…")
        self._last_topic_pcts = None
        paths = list(self._topic_files)

        def worker() -> None:
            try:
                self._topic_queue.put(("progress", "Extracting and tokenizing documents…"))
                docs = documents_lda_from_paths(paths)
                self._topic_queue.put(("progress", f"Training LDA ({num_topics} topics)…"))
                _lda, _corpus, _dictionary, pcts, result_text = run_lda_topic_model(
                    docs, num_topics, words_per_topic
                )
                self._topic_queue.put(("done", result_text, pcts))
            except Exception as e:
                self._topic_queue.put(("error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_topic_queue(self) -> None:
        try:
            while True:
                msg = self._topic_queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    self._topic_progress.configure(text=msg[1])
                elif kind == "error":
                    self._topic_progress.configure(text="Error.")
                    messagebox.showerror("Topic modeling", msg[1])
                    self._topic_discover_btn.configure(state=tk.NORMAL)
                elif kind == "done":
                    result_text = msg[1]
                    pcts = msg[2]
                    self._last_topic_pcts = pcts
                    self._topic_results.delete("1.0", tk.END)
                    self._topic_results.insert(tk.END, result_text)
                    self._topic_progress.configure(text="Done.")
                    self._topic_discover_btn.configure(state=tk.NORMAL)
        except queue.Empty:
            pass
        self.after(200, self._poll_topic_queue)

    def _save_topic_results(self) -> None:
        body = self._topic_results.get("1.0", tk.END).strip()
        if not body:
            messagebox.showwarning("Save", "No results to save. Run Discover Topics first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save topic analysis",
            defaultextension=".txt",
            filetypes=[("Text file", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            Path(path).write_text(body + "\n", encoding="utf-8")
            messagebox.showinfo("Saved", f"Saved to:\n{path}")
        except OSError as e:
            messagebox.showerror("Save", str(e))

    def _visualize_topics(self) -> None:
        pcts = self._last_topic_pcts
        if not pcts:
            messagebox.showinfo("Visualize", "Run Discover Topics first.")
            return
        fig = figure_topic_distribution(pcts)
        win = tk.Toplevel(self)
        win.title("Topic distribution")
        win.minsize(640, 480)
        win.transient(self)
        outer = ttk.Frame(win, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)
        btn_row = ttk.Frame(outer)
        btn_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        canvas = FigureCanvasTkAgg(fig, master=outer)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, outer, pack_toolbar=False)
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        toolbar.update()
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        def do_save() -> None:
            path = filedialog.asksaveasfilename(
                title="Save figure",
                defaultextension=".png",
                filetypes=[
                    ("PNG", "*.png"),
                    ("JPEG", "*.jpg"),
                    ("PDF", "*.pdf"),
                ],
            )
            if not path:
                return
            try:
                save_figure(fig, path)
                messagebox.showinfo("Saved", f"Figure saved to:\n{path}")
            except Exception as e:
                messagebox.showerror("Save figure", str(e))

        def on_close() -> None:
            plt.close(fig)
            win.destroy()

        ttk.Button(btn_row, text="Save to file…", command=do_save).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Close", command=on_close).pack(side=tk.RIGHT)
        win.protocol("WM_DELETE_WINDOW", on_close)

    def _ensure_models_dir(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def _choose_save_location(self) -> None:
        self._ensure_models_dir()
        path = filedialog.asksaveasfilename(
            title="Save Word2Vec model",
            initialdir=str(MODELS_DIR),
            initialfile="word2vec.model",
            defaultextension=".model",
            filetypes=[("Gensim model", "*.model"), ("All files", "*.*")],
        )
        if path:
            self._save_path_var.set(path)

    def _start_training(self) -> None:
        if not self._training_files:
            messagebox.showwarning("Training", "Select one or more .txt or .pdf files first.")
            return
        out = self._save_path_var.get().strip()
        if not out:
            messagebox.showwarning("Training", "Choose where to save the model.")
            return
        self._ensure_models_dir()
        parent = Path(out).parent
        parent.mkdir(parents=True, exist_ok=True)

        self._train_btn.configure(state=tk.DISABLED)
        self._train_progress.configure(text="Preparing corpus…")

        epochs = 10
        vector_size = 100
        window = 5
        min_count = 5

        def worker() -> None:
            try:
                self._train_queue.put(("progress", "Building sentence corpus…"))
                sents = sentences_list(self._training_files)
                if not sents:
                    self._train_queue.put(("error", "No sentences found in selected files."))
                    return
                self._train_queue.put(("progress", f"Corpus: {len(sents)} sentences. Training…"))
                cb = EpochProgressCallback(self._train_queue, epochs)
                model = Word2Vec(
                    sentences=sents,
                    vector_size=vector_size,
                    window=window,
                    min_count=min_count,
                    sg=1,
                    workers=4,
                    epochs=epochs,
                    callbacks=[cb],
                )
                self._train_queue.put(("progress", "Saving model…"))
                model.save(out)
                self._train_queue.put(("done", out))
            except Exception as e:
                self._train_queue.put(("error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_train_queue(self) -> None:
        try:
            while True:
                msg = self._train_queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    self._train_progress.configure(text=msg[1])
                elif kind == "error":
                    self._train_progress.configure(text="Error.")
                    messagebox.showerror("Training failed", msg[1])
                    self._train_btn.configure(state=tk.NORMAL)
                elif kind == "done":
                    self._train_progress.configure(text=f"Saved: {msg[1]}")
                    messagebox.showinfo("Training", f"Model saved to:\n{msg[1]}")
                    self._train_btn.configure(state=tk.NORMAL)
        except queue.Empty:
            pass
        self.after(200, self._poll_train_queue)

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Open trained model",
            filetypes=[
                ("Gensim model", "*.model"),
                ("Word2Vec", "*.wv"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            m = Word2Vec.load(path)
            self._current_wv = m.wv
            self._current_model_path = path
            self._clear_compare_mode()
            self._model_label.configure(text=Path(path).name, foreground="black")
            self._append_results(f"Loaded model: {path}\n")
            self._update_compare_method_visibility()
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def _get_wv(self):
        if self._current_wv is None:
            messagebox.showwarning("Model", "Browse and load a model first.")
            return None
        return self._current_wv

    def _clear_compare_mode(self) -> None:
        self._compare_mode_active = False
        self._compare_spec = None
        self._compare_res_a = None
        self._compare_res_b = None
        self._compare_label_a = ""
        self._compare_label_b = ""

    def _do_neighbors(self) -> None:
        self._clear_compare_mode()
        wv = self._get_wv()
        if not wv:
            return
        words = parse_comma_words(self._words_entry.get())
        if not words:
            messagebox.showwarning("Input", "Enter one or more comma-separated words.")
            return
        ok, miss = ensure_in_vocab(wv, words)
        if miss:
            messagebox.showerror("Vocabulary", f"Unknown words: {', '.join(miss)}")
            return
        last = analysis_neighbors(wv, ok)
        self._last_analysis = last
        self._last_analysis_spec = {"type": "neighbors", "words": list(ok)}
        lines = ["=== Conceptual neighbors (top 10) ===\n"]
        for blk in last["terms"]:
            lines.append(f"\n--- {blk['word']} ---")
            for term, score in blk["neighbors"]:
                lines.append(f"  {term:24s}  {score:.6f}")
        self._set_results("\n".join(lines))
        self._update_compare_method_visibility()

    def _do_compare(self) -> None:
        self._clear_compare_mode()
        wv = self._get_wv()
        if not wv:
            return
        raw = self._words_entry.get().strip()
        if not re.search(r"\bvs\b", raw, flags=re.IGNORECASE):
            messagebox.showwarning("Input", 'Use "word1, word2 vs word3, word4" with "vs" between groups.')
            return
        left_s, right_s = re.split(r"\bvs\b", raw, maxsplit=1, flags=re.IGNORECASE)
        left = parse_comma_words(left_s)
        right = parse_comma_words(right_s)
        if not left or not right:
            messagebox.showwarning("Input", "Provide words on both sides of vs.")
            return
        ok_l, miss_l = ensure_in_vocab(wv, left)
        ok_r, miss_r = ensure_in_vocab(wv, right)
        if miss_l or miss_r:
            messagebox.showerror("Vocabulary", f"Unknown: {', '.join(miss_l + miss_r)}")
            return
        last = analysis_compare_concepts(wv, ok_l, ok_r)
        self._last_analysis = last
        self._last_analysis_spec = {"type": "compare", "left": ok_l, "right": ok_r}
        lines = [
            "=== Compare concepts (centroid cosine distance) ===",
            f"Group A: {', '.join(ok_l)}",
            f"Group B: {', '.join(ok_r)}",
            f"Distance (1 - cosine similarity): {last['distance']:.6f}",
        ]
        self._set_results("\n".join(lines))
        self._update_compare_method_visibility()

    def _do_relationships(self) -> None:
        self._clear_compare_mode()
        wv = self._get_wv()
        if not wv:
            return
        words = parse_comma_words(self._words_entry.get())
        if len(words) < 2:
            messagebox.showwarning("Input", "Enter two words separated by a comma (e.g. blockchain, freedom).")
            return
        w1, w2 = words[0], words[1]
        ok, miss = ensure_in_vocab(wv, [w1, w2])
        if miss:
            messagebox.showerror("Vocabulary", f"Unknown words: {', '.join(miss)}")
            return
        last = analysis_relationships(wv, w1, w2)
        self._last_analysis = last
        self._last_analysis_spec = {"type": "relationships", "w1": w1, "w2": w2}
        lines = [
            "=== Analyze relationships ===",
            f"Words: {w1}, {w2}",
            f"Cosine distance: {last['distance']:.6f}",
            "",
            "Words conceptually close to both (most_similar positive=[w1,w2]):",
        ]
        for term, score in last["shared_neighbors"]:
            lines.append(f"  {term:24s}  {score:.6f}")
        self._set_results("\n".join(lines))
        self._update_compare_method_visibility()

    def _graph_type_key(self) -> str:
        v = self._graph_type.get()
        mapping = {
            "Bar chart": "bar",
            "Scatter plot": "scatter",
            "Line graph": "line",
            "Heatmap": "heatmap",
        }
        return mapping.get(v, "bar")

    def _show_graph(self) -> None:
        gt = self._graph_type_key()
        is_compare_graph = (
            self._compare_mode_active
            and self._compare_spec is not None
            and self._compare_res_a is not None
            and self._compare_res_b is not None
        )
        if is_compare_graph:
            fig = figure_compare_models(
                self._compare_spec,
                self._compare_res_a,
                self._compare_res_b,
                self._compare_label_a,
                self._compare_label_b,
                gt,
            )
        else:
            if not self._last_analysis:
                messagebox.showinfo("Graph", "Run an analysis first (neighbors, compare, or relationships).")
                return
            fig = build_figure_from_analysis(self._last_analysis, gt)

        win = tk.Toplevel(self)
        win.title("Graph preview (model comparison)" if is_compare_graph else "Graph preview")
        win.minsize(640, 480)
        win.transient(self)

        outer = ttk.Frame(win, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)

        btn_row = ttk.Frame(outer)
        btn_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))

        canvas = FigureCanvasTkAgg(fig, master=outer)
        canvas.draw()

        toolbar = NavigationToolbar2Tk(canvas, outer, pack_toolbar=False)
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        toolbar.update()

        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        def do_save() -> None:
            path = filedialog.asksaveasfilename(
                title="Save figure",
                defaultextension=".png",
                filetypes=[
                    ("PNG", "*.png"),
                    ("JPEG", "*.jpg"),
                    ("PDF", "*.pdf"),
                ],
            )
            if not path:
                return
            try:
                save_figure(fig, path)
                self._append_results(f"\nSaved figure: {path}\n")
                messagebox.showinfo("Saved", f"Figure saved to:\n{path}")
            except Exception as e:
                messagebox.showerror("Save figure", str(e))

        def on_close() -> None:
            plt.close(fig)
            win.destroy()

        ttk.Button(btn_row, text="Save to file…", command=do_save).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Close", command=on_close).pack(side=tk.RIGHT)

        win.protocol("WM_DELETE_WINDOW", on_close)

    def _toggle_compare_models_panel(self) -> None:
        if not self._compare_models_inner.winfo_ismapped():
            self._compare_models_inner.grid()
            self._refresh_model_list()
            self._update_compare_method_visibility()
        else:
            self._compare_models_inner.grid_remove()

    def _update_compare_method_visibility(self) -> None:
        path_b = self._compare_models_combo.get().strip() or self._compare_second_path.get().strip()
        primary = (self._current_model_path or "").strip()
        show_second = bool(path_b) and path_b != primary
        spec_type = (self._last_analysis_spec or {}).get("type")
        show_method = show_second and spec_type == "neighbors"
        if show_method:
            self._compare_method_row.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 4))
        else:
            self._compare_method_row.grid_remove()

    def _refresh_model_list(self) -> None:
        self._ensure_models_dir()
        paths: List[str] = []
        for pat in ("*.model", "*.bin", "*.wv"):
            paths.extend(str(p) for p in MODELS_DIR.glob(pat))
        if self._current_model_path and self._current_model_path not in paths:
            paths.insert(0, self._current_model_path)
        self._compare_models_combo["values"] = paths
        if paths:
            self._compare_models_combo.current(0)
        self._update_compare_method_visibility()

    def _browse_second_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select second trained model",
            filetypes=[("Gensim model", "*.model"), ("All files", "*.*")],
        )
        if path:
            self._compare_second_path.set(path)
            vals = list(self._compare_models_combo["values"])
            if path not in vals:
                vals.insert(0, path)
            self._compare_models_combo["values"] = vals
            self._compare_models_combo.set(path)
        self._update_compare_method_visibility()

    def _run_compare_models(self) -> None:
        if not self._last_analysis_spec:
            messagebox.showwarning(
                "Compare models",
                "Run Find Neighbors, Compare Concepts, or Analyze Relationships first.",
            )
            return
        wv_a = self._get_wv()
        if not wv_a:
            return
        path_b = self._compare_models_combo.get().strip() or self._compare_second_path.get().strip()
        if not path_b:
            messagebox.showwarning("Compare models", "Select a second model from the list or browse.")
            return
        if path_b == self._current_model_path:
            messagebox.showwarning("Compare models", "Pick a different model than the primary loaded model.")
            return
        try:
            m_b = Word2Vec.load(path_b)
            wv_b = m_b.wv
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            return
        spec = self._last_analysis_spec
        miss_a = vocab_missing_for_spec(wv_a, spec)
        miss_b = vocab_missing_for_spec(wv_b, spec)
        if miss_a:
            messagebox.showerror("Vocabulary", f"Primary model missing words: {', '.join(miss_a)}")
            return
        if miss_b:
            messagebox.showerror("Vocabulary", f"Second model missing words: {', '.join(miss_b)}")
            return
        try:
            res_a = run_stored_analysis(wv_a, spec)
            res_b = run_stored_analysis(wv_b, spec)
        except Exception as e:
            messagebox.showerror("Analysis", str(e))
            return
        path_a = self._current_model_path
        if spec["type"] == "neighbors":
            method_display = (
                self._compare_method_combo.get()
                if self._compare_method_row.winfo_ismapped()
                else "Jaccard Overlap"
            )
            method_key = COMPARE_METHOD_TO_KEY.get(method_display, "jaccard")
        else:
            method_key = "jaccard"
        report = compare_models_text_report(
            spec, res_a, res_b, wv_a, wv_b, path_a, path_b, method_key
        )
        self._append_results("\n" + report + "\n")
        label_a = model_display_label(path_a)
        label_b = model_display_label(path_b)
        self._compare_spec = spec
        self._compare_res_a = res_a
        self._compare_res_b = res_b
        self._compare_label_a = label_a
        self._compare_label_b = label_b
        self._compare_mode_active = True


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    app = Word2VecApp()
    app.mainloop()


if __name__ == "__main__":
    main()
