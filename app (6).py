"""
Topic Map from a CSV file  ·  Shiny for Python + BERTopic
=========================================================

Upload a CSV / TSV / Excel file of articles (an export from OpenAlex, Scopus, Web of
Science, PubMed, Zotero, Covidence, or an article set saved by the Literature Topic Map
app). The app:

1. Detects the title, abstract, keyword, year, DOI and other columns (you can change them).
2. Removes duplicates and untitled records.
3. Embeds "title. keywords. abstract" with a sentence-transformers model and fits BERTopic
   (UMAP -> HDBSCAN -> c-TF-IDF). A separate 2D UMAP draws the map.
4. Shows: Overview, Map (filters, highlighting, hover details, click a dot to open the
   article), Trends, Topics (sizes, rename, merge, optional naming by Claude), Articles
   (CSV / RIS export), Methods (parameters and a methods paragraph) and Export (PNG, SVG,
   PDF, interactive HTML, project file to reload later).

Run locally:   pip install -r requirements.txt
               shiny run --launch-browser app.py

Optional environment variables: ANTHROPIC_API_KEY (topic naming with Claude),
MAX_DOCS (largest number of articles accepted, default 15000).
"""

from __future__ import annotations

import html
import json
import os
import re
import textwrap
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from plotly.offline import get_plotlyjs
from shiny import App, reactive, render, req, ui

import importlib.util
import time

THIS_YEAR = date.today().year
MAX_DOCS = int(os.environ.get("MAX_DOCS", "15000"))
# Server-side image export (PNG/SVG/PDF buttons) needs the 'kaleido' package, which runs a
# headless browser. The web version leaves it out; the chart camera buttons still save PNGs.
HAS_KALEIDO = importlib.util.find_spec("kaleido") is not None
INFO_KEYS = ("file", "n_rows", "n_dupes", "n_no_title", "date", "params", "has_geo")

def _batches(seq: list, size: int):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _empty_record() -> dict:
    return {"key": "", "pmid": "", "openalex_id": "", "doi": "", "title": "", "abstract": "",
            "keywords": [], "mesh": [], "journal": "", "year": None, "citations": None,
            "doc_type": "", "language": "", "authors": "", "first_author": "",
            "first_affiliation": "", "canada_first": False, "canada_any": False,
            "quebec_first": False, "quebec_any": False, "url": ""}


# ----------------------------------------------------------------------------------------
# Geography helpers
# ----------------------------------------------------------------------------------------

CANADA_RE = re.compile(
    r"\bCanada\b|\bOntario\b|\bQu[ée]bec\b|\bBritish Columbia\b|\bAlberta\b|\bManitoba\b|"
    r"\bSaskatchewan\b|\bNova Scotia\b|\bNew Brunswick\b|\bNewfoundland\b|"
    r"\bPrince Edward Island\b|\bYukon\b|\bNunavut\b|\bNorthwest Territories\b", re.I)
QUEBEC_RE = re.compile(
    r"Qu[ée]bec|Montr[ée]al|Sherbrooke|\bLaval\b|Gatineau|Trois-Rivi[eè]res|Saguenay|"
    r"Chicoutimi|Rimouski|Longueuil|L[ée]vis|McGill|Concordia University|\bUQAM\b|\bUQTR\b|"
    r"\bINRS\b|\bCIUSSS\b|\bCISSS\b|\bGMF\b|\bQC\b,? Canada", re.I)


def _is_quebec_region(region: str | None) -> bool:
    r = (region or "").lower()
    return r.startswith("qu") and "bec" in r


def _authors_short(names: list[str]) -> str:
    if len(names) <= 3:
        return ", ".join(names)
    return ", ".join(names[:3]) + " et al."


def _clean_html(s: str | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()



def build_doc(rec: dict, use_mesh: bool) -> str:
    """Title first, then keywords, then abstract, so the parts that matter most survive
    the embedding model's token limit."""
    seen, kw = set(), []
    for k in list(rec["keywords"]) + (list(rec["mesh"]) if use_mesh else []):
        if k.lower() not in seen:
            seen.add(k.lower())
            kw.append(k)
    parts = [rec["title"].rstrip(".") + "."]
    if kw:
        parts.append("; ".join(kw) + ".")
    if rec["abstract"]:
        parts.append(rec["abstract"])
    return " ".join(parts).strip()



# ----------------------------------------------------------------------------------------
# Modelling
# ----------------------------------------------------------------------------------------

EMBEDDING_MODELS = {
    "all-MiniLM-L6-v2": "all-MiniLM-L6-v2 (fast, general; 384 dimensions)",
    "pritamdeka/S-PubMedBert-MS-MARCO": "S-PubMedBert-MS-MARCO (biomedical; 768)",
    "sentence-transformers/allenai-specter": "SPECTER (scientific papers; 768)",
    "all-mpnet-base-v2": "all-mpnet-base-v2 (general, slower; 768)",
}
REPRESENTATIONS = {
    "ctfidf": "c-TF-IDF (standard BERTopic)",
    "mmr": "c-TF-IDF + diversity (MMR, fewer repeated words)",
    "keybert": "KeyBERT-inspired (words closest in meaning)",
}

# Boilerplate common in abstracts that would otherwise dominate topic labels
EXTRA_STOPWORDS = {
    "study", "studies", "patient", "patients", "result", "results", "method", "methods",
    "conclusion", "conclusions", "background", "objective", "objectives", "aim", "aims",
    "purpose", "introduction", "using", "used", "use", "based", "associated", "compared",
    "significant", "significantly", "including", "included", "showed", "found", "data",
    "analysis", "group", "groups", "total", "years", "year", "new", "high", "higher", "low",
    "lower", "increased", "reported", "review", "observed", "role", "present", "potential",
    "elsevier", "rights", "reserved", "copyright", "springer", "wiley", "author", "authors",
    "abstract", "article", "paper", "participants", "trial", "findings", "outcomes", "outcome",
    # publisher / journal boilerplate that leaks into OpenAlex abstracts
    "lippincott", "wolters", "kluwer", "ce", "cme", "said", "chair", "inc", "ltd", "llc",
    "taylor", "francis", "permission", "permissions", "doi", "journal", "publisher",
    "published", "licensee", "license", "creative", "commons", "press", "university",
    "et", "al", "ie", "eg", "vs", "pp", "test", "google", "scholar", "references", "reference",
    "key", "points", "impact", "pubmed", "medline", "crossref", "scopus", "full", "text",
    "pdf", "online", "version", "page", "pages", "volume", "issue", "supplement",
}

_EMBEDDER_CACHE: dict = {}


def get_embedder(name: str):
    from sentence_transformers import SentenceTransformer
    if name not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[name] = SentenceTransformer(name)
    return _EMBEDDER_CACHE[name]


def common_words(docs: list[str], max_share: float) -> set[str]:
    """Words that appear in more than `max_share` of all documents (typically the search
    terms, e.g. 'depression', 'primary', 'care'). They say nothing about what makes one
    topic different from another, so they are left out of topic words and names."""
    from sklearn.feature_extraction.text import CountVectorizer
    if not max_share or max_share >= 1 or len(docs) < 50:
        return set()
    cv = CountVectorizer(binary=True, lowercase=True)
    X = cv.fit_transform(docs)
    share = np.asarray(X.sum(axis=0)).ravel() / X.shape[0]
    vocab = np.array(cv.get_feature_names_out())
    return set(vocab[share > max_share].tolist())


def _topic_words(topic_model, t: int, n: int = 10) -> list[str]:
    return [w for w, _ in (topic_model.get_topic(t) or []) if w][:n]


def auto_name(words: list[str], n_words: int) -> str:
    return ", ".join(words[:n_words]) if words else "(no words)"


def representative_idx(emb: np.ndarray, topics: np.ndarray, k: int = 5) -> dict[int, list[int]]:
    """Indices of the k documents closest to each topic's mean embedding."""
    out = {}
    for t in sorted(set(topics.tolist())):
        if t == -1:
            continue
        idx = np.where(topics == t)[0]
        c = emb[idx].mean(axis=0)
        sims = emb[idx] @ c / (np.linalg.norm(emb[idx], axis=1) * np.linalg.norm(c) + 1e-9)
        out[t] = idx[np.argsort(-sims)[:k]].tolist()
    return out


def fit_topic_map(docs: list[str], model_name: str, min_topic_size: int, n_neighbors: int,
                  reduce_outliers: bool, nr_topics: str, representation: str, seed: int,
                  progress=None, embedder=None, extra_stopwords: set[str] | None = None,
                  separation: float = 0.5, max_topic_size: int = 0, emb=None) -> dict:
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    from umap import UMAP

    n = len(docs)
    nn = max(2, min(n_neighbors, n - 1))
    if progress:
        progress(40, "Embedding documents", f"{n:,} documents with {model_name}")
    embedder = embedder or get_embedder(model_name)
    if emb is None:
        emb = np.asarray(embedder.encode(docs, batch_size=64, show_progress_bar=False,
                                         normalize_embeddings=True))

    if progress:
        progress(65, "Fitting BERTopic", "UMAP → HDBSCAN → c-TF-IDF")
    stop = sorted(ENGLISH_STOP_WORDS | EXTRA_STOPWORDS | set(extra_stopwords or ()))
    # BERTopic applies this vectorizer to one combined document per TOPIC, so min_df must
    # stay at 1: a higher value would drop exactly the words that are unique to one topic
    vectorizer = CountVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=1)
    rep_model = None
    if representation == "mmr":
        from bertopic.representation import MaximalMarginalRelevance
        rep_model = MaximalMarginalRelevance(diversity=0.4)
    elif representation == "keybert":
        from bertopic.representation import KeyBERTInspired
        rep_model = KeyBERTInspired()
    nrt = None
    if nr_topics == "auto":
        nrt = "auto"
    elif str(nr_topics).isdigit() and int(nr_topics) > 1:
        nrt = int(nr_topics) + 1   # BERTopic counts the outlier group as a topic
    topic_model = BERTopic(
        embedding_model=embedder,
        umap_model=UMAP(n_neighbors=nn, n_components=5, min_dist=0.0, metric="cosine",
                        random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=min_topic_size, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True,
                              max_cluster_size=int(max_topic_size or 0)),
        vectorizer_model=vectorizer,
        representation_model=rep_model,
        nr_topics=nrt,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(docs, emb)
    topics = np.asarray(topics)

    if reduce_outliers and (topics == -1).any() and (topics != -1).any():
        topics = np.asarray(topic_model.reduce_outliers(docs, topics, strategy="embeddings",
                                                        embeddings=emb))
        topic_model.update_topics(docs, topics=topics.tolist(), vectorizer_model=vectorizer,
                                  representation_model=rep_model)

    if progress:
        progress(85, "Computing 2D map", "UMAP (2 components)")
    # The map is a separate 2D projection. With separation > 0 it is guided by the topics
    # found (supervised UMAP), so each topic forms its own island; 0 = purely by similarity.
    sep = float(min(max(separation or 0, 0), 0.95))
    reducer2d = UMAP(n_neighbors=max(nn, 15), n_components=2, min_dist=0.05 if sep else 0.1,
                     metric="cosine", random_state=seed,
                     target_metric="categorical", target_weight=sep)
    if sep > 0:
        xy = reducer2d.fit_transform(emb, y=topics)   # -1 (outliers) counts as unlabelled
    else:
        xy = reducer2d.fit_transform(emb)
    words = {t: _topic_words(topic_model, t) for t in sorted(set(topics.tolist())) if t != -1}
    return {"topics": topics, "xy": xy, "emb": emb, "topic_model": topic_model,
            "reducer2d": reducer2d, "embedder": embedder, "words": words,
            "vectorizer": vectorizer, "rep_model": rep_model}


# ----------------------------------------------------------------------------------------
# Topic naming with Claude (optional)
# ----------------------------------------------------------------------------------------

def name_topics_with_claude(api_key: str, model: str, topics: list[dict], context: str) -> dict[int, str]:
    """topics: [{"id", "words", "titles"}] -> {id: short name}."""
    names: dict[int, str] = {}
    for chunk in _batches(topics, 30):
        listing = "\n\n".join(
            f"Topic {t['id']}\nTop words: {', '.join(t['words'][:10])}\nExample titles:\n"
            + "\n".join(f"- {x}" for x in t["titles"][:5]) for t in chunk)
        prompt = (
            "You are naming clusters from a BERTopic analysis of a scientific literature search"
            + (f" on: {context}" if context else "") + ".\n"
            "For each topic, write a short, specific name of 2 to 6 words that a clinician "
            "would understand (for example 'Perinatal & maternal mental health'). Use the "
            "example titles more than the top words. Avoid generic names like 'Depression "
            "care' when a more specific name fits, and make the names distinct from each other.\n"
            "Reply with JSON only: an object mapping each topic number (as a string) to its "
            "name.\n\n" + listing)
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": model, "max_tokens": 2000,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=120)
        if r.status_code >= 400:
            raise RuntimeError(f"Claude API error {r.status_code}: {r.text[:300]}")
        text = "".join(b.get("text", "") for b in r.json().get("content", []))
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise RuntimeError("Claude did not return names in the expected format.")
        for k, v in json.loads(m.group()).items():
            if str(k).strip().lstrip("Tt").isdigit() and str(v).strip():
                names[int(str(k).strip().lstrip("Tt"))] = str(v).strip()[:80]
    return names


# ----------------------------------------------------------------------------------------
# Filtering, statistics and figures
# ----------------------------------------------------------------------------------------

TOPIC_PALETTE = (px.colors.qualitative.Dark24 + px.colors.qualitative.Light24
                 + px.colors.qualitative.Alphabet)
COMPARE_COLORS = ["#000000", "#E4002B", "#0057B8", "#FF8C00", "#7B2D8E", "#00897B"]
FADE_COLOR = "#C9CDD2"


def topic_color(t: int) -> str:
    return "#B0B0B0" if t == -1 else TOPIC_PALETTE[t % len(TOPIC_PALETTE)]


def _wrap(s: str, width: int = 90) -> str:
    return "<br>".join(textwrap.wrap(html.escape(s or ""), width)) or "(no title)"


def keyword_mask(df: pd.DataFrame, text: str) -> pd.Series:
    terms = [t.strip() for t in re.split(r"[,;\n]+", text or "") if t.strip()]
    if not terms:
        return pd.Series(True, index=df.index)
    pat = "|".join(re.escape(t).replace(r"\*", r"\w*") for t in terms)
    hay = df["title"].fillna("") + " " + df["abstract"].fillna("") + " " + df["kw_text"].fillna("")
    return hay.str.contains(pat, case=False, regex=True)


def focus_mask(df: pd.DataFrame, f: dict) -> pd.Series:
    """True for articles that pass every active filter (others are faded or hidden)."""
    m = pd.Series(True, index=df.index)
    y0, y1 = f.get("years") or (None, None)
    if y0 is not None:
        yr = df["year"].astype("Float64")
        m &= yr.between(y0, y1).fillna(False).astype(bool)
    basis = f.get("geo_basis", "first")
    if f.get("geo") == "canada":
        m &= df[f"canada_{basis}"].astype(bool)
    elif f.get("geo") == "quebec":
        m &= df[f"quebec_{basis}"].astype(bool)
    if f.get("topics"):
        m &= df["topic"].isin([int(t) for t in f["topics"]])
    if f.get("keywords"):
        m &= keyword_mask(df, f["keywords"])
    if not f.get("show_outliers", True):
        m &= df["topic"] != -1
    return m


def topic_stats(df: pd.DataFrame, names: dict[int, str], recent_years: int) -> pd.DataFrame:
    ref = int(df["year"].max()) if df["year"].notna().any() else THIS_YEAR
    cutoff = ref - recent_years + 1
    yr = df["year"].astype("Float64")
    g = df.assign(recent=(yr >= cutoff).fillna(False).astype(bool),
                  prior=yr.between(cutoff - recent_years, cutoff - 1).fillna(False).astype(bool))
    t = g.groupby("topic").agg(articles=("key", "size"), recent=("recent", "sum"),
                               prior=("prior", "sum"), median_year=("year", "median"),
                               citations=("citations", "median"),
                               canada=("canada_first", "sum"), quebec=("quebec_first", "sum"))
    t["pct_corpus"] = 100 * t["articles"] / len(df)
    t["pct_recent"] = 100 * t["recent"] / t["articles"]
    t["growth_ratio"] = (t["recent"] / t["prior"].replace(0, np.nan)).round(2)
    t = t.reset_index()
    t["name"] = t["topic"].map(lambda x: names.get(x, "Outliers" if x == -1 else f"Topic {x}"))
    t.attrs["window"] = f"{cutoff}–{ref}"
    return t


def build_map(corp: dict, names: dict[int, str], f: dict, opts: dict,
              comp: pd.DataFrame | None = None, webgl: bool = True) -> go.Figure:
    """webgl=False draws plain SVG markers: slower in the browser, but needed for image
    export (the export engine cannot render WebGL)."""
    Scatter = go.Scattergl if webgl else go.Scatter
    df = corp["df"]
    m = focus_mask(df, f)
    hide = opts.get("fade_mode") == "hide"
    size = float(opts.get("point_size", 6))
    filtering = not bool(m.all())
    fig = go.Figure()

    if filtering and not hide:
        bg = df[~m]
        if not bg.empty:
            fig.add_trace(Scatter(
                x=bg["x"], y=bg["y"], mode="markers", name=f"Other articles ({len(bg):,})",
                marker=dict(size=size * 0.75, color=FADE_COLOR, opacity=0.45),
                hovertext=bg["hover"], hoverinfo="text", customdata=bg.index.values,
                legendrank=2000))

    fg = df[m]
    for t in sorted(fg["topic"].unique()):
        if t == -1 and not f.get("show_outliers", True):
            continue
        sub = fg[fg["topic"] == t]
        if opts.get("size_by_citations"):
            c = np.log1p(sub["citations"].fillna(0).astype(float))
            sizes = size * 0.6 + c * size * 0.45
        else:
            sizes = size * (0.7 if t == -1 else 1.0)
        fig.add_trace(Scatter(
            x=sub["x"], y=sub["y"], mode="markers",
            name=f"{html.escape(names.get(t, 'Outliers'))} ({len(sub):,})",
            marker=dict(size=sizes, color=topic_color(t), opacity=0.55 if t == -1 else 0.85,
                        line=dict(width=0)),
            hovertext=sub["hover"], hoverinfo="text", customdata=sub.index.values,
            legendrank=1000 if t == -1 else 10 + int(t)))

    if opts.get("show_labels", True):
        src = fg[fg["topic"] != -1]
        cent = src.groupby("topic")[["x", "y"]].median()
        for t, row in cent.iterrows():
            fig.add_annotation(
                x=row["x"], y=row["y"], text=html.escape(names.get(t, f"Topic {t}")),
                showarrow=False, font=dict(size=int(opts.get("label_size", 12)), color="#111"),
                bgcolor="rgba(255,255,255,0.78)", borderpad=2)

    if comp is not None and bool(comp["placed"].any()):
        placed = comp[comp["placed"]]
        for gi, g in enumerate(dict.fromkeys(placed["group"])):
            color = COMPARE_COLORS[gi % len(COMPARE_COLORS)]
            for srcname, symbol, lab in (("corpus", "star", "in search results"),
                                         ("projected", "diamond", "projected (not in corpus)")):
                sub = placed[(placed["group"] == g) & (placed["placement"] == srcname)]
                if sub.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=sub["x"], y=sub["y"], mode="markers", name=f"{g}: {lab} ({len(sub)})",
                    marker=dict(symbol=symbol, size=15 if symbol == "star" else 11, color=color,
                                line=dict(color="white", width=1.3)),
                    hovertext=sub["hover"], hoverinfo="text", legendrank=1))

    if opts.get("zoom_core", True) and len(df) >= 50:
        # Zoom on the main clusters: a few far-away dots would otherwise shrink the map
        lo_x, hi_x = df["x"].quantile([0.01, 0.99])
        lo_y, hi_y = df["y"].quantile([0.01, 0.99])
        px_, py_ = 0.06 * (hi_x - lo_x), 0.06 * (hi_y - lo_y)
        fig.update_xaxes(range=[lo_x - px_, hi_x + px_])
        fig.update_yaxes(range=[lo_y - py_, hi_y + py_])

    title = (opts.get("title") or "").strip()
    fig.update_layout(
        template="plotly_white",
        title=dict(text=html.escape(title), x=0.5, font=dict(size=20)) if title else None,
        margin=dict(l=10, r=10, t=50 if title else 10, b=10),
        legend=dict(itemsizing="constant", font=dict(size=11), title_text="Topics"),
        showlegend=opts.get("show_legend", True),
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
        hoverlabel=dict(align="left", font=dict(size=12)), dragmode="pan",
        height=int(opts.get("height", 760)),
    )
    return fig


def build_hover(df: pd.DataFrame, names: dict[int, str]) -> list[str]:
    out = []
    for r in df.itertuples():
        bits = [f"<b>{_wrap(r.title, 95)}</b>"]
        meta = [x for x in (html.escape(r.authors or ""), html.escape(r.journal or "")) if x]
        if meta:
            bits.append(" · ".join(meta))
        line = [f"Year: {r.year if pd.notna(r.year) else 'n.d.'}"]
        if pd.notna(r.citations):
            line.append(f"Citations: {int(r.citations):,}")
        if r.quebec_first:
            line.append("First author in Quebec")
        elif r.canada_first:
            line.append("First author in Canada")
        bits.append(" · ".join(line))
        bits.append(f"<b>Topic:</b> {html.escape(names.get(r.topic, 'Outliers'))}")
        if r.abstract:
            ab = r.abstract if len(r.abstract) <= 650 else r.abstract[:650].rsplit(" ", 1)[0] + " …"
            bits.append("<i>" + "<br>".join(textwrap.wrap(html.escape(ab), 100)) + "</i>")
        bits.append("<span style='color:#666'>Click the dot to open the article</span>")
        out.append("<br>".join(bits))
    return out


def unique_labels(topics, names: dict[int, str]) -> list[str]:
    """Display names, with the topic number added where two topics share a name (a chart
    axis would otherwise merge them into one row)."""
    labs = [names.get(t, f"Topic {t}") for t in topics]
    dup = {x for x in labs if labs.count(x) > 1}
    return [f"{x} [T{t}]" if x in dup else x for x, t in zip(labs, topics)]


def year_figure(df: pd.DataFrame, names: dict[int, str], topics: list[int]) -> go.Figure:
    d = df[df["year"].notna()]
    counts = d.groupby("year").size()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=counts.index.astype(int), y=counts.values, name="All articles",
                         marker_color="#9AA5B1"))
    for t in topics:
        c = d[d["topic"] == t].groupby("year").size()
        fig.add_trace(go.Scatter(x=c.index.astype(int), y=c.values, mode="lines+markers",
                                 name=names.get(t, f"Topic {t}"), line=dict(color=topic_color(t), width=2.5)))
    fig.update_layout(template="plotly_white", height=420, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Publication year", yaxis_title="Articles",
                      legend=dict(orientation="h", y=-0.2), bargap=0.1)
    return fig


def heatmap_figure(df: pd.DataFrame, names: dict[int, str], start_year: int, share: bool) -> go.Figure:
    d = df[(df["topic"] != -1) & df["year"].notna() & (df["year"] >= start_year)]
    tab = pd.crosstab(d["topic"], d["year"].astype(int))
    order = tab.sum(axis=1).sort_values(ascending=True).index
    tab = tab.loc[order]
    z = tab.div(tab.sum(axis=0).replace(0, np.nan), axis=1) * 100 if share else tab
    fig = go.Figure(go.Heatmap(
        z=z.values, x=tab.columns, y=unique_labels(list(tab.index), names),
        colorscale="Blues", colorbar=dict(title="% of year" if share else "Articles"),
        hovertemplate="%{y}<br>%{x}: %{z:.1f}" + ("%" if share else "") + "<extra></extra>"))
    fig.update_layout(template="plotly_white", height=max(420, 24 * len(tab) + 120),
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def sizes_figure(stats: pd.DataFrame, highlight: list[int]) -> go.Figure:
    s = stats[stats["topic"] != -1].sort_values("articles")
    colors = [topic_color(t) if (not highlight or t in highlight) else FADE_COLOR for t in s["topic"]]
    fig = go.Figure(go.Bar(
        x=s["articles"], y=unique_labels(s["topic"].tolist(), {t: n for t, n in zip(s["topic"], s["name"])}),
        orientation="h", marker_color=colors,
        text=[f"{a:,} ({p:.1f}%)" for a, p in zip(s["articles"], s["pct_corpus"])],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x} articles<extra></extra>"))
    fig.update_layout(template="plotly_white", height=max(380, 26 * len(s) + 80),
                      margin=dict(l=10, r=60, t=20, b=10), xaxis_title="Articles")
    return fig


def to_ris(df: pd.DataFrame, names: dict[int, str]) -> str:
    lines = []
    for r in df.itertuples():
        lines.append("TY  - JOUR")
        lines.append(f"TI  - {r.title}")
        for a in [x.strip() for x in str(r.authors or "").replace(" et al.", "").split(",") if x.strip()]:
            lines.append(f"AU  - {a}")
        if pd.notna(r.year):
            lines.append(f"PY  - {int(r.year)}")
        if r.journal:
            lines.append(f"JO  - {r.journal}")
        if r.doi:
            lines.append(f"DO  - {r.doi}")
        if r.abstract:
            lines.append(f"AB  - {r.abstract}")
        if r.url:
            lines.append(f"UR  - {r.url}")
        if r.pmid:
            lines.append(f"AN  - PMID {r.pmid}")
        lines.append(f"N1  - Topic: {names.get(r.topic, 'Outliers')}")
        lines.append("ER  - ")
        lines.append("")
    return "\n".join(lines)




# ----------------------------------------------------------------------------------------
# Background modelling (keeps the browser connection alive) and caches
# ----------------------------------------------------------------------------------------

import asyncio
import concurrent.futures
import hashlib
import multiprocessing
import pickle
import tempfile
import threading
from pathlib import Path

CACHE_DIR = Path(os.environ.get("TOPICMAP_CACHE", Path(tempfile.gettempdir()) / "topicmap_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
_POOL = None


def _pool():
    """One worker process, reused between runs (keeps the language model loaded)."""
    global _POOL
    if _POOL is None:
        _POOL = concurrent.futures.ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    return _POOL


def _hash(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:20]


def result_key(docs: list[str], params: dict) -> str:
    keep = {k: v for k, v in params.items() if k not in ("columns",)}
    return _hash(docs, keep)


def cached_result(key: str):
    f = CACHE_DIR / f"result_{key}.pkl"
    if f.exists():
        try:
            with open(f, "rb") as fh:
                return pickle.load(fh)
        except Exception:  # noqa: BLE001 - a broken cache file is simply ignored
            return None
    return None


def _write_progress(path: str, value: int, message: str, detail: str = ""):
    try:
        Path(path).write_text(json.dumps({"v": value, "m": message, "d": detail, "t": time.time()}))
    except OSError:
        pass


def run_model_job(docs: list[str], params: dict, extra_stop: list[str], progress_path: str) -> dict:
    """Runs in the worker process. Embeddings and finished results are cached on disk, so
    a re-run on the same file (e.g. after a disconnect) is fast."""
    key = result_key(docs, params)
    hit = cached_result(key)
    if hit is not None:
        _write_progress(progress_path, 95, "Loading the saved result")
        return hit
    model = params["model"]
    _write_progress(progress_path, 10, "Loading the language model", model)
    embedder = get_embedder(model)
    ekey = _hash(model, docs)
    efile = CACHE_DIR / f"emb_{ekey}.npy"
    if efile.exists():
        emb = np.load(efile)
        _write_progress(progress_path, 40, "Embeddings found in cache", f"{len(docs):,} documents")
    else:
        emb_parts = []
        for i in range(0, len(docs), 256):
            emb_parts.append(np.asarray(embedder.encode(docs[i:i + 256], batch_size=64,
                                                        show_progress_bar=False,
                                                        normalize_embeddings=True)))
            _write_progress(progress_path, 10 + int(50 * min(i + 256, len(docs)) / len(docs)),
                            "Embedding documents", f"{min(i + 256, len(docs)):,} / {len(docs):,}")
        emb = np.vstack(emb_parts)
        np.save(efile, emb)
    res = fit_topic_map(
        docs, model, params["min_topic_size"], params["n_neighbors"], params["reduce_outliers"],
        params["nr_topics"], params["representation"], params["seed"],
        progress=lambda v, m, d: _write_progress(progress_path, max(v, 62), m, d),
        embedder=embedder, extra_stopwords=set(extra_stop), separation=params["separation"],
        max_topic_size=params["max_topic_size"], emb=emb)
    tm = res["topic_model"]
    # Keep the fitted model for merging topics, without the (large) language model inside it
    try:
        tm.embedding_model = None
        tm.representation_model = None
    except Exception:  # noqa: BLE001
        pass
    out = {"topics": np.asarray(res["topics"]), "xy": np.asarray(res["xy"]), "emb": emb,
           "words": res["words"], "topic_model": tm, "vectorizer": res["vectorizer"],
           "rep_model": None, "reducer2d": None, "embedder": None}
    try:
        with open(CACHE_DIR / f"result_{key}.pkl", "wb") as fh:
            pickle.dump(out, fh)
    except Exception:  # noqa: BLE001 - caching is best effort
        (CACHE_DIR / f"result_{key}.pkl").unlink(missing_ok=True)
    _write_progress(progress_path, 97, "Drawing map")
    return out


def _warm_up():
    """Start the worker and load the language model when the app starts, not at the first click."""
    try:
        _pool().submit(get_embedder, "all-MiniLM-L6-v2")
    except Exception:  # noqa: BLE001
        pass


if multiprocessing.current_process().name == "MainProcess" and not os.environ.get("TOPICMAP_NO_WARMUP"):
    threading.Timer(2.0, _warm_up).start()


# ----------------------------------------------------------------------------------------
# Reading the uploaded file and recognising its columns
# ----------------------------------------------------------------------------------------

# Column names used by common exports (compared in lower case). The first match wins.
ALIASES = {
    "title": ["title", "article title", "document title", "ti", "display_name", "primary title",
              "publication title (article)", "titre"],
    "abstract": ["abstract", "ab", "abstract note", "abstracts", "summary", "résumé", "resume"],
    "keywords": ["keywords", "author keywords", "kw_text", "de", "manual tags", "keywords.display_name",
                 "mesh terms", "mesh", "index keywords", "topics.display_name", "subject", "tags"],
    "year": ["year", "publication year", "publication_year", "py", "pubyear", "publication date",
             "publication_date", "date", "create date", "date published"],
    "doi": ["doi", "di", "doi link", "doi url"],
    "pmid": ["pmid", "pubmed id", "pm", "pubmed_id"],
    "openalex_id": ["openalex_id", "openalex id", "openalex", "id", "key"],
    "authors": ["authors", "author", "au", "author full names", "authorships.author.display_name",
                "author names", "first_author"],
    "journal": ["journal", "source title", "so", "publication title", "journal/book",
                "primary_location.source.display_name", "source", "journal title", "secondary title"],
    "citations": ["citations", "cited by", "cited_by_count", "tc", "times cited",
                  "times cited, all databases", "citation count"],
    "url": ["url", "link", "landing page", "primary_location.landing_page_url"],
    "affiliation": ["first_affiliation", "affiliations", "affiliation", "c1", "authors with affiliations",
                    "authorships.institutions.display_name", "author affiliations"],
}
FIELD_LABELS = {
    "title": "Title (required)", "abstract": "Abstract", "keywords": "Keywords (one or more columns)",
    "year": "Publication year", "doi": "DOI", "pmid": "PMID", "openalex_id": "OpenAlex ID",
    "authors": "Authors", "journal": "Journal / source", "citations": "Citations",
    "url": "Article link (URL)", "affiliation": "Author affiliations (for Canada / Quebec flags)",
}
NONE = "(none)"
NO_ABSTRACT = re.compile(r"^\s*(\[?no abstract available\]?|n/?a|none|null|nan)\s*\.?\s*$", re.I)


def read_table(path: str, name: str) -> pd.DataFrame:
    name = name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, dtype=str).fillna("")
    last = None
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            sep = "\t" if name.endswith((".tsv", ".txt")) else None
            d = pd.read_csv(path, sep=sep, engine="python", dtype=str, encoding=enc,
                            on_bad_lines="skip", quotechar='"')
            if d.shape[1] == 1 and sep == "\t":
                d = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding=enc,
                                on_bad_lines="skip")
            d.columns = [str(c).strip() for c in d.columns]
            return d.fillna("")
        except Exception as e:  # noqa: BLE001 - try the next encoding
            last = e
    raise ValueError(f"Could not read the file ({last}). Save it as CSV (UTF-8) and try again.")


def _looks_like_openalex(series: pd.Series) -> bool:
    s = series.astype(str).head(50)
    return bool(s.str.contains(r"(?:openalex\.org/)?W\d{4,}", regex=True).mean() > 0.5)


def guess_columns(df: pd.DataFrame) -> dict[str, object]:
    lower = {c.lower(): c for c in df.columns}
    out: dict[str, object] = {}
    for field, names in ALIASES.items():
        hits = [lower[n] for n in names if n in lower]
        if field == "openalex_id":
            hits = [h for h in hits if _looks_like_openalex(df[h])]
        if field == "keywords":
            hits = [h for h in hits if h.lower() != "id"]
            out[field] = hits[:2]
            continue
        out[field] = hits[0] if hits else NONE
    return out


def _split_list(v: str) -> list[str]:
    return [x.strip() for x in re.split(r"[;|]", v or "") if x.strip()]


def _year_of(v: str):
    m = re.search(r"(1[89]\d{2}|20\d{2})", str(v or ""))
    return int(m.group()) if m else None


def _num(v):
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return None


def records_from_table(df: pd.DataFrame, cols: dict[str, object]) -> list[dict]:
    """Turn the uploaded table into the app's article records."""
    def col(field):
        c = cols.get(field)
        return c if isinstance(c, str) and c != NONE and c in df.columns else None

    kw_cols = [c for c in (cols.get("keywords") or []) if c in df.columns]
    has_flags = all(c in df.columns for c in ("canada_first", "canada_any", "quebec_first", "quebec_any"))
    recs = []
    for i, row in enumerate(df.to_dict("records")):
        r = _empty_record()
        g = lambda f: str(row[col(f)]).strip() if col(f) else ""  # noqa: E731
        r["title"] = _clean_html(g("title"))
        ab = _clean_html(g("abstract"))
        r["abstract"] = "" if NO_ABSTRACT.match(ab) else ab
        kws = []
        for c in kw_cols:
            kws += _split_list(str(row[c]))
        r["keywords"] = list(dict.fromkeys(kws))
        r["year"] = _year_of(g("year"))
        r["doi"] = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", g("doi"), flags=re.I).strip().lower()
        m = re.search(r"\d{4,9}", g("pmid"))
        r["pmid"] = m.group() if m else ""
        m = re.search(r"W\d{4,}", g("openalex_id"))
        r["openalex_id"] = m.group() if m else ""
        names = _split_list(g("authors")) or ([g("authors")] if g("authors") else [])
        r["authors"] = _authors_short(names) if len(names) > 1 else (names[0] if names else "")
        r["first_author"] = names[0] if names else ""
        r["journal"] = g("journal")
        r["citations"] = _num(g("citations"))
        aff = g("affiliation")
        r["first_affiliation"] = aff[:300]
        if has_flags:
            for c in ("canada_first", "canada_any", "quebec_first", "quebec_any"):
                r[c] = str(row[c]).strip().lower() in ("true", "1", "yes")
        elif aff:
            first = _split_list(aff)[0] if _split_list(aff) else aff
            r["canada_first"] = bool(CANADA_RE.search(first) or QUEBEC_RE.search(first))
            r["canada_any"] = bool(CANADA_RE.search(aff) or QUEBEC_RE.search(aff))
            r["quebec_first"] = bool(QUEBEC_RE.search(first))
            r["quebec_any"] = bool(QUEBEC_RE.search(aff))
        url = g("url")
        if not url.startswith("http"):
            url = (f"https://openalex.org/{r['openalex_id']}" if r["openalex_id"] else
                   f"https://doi.org/{r['doi']}" if r["doi"] else
                   f"https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/" if r["pmid"] else "")
        r["url"] = url
        r["key"] = r["openalex_id"] or r["doi"] or r["pmid"] or f"row{i + 1}"
        recs.append(r)
    return recs


def clean_records(recs: list[dict]) -> tuple[pd.DataFrame, int, int]:
    """Remove untitled records and duplicates (same ID/DOI, or same title)."""
    n_raw = len(recs)
    recs = [r for r in recs if r["title"]]
    n_no_title = n_raw - len(recs)
    df = pd.DataFrame(recs)
    if df.empty:
        return df, 0, n_no_title
    df = df.drop_duplicates("key")
    df = df[~(df["doi"].ne("") & df["doi"].duplicated())]
    df = df[~df["title"].str.lower().str.strip(" .").duplicated()]
    df = df.sort_values("key", key=lambda s: s.str.zfill(15)).reset_index(drop=True)
    return df, n_raw - n_no_title - len(df), n_no_title


TEMPLATE_CSV = (
    "title,abstract,keywords,year,doi,authors,journal,citations\n"
    '"Collaborative care for depression in primary care: a randomised trial","Background: ...",'
    '"collaborative care; depression; primary care",2016,10.1000/example1,"Smith J; Lee K; Tremblay M",'
    '"Example Journal",42\n'
    '"Nurse-led care management for depression","Objective: ...","nurse; care management",2021,'
    '10.1000/example2,"Roy A; Chen L","Another Journal",7\n'
)

# ----------------------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------------------

CSS = """
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.kpi{background:#f6f8fa;border-radius:10px;padding:12px 14px}
.kpi .v{font-size:1.9rem;font-weight:700;line-height:1.1}
.kpi .l{font-size:.85rem;color:#57606a}
.bar-row{display:grid;grid-template-columns:minmax(0,1fr) 90px;gap:8px;align-items:center;margin:6px 0}
.bar{height:10px;border-radius:5px;background:#e6e9ee}
.bar>div{height:10px;border-radius:5px}
.article-card{border:1px solid #e1e4e8;border-radius:10px;padding:12px 14px;margin-top:10px}
.methods-text{white-space:pre-wrap;background:#f6f8fa;border-radius:8px;padding:12px;font-size:.92rem}
.preview-table{font-size:.8rem}
"""

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.accordion(
            ui.accordion_panel(
                "1 · Upload articles",
                ui.input_file("data_file", "CSV, TSV or Excel file of articles",
                              accept=[".csv", ".tsv", ".txt", ".xlsx", ".xls"]),
                ui.p("One row per article. Needs at least a title column; abstracts and keywords "
                     "make the topics much better. Exports from OpenAlex, Scopus, Web of Science, "
                     "PubMed, Zotero and Covidence are recognised.", class_="small text-muted"),
                ui.download_button("dl_template", "Download an example CSV", class_="btn-sm"),
                ui.output_ui("columns_ui"),
            ),
            ui.accordion_panel(
                "2 · Topic model",
                ui.input_select("model", "Embedding model", EMBEDDING_MODELS),
                ui.input_select("representation", "Topic words", REPRESENTATIONS),
                ui.layout_columns(
                    ui.input_numeric("min_topic_size", "Min. topic size", 20, min=3, max=1000),
                    ui.input_numeric("n_neighbors", "UMAP neighbours", 15, min=2, max=200),
                ),
                ui.layout_columns(
                    ui.input_numeric("max_topic_size", "Max. topic size (0 = no limit)", 0, min=0, step=50),
                    ui.input_numeric("top_n_words", "Words in topic labels", 2, min=1, max=8),
                ),
                ui.layout_columns(
                    ui.input_numeric("seed", "Random seed", 42, min=0),
                    ui.input_numeric("common_pct", "Leave out words in > % of articles", 40,
                                     min=0, max=100, step=5),
                ),
                ui.input_text("nr_topics", "Number of topics (empty = as found, 'auto' = merge similar)", ""),
                ui.input_slider("separation", "Cluster separation on the map (0 = none)", 0, 0.9, 0, step=0.1),
                ui.input_checkbox("reduce_outliers", "Reassign outliers to nearest topic", True),
                ui.p("Tip: if one topic is very large, set Max. topic size (e.g. 10% of your "
                     "articles); if there are too many small topics, raise Min. topic size.",
                     class_="small text-muted"),
            ),
            ui.accordion_panel(
                "3 · Load a saved project (optional)",
                ui.p("Upload a project CSV saved from the Export tab to see a finished map again "
                     "without re-running the model.", class_="small text-muted"),
                ui.input_file("project_file", "Project CSV", accept=[".csv"]),
            ),
            id="settings", open=["1 · Upload articles"], multiple=True,
        ),
        ui.input_task_button("run", "Build topic map", label_busy="Building the map…",
                             class_="btn-success w-100"),
        ui.output_ui("build_progress"),
        width=400,
    ),
    ui.head_content(ui.tags.script(ui.HTML(get_plotlyjs()))),
    ui.tags.style(CSS),
    ui.output_ui("status"),
    ui.navset_card_tab(
        ui.nav_panel("Overview", ui.output_ui("overview")),
        ui.nav_panel(
            "Map",
            ui.layout_columns(
                ui.input_selectize("highlight", "Highlight topics", {}, multiple=True,
                                   options={"placeholder": "All topics"}),
                ui.input_text("kw_filter", "Highlight articles mentioning",
                              placeholder="e.g. nurse*, collaborative care"),
                ui.input_slider("years", "Years", min=1900, max=THIS_YEAR,
                                value=(1900, THIS_YEAR), sep="", step=1),
                ui.div(
                    ui.input_radio_buttons("geo", "Geography (needs affiliations)",
                                           {"all": "All", "canada": "Canada", "quebec": "Quebec"},
                                           inline=True),
                    ui.input_radio_buttons("geo_basis", None,
                                           {"first": "first author", "any": "any author"}, inline=True),
                ),
                col_widths=[3, 3, 3, 3],
            ),
            ui.layout_columns(
                ui.input_radio_buttons("fade_mode", "Articles outside the selection",
                                       {"fade": "Fade", "hide": "Hide"}, inline=True),
                ui.input_switch("show_labels", "Topic labels", True),
                ui.input_slider("label_size", "Label size", 8, 24, 12, step=1),
                ui.input_slider("point_size", "Dot size", 2, 14, 6, step=1),
                ui.div(ui.input_switch("show_outliers", "Show outliers", True),
                       ui.input_switch("zoom_core", "Zoom on main clusters", True),
                       ui.input_switch("size_by_citations", "Dot size by citations", False),
                       ui.input_switch("show_legend", "Legend", True),
                       ui.input_switch("open_on_click", "Clicking a dot opens the article", True)),
                col_widths=[3, 2, 2, 2, 3],
            ),
            ui.input_text("map_title", "Map title", placeholder="e.g. Depression & Primary Care Literature Map",
                          width="100%"),
            ui.output_ui("selection_note"),
            ui.output_ui("topic_map"),
            ui.output_ui("clicked_article"),
        ),
        ui.nav_panel(
            "Trends",
            ui.layout_columns(
                ui.input_numeric("recent_years", "Recent window (years)", 5, min=1, max=30),
                ui.input_numeric("heat_start", "Heatmap from year", 2000, min=1800, max=THIS_YEAR),
                ui.input_switch("heat_share", "Heatmap as % of each year", True),
                col_widths=[3, 3, 6],
            ),
            ui.h5("Publications per year (lines = highlighted topics)"),
            ui.output_ui("year_plot"),
            ui.h5("Topic growth"),
            ui.output_ui("growth_note"),
            ui.output_data_frame("growth_table"),
            ui.h5("Topics over time"),
            ui.output_ui("heatmap"),
        ),
        ui.nav_panel(
            "Topics",
            ui.layout_columns(
                ui.card(
                    ui.card_header("Topic names"),
                    ui.input_select("rename_topic", "Topic", {}),
                    ui.input_text("rename_text", "New name"),
                    ui.input_action_button("rename_btn", "Rename", class_="btn-primary"),
                    ui.hr(),
                    ui.input_password("claude_key", "Anthropic API key (optional)", ""),
                    ui.input_text("claude_model", "Claude model", "claude-haiku-5-5"),
                    ui.input_text("claude_context", "Topic of the review (helps naming)",
                                  placeholder="depression in primary care and collaborative care"),
                    ui.input_action_button("claude_btn", "Name all topics with Claude",
                                           class_="btn-outline-primary"),
                    ui.hr(),
                    ui.input_action_button("auto_names_btn", "Reset to automatic names",
                                           class_="btn-outline-secondary"),
                    ui.download_button("dl_names", "Download names (CSV)"),
                    ui.input_file("names_file", "Upload names (CSV: topic, name)", accept=[".csv"]),
                    ui.hr(),
                    ui.input_selectize("merge_topics", "Merge topics", {}, multiple=True),
                    ui.input_action_button("merge_btn", "Merge selected", class_="btn-outline-danger"),
                ),
                ui.div(ui.output_ui("sizes_plot"), ui.output_data_frame("topics_table")),
                col_widths=[3, 9],
            ),
        ),
        ui.nav_panel(
            "Articles",
            ui.p("Articles in the current map selection (highlighted topics, keywords, years, "
                 "geography). Download them for screening or full-text review.",
                 class_="text-muted small"),
            ui.layout_columns(
                ui.download_button("dl_sel_csv", "Selection (CSV)"),
                ui.download_button("dl_sel_ris", "Selection (RIS for Zotero, EndNote, Covidence)"),
                col_widths=[3, 5]),
            ui.output_data_frame("articles_table"),
        ),
        ui.nav_panel(
            "Methods",
            ui.p("Parameters of the current map and a methods paragraph you can adapt.",
                 class_="text-muted small"),
            ui.output_ui("methods"),
        ),
        ui.nav_panel(
            "Export",
            ui.h5("Figures"),
            ui.p("High-resolution images of the map as it is currently shown (filters, "
                 "highlights, labels and title included). The PNG is saved at 3× the size "
                 "below (1600 × 1100 → 4800 × 3300 pixels), sharp enough for a poster. You can "
                 "also use the camera icon at the top right of any chart.", class_="small text-muted"),
            *([ui.layout_columns(
                ui.input_numeric("img_w", "Width", 1600, min=600, max=4000, step=100),
                ui.input_numeric("img_h", "Height", 1100, min=400, max=4000, step=100),
                col_widths=[3, 3]),
              ui.layout_columns(
                ui.download_button("dl_png", "Map (PNG)"),
                ui.download_button("dl_svg", "Map (SVG)"),
                ui.download_button("dl_pdf", "Map (PDF)"),
                ui.download_button("dl_html", "Interactive map (HTML)"),
                ui.download_button("dl_trend_png", "Trend chart (PNG)"),
                ui.download_button("dl_sizes_png", "Topic sizes (PNG)"),
                col_widths=[2, 2, 2, 2, 2, 2])] if HAS_KALEIDO else [
              ui.div(ui.HTML("<b>To save a chart as an image:</b> hover over it and click the "
                             "<b>camera icon</b> at its top right. The PNG is saved at 4× screen "
                             "resolution, sharp enough for a poster. Set up the map first (title, "
                             "labels, highlights), then click the camera."), class_="alert alert-info"),
              ui.download_button("dl_html", "Interactive map (HTML)")]),
            ui.hr(),
            ui.h5("Data"),
            ui.layout_columns(
                ui.download_button("dl_project", "Save project (CSV, reload later)"),
                ui.download_button("dl_topics", "Topics with statistics (CSV)"),
                col_widths=[4, 4]),
        ),
        id="tabs",
    ),
    title="Topic map from a CSV file · BERTopic",
    fillable=False,
)


# ----------------------------------------------------------------------------------------
# Server
# ----------------------------------------------------------------------------------------

_PLOT_CONFIG = {"scrollZoom": True, "displaylogo": False,
                "toImageButtonOptions": {"format": "png", "scale": 4}}


def plot_html(fig: go.Figure, div_id: str, click_input: str | None = None,
              urls: list[str] | None = None, open_on_click: bool = False):
    """A Plotly chart as plain HTML. With click_input, clicking a dot sends its customdata to
    that Shiny input; with urls and open_on_click it also opens the article in a new tab."""
    post = ""
    if click_input:
        post = ("var gd=document.getElementById('{plot_id}');"
                + ("var urls=" + json.dumps(urls) + ";" if (urls and open_on_click) else "var urls=null;")
                + "gd.on('plotly_click',function(e){var p=e.points&&e.points[0];"
                "if(!p||p.customdata===undefined)return;"
                "if(urls&&urls[p.customdata]){window.open(urls[p.customdata],'_blank','noopener');}"
                "if(window.Shiny){Shiny.setInputValue('" + click_input + "',p.customdata,{priority:'event'});}});")
    return ui.HTML(fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                               post_script=post or None, config=_PLOT_CONFIG))


def _fmt(n) -> str:
    return f"{int(n):,}" if pd.notna(n) else "–"


def server(input, output, session):
    corpus = reactive.value(None)      # dict with df, model objects, file info, params
    names = reactive.value({})         # topic id -> display name
    clicked = reactive.value(None)     # df index of the last clicked dot
    table = reactive.value(None)       # {"df": raw uploaded table, "name": file name}
    status_msg = reactive.value("Step 1: upload a CSV of articles. Step 2: check the columns "
                                "and click <b>Build topic map</b>.")

    def auto_names(words: dict[int, list[str]]) -> dict[int, str]:
        n = int(input.top_n_words() or 2)
        out = {t: auto_name(w, n) for t, w in words.items()}
        out[-1] = "Outliers"
        return out

    # ---- Upload and columns ---------------------------------------------------------------
    @render.download(filename="example_articles.csv")
    def dl_template():
        yield TEMPLATE_CSV

    @reactive.effect
    @reactive.event(input.data_file)
    def _read_upload():
        f = input.data_file()[0]
        try:
            d = read_table(f["datapath"], f["name"])
            if d.empty:
                raise ValueError("the file has no rows.")
            table.set({"df": d, "name": f["name"]})
            status_msg.set(f"<b>{html.escape(f['name'])}</b>: {len(d):,} rows, {d.shape[1]} columns. "
                           "Check the columns in the sidebar, then click <b>Build topic map</b>.")
        except Exception as e:  # noqa: BLE001
            table.set(None)
            ui.notification_show(f"Could not read the file: {e}", type="error", duration=None)

    @render.ui
    def columns_ui():
        t = table()
        if t is None:
            return None
        d = t["df"]
        guess = guess_columns(d)
        opts = [NONE] + list(d.columns)
        rows = [ui.h6("Columns", class_="mt-3")]
        for field, label in FIELD_LABELS.items():
            if field == "keywords":
                rows.append(ui.input_selectize("col_keywords", label, list(d.columns),
                                               selected=guess["keywords"], multiple=True))
            else:
                rows.append(ui.input_select(f"col_{field}", label, opts, selected=guess[field]))
        tc = guess["title"]
        ac = guess["abstract"]
        n_abs = int((d[ac].astype(str).str.strip().str.len() > 20).sum()) if ac != NONE else 0
        rows.append(ui.p(f"{len(d):,} rows · {n_abs:,} with an abstract" +
                         ("" if tc != NONE else " · no title column found: please choose one"),
                         class_="small " + ("text-muted" if tc != NONE else "text-danger")))
        return ui.div(*rows)

    def chosen_columns() -> dict[str, object]:
        out = {}
        for field in FIELD_LABELS:
            try:
                out[field] = list(input.col_keywords() or []) if field == "keywords" else input[f"col_{field}"]()
            except Exception:  # noqa: BLE001 - inputs not drawn yet
                out[field] = [] if field == "keywords" else NONE
        return out

    # ---- Background modelling --------------------------------------------------------------
    pending = reactive.value(None)     # {"df", "info", "prog", "start"} while a map is being built

    @ui.bind_task_button(button_id="run")
    @reactive.extended_task
    async def model_task(docs, params, extra, prog):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_pool(), run_model_job, docs, params, extra, prog)

    @reactive.effect
    def _model_done():
        st = model_task.status()
        if st not in ("success", "error"):
            return
        with reactive.isolate():
            pend = pending()
            if pend is None:
                return
            pending.set(None)
            if st == "error":
                global _POOL
                try:
                    model_task.result()
                except concurrent.futures.process.BrokenProcessPool:
                    _POOL = None
                    ui.notification_show("The server ran out of memory while building the map. "
                                         "Try a smaller file, or run the app on your own computer.",
                                         type="error", duration=None)
                except Exception as e:  # noqa: BLE001
                    ui.notification_show(f"Error while building the map: {e}", type="error", duration=None)
                return
            try:
                res = model_task.result()
                _install_corpus(pend["df"], res, pend["info"], auto_names(res["words"]))
                mins = (time.time() - pend["start"]) / 60
                ui.notification_show(f"Map ready ({mins:.1f} min). Open the Map tab.", type="message",
                                     duration=8)
            except Exception as e:  # noqa: BLE001
                ui.notification_show(f"Error: {e}", type="error", duration=None)

    @render.ui
    def build_progress():
        if model_task.status() != "running":
            return None
        reactive.invalidate_later(1.5)
        pend = pending()
        info = {"v": 5, "m": "Working", "d": ""}
        if pend:
            try:
                info = json.loads(Path(pend["prog"]).read_text())
            except (OSError, ValueError):
                pass
        el = int(time.time() - pend["start"]) if pend else 0
        return ui.div(
            ui.div(ui.div(style=f"width:{int(info.get('v', 5))}%;height:8px;background:#198754;border-radius:4px"),
                   style="background:#e9ecef;border-radius:4px;margin-top:8px"),
            ui.div(f"{info.get('m', '')} {('· ' + info['d']) if info.get('d') else ''}", class_="small mt-1"),
            ui.div(f"Elapsed {el // 60}:{el % 60:02d}. Keep this page open; if the connection drops, "
                   "upload the same file and click Build again: finished work is reused.",
                   class_="small text-muted"))

    # ---- Build the map ----------------------------------------------------------------------
    @reactive.effect
    @reactive.event(input.run)
    def _run():
        t = table()
        if t is None:
            ui.notification_show("Upload a CSV file of articles first (sidebar, step 1).", type="warning")
            return
        cols = chosen_columns()
        if cols.get("title") in (None, NONE):
            ui.notification_show("Choose the column that contains the article titles.", type="warning")
            return
        try:
            with ui.Progress(min=0, max=100) as p:
                p.set(3, message="Reading articles")
                recs = records_from_table(t["df"], cols)
                df, n_dupes, n_no_title = clean_records(recs)
                if len(df) < 20:
                    raise ValueError(f"Only {len(df)} usable articles; BERTopic needs more "
                                     "documents (at least ~20, ideally hundreds).")
                if len(df) > MAX_DOCS:
                    raise ValueError(f"{len(df):,} articles is more than this server can model "
                                     f"(limit {MAX_DOCS:,}). Split the file or run the app locally.")
                df["doc"] = [build_doc(r, False) for r in df.to_dict("records")]
                params = {
                    "model": input.model(), "representation": input.representation(),
                    "min_topic_size": int(input.min_topic_size() or 20),
                    "n_neighbors": int(input.n_neighbors() or 15),
                    "reduce_outliers": bool(input.reduce_outliers()),
                    "nr_topics": (input.nr_topics() or "").strip().lower(),
                    "seed": int(input.seed() or 42),
                    "top_n_words": int(input.top_n_words() or 2),
                    "common_pct": float(input.common_pct() or 0),
                    "separation": float(input.separation() or 0),
                    "max_topic_size": int(input.max_topic_size() or 0),
                    "columns": {k: v for k, v in cols.items() if v not in (NONE, [], None)},
                }
            info = {"file": t["name"], "n_rows": len(t["df"]), "n_dupes": n_dupes,
                    "n_no_title": n_no_title, "date": date.today().isoformat(), "params": params,
                    "has_geo": bool(cols.get("affiliation") not in (None, NONE)
                                    or "canada_first" in t["df"].columns)}
            prog = str(CACHE_DIR / f"progress_{session.id}.json")
            _write_progress(prog, 5, "Starting", "")
            pending.set({"df": df, "info": info, "prog": prog, "start": time.time()})
            docs = df["doc"].tolist()
            model_task(docs, params, sorted(common_words(docs, params["common_pct"] / 100)), prog)
        except Exception as e:  # noqa: BLE001
            ui.notification_show(f"Error: {e}", type="error", duration=None)

    def _install_corpus(df: pd.DataFrame, res: dict, info: dict, nm: dict[int, str]):
        df = df.copy().reset_index(drop=True)
        df["topic"] = np.asarray(res["topics"]).astype(int)
        df["x"], df["y"] = np.asarray(res["xy"])[:, 0], np.asarray(res["xy"])[:, 1]
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
        df["citations"] = pd.to_numeric(df["citations"], errors="coerce")
        df["kw_text"] = df["keywords"].map(lambda k: "; ".join(k) if isinstance(k, list) else str(k or ""))
        for c in ("canada_first", "canada_any", "quebec_first", "quebec_any"):
            df[c] = df[c].map(lambda v: str(v).strip().lower() in ("true", "1", "yes"))
        df["hover"] = build_hover(df, nm)
        reps = {}
        if res.get("emb") is not None:
            reps = representative_idx(res["emb"], df["topic"].to_numpy())
        corpus.set({**res, "df": df, "reps": reps, **info})
        names.set(nm)
        clicked.set(None)
        _refresh_controls(df, nm)
        n_topics = len([t for t in nm if t != -1])
        n_out = int((df["topic"] == -1).sum())
        n_abs = int((df["abstract"].str.len() > 0).sum())
        status_msg.set(
            f"<b>{html.escape(str(info.get('file', '')))}</b>: {info.get('n_rows', len(df)):,} rows · "
            f"<b>{len(df):,}</b> articles mapped ({n_abs:,} with abstract; "
            f"{info.get('n_dupes', 0):,} duplicates and {info.get('n_no_title', 0):,} untitled removed) · "
            f"<b>{n_topics}</b> topics · {n_out:,} outliers")

    def _refresh_controls(df: pd.DataFrame, nm: dict[int, str]):
        choices = {str(t): f"{nm.get(t, t)} ({c:,})"
                   for t, c in df["topic"].value_counts().sort_index().items() if t != -1}
        ui.update_selectize("highlight", choices=choices, selected=[])
        ui.update_selectize("merge_topics", choices=choices, selected=[])
        ui.update_select("rename_topic", choices=choices)
        yrs = df["year"].dropna()
        if len(yrs):
            lo, hi = int(yrs.min()), int(yrs.max())
            ui.update_slider("years", min=lo, max=hi, value=(lo, hi))

    def _set_names(nm: dict[int, str], keep_selection: bool = True):
        corp = corpus()
        if corp is None:
            return
        nm = {**nm, -1: "Outliers"}
        df = corp["df"]
        df["hover"] = build_hover(df, nm)
        names.set(nm)
        sel_h, sel_r = list(input.highlight()), input.rename_topic()
        choices = {str(t): f"{nm.get(t, t)} ({c:,})"
                   for t, c in df["topic"].value_counts().sort_index().items() if t != -1}
        ui.update_selectize("highlight", choices=choices, selected=sel_h if keep_selection else [])
        ui.update_selectize("merge_topics", choices=choices, selected=[])
        ui.update_select("rename_topic", choices=choices, selected=sel_r)

    # ---- Load a saved project -------------------------------------------------------------
    @reactive.effect
    @reactive.event(input.project_file)
    def _load_project():
        try:
            f = input.project_file()[0]
            df = pd.read_csv(f["datapath"], dtype={"pmid": str, "openalex_id": str, "doi": str, "key": str},
                             keep_default_na=False)
            need = {"key", "title", "topic", "x", "y"}
            if not need.issubset(df.columns):
                raise ValueError("this is not a project file saved by the app (missing columns "
                                 + ", ".join(sorted(need - set(df.columns))) + ").")
            for c, v in _empty_record().items():
                if c not in df.columns:
                    df[c] = "" if isinstance(v, list) else v
            for c in ("pmid", "openalex_id", "doi", "title", "abstract", "journal", "authors",
                      "url", "first_affiliation", "first_author", "doc_type", "language", "key"):
                df[c] = df[c].astype(str).replace("nan", "")
            for c in ("keywords", "mesh"):
                df[c] = df[c].astype(str).map(lambda s: [k.strip() for k in s.split(";") if k.strip()])
            df["topic"] = pd.to_numeric(df["topic"]).astype(int)
            df["x"], df["y"] = pd.to_numeric(df["x"]), pd.to_numeric(df["y"])
            nm = {-1: "Outliers"}
            if "topic_name" in df.columns:
                nm.update({int(t): str(n) for t, n in df[["topic", "topic_name"]].drop_duplicates("topic").values})
            words = {}
            if "topic_words" in df.columns:
                words = {int(t): str(w).split(", ") for t, w in
                         df[["topic", "topic_words"]].drop_duplicates("topic").values if int(t) != -1}
            meta = {}
            for col in ("project_info", "search_info"):
                if col in df.columns and str(df[col].iloc[0]).strip():
                    try:
                        meta = json.loads(df[col].iloc[0])
                    except ValueError:
                        pass
            res = {"topics": df["topic"].to_numpy(), "xy": df[["x", "y"]].to_numpy(),
                   "emb": None, "topic_model": None, "reducer2d": None, "embedder": None,
                   "words": words}
            info = {"file": meta.get("file") or meta.get("query") or f["name"],
                    "n_rows": meta.get("n_rows", meta.get("count", len(df))),
                    "n_dupes": meta.get("n_dupes", 0), "n_no_title": meta.get("n_no_title", 0),
                    "date": meta.get("date", ""), "params": meta.get("params", {}),
                    "has_geo": bool(df["canada_any"].astype(str).str.lower().eq("true").any())}
            keep = [c for c in df.columns if c not in ("topic_name", "topic_words", "project_info",
                                                       "search_info", "topic", "x", "y", "hover", "doc")]
            _install_corpus(df[keep], res, info, nm)
            ui.notification_show("Project loaded. Merging topics needs a fresh run.",
                                 type="message", duration=8)
        except Exception as e:  # noqa: BLE001
            ui.notification_show(f"Could not load the project: {e}", type="error", duration=None)

    # ---- Topic names ----------------------------------------------------------------------
    @reactive.effect
    @reactive.event(input.rename_btn)
    def _rename():
        t, txt = input.rename_topic(), input.rename_text().strip()
        if not t or not txt:
            return
        _set_names({**names(), int(t): txt})
        ui.update_text("rename_text", value="")

    @reactive.effect
    @reactive.event(input.rename_topic)
    def _prefill():
        t = input.rename_topic()
        if t:
            ui.update_text("rename_text", value=names().get(int(t), ""))

    @reactive.effect
    @reactive.event(input.auto_names_btn)
    def _reset_names():
        corp = corpus()
        if corp is None or not corp.get("words"):
            return
        _set_names(auto_names(corp["words"]))

    @reactive.effect
    @reactive.event(input.names_file)
    def _upload_names():
        try:
            d = pd.read_csv(input.names_file()[0]["datapath"])
            cols = {c.lower(): c for c in d.columns}
            nm = dict(names())
            for t, n in d[[cols["topic"], cols["name"]]].values:
                if str(n).strip() and str(n) != "nan":
                    nm[int(t)] = str(n).strip()
            _set_names(nm)
        except Exception as e:  # noqa: BLE001
            ui.notification_show(f"Could not read the names file: {e}", type="error")

    @reactive.effect
    @reactive.event(input.claude_btn)
    def _claude_names():
        corp = corpus()
        if corp is None:
            ui.notification_show("Build the map first.", type="warning")
            return
        key = input.claude_key().strip() or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            ui.notification_show("Enter an Anthropic API key (console.anthropic.com) or set "
                                 "ANTHROPIC_API_KEY on the server.", type="warning", duration=10)
            return
        df = corp["df"]
        topics = []
        for t in sorted(x for x in df["topic"].unique() if x != -1):
            idx = corp["reps"].get(t) or df.index[df["topic"] == t][:5].tolist()
            topics.append({"id": int(t), "words": corp["words"].get(t, []),
                           "titles": df.loc[idx, "title"].tolist()})
        try:
            with ui.Progress() as p:
                p.set(message="Asking Claude to name the topics")
                new = name_topics_with_claude(key, input.claude_model().strip(), topics,
                                              input.claude_context().strip() or corp.get("query", ""))
            _set_names({**names(), **new})
            ui.notification_show(f"{len(new)} topics named. Rename any of them by hand if needed.",
                                 type="message")
        except Exception as e:  # noqa: BLE001
            ui.notification_show(f"Error: {e}", type="error", duration=None)

    # ---- Merge topics ---------------------------------------------------------------------
    @reactive.effect
    @reactive.event(input.merge_btn)
    def _merge():
        corp = corpus()
        sel = [int(t) for t in input.merge_topics()]
        if corp is None or len(sel) < 2:
            ui.notification_show("Select at least two topics to merge.", type="warning")
            return
        if corp.get("topic_model") is None:
            ui.notification_show("Merging needs a fresh run (not available for a loaded project).",
                                 type="warning")
            return
        try:
            tm, df = corp["topic_model"], corp["df"]
            old_names = names()
            keep_name = old_names.get(min(sel), "")
            tm.merge_topics(df["doc"].tolist(), sel)
            topics = np.asarray(tm.topics_)
            # BERTopic renumbers topics by size after a merge: carry custom names over by
            # matching each new topic to the old topic it shares most articles with
            old = df["topic"].to_numpy()
            words = {t: _topic_words(tm, t) for t in sorted(set(topics.tolist())) if t != -1}
            auto = auto_names(words)
            nm = {-1: "Outliers"}
            for t in words:
                prev = pd.Series(old[topics == t]).mode()
                p0 = int(prev.iloc[0]) if len(prev) else None
                if p0 in sel:
                    nm[t] = keep_name or auto[t]
                else:
                    nm[t] = old_names.get(p0, auto[t])
            res = {**{k: corp[k] for k in ("emb", "topic_model", "reducer2d", "embedder",
                                           "vectorizer", "rep_model")},
                   "topics": topics, "xy": df[["x", "y"]].to_numpy(), "words": words}
            info = {k: corp.get(k) for k in INFO_KEYS}
            info["params"] = {**info["params"], "merged": info["params"].get("merged", 0) + 1}
            _install_corpus(df.drop(columns=["topic"]), res, info, nm)
            ui.notification_show("Topics merged.", type="message")
        except Exception as e:  # noqa: BLE001
            ui.notification_show(f"Error: {e}", type="error", duration=None)


    # ---- Shared view state ------------------------------------------------------------------
    def filters() -> dict:
        return {"years": input.years(), "geo": input.geo(), "geo_basis": input.geo_basis(),
                "topics": list(input.highlight()), "keywords": input.kw_filter(),
                "show_outliers": input.show_outliers()}

    def map_opts() -> dict:
        return {"fade_mode": input.fade_mode(), "show_labels": input.show_labels(),
                "label_size": input.label_size(), "point_size": input.point_size(),
                "size_by_citations": input.size_by_citations(), "show_legend": input.show_legend(),
                "zoom_core": input.zoom_core(),
                "title": input.map_title()}

    @reactive.calc
    def selection() -> pd.DataFrame:
        corp = corpus()
        req(corp)
        df = corp["df"]
        return df[focus_mask(df, filters())]

    @reactive.calc
    def stats() -> pd.DataFrame:
        corp = corpus()
        req(corp)
        return topic_stats(corp["df"], names(), int(input.recent_years() or 5))



    # ---- Outputs: status and overview -----------------------------------------------------
    @render.ui
    def status():
        return ui.div(ui.HTML(status_msg()), class_="small text-muted mb-2")

    @render.ui
    def overview():
        corp = corpus()
        if corp is None:
            t = table()
            if t is None:
                return ui.p("Upload a CSV of articles and click Build topic map.", class_="text-muted")
            prev = t["df"].head(5)
            return ui.div(
                ui.p(f"Preview of {html.escape(t['name'])} (first 5 of {len(t['df']):,} rows):", class_="small"),
                ui.HTML(prev.to_html(index=False, classes="table table-sm preview-table", max_cols=12,
                                     escape=True)))
        df = corp["df"]
        n = len(df)
        n_abs = int((df["abstract"].str.len() > 0).sum())
        yrs = df["year"].dropna()
        span = f"{int(yrs.min())}–{int(yrs.max())}" if len(yrs) else "–"
        n_topics = len([t for t in df["topic"].unique() if t != -1])
        sel = selection()
        st = stats()

        def kpi(v, label):
            return ui.div(ui.div(v, class_="v"), ui.div(label, class_="l"), class_="kpi")

        if corp.get("has_geo"):
            geo = ui.div(
                ui.tags.table(
                    ui.tags.tr(ui.tags.th(""), ui.tags.th("First author", class_="text-end"),
                               ui.tags.th("Any author", class_="text-end")),
                    ui.tags.tr(ui.tags.td("Canada"), ui.tags.td(_fmt(df["canada_first"].sum()), class_="text-end"),
                               ui.tags.td(_fmt(df["canada_any"].sum()), class_="text-end")),
                    ui.tags.tr(ui.tags.td("Quebec"), ui.tags.td(_fmt(df["quebec_first"].sum()), class_="text-end"),
                               ui.tags.td(_fmt(df["quebec_any"].sum()), class_="text-end")),
                    class_="table table-sm mb-1"),
                ui.p("Based on author affiliations in the file.", class_="small text-muted mb-0"))
        else:
            geo = ui.p("Not available: the file has no author-affiliation column.", class_="small text-muted")

        top = st[st["topic"] != -1].sort_values("articles", ascending=False)
        hl = [int(t) for t in input.highlight()]
        show = top[top["topic"].isin(hl)] if hl else top.head(8)
        mx = max(int(show["articles"].max()) if len(show) else 1, 1)
        bars = [ui.div(
            ui.div(ui.div(f"{r.name}", class_="small"),
                   ui.div(ui.div(style=f"width:{100 * r.articles / mx:.0f}%;background:{topic_color(r.topic)}"),
                          class_="bar")),
            ui.div(f"{r.articles:,} · {r.pct_corpus:.1f}%", class_="small text-end"),
            class_="bar-row") for r in show.itertuples()]
        growth = top[top["articles"] >= max(10, int((corp.get("params") or {}).get("min_topic_size", 10)))]
        growth = growth.sort_values("pct_recent", ascending=False).head(5)
        growth_items = [ui.tags.li(f"{r.name}: {r.pct_recent:.1f}% of its {r.articles:,} articles")
                        for r in growth.itertuples()]
        return ui.div(
            ui.div(f"{corp.get('file', '')}" + (f" · modelled {corp['date']}" if corp.get("date") else ""),
                   class_="mb-3 small text-muted"),
            ui.layout_columns(
                ui.card(ui.card_header("Articles"),
                        ui.div(kpi(_fmt(corp.get("n_rows", n)), "Rows in file"), kpi(_fmt(n), "Mapped"),
                               kpi(_fmt(n_abs), "With abstract"), kpi(_fmt(n - n_abs), "Title only"),
                               kpi(span, "Time span"), kpi(str(n_topics), "Topics found"),
                               kpi(_fmt(len(sel)), "In current selection"), class_="kpi-grid")),
                ui.card(ui.card_header("Geographic coverage"), geo),
                col_widths=[7, 5]),
            ui.layout_columns(
                ui.card(ui.card_header("Highlighted topics" if hl else "Largest topics"), *bars),
                ui.card(ui.card_header(f"Fastest recent growth ({st.attrs.get('window', '')})"),
                        ui.tags.ul(*growth_items, class_="mb-1"),
                        ui.p("Share of each topic's articles published in the recent window "
                             "(set on the Trends tab).", class_="small text-muted mb-0")),
                col_widths=[7, 5]),
        )

    # ---- Methods ----------------------------------------------------------------------------
    @render.ui
    def methods():
        corp = corpus()
        if corp is None:
            return ui.p("Build a map first.", class_="text-muted")
        p = corp.get("params") or {}
        df = corp["df"]
        n_topics = len([t for t in df["topic"].unique() if t != -1])
        model = p.get("model", "all-MiniLM-L6-v2")
        dims = 384 if "MiniLM" in model else 768
        yrs = df["year"].dropna()
        span = f"{int(yrs.min())}–{int(yrs.max())}" if len(yrs) else ""
        cols = p.get("columns", {})
        text_parts = "title" + (" + keywords" if cols.get("keywords") else "") + (" + abstract" if cols.get("abstract") else "")
        rows = [
            ("Data file", str(corp.get("file", ""))), ("Modelled on", corp.get("date", "")),
            ("Rows in file", _fmt(corp.get("n_rows"))),
            ("Duplicates / untitled removed", f"{corp.get('n_dupes', 0):,} / {corp.get('n_no_title', 0):,}"),
            ("Documents modelled", f"{len(df):,} ({text_parts}; {int((df['abstract'].str.len() > 0).sum()):,} with abstract)"),
            ("Embedding model", f"{model} ({dims}-dimensional sentence embeddings)"),
            ("Dimension reduction", f"UMAP, {p.get('n_neighbors', '')} neighbours, 5 components "
                                    "(clustering) and 2 components (map), cosine distance"),
            ("Clustering", f"HDBSCAN, minimum cluster size {p.get('min_topic_size', '')}"
                           + (f", maximum cluster size {p.get('max_topic_size')}" if p.get("max_topic_size") else "")),
            ("Topic words", REPRESENTATIONS.get(p.get("representation", "ctfidf"), "")
                            + f"; labels = top {p.get('top_n_words', 2)} words"),
            ("Very common words left out", f"words in more than {p.get('common_pct', 0):.0f}% of articles"
                                           if p.get("common_pct") else "none"),
            ("Map layout", f"2D UMAP, cluster separation {p.get('separation', 0)}"),
            ("Topics found", f"{n_topics} (+ outliers: {int((df['topic'] == -1).sum()):,})"),
            ("Outliers reassigned", "yes" if p.get("reduce_outliers") else "no"),
            ("Random seed", str(p.get("seed", 42))),
        ]
        text = (
            f"After removing {corp.get('n_dupes', 0):,} duplicates and {corp.get('n_no_title', 0):,} records "
            f"without a title, {len(df):,} documents" + (f" published {span}" if span else "") +
            f" were analysed. Each document combined the {text_parts.replace(' + ', ', ')} (when available). "
            f"Documents were embedded with the sentence-transformer model {model} ({dims} dimensions) and "
            f"clustered with BERTopic: UMAP reduced the embeddings to five dimensions "
            f"({p.get('n_neighbors', '')} neighbours, cosine distance), HDBSCAN grouped semantically "
            f"similar documents (minimum cluster size {p.get('min_topic_size', '')}"
            + (f", maximum {p.get('max_topic_size')}" if p.get("max_topic_size") else "") + "), "
            "and class-based TF-IDF identified the words that characterise each topic"
            + (f" (words occurring in more than {p.get('common_pct'):.0f}% of documents were excluded)"
               if p.get("common_pct") else "") + ". A separate two-dimensional UMAP projection was used "
            f"to draw an interactive map. The analysis identified {n_topics} topics"
            + ("; documents not assigned to any cluster were reassigned to the nearest topic"
               if p.get("reduce_outliers") else "") +
            f". A fixed random seed ({p.get('seed', 42)}) was used for reproducibility. Publication trends "
            f"were described as the share of each topic's documents published in the last "
            f"{int(input.recent_years() or 5)} years.")
        return ui.div(
            ui.tags.table(*[ui.tags.tr(ui.tags.th(k, style="width:240px"), ui.tags.td(v)) for k, v in rows],
                          class_="table table-sm"),
            ui.h6("Methods paragraph"), ui.div(text, class_="methods-text"))

    # ---- Map --------------------------------------------------------------------------------
    @render.ui
    def selection_note():
        corp = corpus()
        if corp is None:
            return ui.p("Build a map to see it here.", class_="text-muted")
        n, k = len(corp["df"]), len(selection())
        if k == n:
            return None
        return ui.div(ui.HTML(f"<b>{k:,}</b> of {n:,} articles match the current selection."),
                      class_="small mb-1")

    @render.ui
    def topic_map():
        corp = corpus()
        req(corp)
        fig = build_map(corp, names(), filters(), map_opts(), None)
        return plot_html(fig, "topic_map_plot", click_input="map_click",
                         urls=corp["df"]["url"].tolist(), open_on_click=bool(input.open_on_click()))

    @reactive.effect
    @reactive.event(input.map_click)
    def _on_click():
        v = input.map_click()
        if v is not None:
            clicked.set(int(v))

    @render.ui
    def clicked_article():
        corp = corpus()
        i = clicked()
        if corp is None or i is None or i not in corp["df"].index:
            return ui.p("Click a dot to show the article and its links here.",
                        class_="small text-muted mt-2")
        r = corp["df"].loc[i]
        links = []
        if r["openalex_id"]:
            links.append(ui.a("OpenAlex", href=f"https://openalex.org/{r['openalex_id']}", target="_blank"))
        if r["doi"]:
            links.append(ui.a("DOI / publisher", href=f"https://doi.org/{r['doi']}", target="_blank"))
        if r["pmid"]:
            links.append(ui.a("PubMed", href=f"https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/", target="_blank"))
        sep = []
        for j, a in enumerate(links):
            sep += ([" · "] if j else []) + [a]
        meta = " · ".join(str(x) for x in (
            r["authors"], r["journal"],
            int(r["year"]) if pd.notna(r["year"]) else "n.d.",
            f"{int(r['citations']):,} citations" if pd.notna(r["citations"]) else "") if x)
        return ui.div(
            ui.h6(r["title"]), ui.div(meta, class_="small text-muted"),
            ui.div(f"Topic: {names().get(int(r['topic']), 'Outliers')}"
                   + (f" · First author: {r['first_affiliation']}" if r["first_affiliation"] else ""),
                   class_="small"),
            ui.p(r["abstract"] or "(no abstract)", class_="small mt-2 mb-2"),
            ui.div(*sep, class_="small"), class_="article-card")


    # ---- Trends -----------------------------------------------------------------------------
    @render.ui
    def year_plot():
        corp = corpus()
        req(corp)
        return plot_html(year_figure(corp["df"], names(), [int(t) for t in input.highlight()]), "year_plot_div")

    @render.ui
    def growth_note():
        corp = corpus()
        req(corp)
        st = stats()
        return ui.p(ui.HTML(
            f"<b>Recent</b> = published {st.attrs.get('window', '')}; <b>growth ratio</b> = recent "
            f"articles ÷ articles in the {int(input.recent_years() or 5)} years before. "
            "Sort by clicking a column header."), class_="small text-muted")

    @render.data_frame
    def growth_table():
        st = stats()
        d = st[st["topic"] != -1][["topic", "name", "articles", "pct_corpus", "recent",
                                   "pct_recent", "growth_ratio", "median_year"]].copy()
        d["pct_corpus"] = d["pct_corpus"].round(1)
        d["pct_recent"] = d["pct_recent"].round(1)
        d = d.rename(columns={"pct_corpus": "% of corpus", "recent": "recent articles",
                              "pct_recent": "% recent", "growth_ratio": "growth ratio",
                              "median_year": "median year"})
        return render.DataGrid(d.sort_values("% recent", ascending=False), filters=False, height="420px")

    @render.ui
    def heatmap():
        corp = corpus()
        req(corp)
        return plot_html(heatmap_figure(corp["df"], names(), int(input.heat_start() or 2000),
                                        input.heat_share()), "heatmap_div")


    # ---- Topics -----------------------------------------------------------------------------
    @render.ui
    def sizes_plot():
        return plot_html(sizes_figure(stats(), [int(t) for t in input.highlight()]), "sizes_div")

    def topics_out() -> pd.DataFrame:
        corp = corpus()
        req(corp)
        st = stats().copy()
        df = corp["df"]
        st["top_words"] = st["topic"].map(lambda t: ", ".join(corp["words"].get(t, [])))
        st["example_titles"] = st["topic"].map(
            lambda t: " | ".join(df.loc[corp["reps"].get(t, []), "title"].tolist()) if corp["reps"].get(t) else "")
        comp = None
        if comp is not None:
            placed = comp[comp["placed"]]
            for g in dict.fromkeys(placed["group"]):
                cnt = placed[placed["group"] == g].groupby("topic").size()
                st[f"list: {g}"] = st["topic"].map(cnt).fillna(0).astype(int)
        st["pct_corpus"] = st["pct_corpus"].round(1)
        st["pct_recent"] = st["pct_recent"].round(1)
        cols = ["topic", "name", "articles", "pct_corpus", "pct_recent", "median_year", "citations",
                "canada", "quebec", "top_words", "example_titles", *[c for c in st.columns if c.startswith("list: ")]]
        return st[cols].rename(columns={"citations": "median_citations",
                                        "canada": "canada_first_author", "quebec": "quebec_first_author"})

    @render.data_frame
    def topics_table():
        return render.DataGrid(topics_out(), filters=True, height="500px")


    # ---- Articles ---------------------------------------------------------------------------
    def articles_out(d: pd.DataFrame) -> pd.DataFrame:
        nm = names()
        o = d.copy()
        o["topic_name"] = o["topic"].map(lambda t: nm.get(t, ""))
        o["keywords"] = o["kw_text"]
        o["has_abstract"] = o["abstract"].str.len() > 0
        return o[["openalex_id", "pmid", "doi", "year", "title", "authors", "journal", "citations",
                  "doc_type", "topic", "topic_name", "canada_first", "quebec_first", "canada_any",
                  "quebec_any", "first_affiliation", "keywords", "has_abstract", "abstract", "url"]]

    @render.data_frame
    def articles_table():
        d = articles_out(selection()).drop(columns=["abstract", "first_affiliation", "keywords"])
        return render.DataGrid(d, filters=True, height="620px")

    @render.download(filename=lambda: f"selected_articles_{date.today()}.csv")
    def dl_sel_csv():
        yield articles_out(selection()).to_csv(index=False)

    @render.download(filename=lambda: f"selected_articles_{date.today()}.ris")
    def dl_sel_ris():
        yield to_ris(selection(), names())


    # ---- Exports ------------------------------------------------------------------------------
    def export_map(fmt: str) -> bytes:
        corp = corpus()
        req(corp)
        fig = build_map(corp, names(), filters(), map_opts(), None, webgl=False)
        fig.update_layout(height=None, dragmode=False, legend=dict(font=dict(size=13)))
        return fig.to_image(format=fmt, width=int(input.img_w() or 1600),
                            height=int(input.img_h() or 1100), scale=3 if fmt == "png" else 1)

    @render.download(filename="topic_map.png")
    def dl_png():
        yield export_map("png")

    @render.download(filename="topic_map.svg")
    def dl_svg():
        yield export_map("svg")

    @render.download(filename="topic_map.pdf")
    def dl_pdf():
        yield export_map("pdf")

    @render.download(filename="topic_map.html")
    def dl_html():
        corp = corpus()
        req(corp)
        fig = build_map(corp, names(), filters(), map_opts(), None)
        df = corp["df"]
        urls = df["url"].where(df["url"] != "", "https://doi.org/" + df["doi"]).tolist()
        js = ("var urls=" + json.dumps(urls) + ";"
              "document.getElementById('{plot_id}').on('plotly_click',function(e){"
              "var p=e.points[0]; if(p&&p.customdata!==undefined&&urls[p.customdata]){"
              "window.open(urls[p.customdata],'_blank');}});")
        fig.update_layout(height=None)
        yield fig.to_html(include_plotlyjs="cdn", full_html=True, post_script=js,
                          config={"scrollZoom": True, "toImageButtonOptions":
                                  {"format": "png", "scale": 4, "filename": "topic_map"}},
                          default_height="95vh")

    @render.download(filename="publications_per_year.png")
    def dl_trend_png():
        corp = corpus()
        req(corp)
        fig = year_figure(corp["df"], names(), [int(t) for t in input.highlight()])
        yield fig.to_image(format="png", width=1600, height=800, scale=2)

    @render.download(filename="topic_sizes.png")
    def dl_sizes_png():
        st = stats()
        fig = sizes_figure(st, [int(t) for t in input.highlight()])
        yield fig.to_image(format="png", width=1600, height=max(800, 30 * len(st) + 100), scale=2)

    @render.download(filename=lambda: f"topic_map_project_{date.today()}.csv")
    def dl_project():
        corp = corpus()
        req(corp)
        nm = names()
        d = corp["df"].drop(columns=["hover", "doc"], errors="ignore").copy()
        d["keywords"] = d["kw_text"]
        d["mesh"] = d["mesh"].map(lambda m: "; ".join(m) if isinstance(m, list) else str(m or ""))
        d = d.drop(columns=["kw_text"])
        d["topic_name"] = d["topic"].map(lambda t: nm.get(t, ""))
        d["topic_words"] = d["topic"].map(lambda t: ", ".join(corp["words"].get(t, [])))
        info = {k: corp.get(k) for k in INFO_KEYS}
        d["project_info"] = ""
        d.loc[d.index[0], "project_info"] = json.dumps(info, default=str)
        yield d.to_csv(index=False)

    @render.download(filename="topics.csv")
    def dl_topics():
        yield topics_out().to_csv(index=False)

    @render.download(filename="topic_names.csv")
    def dl_names():
        nm = names()
        yield pd.DataFrame([{"topic": t, "name": n} for t, n in sorted(nm.items()) if t != -1]).to_csv(index=False)


app = App(app_ui, server)
