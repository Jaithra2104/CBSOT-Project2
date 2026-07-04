import os
import numpy as np
import pandas as pd
import streamlit as st
import faiss
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from keybert import KeyBERT
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ----------------- Premium Page Configurations -----------------
st.set_page_config(
    page_title="AI Research Paper Intelligence System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom premium CSS for aesthetics
st.markdown("""
    <style>
    /* Premium font and backgrounds */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Premium Title and Header Styling */
    .title-gradient {
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        font-size: 1.25rem;
        color: #94a3b8;
        margin-bottom: 2rem;
    }
    
    /* Paper Result Card Styling */
    .paper-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .paper-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    .paper-title {
        font-size: 1.4rem;
        font-weight: 600;
        color: #f8fafc;
        margin-bottom: 0.5rem;
    }
    
    .score-badge {
        background-color: #6366f1;
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 0.8rem;
    }
    
    .section-title {
        font-size: 1rem;
        font-weight: 600;
        color: #38bdf8;
        margin-top: 0.8rem;
        margin-bottom: 0.4rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .tag-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.5rem;
    }
    
    .keyword-tag {
        background-color: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        font-size: 0.8rem;
    }
    
    /* Collapsible styles */
    .streamlit-expanderHeader {
        background-color: rgba(30, 41, 59, 0.4) !important;
        border-radius: 8px !important;
        border: 1px solid rgba(148, 163, 184, 0.05) !important;
    }
    
    /* Metrics panel */
    .metric-container {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------- Data & Model Loaders with Caching -----------------

@st.cache_data(show_spinner="Loading arXiv Dataset (15,000 papers)...")
def load_arxiv_data(sample_size=15000):
    try:
        dataset = load_dataset("CShorten/ML-ArXiv-Papers", split='train')
        df = pd.DataFrame(dataset)
        df = df[['title', 'abstract']].dropna()
        # Keep only the requested subset
        df = df.head(sample_size)
        
        # Prepare merged paper text for embeddings
        df["paper_text"] = df["title"] + " " + df["abstract"]
        df["paper_text"] = df["paper_text"].str.replace("\n", " ", regex=False).str.strip()
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return pd.DataFrame()

@st.cache_resource(show_spinner="Loading AI Models (SentenceTransformer, KeyBERT, BART Summarizer)...")
def load_ml_models():
    # Load embedding model
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Initialize KeyBERT using the same sentence transformer
    kw_model = KeyBERT(embed_model)
    
    # Initialize Summarization Pipeline
    summarizer = pipeline(
        task="summarization",
        model="facebook/bart-large-cnn",
        framework="pt",
        device=-1  # Force CPU to avoid CUDA conflicts on user machines
    )
    
    return embed_model, kw_model, summarizer

@st.cache_data(show_spinner="Loading/Generating Paper Embeddings & FAISS Index...")
def get_embeddings_and_index(_df, _embed_model):
    embedding_path = "paper_embedding.npy"
    faiss_path = "paper_faiss.index"
    
    embeddings = None
    if os.path.exists(embedding_path):
        try:
            embeddings = np.load(embedding_path)
            # Verify shape compatibility
            if embeddings.shape[0] != len(_df):
                st.warning("Saved embeddings length mismatch with current dataset. Regenerating...")
                embeddings = None
        except Exception as e:
            st.warning(f"Failed to load embeddings: {e}. Regenerating...")
            embeddings = None
            
    if embeddings is None:
        # Encode all paper texts
        embeddings = _embed_model.encode(
            _df["paper_text"].to_list(),
            batch_size=32,
            show_progress_bar=True
        )
        np.save(embedding_path, embeddings)
        st.success("Generated and saved new paper embeddings.")
        
    index = None
    if os.path.exists(faiss_path):
        try:
            index = faiss.read_index(faiss_path)
        except Exception as e:
            st.warning(f"Failed to load FAISS index: {e}. Rebuilding...")
            index = None
            
    if index is None:
        # Create FAISS Index using L2-normalized embeddings for Inner Product (Cosine Similarity)
        embeddings_norm = embeddings.copy()
        faiss.normalize_L2(embeddings_norm)
        index = faiss.IndexFlatIP(384)
        index.add(embeddings_norm)
        faiss.write_index(index, faiss_path)
        st.success("Built and saved new FAISS Index.")
        
    return embeddings, index

@st.cache_data(show_spinner="Performing K-Means Clustering & Dimensionality Reduction (PCA)...")
def get_clusters_and_pca(embeddings, n_clusters=8):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings)
    
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings)
    
    return clusters, reduced

# ----------------- App Layout & State Initialization -----------------

# Sidebar
st.sidebar.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=70)
st.sidebar.markdown("### **System Configurations**")

dataset_size = st.sidebar.number_input(
    "Dataset Sample Size",
    min_value=1000,
    max_value=117592,
    value=15000,
    step=1000,
    help="Number of papers to load from arXiv database."
)

n_clusters = st.sidebar.slider(
    "Number of Clusters (K)",
    min_value=2,
    max_value=15,
    value=8,
    help="Number of thematic clusters to group the papers into."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### **Model Status**")
st.sidebar.markdown("- **Embeddings**: `all-MiniLM-L6-v2` (384d)")
st.sidebar.markdown("- **Summarizer**: `BART-large-CNN`")
st.sidebar.markdown("- **Keywords**: `KeyBERT` (Stopwords: English)")

# Main Header
st.markdown('<div class="title-gradient">AI Research Intelligence System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">An advanced semantic search, summarization, and clustering platform for Machine Learning papers.</div>', unsafe_allow_html=True)

# Load data, models, embeddings, index
df = load_arxiv_data(dataset_size)

if not df.empty:
    embed_model, kw_model, summarizer = load_ml_models()
    embeddings, index = get_embeddings_and_index(df, embed_model)
    clusters, reduced = get_clusters_and_pca(embeddings, n_clusters)
    df["cluster"] = clusters
    
    # Overview Metrics Row
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.markdown(f'<div class="metric-container"><h3>📚 Papers Loaded</h3><h2>{len(df):,}</h2></div>', unsafe_allow_html=True)
    with col_m2:
        st.markdown(f'<div class="metric-container"><h3>🧩 Embeddings Size</h3><h2>{embeddings.shape[0]:,} x {embeddings.shape[1]}</h2></div>', unsafe_allow_html=True)
    with col_m3:
        st.markdown(f'<div class="metric-container"><h3>🎯 Search Index</h3><h2>FAISS FlatIP</h2></div>', unsafe_allow_html=True)
    with col_m4:
        st.markdown(f'<div class="metric-container"><h3>🏷️ Clusters (K)</h3><h2>{n_clusters}</h2></div>', unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ----------------- Tabbed Interfaces -----------------
    tab_search, tab_clusters, tab_wordcloud, tab_stats = st.tabs([
        "🔍 Intelligent Search", 
        "📊 Topic Clustering", 
        "☁️ Word Clouds", 
        "📈 Dataset Insights"
    ])
    
    # Tab 1: Intelligent Search
    with tab_search:
        st.markdown("### **Semantic Search & Abstract Intelligence**")
        st.markdown("Search for concepts, techniques, or paper themes. The system will retrieve the top matches using FAISS, summarize them using BART, and extract their core keywords using KeyBERT.")
        
        search_col1, search_col2 = st.columns([4, 1])
        with search_col1:
            query = st.text_input("Enter search query", placeholder="e.g. attention mechanism in transformer models")
        with search_col2:
            top_k = st.slider("Results Count (k)", min_value=1, max_value=10, value=5)
            
        if query:
            # Encode and normalise query
            query_emb = embed_model.encode([query])
            faiss.normalize_L2(query_emb)
            
            # FAISS Search
            distances, indices = index.search(query_emb, top_k)
            
            st.markdown(f"#### **Top {top_k} Matching Papers**")
            
            # Loop over search results
            for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), 1):
                paper_title = df.iloc[idx]["title"]
                paper_abstract = df.iloc[idx]["abstract"]
                paper_cluster = df.iloc[idx]["cluster"]
                
                # HTML Card layout
                st.markdown(f"""
                <div class="paper-card">
                    <div class="score-badge">Rank #{rank} | Cosine Similarity: {score:.4f}</div>
                    <div class="paper-title">{paper_title}</div>
                    <div style="font-size: 0.9rem; color: #a5b4fc; margin-bottom: 0.5rem;">Thematic Cluster: <b>Cluster #{paper_cluster}</b></div>
                </div>
                """, unsafe_allow_html=True)
                
                # Expandable details
                with st.expander("🔍 View Abstract, AI Summary & Keywords", expanded=(rank == 1)):
                    # Abstract
                    st.markdown('<div class="section-title">Original Abstract</div>', unsafe_allow_html=True)
                    st.write(paper_abstract)
                    
                    # Generate Summary (cached via BART)
                    st.markdown('<div class="section-title">BART AI Summary</div>', unsafe_allow_html=True)
                    with st.spinner("Generating summary..."):
                        # BART can fail if text is extremely short, handle gracefully
                        if len(paper_abstract.strip().split()) < 10:
                            summary_text = "Abstract is too short to summarize."
                        else:
                            summary_output = summarizer(paper_abstract, max_length=100, min_length=30, do_sample=False)
                            summary_text = summary_output[0]["summary_text"]
                    st.write(summary_text)
                    
                    # Generate Keywords (cached via KeyBERT)
                    st.markdown('<div class="section-title">KeyBERT Extracted Keyphrases</div>', unsafe_allow_html=True)
                    with st.spinner("Extracting keywords..."):
                        keywords = kw_model.extract_keywords(
                            paper_abstract, 
                            keyphrase_ngram_range=(1, 3), 
                            stop_words="english", 
                            top_n=5
                        )
                    
                    # Keywords badges
                    tags_html = "".join([f'<span class="keyword-tag">{kw} ({sc:.2f})</span>' for kw, sc in keywords])
                    st.markdown(f'<div class="tag-container">{tags_html}</div>', unsafe_allow_html=True)
                    
                st.markdown("<hr style='border-color: rgba(148, 163, 184, 0.1);'>", unsafe_allow_html=True)
                
    # Tab 2: Topic Clustering
    with tab_clusters:
        st.markdown("### **Thematic Clustering & Dimensionality Reduction**")
        st.markdown("All 15,000 papers are grouped into thematic clusters using K-Means clustering. Below is an interactive 2D scatter plot generated via PCA (Principal Component Analysis). Hover over points to see titles.")
        
        # Build DataFrame for Plotly
        plot_df = pd.DataFrame({
            "x": reduced[:, 0],
            "y": reduced[:, 1],
            "Cluster": df["cluster"].astype(str),
            "Title": df["title"],
            "Abstract": df["abstract"].str[:150] + "..."
        })
        
        # Interactive Plotly scatter
        fig = px.scatter(
            plot_df,
            x="x",
            y="y",
            color="Cluster",
            hover_data=["Title", "Abstract"],
            color_discrete_sequence=px.colors.qualitative.D3,
            category_orders={"Cluster": [str(i) for i in range(n_clusters)]}
        )
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#f8fafc',
            xaxis=dict(showgrid=True, gridcolor='rgba(148,163,184,0.1)', title="PCA Component 1"),
            yaxis=dict(showgrid=True, gridcolor='rgba(148,163,184,0.1)', title="PCA Component 2"),
            legend_title_text="Topic Cluster",
            height=700,
            margin=dict(l=0, r=0, t=30, b=0)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    # Tab 3: Word Clouds
    with tab_wordcloud:
        st.markdown("### **Thematic Word Clouds**")
        st.markdown("Generate a word cloud highlighting the most dominant concepts either within a chosen Cluster, or for any custom paper.")
        
        wc_opt = st.radio("Generate Word Cloud By:", ["Thematic Cluster", "Specific Paper Abstract"], horizontal=True)
        
        if wc_opt == "Thematic Cluster":
            selected_cluster = st.selectbox("Select Cluster to visualize", range(n_clusters))
            cluster_papers = df[df["cluster"] == selected_cluster]
            
            st.write(f"Analyzing {len(cluster_papers)} papers in Cluster #{selected_cluster}...")
            
            # Combine abstracts of cluster (sample 100 for performance)
            sample_abstracts = " ".join(cluster_papers["abstract"].sample(min(100, len(cluster_papers)), random_state=42).tolist())
            
            if sample_abstracts.strip():
                with st.spinner("Generating Word Cloud..."):
                    wordcloud = WordCloud(
                        width=1000, 
                        height=500, 
                        background_color='#0f172a',
                        colormap='cool',
                        max_words=100
                    ).generate(sample_abstracts)
                    
                    fig, ax = plt.subplots(figsize=(12, 6))
                    fig.patch.set_facecolor('#0f172a')
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis("off")
                    st.pyplot(fig)
            else:
                st.info("No papers found in this cluster.")
                
        else:
            paper_idx = st.selectbox("Select a Paper", range(len(df)), format_func=lambda x: f"{df.iloc[x]['title'][:80]}...")
            selected_paper = df.iloc[paper_idx]
            st.markdown(f"**Title**: {selected_paper['title']}")
            
            with st.spinner("Extracting Keyphrases & Generating Word Cloud..."):
                paper_keywords = kw_model.extract_keywords(
                    selected_paper["abstract"], 
                    keyphrase_ngram_range=(1, 3), 
                    stop_words="english", 
                    top_n=20
                )
                keywords_str = " ".join([kw for kw, _ in paper_keywords])
                
                if keywords_str.strip():
                    wordcloud = WordCloud(
                        width=1000, 
                        height=500, 
                        background_color='#0f172a',
                        colormap='rainbow',
                        max_words=20
                    ).generate(keywords_str)
                    
                    fig, ax = plt.subplots(figsize=(12, 6))
                    fig.patch.set_facecolor('#0f172a')
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis("off")
                    st.pyplot(fig)
                else:
                    st.info("Insufficient text for wordcloud generation.")

    # Tab 4: Dataset Insights
    with tab_stats:
        st.markdown("### **Dataset Insights & Statistics**")
        
        col_s1, col_s2 = st.columns(2)
        
        with col_s1:
            st.markdown("#### **Papers per Thematic Cluster**")
            cluster_counts = df["cluster"].value_counts().sort_index().reset_index()
            cluster_counts.columns = ["Cluster", "Papers Count"]
            
            fig_bar = px.bar(
                cluster_counts, 
                x="Cluster", 
                y="Papers Count", 
                color="Cluster",
                color_discrete_sequence=px.colors.qualitative.D3,
                title="Distribution of Papers Across Clusters"
            )
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f8fafc',
                xaxis=dict(gridcolor='rgba(148,163,184,0.1)'),
                yaxis=dict(gridcolor='rgba(148,163,184,0.1)'),
                showlegend=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with col_s2:
            st.markdown("#### **Data Sample View**")
            st.dataframe(
                df[['title', 'cluster']].head(100),
                use_container_width=True,
                height=400
            )

else:
    st.error("Error: Could not load the arXiv paper dataset. Make sure you are connected to the internet.")
