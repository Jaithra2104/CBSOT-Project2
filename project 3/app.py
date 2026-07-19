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

# LangChain Imports for AI Agent
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_groq import ChatGroq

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

    /* Chat bubble styles */
    .chat-container {
        background: rgba(30, 41, 59, 0.3);
        border: 1px solid rgba(148, 163, 184, 0.08);
        border-radius: 12px;
        padding: 1rem;
        max-height: 500px;
        overflow-y: auto;
        margin-bottom: 1rem;
    }

    .chat-message {
        display: flex;
        margin-bottom: 1rem;
        width: 100%;
    }

    .chat-message.user {
        justify-content: flex-end;
    }

    .chat-message.assistant {
        justify-content: flex-start;
    }

    .chat-bubble {
        padding: 0.8rem 1.2rem;
        border-radius: 15px;
        max-width: 75%;
        line-height: 1.5;
        font-size: 0.95rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }

    .chat-message.user .chat-bubble {
        background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%);
        color: white;
        border-bottom-right-radius: 4px;
    }

    .chat-message.assistant .chat-bubble {
        background: rgba(30, 41, 59, 0.9);
        color: #f1f5f9;
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-bottom-left-radius: 4px;
    }

    /* Comparison Table Styling */
    .comparison-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1.5rem 0;
        font-size: 0.95rem;
        background: rgba(30, 41, 59, 0.5);
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.1);
    }

    .comparison-table th {
        background-color: rgba(99, 102, 241, 0.2);
        color: #38bdf8;
        text-align: left;
        padding: 0.8rem 1rem;
        font-weight: 600;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
    }

    .comparison-table td {
        padding: 0.8rem 1rem;
        color: #e2e8f0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
        vertical-align: top;
    }

    .comparison-table tr:hover {
        background-color: rgba(148, 163, 184, 0.04);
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

@st.cache_resource(show_spinner="Loading AI Core Models (SentenceTransformer, KeyBERT, BART Summarizer)...")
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

@st.cache_resource(show_spinner="Loading AI Named Entity Recognition (NER) Model...")
def load_ner_model():
    try:
        # Load dslim/bert-base-NER (standard, fast NER pipeline)
        return pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    except Exception as e:
        st.warning(f"Failed to load dslim/bert-base-NER: {e}. Falling back to default NER pipeline.")
        return pipeline("ner", aggregation_strategy="simple")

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

# ----------------- NER Badges Helper Function -----------------
def render_ner_badges(text, ner_pipeline):
    if not text or not ner_pipeline:
        return ""
    try:
        entities = ner_pipeline(text)
        if not entities:
            return "<span style='color: #64748b; font-style: italic; font-size: 0.85rem;'>No entities detected by NER.</span>"
        
        badge_colors = {
            "ORG": ("rgba(59, 130, 246, 0.12)", "#60a5fa", "Organization"),
            "LOC": ("rgba(16, 185, 129, 0.12)", "#34d399", "Location"),
            "MISC": ("rgba(139, 92, 246, 0.12)", "#a78bfa", "Model / Dataset / Framework"),
            "PER": ("rgba(20, 184, 166, 0.12)", "#2dd4bf", "Person / Author")
        }
        
        seen = {}
        for ent in entities:
            word = ent['word'].replace("##", "").strip()
            etype = ent['entity_group']
            # Clean punctuation from words
            word = word.strip(",.()[]{}'")
            if len(word) < 2 or not word.isalnum():
                continue
            seen[(word.lower(), etype)] = max(seen.get((word.lower(), etype), 0.0), float(ent['score']))
            
        badges = []
        for (word_lower, etype), score in seen.items():
            # Retrieve formatting/capitalization from text
            match_word = word_lower
            for w in text.split():
                clean_w = w.strip(",.()[]{}'\"")
                if clean_w.lower() == word_lower:
                    match_word = clean_w
                    break
            else:
                match_word = word_lower.capitalize()
                
            bg_col, txt_col, desc = badge_colors.get(etype, ("rgba(148, 163, 184, 0.12)", "#94a3b8", etype))
            badges.append(
                f'<span style="background-color: {bg_col}; color: {txt_col}; border: 1px solid {txt_col}30; '
                f'padding: 0.15rem 0.5rem; border-radius: 6px; font-size: 0.78rem; display: inline-block; '
                f'margin-right: 0.4rem; margin-bottom: 0.4rem; font-weight: 500;" title="{desc} (Conf: {score:.2f})">'
                f'{match_word} <span style="opacity: 0.6; font-size: 0.65rem;">({etype})</span></span>'
            )
            
        if not badges:
            return "<span style='color: #64748b; font-style: italic; font-size: 0.85rem;'>No entities detected by NER.</span>"
        return '<div style="display: flex; flex-wrap: wrap; margin-top: 0.3rem;">' + "".join(badges) + '</div>'
    except Exception as e:
        return f"<span style='color: #f87171; font-style: italic; font-size: 0.85rem;'>NER execution failed: {e}</span>"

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
st.sidebar.markdown("### **Groq AI Assistant**")
groq_api_key = st.sidebar.text_input(
    "Groq API Key",
    type="password",
    placeholder="gsk_...",
    help="Enter your Groq API Key to enable the LLM agent and paper comparison features."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### **Model Status**")
st.sidebar.markdown("- **Embeddings**: `all-MiniLM-L6-v2` (384d)")
st.sidebar.markdown("- **Summarizer**: `BART-large-CNN`")
st.sidebar.markdown("- **Keywords**: `KeyBERT` (Stopwords: English)")
st.sidebar.markdown("- **NER Model**: `dslim/bert-base-NER`")

# Initialize Chat History
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = [
        {
            "role": "assistant",
            "content": "Hi! I am your AI Research Assistant. Enter your **Groq API Key** in the sidebar to activate my reasoning agent. I can search papers, extract keywords, and compare papers. If you don't have a key, I will still run simple queries in fallback mode!"
        }
    ]

# Main Header
st.markdown('<div class="title-gradient">AI Research Intelligence System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">An advanced semantic search, NER, summarization, and LangChain agent platform for Machine Learning papers.</div>', unsafe_allow_html=True)

# Load data, models, embeddings, index
df = load_arxiv_data(dataset_size)

if not df.empty:
    embed_model, kw_model, summarizer = load_ml_models()
    ner_model = load_ner_model()
    embeddings, index = get_embeddings_and_index(df, embed_model)
    clusters, reduced = get_clusters_and_pca(embeddings, n_clusters)
    df["cluster"] = clusters
    
    # Define LangChain Tools (that access scope variables)
    @tool
    def search_and_summarize_tool(query: str, k: int = 5) -> str:
        """
        Search research papers from the FAISS database,
        retrieve the top-k most similar papers,
        summarize each paper using BART,
        and return the results containing titles, abstracts and summaries.
        """
        query_embedding = embed_model.encode([query])
        faiss.normalize_L2(query_embedding)
        D, I = index.search(query_embedding, k)
        
        result = ""
        for rank, (score, idx) in enumerate(zip(D[0], I[0]), start=1):
            paper = df.iloc[idx]
            abstract_text = paper["abstract"]
            if len(abstract_text.strip().split()) < 10:
                summary_text = "Abstract is too short to summarize."
            else:
                try:
                    summary_output = summarizer(abstract_text, max_length=100, min_length=30, do_sample=False)
                    summary_text = summary_output[0]["summary_text"]
                except Exception:
                    summary_text = "Summarization model failed."
            
            result += f"Rank: {rank}\n"
            result += f"Similarity Score: {round(float(score), 4)}\n"
            result += f"Title: {paper['title']}\n"
            result += f"Original Abstract: {abstract_text}\n"
            result += f"Summary: {summary_text}\n\n"
            
        return result

    @tool
    def extract_keywords_tool(text: str, top_n: int = 5) -> str:
        """
        Extract the most important keywords from the given text
        using the KeyBERT model.
        """
        keywords = kw_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=top_n
        )
        result = "Top Keywords:\n\n"
        for rank, (keyword, score) in enumerate(keywords, start=1):
            result += f"{rank}. {keyword} (Relevance: {round(score, 4)})\n"
        return result

    @tool
    def compare_papers_tool(paper1: str, paper2: str) -> str:
        """
        Compare two research papers based on their descriptions/titles.
        The tool retrieves the closest matching papers from the FAISS database and compares them.
        """
        if not groq_api_key:
            return "Groq API Key is missing. Comparison tool cannot run."
            
        # Paper 1 search
        emb1 = embed_model.encode([paper1])
        faiss.normalize_L2(emb1)
        _, idx1 = index.search(emb1, 1)
        p1 = df.iloc[idx1[0][0]]
        
        # Paper 2 search
        emb2 = embed_model.encode([paper2])
        faiss.normalize_L2(emb2)
        _, idx2 = index.search(emb2, 1)
        p2 = df.iloc[idx2[0][0]]
        
        comparison_prompt = f"""Compare the following two research papers:

Paper 1:
Title: {p1['title']}
Abstract: {p1['abstract']}

Paper 2:
Title: {p2['title']}
Abstract: {p2['abstract']}

Compare them based on:
1. Research Objective
2. Methodology
3. Key Contributions
4. Advantages
5. Limitations
6. Applications

Present the comparison in a markdown table format with columns 'Feature', 'Paper 1: {p1['title'][:40]}...', 'Paper 2: {p2['title'][:40]}...'. Use bullet points for cells.
"""
        try:
            llm = ChatGroq(model="llama-3.1-8b-instant", api_key=groq_api_key, temperature=0.1)
            response = llm.invoke(comparison_prompt)
            return response.content
        except Exception as e:
            return f"Error executing comparison with Groq LLM: {e}"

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
    tab_search, tab_agent, tab_compare, tab_clusters, tab_wordcloud, tab_stats = st.tabs([
        "🔍 Intelligent Search & NER", 
        "💬 AI Agent Chatbot",
        "⚖️ Paper Comparison",
        "📊 Topic Clustering", 
        "☁️ Word Clouds", 
        "📈 Dataset Insights"
    ])
    
    # Tab 1: Intelligent Search & NER
    with tab_search:
        st.markdown("### **Semantic Search & Named Entity Extraction**")
        st.markdown("Search for concepts, techniques, or paper themes. The system will retrieve top matches, run **Named Entity Recognition (NER)** to extract organizations, locations, and frameworks, summarize them using BART, and extract keywords.")
        
        search_col1, search_col2 = st.columns([4, 1])
        with search_col1:
            query = st.text_input("Enter search query", placeholder="e.g. attention mechanism in transformer models", key="search_query_input")
        with search_col2:
            top_k = st.slider("Results Count (k)", min_value=1, max_value=10, value=5, key="search_top_k_slider")
            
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
                with st.expander("🔍 View Abstract, NER Badges, Summary & Keywords", expanded=(rank == 1)):
                    # Abstract
                    st.markdown('<div class="section-title">Original Abstract</div>', unsafe_allow_html=True)
                    st.write(paper_abstract)

                    # NER Entities
                    st.markdown('<div class="section-title">Extracted Named Entities (NER)</div>', unsafe_allow_html=True)
                    with st.spinner("Extracting entities..."):
                        ner_html = render_ner_badges(paper_abstract, ner_model)
                        st.markdown(ner_html, unsafe_allow_html=True)
                    
                    # Generate Summary (cached via BART)
                    st.markdown('<div class="section-title">BART AI Summary</div>', unsafe_allow_html=True)
                    with st.spinner("Generating summary..."):
                        if len(paper_abstract.strip().split()) < 10:
                            summary_text = "Abstract is too short to summarize."
                        else:
                            try:
                                summary_output = summarizer(paper_abstract, max_length=100, min_length=30, do_sample=False)
                                summary_text = summary_output[0]["summary_text"]
                            except Exception:
                                summary_text = "Summarization failed."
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
                    
                    tags_html = "".join([f'<span class="keyword-tag">{kw} ({sc:.2f})</span>' for kw, sc in keywords])
                    st.markdown(f'<div class="tag-container">{tags_html}</div>', unsafe_allow_html=True)
                    
                st.markdown("<hr style='border-color: rgba(148, 163, 184, 0.1);'>", unsafe_allow_html=True)

    # Tab 2: Conversational AI Agent Chatbot
    with tab_agent:
        st.markdown("### **AI Agent Chat Interface**")
        st.markdown("Ask natural language questions about the loaded paper collection. If Groq API Key is configured, the agent will execute tools (Search, Extract Keywords, Compare) automatically.")
        
        # Display Message History
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        for msg in st.session_state.agent_messages:
            role_class = "user" if msg["role"] == "user" else "assistant"
            st.markdown(f"""
            <div class="chat-message {role_class}">
                <div class="chat-bubble">{msg["content"]}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        user_input = st.chat_input("Ask something (e.g., Search papers on deep learning, or compare CNN and Transformer)")

        if user_input:
            # Display user's input immediately
            st.session_state.agent_messages.append({"role": "user", "content": user_input})
            st.rerun()

        # Handle agent processing if last message is from user
        if st.session_state.agent_messages[-1]["role"] == "user":
            last_query = st.session_state.agent_messages[-1]["content"]
            
            with st.spinner("Thinking..."):
                if groq_api_key:
                    try:
                        # Initialize LLM
                        llm = ChatGroq(model="llama-3.1-8b-instant", api_key=groq_api_key, temperature=0.2)
                        tools = [search_and_summarize_tool, extract_keywords_tool, compare_papers_tool]
                        llm_with_tools = llm.bind_tools(tools)
                        
                        # Prepare context messages
                        context = [
                            SystemMessage(
                                content="You are a helpful research assistant. You have access to tools to search and summarize research papers, extract keywords, and compare papers. Use them to answer user queries accurately. When displaying keywords or search results, present them exactly as received. Keep formatting clean."
                            )
                        ]
                        for m in st.session_state.agent_messages[:-1]:
                            if m["role"] == "user":
                                context.append(HumanMessage(content=m["content"]))
                            else:
                                context.append(AIMessage(content=m["content"]))
                        context.append(HumanMessage(content=last_query))
                        
                        # Call LLM with tools
                        response = llm_with_tools.invoke(context)
                        
                        # Check for tool call
                        if response.tool_calls:
                            for tool_call in response.tool_calls:
                                name = tool_call["name"]
                                args = tool_call["args"]
                                
                                st.info(f"Agent executing tool: `{name}` with arguments: `{args}`")
                                
                                # Execute tool
                                if name == "search_and_summarize_tool":
                                    tool_result = search_and_summarize_tool.invoke(args)
                                elif name == "extract_keywords_tool":
                                    tool_result = extract_keywords_tool.invoke(args)
                                elif name == "compare_papers_tool":
                                    tool_result = compare_papers_tool.invoke(args)
                                else:
                                    tool_result = "Tool not found."
                                    
                                tool_message = ToolMessage(
                                    content=tool_result,
                                    tool_call_id=tool_call["id"]
                                )
                                context.append(response)
                                context.append(tool_message)
                            
                            # Fetch final response
                            final_resp = llm.invoke(context)
                            agent_response = final_resp.content
                        else:
                            agent_response = response.content
                            
                        st.session_state.agent_messages.append({"role": "assistant", "content": agent_response})
                        st.rerun()
                        
                    except Exception as e:
                        st.session_state.agent_messages.append({"role": "assistant", "content": f"Failed to execute agent loop: {e}"})
                        st.rerun()
                else:
                    # Fallback Mode logic
                    query_lower = last_query.lower()
                    
                    if "search" in query_lower or "find" in query_lower or "look up" in query_lower:
                        # Extract query terms
                        terms = last_query.replace("search", "").replace("find", "").replace("look up", "").replace("papers", "").replace("for", "").strip()
                        if not terms:
                            terms = "Machine Learning"
                            
                        # Run search tool
                        st.info(f"Running search tool in offline fallback mode for query: `{terms}`...")
                        res = search_and_summarize_tool.invoke({"query": terms, "k": 3})
                        
                        fallback_response = f"**Fallback Mode Search Results for '{terms}':**\n\n" + res
                    elif "keyword" in query_lower or "extract" in query_lower:
                        terms = last_query.replace("keywords", "").replace("extract", "").replace("from", "").replace("text", "").strip()
                        if len(terms) < 10:
                            # Use default paper abstract
                            terms = df.iloc[0]["abstract"]
                            st.info("No sufficient text provided. Extracting from default paper abstract.")
                        
                        st.info("Running keyword extraction in offline fallback mode...")
                        res = extract_keywords_tool.invoke({"text": terms, "top_n": 5})
                        fallback_response = f"**Fallback Mode Keyword Extraction:**\n\n" + res
                    else:
                        fallback_response = (
                            "**No Groq API Key Configured**\n\n"
                            "I am currently operating in **Offline Fallback Mode**. I can answer basic search or keyword requests using simple keywords:\n"
                            "- Try typing: `search neural networks` to retrieve papers.\n"
                            "- Try typing: `keywords [paste text here]` to run KeyBERT.\n\n"
                            "Please enter your **Groq API Key** in the sidebar to activate full GPT conversational logic and paper comparisons!"
                        )
                    
                    st.session_state.agent_messages.append({"role": "assistant", "content": fallback_response})
                    st.rerun()

    # Tab 3: Paper Comparison Panel
    with tab_compare:
        st.markdown("### **AI Paper Comparison Tool**")
        st.markdown("Select or input terms describing two research papers to compare them side-by-side on Research Objective, Methodology, Contributions, Advantages, and Limitations.")
        
        comp_col1, comp_col2 = st.columns(2)
        with comp_col1:
            paper1_q = st.text_input("First Paper Title/Concept", placeholder="e.g. YOLO real-time object detection", key="paper1_q")
        with comp_col2:
            paper2_q = st.text_input("Second Paper Title/Concept", placeholder="e.g. ResNet deep residual learning", key="paper2_q")
            
        compare_clicked = st.button("Generate Comparison Table", type="primary")
        
        if compare_clicked:
            if not paper1_q or not paper2_q:
                st.warning("Please specify descriptions or concepts for both papers.")
            else:
                with st.spinner("Retrieving and comparing papers..."):
                    # Find closest matches in index
                    emb1 = embed_model.encode([paper1_q])
                    faiss.normalize_L2(emb1)
                    _, idx1 = index.search(emb1, 1)
                    p1 = df.iloc[idx1[0][0]]
                    
                    emb2 = embed_model.encode([paper2_q])
                    faiss.normalize_L2(emb2)
                    _, idx2 = index.search(emb2, 1)
                    p2 = df.iloc[idx2[0][0]]
                    
                    st.markdown("#### **Matched Research Papers**")
                    st.markdown(f"- **Paper 1**: *{p1['title']}*")
                    st.markdown(f"- **Paper 2**: *{p2['title']}*")
                    st.write("")
                    
                    if groq_api_key:
                        try:
                            # Execute LLM comparison
                            comparison_result = compare_papers_tool.invoke({"paper1": p1['title'], "paper2": p2['title']})
                            st.markdown("### **AI Comparison Analysis**")
                            st.markdown(comparison_result)
                        except Exception as e:
                            st.error(f"Error calling comparison tool: {e}")
                    else:
                        st.warning("Groq API Key is missing. Showing abstracts side-by-side in Offline Fallback Mode. Provide an API key for a structured AI comparison table.")
                        
                        col_side1, col_side2 = st.columns(2)
                        with col_side1:
                            st.markdown(f"**Paper 1: {p1['title']}**")
                            st.markdown("**Original Abstract**:")
                            st.write(p1['abstract'])
                            
                            # BART Summary & KeyBERT Keywords
                            with st.spinner("Summarizing Paper 1..."):
                                if len(p1['abstract'].strip().split()) >= 10:
                                    s1 = summarizer(p1['abstract'], max_length=100, min_length=30, do_sample=False)[0]["summary_text"]
                                else:
                                    s1 = "Abstract too short."
                            st.markdown("**BART Summary**:")
                            st.write(s1)
                            
                        with col_side2:
                            st.markdown(f"**Paper 2: {p2['title']}**")
                            st.markdown("**Original Abstract**:")
                            st.write(p2['abstract'])
                            
                            with st.spinner("Summarizing Paper 2..."):
                                if len(p2['abstract'].strip().split()) >= 10:
                                    s2 = summarizer(p2['abstract'], max_length=100, min_length=30, do_sample=False)[0]["summary_text"]
                                else:
                                    s2 = "Abstract too short."
                            st.markdown("**BART Summary**:")
                            st.write(s2)

    # Tab 4: Topic Clustering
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
        
        # Cluster drilldown inspector
        st.markdown("---")
        st.markdown("#### **Explore Cluster Contents**")
        drill_cluster = st.selectbox("Select cluster to inspect", range(n_clusters), key="drill_cluster_select")
        cluster_papers = df[df["cluster"] == drill_cluster]
        
        col_dr1, col_dr2 = st.columns(2)
        with col_dr1:
            st.markdown(f"**Thematic Word Cloud for Cluster #{drill_cluster}**")
            sample_abstracts = " ".join(cluster_papers["abstract"].sample(min(100, len(cluster_papers)), random_state=42).tolist())
            if sample_abstracts.strip():
                with st.spinner("Generating Word Cloud..."):
                    wordcloud = WordCloud(
                        width=800, 
                        height=400, 
                        background_color='#0f172a',
                        colormap='cool',
                        max_words=80
                    ).generate(sample_abstracts)
                    
                    fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
                    fig_wc.patch.set_facecolor('#0f172a')
                    ax_wc.imshow(wordcloud, interpolation='bilinear')
                    ax_wc.axis("off")
                    st.pyplot(fig_wc)
            else:
                st.info("No papers in cluster.")
                
        with col_dr2:
            st.markdown(f"**Top papers in Cluster #{drill_cluster} (Random sample)**")
            st.dataframe(
                cluster_papers[['title', 'abstract']].sample(min(10, len(cluster_papers)), random_state=42).reset_index(drop=True),
                use_container_width=True,
                height=400
            )

    # Tab 5: Word Clouds
    with tab_wordcloud:
        st.markdown("### **Thematic Word Clouds**")
        st.markdown("Generate a word cloud highlighting the most dominant concepts either within a chosen Cluster, or for any custom paper.")
        
        wc_opt = st.radio("Generate Word Cloud By:", ["Thematic Cluster", "Specific Paper Abstract"], horizontal=True, key="wc_option_radio")
        
        if wc_opt == "Thematic Cluster":
            selected_cluster = st.selectbox("Select Cluster to visualize", range(n_clusters), key="wc_cluster_select")
            cluster_papers = df[df["cluster"] == selected_cluster]
            
            st.write(f"Analyzing {len(cluster_papers)} papers in Cluster #{selected_cluster}...")
            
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
            paper_idx = st.selectbox("Select a Paper", range(len(df)), format_func=lambda x: f"{df.iloc[x]['title'][:80]}...", key="wc_paper_select")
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

    # Tab 6: Dataset Insights & Statistics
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
