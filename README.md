# AI Research Paper Intelligence System

An advanced semantic search, automatic summarization, and thematic clustering platform designed to query, analyze, and visualize machine learning research papers. This project contains both a clean Jupyter Notebook workflow and an interactive, premium Streamlit web application.

---

## 🚀 Key Features

1. **Semantic Search**: Fast, high-dimensional vector search using Sentence Transformers (`all-MiniLM-L6-v2`) and FAISS (`IndexFlatIP`). Retrieves papers based on conceptual meaning rather than exact keywords.
2. **AI Summarization**: Automatic abstract summarization powered by the state-of-the-art `facebook/bart-large-cnn` model.
3. **Keyphrase Extraction**: Salient keyword and phrase extraction using `KeyBERT` to surface core technical concepts.
4. **Interactive Topic Clustering**: K-Means clustering ($K=8$ by default) to group papers by theme, visualized interactively in 2D using PCA (Principal Component Analysis) via Plotly.
5. **Thematic Word Clouds**: Concept visualization for individual papers or whole clusters using custom word clouds.

---

## 📁 Repository Structure

*   `CBSOT(SIP)project2.ipynb`: Refactored Jupyter Notebook outlining the full machine learning and NLP pipeline step-by-step.
*   `app.py`: Premium Streamlit Web Application implementing the user interface.
*   `paper_embedding.npy`: Saved 384-dimensional embeddings of the 15,000 paper dataset.
*   `paper_faiss.index`: Saved FAISS index for quick vector searching.
*   `requirements.txt`: Unified python dependency list.
*   `README.md`: Project documentation and guidelines.

---

## 🛠️ Installation & Setup

### Prerequisites
Make sure you have **Python 3.10 to 3.13** installed.

### 1. Clone or Open the Workspace
Navigate to the project root directory:
```bash
cd "c:/Users/jaith/Desktop/CBSOT 2"
```

### 2. Create and Activate a Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate on Windows (Command Prompt)
.\venv\Scripts\activate.bat
```

### 3. Install Dependencies
Install all required libraries using `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## 💻 Running the Components

### Running the Streamlit Web Application
To start the interactive web application, run:
```bash
streamlit run app.py
```
This will start a local server (typically at `http://localhost:8501`) and open the application in your browser. 

The Streamlit app is fully cached. It will load the dataset, ML models, and reuse the pre-saved `paper_embedding.npy` and `paper_faiss.index` to perform search operations instantly.

### Running the Jupyter Notebook
To run or step through the training pipeline:
```bash
jupyter notebook "CBSOT(SIP)project2.ipynb"
```
Or open it inside your IDE (VS Code, Colab, etc.).

---

## ⚙️ Technical Architecture & Pipeline

```mermaid
graph TD
    A[arXiv ML Dataset] -->|Load Title & Abstract| B(Pandas DataFrame)
    B -->|Combine Text| C(all-MiniLM-L6-v2 Embedder)
    C -->|Generate 384d Embeddings| D[paper_embedding.npy]
    D -->|L2 Normalization| E(FAISS IndexFlatIP)
    E -->|Save Index| F[paper_faiss.index]
    
    %% Search Query Path
    G[User Search Query] -->|all-MiniLM-L6-v2| H(Query Embedding)
    H -->|FAISS Search| F
    F -->|Top K Results| I(Retrieve Paper Metadata)
    I -->|Extract Abstract| J(BART Summarizer)
    I -->|Extract Abstract| K(KeyBERT Keyword Extractor)
    
    J -->|Output| L[AI Summarized Abstract]
    K -->|Output| M[Top N Keyphrases]
```

1. **Embedding generation**: Papers are processed and titles are merged with abstracts to build a dense representation of the papers using `all-MiniLM-L6-v2`.
2. **FAISS indexing**: Normalized embeddings are indexed into a FAISS Flat Inner-Product space. The index searches matching papers based on cosine similarity, completing searches in sub-millisecond times.
3. **BART Summarization**: BART (Bidirectional and Auto-Regressive Transformers) takes the original abstract of retrieved papers and produces a condensed, grammatically coherent summary.
4. **KeyBERT Keyword Extraction**: Uses BERT embeddings to calculate similarity between words/n-grams and the abstract itself to extract keywords that represent the paper's core ideas.
5. **PCA Dimensionality Reduction**: Embeddings are projected from 384 dimensions to 2 dimensions for visualization while retaining maximum variance.
