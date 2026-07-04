import os
import re
import tempfile
import docx
import fitz  # PyMuPDF
import pdfplumber
import pandas as pd
import numpy as np
import joblib
import spacy
import time
from textblob import TextBlob, Word
import textstat
import matplotlib.pyplot as plt
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ReportLab imports for PDF download
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

# Configuration
st.set_page_config(
    page_title="AI Document Review Suite",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Style Injection for Premium UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    /* Global styling */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #080C14 !important;
        color: #E2E8F0 !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Typography override */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
        letter-spacing: -0.02em !important;
    }
    
    /* Stepper Styling */
    .stepper-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 20px 0 40px 0;
        background: rgba(15, 23, 42, 0.4);
        padding: 20px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .step-item {
        flex: 1;
        text-align: center;
        position: relative;
    }
    
    .step-badge {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        line-height: 38px;
        margin: 0 auto 8px auto;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 1.1rem;
        background-color: #0F172A;
        border: 2px solid rgba(255, 255, 255, 0.1);
        color: #94A3B8;
        transition: all 0.3s ease;
    }
    
    .step-item.active .step-badge {
        background: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%);
        border-color: transparent;
        color: white;
        box-shadow: 0 0 15px rgba(124, 58, 237, 0.4);
    }
    
    .step-item.completed .step-badge {
        background: #10B981;
        border-color: transparent;
        color: white;
    }
    
    .step-title {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
    }
    
    .step-item.active .step-title {
        color: white;
    }
    
    .step-item.completed .step-title {
        color: #34D399;
    }

    /* Cards - Glassmorphism */
    .glass-card {
        background: rgba(15, 23, 42, 0.65) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        margin-bottom: 20px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    
    /* Metrics Box */
    .metric-container {
        display: flex;
        justify-content: space-between;
        gap: 15px;
        margin-bottom: 25px;
    }
    .metric-box {
        flex: 1;
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }
    .metric-val {
        font-size: 2.2rem;
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        margin-bottom: 5px;
        background: linear-gradient(135deg, #60A5FA 0%, #C084FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }

    /* Buttons Styling */
    div.stButton > button {
        background: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 30px !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-family: 'Outfit', sans-serif !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.5) !important;
        filter: brightness(1.15);
    }

    /* Download button */
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 30px !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-family: 'Outfit', sans-serif !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3) !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div.stDownloadButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.5) !important;
        filter: brightness(1.15);
    }

    /* Custom Alert Boxes */
    .alert-card {
        padding: 16px 20px;
        border-radius: 12px;
        margin-bottom: 20px;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .alert-card-success {
        background: rgba(16, 185, 129, 0.08);
        border-color: rgba(16, 185, 129, 0.25);
        color: #34D399;
    }
    .alert-card-error {
        background: rgba(239, 68, 68, 0.08);
        border-color: rgba(239, 68, 68, 0.25);
        color: #F87171;
    }
    .alert-card-info {
        background: rgba(59, 130, 246, 0.08);
        border-color: rgba(59, 130, 246, 0.25);
        color: #60A5FA;
    }
    .gradient-text {
        background: linear-gradient(135deg, #60A5FA 0%, #C084FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)


# Load spaCy
@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_sm")

nlp = load_nlp()

# Technical Whitelist
TECH_VOCAB = {"neural", "network", "networks", "learning", "autonomous", "navigation", "vision", "algorithm", 
              "model", "evaluation", "results", "analysis", "framework", "performance", "architecture", 
              "resnet", "vit", "transformer", "transformers", "cnn", "cnns", "dataset", "datasets", 
              "robotics", "robot", "robots", "intelligence", "methodology", "hyperparameter", "tuning", 
              "edge", "latency", "multi-modal", "accuracy", "milestone"}

# ----------------- PARSERS & CALCULATORS -----------------

def parse_docx(file_path):
    doc = docx.Document(file_path)
    paragraphs_data = []
    
    for idx, p in enumerate(doc.paragraphs):
        text = p.text.strip()
        if not text: continue
        
        alignment = p.alignment
        align_str = "LEFT"
        if alignment == 0: align_str = "LEFT"
        elif alignment == 1: align_str = "CENTER"
        elif alignment == 2: align_str = "RIGHT"
        elif alignment == 3: align_str = "JUSTIFY"
        
        space_before = p.paragraph_format.space_before.pt if p.paragraph_format.space_before else 0.0
        space_after = p.paragraph_format.space_after.pt if p.paragraph_format.space_after else 0.0
        line_spacing = p.paragraph_format.line_spacing if p.paragraph_format.line_spacing else 1.0
        if hasattr(line_spacing, 'pt'):
            line_spacing = line_spacing.pt / 12.0
            
        fonts = []
        sizes = []
        for run in p.runs:
            if run.font.name: fonts.append(run.font.name)
            if run.font.size: sizes.append(run.font.size.pt)
            
        font_name = fonts[0] if fonts else (p.style.font.name if p.style.font.name else "Calibri")
        font_size = sizes[0] if sizes else (p.style.font.size.pt if p.style.font.size else 11.0)
        
        is_heading = False
        style_name = p.style.name.lower()
        if "heading" in style_name or style_name.startswith("h1") or style_name.startswith("h2"):
            is_heading = True
            
        paragraphs_data.append({
            "text": text,
            "font_name": font_name,
            "font_size": font_size,
            "alignment": align_str,
            "space_before": space_before,
            "space_after": space_after,
            "line_spacing": line_spacing,
            "is_heading": is_heading
        })
        
    ref_count = sum(1 for p in doc.paragraphs if re.match(r'^\[\d+\]', p.text.strip()))
    
    return {
        "paragraphs": pd.DataFrame(paragraphs_data),
        "table_count": len(doc.tables),
        "image_count": len(doc.inline_shapes),
        "reference_count": ref_count
    }

def parse_pdf(file_path):
    doc = fitz.open(file_path)
    blocks_data = []
    image_count = sum(len(page.get_images()) for page in doc)
    
    table_count = 0
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                if tables: table_count += len(tables)
    except:
        pass
        
    for page_num in range(len(doc)):
        page = doc[page_num]
        text_dict = page.get_text("dict")
        for block_idx, block in enumerate(text_dict.get("blocks", [])):
            if "lines" not in block: continue
            
            block_text_parts = []
            fonts = []
            sizes = []
            for line in block["lines"]:
                for span in line["spans"]:
                    t = span["text"].strip()
                    if not t: continue
                    block_text_parts.append(span["text"])
                    fonts.append(span["font"])
                    sizes.append(span["size"])
                    
            full_text = " ".join(block_text_parts).strip()
            if not full_text: continue
            
            font_name = max(set(fonts), key=fonts.count) if fonts else "Helvetica"
            font_size = max(set(sizes), key=sizes.count) if sizes else 10.0
            
            is_heading = False
            if font_size > 14: is_heading = True
            
            blocks_data.append({
                "text": full_text,
                "font_name": font_name,
                "font_size": font_size,
                "alignment": "LEFT",
                "space_before": 0.0,
                "space_after": 0.0,
                "line_spacing": 1.0,
                "is_heading": is_heading
            })
            
    # Reference count guesser for PDF
    ref_count = 0
    for block in blocks_data:
        if re.match(r'^\[\d+\]', block["text"]):
            ref_count += 1
            
    return {
        "paragraphs": pd.DataFrame(blocks_data),
        "table_count": table_count,
        "image_count": image_count,
        "reference_count": ref_count
    }

def spacy_analyze(text):
    doc = nlp(text)
    tokens = [t.text for t in doc if not t.is_punct and not t.is_space]
    passive_verbs = sum(1 for t in doc if t.pos_ == "VERB" and (t.dep_ == "auxpass" or any(c.dep_ == "auxpass" for c in t.children)))
    total_verbs = sum(1 for t in doc if t.pos_ == "VERB")
    return {
        "tokens_count": len(tokens),
        "sentence_count": max(1, len(list(doc.sents))),
        "passive_voice_pct": (passive_verbs / total_verbs * 100.0) if total_verbs > 0 else 0.0
    }

def count_spelling_errors(text):
    doc = nlp(text)
    errors = 0
    for token in doc:
        if not token.is_alpha or token.is_stop:
            continue
        lemma = token.lemma_.lower()
        if lemma in TECH_VOCAB: continue
        spellcheck = Word(lemma).spellcheck()
        if spellcheck and spellcheck[0][0].lower() != lemma and spellcheck[0][1] > 0.85:
            errors += 1
    return errors

def extract_features(file_path, is_pdf):
    if is_pdf:
        parsed = parse_pdf(file_path)
    else:
        parsed = parse_docx(file_path)
        
    df_p = parsed["paragraphs"]
    if df_p.empty: return None
    
    df_body = df_p[~df_p["is_heading"]]
    unique_fonts = df_p["font_name"].nunique()
    dominant_font_pct = df_p["font_name"].value_counts().iloc[0] / len(df_p) * 100.0
    unique_sizes = df_p["font_size"].nunique()
    body_size_variance = df_body["font_size"].var() if len(df_body) > 1 else 0.0
    if np.isnan(body_size_variance): body_size_variance = 0.0
    
    dominant_alignment_pct = 100.0
    if not df_body.empty:
        dominant_alignment_pct = df_body["alignment"].value_counts().iloc[0] / len(df_body) * 100.0
        
    spacing_variance = df_p["space_after"].var() if len(df_p) > 1 else 0.0
    if np.isnan(spacing_variance): spacing_variance = 0.0
    
    total_words = 0
    total_sentences = 0
    spelling_errors = 0
    passive_voice_percentages = []
    readability_scores = []
    tech_keyword_count = 0
    
    for text in df_p["text"]:
        sp_res = spacy_analyze(text)
        total_words += sp_res["tokens_count"]
        total_sentences += sp_res["sentence_count"]
        passive_voice_percentages.append(sp_res["passive_voice_pct"])
        
        spelling_errors += count_spelling_errors(text)
        readability_scores.append(textstat.flesch_reading_ease(text))
        
        words = text.lower().split()
        tech_keyword_count += sum(1 for w in words if w.strip(".,?!;:-()\"'") in TECH_VOCAB)
        
    avg_sentence_len = total_words / max(1, total_sentences)
    spelling_error_density = (spelling_errors / max(1, total_words)) * 100.0
    avg_readability = np.mean(readability_scores) if readability_scores else 60.0
    avg_passive_voice = np.mean(passive_voice_percentages) if passive_voice_percentages else 0.0
    tech_keyword_density = (tech_keyword_count / max(1, total_words)) * 100.0
    
    return {
        "font_count": unique_fonts,
        "dominant_font_pct": dominant_font_pct,
        "size_count": unique_sizes,
        "body_size_variance": body_size_variance,
        "alignment_consistency": dominant_alignment_pct,
        "spacing_variance": spacing_variance,
        "total_words": total_words,
        "avg_sentence_len": avg_sentence_len,
        "avg_readability_ease": avg_readability,
        "spelling_error_density": spelling_error_density,
        "passive_voice_pct": avg_passive_voice,
        "tech_keyword_density": tech_keyword_density,
        "table_count": parsed["table_count"],
        "image_count": parsed["image_count"],
        "reference_count": parsed["reference_count"],
        "page_count": len(fitz.open(file_path)) if is_pdf else max(1, round(total_words / 500))
    }

def calculate_scores(features):
    font_penalty = (features["font_count"] - 1) * 15
    size_penalty = features["body_size_variance"] * 4
    align_penalty = 100.0 - features["alignment_consistency"]
    spacing_penalty = features["spacing_variance"] * 0.5
    formatting_score = max(0.0, min(100.0, 100.0 - (font_penalty + size_penalty + align_penalty + spacing_penalty)))
    
    grammar_score = max(0.0, min(100.0, 100.0 - (features["spelling_error_density"] * 6)))
    readability_score = max(0.0, min(100.0, features["avg_readability_ease"]))
    
    ref_credit = features["reference_count"] * 15
    table_credit = features["table_count"] * 20
    tech_credit = features["tech_keyword_density"] * 4
    content_score = max(0.0, min(100.0, ref_credit + table_credit + tech_credit))
    
    overall_score = (0.3 * formatting_score) + (0.3 * grammar_score) + (0.2 * readability_score) + (0.2 * content_score)
    
    return {
        "formatting": round(formatting_score, 1),
        "grammar": round(grammar_score, 1),
        "readability": round(readability_score, 1),
        "content": round(content_score, 1),
        "overall": round(overall_score, 1)
    }

# ----------------- REPORTLAB COMPILER -----------------

def compile_pdf_report(doc_name, features, scores, rating, output_path):
    doc = SimpleDocTemplate(output_path, pagesize=letter,
                            rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
    
    # Matplotlib chart embedded
    categories = ['Formatting', 'Grammar', 'Readability', 'Content', 'Overall']
    vals = [scores['formatting'], scores['grammar'], scores['readability'], scores['content'], scores['overall']]
    
    plt.figure(figsize=(6, 3.5))
    colors_list = ['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#d62728']
    plt.barh(categories, vals, color=colors_list)
    plt.xlim(0, 100)
    plt.xlabel('Score (0 - 100)')
    plt.title('Document Quality Breakdown')
    plt.tight_layout()
    chart_path = tempfile.mktemp(suffix='.png')
    plt.savefig(chart_path, dpi=150)
    plt.close()
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('RepTitle', parent=styles['Heading1'], fontName='Helvetica-Bold', fontSize=22, spaceAfter=20, textColor=colors.HexColor('#1A365D'))
    h1_style = ParagraphStyle('RepH1', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=14, spaceBefore=15, spaceAfter=8, textColor=colors.HexColor('#2B6CB0'))
    body_style = ParagraphStyle('RepBody', parent=styles['Normal'], fontName='Helvetica', fontSize=10, spaceAfter=8, leading=14)
    
    story = []
    
    # Title Page block
    story.append(Paragraph("AI Project Documentation Audit Report", title_style))
    story.append(Paragraph(f"<b>Target Document:</b> {doc_name}", body_style))
    story.append(Paragraph(f"<b>Classifier Quality Rating:</b> <font color='red'><b>{rating}</b></font>", body_style))
    story.append(Spacer(1, 10))
    
    # Scores Summary Table
    story.append(Paragraph("Quality Metrics Dashboard", h1_style))
    score_data = [
        ['Metric Category', 'Score (0 - 100)'],
        ['Formatting Score', f"{scores['formatting']}%"],
        ['Grammar & Typos Score', f"{scores['grammar']}%"],
        ['Readability Score', f"{scores['readability']}%"],
        ['Content Completeness Score', f"{scores['content']}%"],
        ['Overall Composite Score', f"{scores['overall']}%"],
    ]
    t_score = Table(score_data, colWidths=[250, 150])
    t_score.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2B6CB0')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#E2E8F0')),
        ('BACKGROUND', (0,1), (-1,-2), colors.HexColor('#F7FAFC')),
        ('BACKGROUND', (0,-1), (-1,-1), colors.HexColor('#EDF2F7')),
        ('FONTNAME', (0,-1), (-1,-1), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_score)
    story.append(Spacer(1, 15))
    
    # Embed Chart
    story.append(Image(chart_path, width=400, height=230))
    story.append(Spacer(1, 15))
    
    story.append(PageBreak())
    
    story.append(Paragraph("Detailed Audit Breakdown", title_style))
    
    story.append(Paragraph("Key Document Strengths", h1_style))
    strengths = []
    if scores["formatting"] >= 75: strengths.append("High typographical consistency: single font theme and regular body text sizing.")
    if scores["grammar"] >= 85: strengths.append("Exceptional grammatical quality: negligible spelling or typographic errors.")
    if scores["content"] >= 50: strengths.append("Rich data layout: document includes analytical tables and references.")
    if not strengths: strengths.append("Basic document length is sufficient.")
    for st in strengths: story.append(Paragraph(f"• {st}", body_style))
        
    story.append(Spacer(1, 10))
    
    story.append(Paragraph("Identified Weaknesses & Gaps", h1_style))
    weaknesses = []
    if scores["formatting"] < 75: weaknesses.append("Erratic typography: detected font size variance, margins, or multiple fonts.")
    if scores["grammar"] < 85: weaknesses.append("Spelling errors: multiple typos and grammar slip-ups flagged.")
    if scores["content"] < 50: weaknesses.append("Incomplete content structures: lacks bibliography citations, tables or figures.")
    if not weaknesses: weaknesses.append("None detected. The document structure aligns with quality benchmarks.")
    for wk in weaknesses: story.append(Paragraph(f"• {wk}", body_style))
        
    story.append(Spacer(1, 10))
    
    story.append(Paragraph("Actionable Recommendations", h1_style))
    recs = []
    if scores["formatting"] < 75: recs.append("Establish a stylesheet: set one font (e.g., Calibri) with strict sizes (Heading 1 = 16pt, body = 11pt).")
    if scores["grammar"] < 85: recs.append("Run standard proofreading and grammar checkers to correct spelling discrepancies.")
    if scores["content"] < 50: recs.append("Expand citation grounding: include references sections and format figures/tables to support arguments.")
    if not recs: recs.append("No major fixes required. Maintain formatting templates for future releases.")
    for rc in recs: story.append(Paragraph(f"• {rc}", body_style))
        
    story.append(Spacer(1, 15))
    
    # Checklist table
    story.append(Paragraph("Improvement Checklist", h1_style))
    checklist_data = [
        ['Task Item', 'Target Area', 'Status'],
        ['[  ] Standardize document fonts', 'Formatting', 'Pending' if scores["formatting"]<75 else 'Complete'],
        ['[  ] Proofread spelling typos', 'Grammar', 'Pending' if scores["grammar"]<85 else 'Complete'],
        ['[  ] Ground claims in references', 'Content', 'Pending' if scores["content"]<50 else 'Complete'],
        ['[  ] Format text flow alignments', 'Formatting', 'Pending' if features["alignment_consistency"]<90 else 'Complete'],
    ]
    t_check = Table(checklist_data, colWidths=[200, 100, 100])
    t_check.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#EDF2F7')),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#CBD5E0')),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t_check)
    
    doc.build(story)
    try:
        os.remove(chart_path)
    except: pass


# ----------------- SESSION STATE & NAVIGATION -----------------

if "current_step" not in st.session_state:
    st.session_state["current_step"] = 1

if "document_processed" not in st.session_state:
    st.session_state["document_processed"] = False

# Model Loader
@st.cache_resource
def load_classifier_models():
    model_path = "models/random_forest_model.joblib"
    scaler_path = "models/scaler.joblib"
    if not os.path.exists(model_path):
        model_path = "../models/random_forest_model.joblib"
        scaler_path = "../models/scaler.joblib"
        
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

try:
    clf_model, clf_scaler = load_classifier_models()
except Exception as e:
    st.error(f"Model Load Error: {e}")

# Header
st.markdown("""
<div style='text-align: center; padding: 20px 0 10px 0;'>
    <h1 style='margin: 0; font-size: 2.8rem; letter-spacing: -0.05em;'>
        <span class='gradient-text'>AI Document Review Suite</span>
    </h1>
    <p style='color: #64748B; font-size: 1rem; margin: 8px 0 0 0;'>INTELLIGENT DOCUMENT QUALITY AUDITING & METRIC MODELING</p>
</div>
""", unsafe_allow_html=True)

# Stepper UI Clickable logic using horizontal columns
step = st.session_state["current_step"]
processed = st.session_state["document_processed"]

c1, c2, c3, c4 = st.columns(4)

with c1:
    state_cls = "active" if step == 1 else ("completed" if processed else "")
    st.markdown(f"""
    <div class='step-item {state_cls}'>
        <div class='step-badge'>1</div>
        <div class='step-title'>Ingest Document</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("1. Ingest", key="btn_step1"):
        st.session_state["current_step"] = 1
        st.rerun()

with c2:
    state_cls = "active" if step == 2 else ("completed" if processed and step > 2 else "")
    st.markdown(f"""
    <div class='step-item {state_cls}'>
        <div class='step-badge'>2</div>
        <div class='step-title'>Analytics Dashboard</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("2. Dashboard", key="btn_step2", disabled=not processed):
        st.session_state["current_step"] = 2
        st.rerun()

with c3:
    state_cls = "active" if step == 3 else ("completed" if processed and step > 3 else "")
    st.markdown(f"""
    <div class='step-item {state_cls}'>
        <div class='step-badge'>3</div>
        <div class='step-title'>Diagnostics</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("3. Diagnostics", key="btn_step3", disabled=not processed):
        st.session_state["current_step"] = 3
        st.rerun()

with c4:
    state_cls = "active" if step == 4 else ""
    st.markdown(f"""
    <div class='step-item {state_cls}'>
        <div class='step-badge'>4</div>
        <div class='step-title'>Export Report</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("4. Export", key="btn_step4", disabled=not processed):
        st.session_state["current_step"] = 4
        st.rerun()

st.write("---")

# ----------------- FLOW STEPS -----------------

if st.session_state["current_step"] == 1:
    col_intro, col_upload = st.columns([1, 1])
    
    with col_intro:
        st.markdown("""
        <div class='glass-card' style='height: 100%;'>
            <h3 style='margin-top: 0;'>⚙️ System Scope & Dimensions</h3>
            <p style='color: #94A3B8; line-height: 1.6;'>
                Upload a document to run the multi-dimensional auditing engine. The tool calculates:
            </p>
            <ul style='color: #94A3B8; line-height: 1.8;'>
                <li><b>Typography consistency:</b> Variance of font size and families</li>
                <li><b>Spelling density:</b> Typographical error density</li>
                <li><b>Readability indexes:</b> Flesh-Kincaid read-ease rating</li>
                <li><b>Structural completeness:</b> Tables, citation elements, and terminology</li>
            </ul>
            <p style='color: #94A3B8;'>
                Once the file is uploaded, the sections will be audited and the dashboard metrics revealed step-by-step.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_upload:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload a report file (.docx, .pdf)", type=["docx", "pdf"])
        st.markdown("</div>", unsafe_allow_html=True)
        
        if uploaded_file is not None:
            is_pdf = uploaded_file.name.endswith(".pdf")
            suffix = ".pdf" if is_pdf else ".docx"
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(uploaded_file.read())
                temp_path = temp_file.name
                
            # Animation / Staggered processing reveal
            with st.spinner("Processing document layout..."):
                try:
                    features = extract_features(temp_path, is_pdf)
                    
                    feat_cols = ["font_count", "dominant_font_pct", "size_count", "body_size_variance",
                                 "alignment_consistency", "spacing_variance", "total_words", "avg_sentence_len",
                                 "avg_readability_ease", "spelling_error_density", "passive_voice_pct", 
                                 "tech_keyword_density", "table_count", "image_count", "reference_count"]
                    feat_df = pd.DataFrame([features])[feat_cols]
                    scaled_feats = clf_scaler.transform(feat_df)
                    pred_class = clf_model.predict(scaled_feats)[0]
                    
                    class_labels = {2: "Good", 1: "Average", 0: "Poor"}
                    rating = class_labels[pred_class]
                    
                    scores = calculate_scores(features)
                    
                    st.session_state["uploaded_filename"] = uploaded_file.name
                    st.session_state["features"] = features
                    st.session_state["scores"] = scores
                    st.session_state["rating"] = rating
                    st.session_state["temp_path"] = temp_path
                    st.session_state["document_processed"] = True
                    
                    # Staggered one-by-one metrics visualization reveal
                    progress_placeholder = st.empty()
                    
                    steps_list = [
                        ("Formatting & Typography Structure Audited...", "formatting", "🎨"),
                        ("Grammar & spelling Typo Density Evaluated...", "grammar", "✍️"),
                        ("Flesch Readability Index Computed...", "readability", "📖"),
                        ("Reference Citations & Terminology Quantified...", "content", "📊"),
                        ("Executing Machine Learning Quality Classifier...", "overall", "🧠")
                    ]
                    
                    for step_name, score_key, icon in steps_list:
                        with progress_placeholder.container():
                            st.markdown(f"<div class='alert-card alert-card-info'>{icon} <b>{step_name}</b></div>", unsafe_allow_html=True)
                            time.sleep(0.8)
                    
                    progress_placeholder.empty()
                    st.markdown("<div class='alert-card alert-card-success'>✅ <b>Analysis Complete!</b> Ingestion finished. Proceeding to Dashboard...</div>", unsafe_allow_html=True)
                    time.sleep(1.0)
                    
                    st.session_state["current_step"] = 2
                    st.rerun()
                    
                except Exception as e:
                    st.markdown(f"<div class='alert-card alert-card-error'>❌ <b>Parser Error:</b> {e}</div>", unsafe_allow_html=True)
                    try: os.remove(temp_path)
                    except: pass


elif st.session_state["current_step"] == 2:
    scores = st.session_state["scores"]
    features = st.session_state["features"]
    rating = st.session_state["rating"]
    filename = st.session_state["uploaded_filename"]
    
    st.markdown(f"<p style='color: #94A3B8; margin-top: -20px;'>Analytics summary for <code>{filename}</code></p>", unsafe_allow_html=True)
    
    # Premium Metric Cards Grid
    st.markdown(f"""
    <div class='metric-container'>
        <div class='metric-box'>
            <div class='metric-val'>{scores['overall']}%</div>
            <div class='metric-label'>Overall Score</div>
        </div>
        <div class='metric-box'>
            <div class='metric-val'>{rating}</div>
            <div class='metric-label'>Quality Tier</div>
        </div>
        <div class='metric-box'>
            <div class='metric-val'>{features['total_words']}</div>
            <div class='metric-label'>Word Count</div>
        </div>
        <div class='metric-box'>
            <div class='metric-val'>{features['page_count']}</div>
            <div class='metric-label'>Est. Pages</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3 style='margin-top: 0; margin-bottom: 20px;'>📈 Score Breakdown Gauge</h3>", unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=scores["overall"],
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                'bar': {'color': "#3B82F6"},
                'bgcolor': "rgba(0,0,0,0)",
                'borderwidth': 2,
                'bordercolor': "rgba(255,255,255,0.08)",
                'steps': [
                    {'range': [0, 50], 'color': "rgba(239, 68, 68, 0.15)"},
                    {'range': [50, 75], 'color': "rgba(245, 158, 11, 0.15)"},
                    {'range': [75, 100], 'color': "rgba(16, 185, 129, 0.15)"}
                ],
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#E2E8F0", 'family': "Outfit"},
            height=300,
            margin=dict(l=30, r=30, t=30, b=30)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3 style='margin-top: 0; margin-bottom: 20px;'>🗺️ Sub-Scores Comparison</h3>", unsafe_allow_html=True)
        categories = ['Formatting', 'Grammar', 'Readability', 'Content']
        values = [scores['formatting'], scores['grammar'], scores['readability'], scores['content']]
        
        fig_radar = go.Figure(data=go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            fillcolor='rgba(99, 102, 241, 0.2)',
            line=dict(color='#6366F1', width=3)
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor='rgba(0,0,0,0)',
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    gridcolor="rgba(255, 255, 255, 0.1)",
                    linecolor="rgba(255, 255, 255, 0.1)",
                    tickfont=dict(color="#94A3B8")
                ),
                angularaxis=dict(
                    gridcolor="rgba(255, 255, 255, 0.1)",
                    tickfont=dict(color="#E2E8F0", size=11, family="Outfit")
                )
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=300,
            margin=dict(l=30, r=30, t=30, b=30)
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top: 0; margin-bottom: 20px;'>🎚️ Quality Metric Progress Bars</h3>", unsafe_allow_html=True)
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown(f"<div style='margin-bottom: 15px;'><span style='font-weight: 500; font-size: 0.95rem; color: #E2E8F0;'>Formatting Consistency: {scores['formatting']}%</span></div>", unsafe_allow_html=True)
        st.progress(scores["formatting"] / 100.0)
        st.write("")
        st.markdown(f"<div style='margin-bottom: 15px;'><span style='font-weight: 500; font-size: 0.95rem; color: #E2E8F0;'>Writing Grammar Quality: {scores['grammar']}%</span></div>", unsafe_allow_html=True)
        st.progress(scores["grammar"] / 100.0)
    with col_p2:
        st.markdown(f"<div style='margin-bottom: 15px;'><span style='font-weight: 500; font-size: 0.95rem; color: #E2E8F0;'>Text Readability Ease: {scores['readability']}%</span></div>", unsafe_allow_html=True)
        st.progress(scores["readability"] / 100.0)
        st.write("")
        st.markdown(f"<div style='margin-bottom: 15px;'><span style='font-weight: 500; font-size: 0.95rem; color: #E2E8F0;'>Content Completeness: {scores['content']}%</span></div>", unsafe_allow_html=True)
        st.progress(scores["content"] / 100.0)
    st.markdown("</div>", unsafe_allow_html=True)
    
    col_btn_prev, col_btn_next = st.columns([1, 1])
    with col_btn_prev:
        if st.button("⬅️ Back to Ingest"):
            st.session_state["current_step"] = 1
            st.rerun()
    with col_btn_next:
        if st.button("Proceed to Diagnostics ➡️"):
            st.session_state["current_step"] = 3
            st.rerun()


elif st.session_state["current_step"] == 3:
    scores = st.session_state["scores"]
    features = st.session_state["features"]
    rating = st.session_state["rating"]
    filename = st.session_state["uploaded_filename"]
    
    st.markdown(f"<p style='color: #94A3B8; margin-top: -20px;'>Diagnostics for <code>{filename}</code></p>", unsafe_allow_html=True)
    
    col_rec1, col_rec2 = st.columns(2)
    with col_rec1:
        st.markdown("<div class='glass-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: #10B981 !important; margin-top: 0; margin-bottom: 20px;'>🟢 Document Strengths</h3>", unsafe_allow_html=True)
        strengths_found = False
        if scores["formatting"] >= 75:
            st.markdown("""
            <div class='alert-card alert-card-success' style='margin-bottom: 15px;'>
                <b>✅ Typographical Consistency:</b> Font family styles and sizing conform tightly to structural guidelines.
            </div>
            """, unsafe_allow_html=True)
            strengths_found = True
        if scores["grammar"] >= 85:
            st.markdown("""
            <div class='alert-card alert-card-success' style='margin-bottom: 15px;'>
                <b>✅ High Grammatical Standard:</b> Detected typo densities fall below critical project boundaries.
            </div>
            """, unsafe_allow_html=True)
            strengths_found = True
        if scores["content"] >= 50:
            st.markdown("""
            <div class='alert-card alert-card-success' style='margin-bottom: 15px;'>
                <b>✅ Structural Completeness:</b> Contains tables, citations, and relevant terminology clusters.
            </div>
            """, unsafe_allow_html=True)
            strengths_found = True
        if not strengths_found:
            st.markdown("""
            <div class='alert-card alert-card-info'>
                ℹ️ Document length parameters fall within compliant ranges.
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
            
    with col_rec2:
        st.markdown("<div class='glass-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: #EF4444 !important; margin-top: 0; margin-bottom: 20px;'>🔴 Layout & Text Gaps</h3>", unsafe_allow_html=True)
        weaknesses_found = False
        if scores["formatting"] < 75:
            st.markdown("""
            <div class='alert-card alert-card-error' style='margin-bottom: 15px;'>
                <b>❌ Inconsistent Font Theme:</b> Multiple unique fonts or body size variances detected.
            </div>
            """, unsafe_allow_html=True)
            weaknesses_found = True
        if scores["grammar"] < 85:
            st.markdown("""
            <div class='alert-card alert-card-error' style='margin-bottom: 15px;'>
                <b>❌ spelling Discrepancies:</b> Identified spelling error densities could be reduced.
            </div>
            """, unsafe_allow_html=True)
            weaknesses_found = True
        if scores["content"] < 50:
            st.markdown("""
            <div class='alert-card alert-card-error' style='margin-bottom: 15px;'>
                <b>❌ Sparse Content Elements:</b> Lacks bibliography brackets, dataset charts, or detail tables.
            </div>
            """, unsafe_allow_html=True)
            weaknesses_found = True
        if not weaknesses_found:
            st.markdown("""
            <div class='alert-card alert-card-success'>
                🎉 No significant weaknesses or structural gaps detected.
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
            
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top: 0; margin-bottom: 25px;'>🛠️ Actionable Improvement Plan</h3>", unsafe_allow_html=True)
    
    has_actions = False
    if scores["formatting"] < 75:
        st.markdown("""
        <div style='margin-bottom: 20px;'>
            <strong style='color: #60A5FA;'>👉 Typography Uniformity:</strong>
            <p style='color: #94A3B8; margin-top: 5px;'>Consolidate the typography system into one default font body theme (e.g. Arial or Calibri). Align formatting structures to a single stylesheet template.</p>
        </div>
        """, unsafe_allow_html=True)
        has_actions = True
    if scores["grammar"] < 85:
        st.markdown("""
        <div style='margin-bottom: 20px;'>
            <strong style='color: #60A5FA;'>👉 proofreading & Grammar Cleanups:</strong>
            <p style='color: #94A3B8; margin-top: 5px;'>Standardize words, fix double spacings, and verify tech abbreviations using custom vocabulary extensions.</p>
        </div>
        """, unsafe_allow_html=True)
        has_actions = True
    if scores["content"] < 50:
        st.markdown("""
        <div style='margin-bottom: 20px;'>
            <strong style='color: #60A5FA;'>👉 Expand Context Foundations:</strong>
            <p style='color: #94A3B8; margin-top: 5px;'>Insert formal references numbered lists <code>[1]</code> and construct structured tables to represent model performance evaluations.</p>
        </div>
        """, unsafe_allow_html=True)
        has_actions = True
        
    if not has_actions:
        st.markdown("""
        <div class='alert-card alert-card-success'>
            🌟 All core metrics are above target bounds. The report template matches quality guidelines.
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top: 0; margin-bottom: 20px;'>📋 Improvement Checklist</h3>", unsafe_allow_html=True)
    c_formatting = scores["formatting"] >= 75
    c_grammar = scores["grammar"] >= 85
    
    st.checkbox("Standardize Document Typography Faces", value=c_formatting, disabled=True)
    st.checkbox("Verify spelling error densities", value=c_grammar, disabled=True)
    st.checkbox("Implement analytical tables/figures", value=features["table_count"] > 0, disabled=True)
    st.checkbox("Include references & citations section", value=features["reference_count"] > 0, disabled=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    col_btn_prev, col_btn_next = st.columns([1, 1])
    with col_btn_prev:
        if st.button("⬅️ Back to Dashboard"):
            st.session_state["current_step"] = 2
            st.rerun()
    with col_btn_next:
        if st.button("Proceed to Export ➡️"):
            st.session_state["current_step"] = 4
            st.rerun()


elif st.session_state["current_step"] == 4:
    scores = st.session_state["scores"]
    features = st.session_state["features"]
    rating = st.session_state["rating"]
    filename = st.session_state["uploaded_filename"]
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top: 0; margin-bottom: 15px;'>Generate PDF Audit Report</h3>", unsafe_allow_html=True)
    st.markdown(f"""
    <p style='color: #94A3B8; line-height: 1.6;'>
        Compile a professional evaluation summary for <code>{filename}</code> using the ReportLab engine. 
        The resulting PDF includes numerical metric indicators, layout quality classifications, 
        and structured checklists.
    </p>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
        pdf_path = temp_pdf.name
        
    if st.button("Compile PDF Report"):
        with st.spinner("Compiling PDF with layout structures..."):
            try:
                compile_pdf_report(filename, features, scores, rating, pdf_path)
                
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                    
                st.markdown("""
                <div class='alert-card alert-card-success' style='margin-top: 20px;'>
                    🎉 <strong>Compilation Successful:</strong> The PDF audit report has been compiled and is ready for download.
                </div>
                """, unsafe_allow_html=True)
                
                st.download_button(
                    label="📥 Download PDF Summary Report",
                    data=pdf_bytes,
                    file_name=f"{filename.split('.')[0]}_audit_report.pdf",
                    mime="application/pdf"
                )
                
            except Exception as e:
                st.markdown(f"<div class='alert-card alert-card-error'>❌ <strong>PDF Engine Error:</strong> {e}</div>", unsafe_allow_html=True)
            finally:
                try: os.remove(pdf_path)
                except: pass
                
    st.write("")
    if st.button("⬅️ Back to Diagnostics"):
        st.session_state["current_step"] = 3
        st.rerun()
