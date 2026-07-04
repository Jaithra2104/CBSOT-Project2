import os
import random
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

# Ensure target directories exist
os.makedirs("dataset/raw_reports", exist_ok=True)

# Word lists for content generation
TECHNICAL_WORDS = ["neural network", "deep learning", "autonomous navigation", "computer vision", "algorithm",
                   "model optimization", "evaluation framework", "latency analysis", "dataset constraints",
                   "reinforcement learning", "transformer architecture", "convolutional layer", "hyperparameter tuning"]

INFORMAL_WORDS = ["super hard", "cool things", "pretty bad", "literally", "like, you know", "kind of works", 
                  "whatever", "stuff and things", "mostly fine", "nothing special", "awesome results"]

def introduce_spelling_errors(text, error_rate=0.1):
    words = text.split()
    new_words = []
    for w in words:
        clean_w = w.strip(".,?!;:-()\"'")
        # Only misspelling words longer than 3 characters
        if len(clean_w) > 3 and clean_w.isalpha() and random.random() < error_rate:
            # Swap two adjacent characters to create a realistic typo
            idx = random.randint(1, len(clean_w) - 2)
            chars = list(clean_w)
            chars[idx], chars[idx+1] = chars[idx+1], chars[idx]
            misspelled = "".join(chars)
            new_words.append(w.replace(clean_w, misspelled))
        else:
            new_words.append(w)
    return " ".join(new_words)

def generate_report(quality, filename):
    doc = Document()
    
    # Configure page margins
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # Style definitions based on quality
    if quality == "good":
        fonts = ["Arial", "Calibri", "Times New Roman"]
        body_font = random.choice(fonts)
        heading_font = body_font
        body_size = Pt(11)
        heading_size = Pt(16)
        alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        space_after = Pt(6)
        error_rate = 0.0 # Good report has NO spelling errors
        ref_count = random.randint(3, 5)
        table_count = random.randint(1, 2)
        
    elif quality == "average":
        body_font = "Calibri"
        heading_font = "Arial" 
        body_size = Pt(random.choice([11, 12]))
        heading_size = Pt(14)
        alignment = WD_ALIGN_PARAGRAPH.LEFT
        space_after = Pt(random.choice([4, 12]))
        error_rate = 0.05 # Average report has ~5% spelling errors
        ref_count = random.randint(1, 2)
        table_count = random.randint(0, 1)
        
    else: # poor
        body_font = random.choice(["Comic Sans MS", "Courier New", "Georgia"])
        heading_font = random.choice(["Courier New", "Comic Sans MS", "Impact"])
        body_size = Pt(random.choice([9, 14]))
        heading_size = Pt(random.choice([10, 24])) 
        alignment = random.choice([WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER])
        space_after = Pt(random.randint(15, 30)) 
        error_rate = 0.20 # Poor report has ~20% spelling errors
        ref_count = 0
        table_count = 0

    # Add Title
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run(f"Project Report on Autonomous Systems - Batch {random.randint(100, 999)}")
    title_run.font.name = heading_font
    title_run.font.size = heading_size + Pt(4)
    title_run.bold = True
    
    # 1. Introduction
    h1 = doc.add_paragraph()
    h1_run = h1.add_run("1. Introduction")
    h1_run.font.name = heading_font
    h1_run.font.size = heading_size
    h1_run.bold = True
    h1.paragraph_format.space_after = Pt(12)
    
    p1 = doc.add_paragraph()
    p1.alignment = alignment
    p1.paragraph_format.space_after = space_after
    
    intro_text = (
        "Autonomous navigation represents a fundamental milestone in robotics and artificial intelligence. "
        "Over the last decade, computer vision techniques have shifted from hand-crafted feature extractors to deep convolutional neural networks. "
        "These systems enable robots to perceive their surroundings, construct maps, and make decisions in real-time."
    )
    if quality == "poor":
        intro_text = " ".join([random.choice(INFORMAL_WORDS) for _ in range(5)]) + ". We wanted to do a study about autonomous car computer stuff because its super hard."
    elif quality == "average":
        intro_text = intro_text + " This is kind of hard to do, but we managed to make some cool things work."
    else:
        intro_text = intro_text + " In this work, we present a robust evaluation framework for system performance."
        
    intro_text = introduce_spelling_errors(intro_text, error_rate)
    p1_run = p1.add_run(intro_text)
    p1_run.font.name = body_font
    p1_run.font.size = body_size

    # 2. Methodology
    h2 = doc.add_paragraph()
    h2_run = h2.add_run("2. Methodology")
    h2_run.font.name = heading_font
    h2_run.font.size = heading_size
    h2_run.bold = True
    h2.paragraph_format.space_after = Pt(12)
    
    p2 = doc.add_paragraph()
    p2.alignment = alignment
    p2.paragraph_format.space_after = space_after
    
    method_text = (
        "Our methodology relies on deploying multi-modal neural network architectures on edge platforms. "
        "We evaluate three distinct deep learning architectures: Convolutional Neural Networks (CNNs), Transformers, and Reinforcement Learning agents. "
        "Each architecture is evaluated on its latency, prediction accuracy, and computational resource consumption."
    )
    if quality == "poor":
        method_text = "So basically, we did some tests with models and they were kind of good but sometimes they failed. " + " ".join([random.choice(INFORMAL_WORDS) for _ in range(4)])
    
    method_text = introduce_spelling_errors(method_text, error_rate)
    p2_run = p2.add_run(method_text)
    p2_run.font.name = body_font
    p2_run.font.size = body_size

    # Tables
    if table_count > 0:
        table = doc.add_table(rows=2, cols=2)
        table.style = 'Light Shading Accent 1'
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = 'Model Name'
        hdr_cells[1].text = 'Accuracy'
        row_cells = table.rows[1].cells
        row_cells[0].text = 'ResNet-50'
        row_cells[1].text = '92.4%'
        doc.add_paragraph().paragraph_format.space_after = space_after

    # 3. References
    if ref_count > 0:
        h3 = doc.add_paragraph()
        h3_run = h3.add_run("3. References")
        h3_run.font.name = heading_font
        h3_run.font.size = heading_size
        h3_run.bold = True
        
        for r in range(1, ref_count + 1):
            ref = doc.add_paragraph()
            ref.alignment = WD_ALIGN_PARAGRAPH.LEFT
            ref_text = f"[{r}] Researcher, A. (202{r}). Important research paper about {random.choice(TECHNICAL_WORDS)}. Journal of Science, {random.randint(10, 99)}."
            ref_run = ref.add_run(ref_text)
            ref_run.font.name = body_font
            ref_run.font.size = body_size - Pt(1)

    # Save to disk
    doc.save(f"dataset/raw_reports/{filename}")

if __name__ == "__main__":
    print("Generating dataset of 30 DOCX files...")
    for i in range(1, 11):
        generate_report("good", f"good_report_{i}.docx")
        generate_report("average", f"average_report_{i}.docx")
        generate_report("poor", f"poor_report_{i}.docx")
    print("Dataset generation complete. Files saved in dataset/raw_reports/")
