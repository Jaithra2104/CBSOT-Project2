# AI Project Documentation Analyzer (Prototype Version)

A prototype of an AI-based **Project Documentation Analyzer** that audits PDF and DOCX reports. It extracts structural, typographical, and textual attributes, grades them using a machine learning classifier, and outputs interactive dashboards and downloadable PDF summaries.

---

## Project Structure

```
ProjectDocumentationAnalyzer/
│
├── notebooks/
│   ├── 01_Document_Parsing.ipynb
│   ├── 02_Text_Preprocessing.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Model_Training.ipynb
│   ├── 05_Model_Evaluation.ipynb
│   └── 06_Report_Generation.ipynb
│
├── streamlit/
│   └── app.py
│
├── dataset/
│   ├── raw_reports/             # 30 synthetic training documents
│   ├── features_dataset.csv     # Document-level ML features
│   └── generate_dataset.py      # Synthetic training data generator
│
├── models/
│   ├── random_forest_model.joblib
│   └── scaler.joblib
│
├── reports/
│   ├── good_audit_report.pdf
│   └── poor_audit_report.pdf
│
└── requirements.txt
```

---

## Machine Learning & NLP Pipeline

The pipeline is developed step-by-step across six Jupyter Notebooks:

1. **`01_Document_Parsing`**: Loads PDF and DOCX documents and parses structural blocks (paragraphs, headings) and layout metrics (fonts, sizes, bold/italic, margins).
2. **`02_Text_Preprocessing`**: Cleans and normalizes text. Leverages `spaCy` for tokenization and lemmatization, `TextBlob` for spelling, and `textstat` for readability indexing.
3. **`03_Feature_Engineering`**: Aggregates paragraph-level attributes into document-level metrics (e.g. body size variance, dominant font percentage, spelling error density, passive voice ratio, reference counts).
4. **`04_Model_Training`**: Trains a Random Forest Classifier alongside Decision Tree and Logistic Regression models. Saves the best model and standard scaler.
5. **`05_Model_Evaluation`**: Evaluates model performance and plots Confusion Matrices and Feature Importances using Plotly.
6. **`06_Report_Generation`**: Formulates Formatting, Grammar, Readability, and Content scores out of 100, and compiles a professional multi-page ReportLab PDF report containing strengths, weaknesses, checklists, and classification labels.

---

## Installation & Setup

1. **Clone or locate this workspace directory**.
2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Download the spaCy English model**:
   ```bash
   python -m spacy download en_core_web_sm
   ```

---

## Running the Streamlit App

Start the Streamlit dashboard using the following command:
```bash
streamlit run streamlit/app.py
```

### Streamlit Features:
- **Home**: Project overview and tech stack.
- **Upload Document**: Upload `.docx` or `.pdf` files. Run features extraction and ML predictions.
- **Dashboard**: Metric cards, overall score gauge, polar sub-score comparisons, and progress indicators.
- **Analysis**: Clear strengths, weaknesses, actionable tips, and checklists.
- **Download Report**: Compiles a ReportLab PDF summary of the audit score sheets for download.
