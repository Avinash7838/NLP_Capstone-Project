# KeyMind – Intelligent Keyword & Keyphrase Extraction System
### Modern Flask Backend & Responsive Single-Page UI

[![Python Version](https://img.shields.io/badge/Python-3.13%2B-blue.svg)](https://python.org)
[![Backend Framework](https://img.shields.io/badge/Backend-Flask%203.1-00F5D4.svg)](https://flask.palletsprojects.com/)
[![NLP Engine](https://img.shields.io/badge/NLP-NLTK%20%7C%20Scikit--Learn%20%7C%20NetworkX-3A86FF.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

> **Discover What Matters in Every Document.**  
> A lightweight, university-grade Natural Language Processing web application built with **Flask**, engineered to automatically extract, rank, and cross-compare keywords and keyphrases from text, PDF, and TXT documents.

---

## 🌟 Key Features
- **Pure Flask Architecture:** Lightweight, responsive single-page dashboard with zero frontend bloat.
- **Three NLP Paradigms:**
  - **TF-IDF:** Statistical term weighting with arXiv corpus calibration.
  - **RAKE:** Rose et al. (2010) candidate phrase segmentation using word degree-to-frequency ratios.
  - **TextRank:** Graph-based PageRank random walks over sliding-window lexical networks.
- **Cross-Algorithm Comparison:** Side-by-side ranking tables and multi-algorithm consensus (3-Way Agreement & 2-Way Overlap).
- **Ensemble Fused Ranking:** Combines normalized scores with consensus validation bonuses.
- **Multi-Device Responsiveness:** Fluid edge-to-edge layout optimized for phones, tablets, and desktop displays.
- **User Profile Pill:** Integrated `👤 Guest Researcher` profile modal replacing all default menus.
- **1-Click Downloads:** Export results directly as **CSV datasets** or **Academic TXT reports**.
- **Pre-Loaded Sample Papers:** Instant 1-click loading for *Transformer Models*, *LoRA*, and *ResNet*.

---

## 🏗️ Project Architecture
```
NLP PROJECT/
│
├── app.py                      # Flask application & REST API endpoints
│
├── templates/
│   └── index.html              # Clean, responsive single-page dashboard
│
├── static/
│   ├── css/
│   │   └── style.css           # Modern Dark Navy & Blue SaaS CSS3 stylesheet
│   └── js/
│       └── main.js             # Asynchronous AJAX client controller
│
├── modules/                    # Pure Python NLP core modules
│   ├── data_cleaning.py        # LaTeX neutralization, noise removal, NFKD unicode
│   ├── preprocessing.py        # Tokenization, academic stopwords, lemmatization
│   ├── pdf_reader.py           # Multi-page PDF (pypdf) & TXT ingestion
│   ├── tfidf_extractor.py      # TF-IDF single-doc & corpus-calibrated vectorizer
│   ├── rake_extractor.py       # RAKE candidate phrase extraction & scoring
│   ├── textrank_extractor.py   # NetworkX co-occurrence graph & PageRank centrality
│   ├── ranking.py              # Score normalization, consensus, ensemble fusion
│   ├── evaluation.py           # Precision@K, Recall@K, F1@K metrics
│   └── dataset_loader.py       # ArXiv research paper corpus manager
│
├── dataset/
│   └── research_papers.csv     # Research paper corpus with ground-truth keywords
│
├── tests/
│   ├── test_pipeline.py        # NLP pipeline integration test suite
│   └── test_flask.py           # Flask REST API automated test suite
│
├── uploads/
│   ├── sample_paper.pdf        # Test PDF document
│   └── sample_paper.txt        # Test TXT document
│
├── requirements.txt            # Python dependencies
└── README.md                   # System documentation
```

---

## 🚀 How to Run the Application

```powershell
# 1. Open the project directory
cd "c:\Users\Avinash\OneDrive\Desktop\NLP PROJECT"

# 2. Start the Flask application
.\.venv\Scripts\python.exe app.py
```

The application will launch on:
👉 **[http://localhost:5000](http://localhost:5000)**

---

## 🧪 Running Automated Tests

```powershell
# Run the 14-point NLP integration test suite
.\.venv\Scripts\python.exe tests/test_pipeline.py

# Run the Flask REST API test suite
.\.venv\Scripts\python.exe tests/test_flask.py
```

---

**KeyMind &bull; Academic Natural Language Processing System**
