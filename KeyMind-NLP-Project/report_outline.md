# UNIVERSITY PROJECT REPORT OUTLINE
## KEYMIND: INTELLIGENT KEYWORD & KEYPHRASE EXTRACTION SYSTEM

**Degree:** Bachelor of Technology / Master of Science in Computer Science & Engineering  
**Specialization:** Natural Language Processing / Artificial Intelligence  
**Academic Year:** 2024–2025  

---

### TITLE PAGE
- **Project Title:** KeyMind – Intelligent Keyword & Keyphrase Extraction System
- **Candidate Details:** Name, Roll Number, Department
- **Supervisor / Guide Details:** Guide Name, Designation, Department
- **Institution:** Department of Computer Science & Engineering, University Name
- **Submission Month & Year:** 2025

---

### CERTIFICATE OF APPROVAL
- Formal certificate signed by Internal Guide, Head of Department, and External Examiner.

### DECLARATION
- Student academic integrity declaration stating originality of the work.

### ACKNOWLEDGEMENTS
- Acknowledgement of faculty guides, university lab facilities, and open-source contributors.

### ABSTRACT
- Concise 250-word summary covering:
  - Background & Information Overload in Academic Literature
  - Proposed Multi-Algorithmic System (TF-IDF, RAKE, TextRank)
  - Key Innovations: Multi-Format Ingestion, Score Normalization, Consensus Ensemble, IR Evaluation
  - Benchmark Results: Precision@K, Recall@K, and F1@K performance across research paper corpus.

---

### TABLE OF CONTENTS
- List of Chapters
- List of Figures
- List of Tables
- List of Symbols & Abbreviations

---

### CHAPTER 1: INTRODUCTION
1.1 Background and Context of Unstructured Text Data  
1.2 Information Overload in Scientific Research Literature  
1.3 Definition of Keywords vs. Multi-Word Keyphrases  
1.4 Problem Statement  
1.5 Project Motivation & Academic Significance  
1.6 Objectives of KeyMind  
1.7 Scope and Boundaries of the Project  
1.8 Organization of the Report  

---

### CHAPTER 2: LITERATURE SURVEY & THEORETICAL FOUNDATIONS
2.1 Evolution of Keyword Extraction in NLP  
2.2 Statistical Keyword Extraction Approaches  
&nbsp;&nbsp;&nbsp;&nbsp;2.2.1 Term Frequency and Document Frequency  
&nbsp;&nbsp;&nbsp;&nbsp;2.2.2 The Mathematical Rationale of TF-IDF  
2.3 Co-occurrence & Syntactic Methods  
&nbsp;&nbsp;&nbsp;&nbsp;2.3.1 Part-of-Speech and Stopword Delimitation  
&nbsp;&nbsp;&nbsp;&nbsp;2.3.2 RAKE: Word Degree to Frequency Ratios  
2.4 Graph-Based Ranking Models  
&nbsp;&nbsp;&nbsp;&nbsp;2.4.1 Random Walks and Markov Chains  
&nbsp;&nbsp;&nbsp;&nbsp;2.4.2 TextRank: Graph Topology and PageRank Formulation  
2.5 Modern Embedding & Deep Learning Techniques (KeyBERT, Transformers)  
2.6 Comparative Analysis of Existing Methodologies (Summary Table)  
2.7 Research Gaps Identified  

---

### CHAPTER 3: SYSTEM ARCHITECTURE & DESIGN
3.1 Architectural Overview (System Flowchart & Block Diagram)  
3.2 Modular Component Design  
&nbsp;&nbsp;&nbsp;&nbsp;3.2.1 Document Ingestion Subsystem (PDF, TXT, Raw Text)  
&nbsp;&nbsp;&nbsp;&nbsp;3.2.2 Data Cleaning & Noise Neutralization Engine  
&nbsp;&nbsp;&nbsp;&nbsp;3.2.3 Preprocessing & Linguistic Analysis Engine  
&nbsp;&nbsp;&nbsp;&nbsp;3.2.4 Algorithmic Extraction Engine (TF-IDF, RAKE, TextRank)  
&nbsp;&nbsp;&nbsp;&nbsp;3.2.5 Consensus & Score Harmonization Module  
&nbsp;&nbsp;&nbsp;&nbsp;3.2.6 Evaluation Subsystem  
&nbsp;&nbsp;&nbsp;&nbsp;3.2.7 Presentation & Interactive Dashboard Layer  
3.3 Data Flow Diagrams (DFD Level 0, Level 1, Level 2)  
3.4 User Interface Architecture (Streamlit Multipage Routing)  

---

### CHAPTER 4: METHODOLOGY & IMPLEMENTATION
4.1 Dataset Collection and Curation  
&nbsp;&nbsp;&nbsp;&nbsp;4.1.1 ArXiv Research Paper Corpus Overview  
&nbsp;&nbsp;&nbsp;&nbsp;4.1.2 Corpus Schema and Metadata Attributes  
4.2 Data Cleaning & Normalization Pipeline  
&nbsp;&nbsp;&nbsp;&nbsp;4.2.1 Handling Missing and Duplicate Documents  
&nbsp;&nbsp;&nbsp;&nbsp;4.2.2 LaTeX Mathematical Formula Neutralization  
&nbsp;&nbsp;&nbsp;&nbsp;4.2.3 Unicode Standardization (NFKD)  
4.3 Text Preprocessing Pipeline  
&nbsp;&nbsp;&nbsp;&nbsp;4.3.1 Sentence and Word Tokenization  
&nbsp;&nbsp;&nbsp;&nbsp;4.3.2 Academic Stopword Filtering  
&nbsp;&nbsp;&nbsp;&nbsp;4.3.3 Lemmatization with WordNet  
4.4 Implementation of Extraction Algorithms  
&nbsp;&nbsp;&nbsp;&nbsp;4.4.1 Corpus-Calibrated & Single-Doc TF-IDF Vectorization  
&nbsp;&nbsp;&nbsp;&nbsp;4.4.2 RAKE Co-occurrence Matrix Construction  
&nbsp;&nbsp;&nbsp;&nbsp;4.4.3 TextRank Co-occurrence Graph & NetworkX PageRank Convergence  
4.5 Ranking Harmonization & Ensemble Consensus Formulation  
&nbsp;&nbsp;&nbsp;&nbsp;4.5.1 Min-Max Normalization of Disparate Score Metrics  
&nbsp;&nbsp;&nbsp;&nbsp;4.5.2 Multi-Algorithm Voting Logic & Consensus Bonus  

---

### CHAPTER 5: EXPERIMENTAL RESULTS & EVALUATION
5.1 Exploratory Data Analysis (EDA) of the Corpus  
&nbsp;&nbsp;&nbsp;&nbsp;5.1.1 Document Length Distributions  
&nbsp;&nbsp;&nbsp;&nbsp;5.1.2 Category Distribution across CS/AI/ML/CV  
&nbsp;&nbsp;&nbsp;&nbsp;5.1.3 Content Unigram and Bigram Frequency Analysis  
&nbsp;&nbsp;&nbsp;&nbsp;5.1.4 Corpus WordCloud Analysis  
5.2 Evaluation Metrics Formulation  
&nbsp;&nbsp;&nbsp;&nbsp;5.2.1 Precision@K ($K \in \{5, 10, 15\}$)  
&nbsp;&nbsp;&nbsp;&nbsp;5.2.2 Recall@K ($K \in \{5, 10, 15\}$)  
&nbsp;&nbsp;&nbsp;&nbsp;5.2.3 F1-Score@K  
&nbsp;&nbsp;&nbsp;&nbsp;5.2.4 Exact Matching vs. Soft Token-Overlap Matching Protocol  
5.3 Benchmark Evaluation Results (Tables and Line Charts)  
5.4 Comparative Analysis of Algorithm Strengths & Weaknesses  
5.5 Qualitative Case Studies on Seminal Papers (e.g. Attention Is All You Need)  

---

### CHAPTER 6: USER INTERFACE & VERIFICATION
6.1 Modern SaaS Dashboard Design & Visual Aesthetics  
6.2 Page-by-Page Walkthrough  
&nbsp;&nbsp;&nbsp;&nbsp;6.2.1 Page 1: Home & Overview  
&nbsp;&nbsp;&nbsp;&nbsp;6.2.2 Page 2: Keyword Extractor Workbench  
&nbsp;&nbsp;&nbsp;&nbsp;6.2.3 Page 3: Results Dashboard & Data Export  
&nbsp;&nbsp;&nbsp;&nbsp;6.2.4 Page 4: Algorithm Comparison Workbench  
&nbsp;&nbsp;&nbsp;&nbsp;6.2.5 Page 5: Dataset & EDA Analytics  
&nbsp;&nbsp;&nbsp;&nbsp;6.2.6 Page 6: Empirical Model Evaluation  
&nbsp;&nbsp;&nbsp;&nbsp;6.2.7 Page 7: Technical Documentation  
6.3 Automated Integration Testing (14-Point Test Suite Verification)  
6.4 Performance and Latency Benchmarks  

---

### CHAPTER 7: CONCLUSION & FUTURE WORK
7.1 Summary of Contributions  
7.2 Limitations of the Current System  
7.3 Recommendations for Future Work  
&nbsp;&nbsp;&nbsp;&nbsp;7.3.1 Dense Transformer Semantic Embeddings (KeyBERT)  
&nbsp;&nbsp;&nbsp;&nbsp;7.3.2 Multilingual and Cross-Lingual Extraction  
&nbsp;&nbsp;&nbsp;&nbsp;7.3.3 Enterprise REST API & Microservice Deployment  

---

### REFERENCES
- Standard IEEE or Harvard referencing format citing foundational papers:
  - Vaswani et al. (2017) *Attention Is All You Need*
  - Rose et al. (2010) *Automatic Keyword Extraction from Individual Documents*
  - Mihalcea & Tarau (2004) *TextRank: Bringing Order into Texts*
  - Salton & Buckley (1988) *Term-weighting approaches in automatic text retrieval*
  - Devlin et al. (2019) *BERT: Pre-training of Deep Bidirectional Transformers*

---

### APPENDICES
- **Appendix A:** Complete Mathematical Formulations  
- **Appendix B:** Source Code Listings of Core Modules (`preprocessing.py`, `tfidf_extractor.py`, `rake_extractor.py`, `textrank_extractor.py`, `ranking.py`)  
- **Appendix C:** Test Execution Logs and Verification Screenshots  
- **Appendix D:** User Installation and Execution Manual  
