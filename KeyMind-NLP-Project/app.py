"""
KeyMind - Intelligent Keyword & Keyphrase Extraction System
Modern Flask Application Backend
"""

import os
import time
import io
import json
from flask import Flask, render_template, request, jsonify, Response, send_file
import pandas as pd

from modules.data_cleaning import clean_text
from modules.preprocessing import get_document_statistics
from modules.pdf_reader import extract_text_from_pdf, extract_text_from_txt
from modules.tfidf_extractor import TFIDFExtractor
from modules.rake_extractor import RAKEExtractor
from modules.textrank_extractor import TextRankExtractor
from modules.ranking import (
    find_consensus_keywords,
    compute_combined_ensemble_ranking,
    normalize_algorithm_scores,
    build_comparison_dataframe
)
from modules.dataset_loader import load_research_dataset

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload size
app.config['TEMPLATES_AUTO_RELOAD'] = True

# Pre-load reference corpus for TF-IDF calibration
try:
    df_corpus, _ = load_research_dataset()
    GLOBAL_CORPUS = df_corpus['abstract'].tolist()
except Exception:
    GLOBAL_CORPUS = []

# Pre-configured seminal research papers
SAMPLE_PAPERS = {
    "transformer": {
        "title": "Transformer Models (Attention Is All You Need)",
        "text": (
            "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks "
            "in an encoder-decoder configuration. In this work, we propose the Transformer, a model architecture eschewing "
            "recurrence and relying entirely on an attention mechanism to draw global dependencies between input and output. "
            "The Transformer allows for significantly more parallelization and can reach a new state of the art in translation "
            "quality after being trained for as little as twelve hours on eight P100 GPUs. On the WMT 2014 English-to-German "
            "translation task, the transformer model establishes a new state-of-the-art BLEU score of 28.4. "
            "In addition to computational efficiency, multi-head self-attention enables the model to jointly attend to information "
            "from different representation subspaces at different sequence positions."
        )
    },
    "lora": {
        "title": "Low-Rank Adaptation (LoRA) for Large Language Models",
        "text": (
            "An important paradigm of natural language processing consists of large-scale pre-training on general domain data "
            "and adaptation to specific tasks or domains. As we pre-train larger models, full fine-tuning, which retrains all "
            "model parameters, becomes less feasible. We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained "
            "model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, "
            "greatly reducing the number of trainable parameters for downstream tasks. Compared to fine-tuning with Adam on "
            "GPT-3 175B, LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by "
            "3 times. LoRA performs on-par or better than fine-tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3."
        )
    },
    "resnet": {
        "title": "Deep Residual Learning for Image Recognition (ResNet)",
        "text": (
            "Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training "
            "of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as learning "
            "residual functions with reference to the layer inputs, instead of learning unreferenced functions. We provide comprehensive "
            "empirical evidence showing that these residual networks are easier to optimize, and can gain accuracy from considerably "
            "increased depth. On the ImageNet dataset, we evaluate residual nets with a depth of up to 152 layers—8 times deeper "
            "than VGG nets but still having lower complexity. An ensemble of these residual nets achieves a 3.57% top-5 error on the "
            "ImageNet test set, winning 1st place on the ILSVRC 2015 classification task."
        )
    }
}


@app.route('/')
def index():
    """Renders the single-page responsive dashboard."""
    return render_template('index.html')


@app.route('/api/sample/<sample_id>', methods=['GET'])
def get_sample(sample_id):
    """Returns sample paper content for 1-click loading."""
    sample = SAMPLE_PAPERS.get(sample_id)
    if not sample:
        return jsonify({'success': False, 'error': 'Sample not found'}), 404
    return jsonify({'success': True, 'title': sample['title'], 'text': sample['text']})


@app.route('/api/extract', methods=['POST'])
def extract_keywords():
    """
    Main extraction endpoint.
    Handles text, PDF, and TXT inputs, executes selected algorithms,
    and returns ranked keywords and cross-algorithm comparison.
    """
    start_time = time.time()
    
    text = ""
    doc_name = "Manual Input"
    doc_source = "Pasted Text"
    
    # Check if a file was uploaded
    if 'file' in request.files and request.files['file'].filename:
        file = request.files['file']
        filename = file.filename.lower()
        doc_name = file.filename
        
        if filename.endswith('.pdf'):
            doc_source = "PDF Document"
            pdf_res = extract_text_from_pdf(file.stream)
            if not pdf_res['success']:
                return jsonify({'success': False, 'error': pdf_res.get('error', 'Failed to read PDF')}), 400
            text = pdf_res['text']
        elif filename.endswith(('.txt', '.md', '.text')):
            doc_source = "TXT Document"
            txt_res = extract_text_from_txt(file.stream)
            if not txt_res['success']:
                return jsonify({'success': False, 'error': txt_res.get('error', 'Failed to read TXT file')}), 400
            text = txt_res['text']
        else:
            return jsonify({'success': False, 'error': 'Unsupported file format. Please upload PDF or TXT files.'}), 400
    else:
        # JSON or form text data
        if request.is_json:
            data = request.get_json()
            text = data.get('text', '')
            doc_name = data.get('doc_name', 'Manual Input')
            top_k = int(data.get('top_k', 10))
            algo_choice = data.get('algorithm', 'all').lower()
            use_corpus = bool(data.get('use_corpus', True))
        else:
            text = request.form.get('text', '')
            doc_name = request.form.get('doc_name', 'Manual Input')
            top_k = int(request.form.get('top_k', 10))
            algo_choice = request.form.get('algorithm', 'all').lower()
            use_corpus = request.form.get('use_corpus', 'true').lower() == 'true'

    if not text or len(text.strip()) < 15:
        return jsonify({'success': False, 'error': 'Please provide at least 15 characters of valid document text.'}), 400

    # Ensure parameters exist
    if not request.is_json and 'file' in request.files:
        top_k = int(request.form.get('top_k', 10))
        algo_choice = request.form.get('algorithm', 'all').lower()
        use_corpus = request.form.get('use_corpus', 'true').lower() == 'true'

    # Clean text & compute statistics
    cleaned_doc = clean_text(text, preserve_case=False)
    doc_stats = get_document_statistics(text)
    
    # Initialize extractors
    corpus = GLOBAL_CORPUS if use_corpus else None
    tfidf_extractor = TFIDFExtractor(corpus=corpus, ngram_range=(1, 2))
    rake_extractor = RAKEExtractor(max_phrase_length=4)
    textrank_extractor = TextRankExtractor(window_size=4)
    
    results = {
        'tfidf': [],
        'rake': [],
        'textrank': [],
        'combined': [],
        'consensus': {},
        'comparison_table': []
    }
    
    # Execute TF-IDF
    if algo_choice in ['all', 'tfidf']:
        raw_tfidf = tfidf_extractor.extract(cleaned_doc, top_n=top_k, use_corpus_if_available=use_corpus)
        results['tfidf'] = normalize_algorithm_scores(raw_tfidf)
        
    # Execute RAKE
    if algo_choice in ['all', 'rake']:
        raw_rake = rake_extractor.extract(cleaned_doc, top_n=top_k)
        results['rake'] = normalize_algorithm_scores(raw_rake)
        
    # Execute TextRank
    if algo_choice in ['all', 'textrank']:
        raw_tr, tr_stats = textrank_extractor.extract(cleaned_doc, top_n=top_k, return_graph_stats=True)
        results['textrank'] = normalize_algorithm_scores(raw_tr)
        results['textrank_graph_stats'] = tr_stats
        
    # Cross-Algorithm Consensus & Combined Ensemble
    if algo_choice == 'all' or (results['tfidf'] and results['rake'] and results['textrank']):
        results['consensus'] = find_consensus_keywords(results['tfidf'], results['rake'], results['textrank'])
        results['combined'] = compute_combined_ensemble_ranking(
            results['tfidf'], results['rake'], results['textrank'], top_n=top_k
        )
        
        # Build side-by-side comparison table
        comp_df = build_comparison_dataframe(results['tfidf'], results['rake'], results['textrank'], top_n=10)
        results['comparison_table'] = comp_df.to_dict(orient='records')

    elapsed = round(time.time() - start_time, 3)
    
    return jsonify({
        'success': True,
        'doc_name': doc_name,
        'doc_source': doc_source,
        'stats': doc_stats,
        'execution_time': elapsed,
        'selected_algo': algo_choice,
        'top_k': top_k,
        'results': results
    })


@app.route('/api/download/csv', methods=['POST'])
def download_csv():
    """Generates and streams a CSV of the extracted keywords."""
    data = request.get_json() or {}
    results = data.get('results', {})
    doc_name = data.get('doc_name', 'Document')
    
    rows = []
    
    for item in results.get('combined', []):
        rows.append({
            'Algorithm': 'Ensemble (Combined)',
            'Rank': item.get('rank', ''),
            'Keyword': item.get('keyword', ''),
            'Fused Score': item.get('fused_score', ''),
            'Normalized Score': item.get('fused_score', ''),
            'Votes': item.get('votes', ''),
            'Type': item.get('type', '')
        })
        
    for item in results.get('tfidf', []):
        rows.append({
            'Algorithm': 'TF-IDF',
            'Rank': item.get('rank', ''),
            'Keyword': item.get('keyword', ''),
            'Fused Score': '',
            'Normalized Score': item.get('norm_score', ''),
            'Votes': '',
            'Type': item.get('type', '')
        })
        
    for item in results.get('rake', []):
        rows.append({
            'Algorithm': 'RAKE',
            'Rank': item.get('rank', ''),
            'Keyword': item.get('keyword', ''),
            'Fused Score': '',
            'Normalized Score': item.get('norm_score', ''),
            'Votes': '',
            'Type': item.get('type', '')
        })
        
    for item in results.get('textrank', []):
        rows.append({
            'Algorithm': 'TextRank',
            'Rank': item.get('rank', ''),
            'Keyword': item.get('keyword', ''),
            'Fused Score': '',
            'Normalized Score': item.get('norm_score', ''),
            'Votes': '',
            'Type': item.get('type', '')
        })
        
    df = pd.DataFrame(rows)
    csv_str = df.to_csv(index=False)
    
    safe_name = "".join([c for c in doc_name if c.isalnum() or c in (' ', '_', '-')]).rstrip()
    return Response(
        csv_str,
        mimetype="text/csv",
        headers={"Content-disposition": f"attachment; filename=KeyMind_{safe_name}.csv"}
    )


@app.route('/api/download/txt', methods=['POST'])
def download_txt():
    """Generates and streams an academic text report."""
    data = request.get_json() or {}
    results = data.get('results', {})
    doc_name = data.get('doc_name', 'Document')
    stats = data.get('stats', {})
    
    lines = []
    lines.append("=" * 65)
    lines.append("  KEYMIND - INTELLIGENT KEYWORD EXTRACTION REPORT")
    lines.append("=" * 65)
    lines.append(f"Document Name : {doc_name}")
    if stats:
        lines.append(f"Total Words   : {stats.get('word_count', 0)}")
        lines.append(f"Sentences     : {stats.get('sentence_count', 0)}")
        lines.append(f"Unique Terms  : {stats.get('unique_words', 0)}")
        lines.append(f"Avg Sent Len  : {stats.get('avg_sentence_length', 0)}")
    lines.append("-" * 65)
    lines.append("")
    
    if results.get('combined'):
        lines.append("--- ENSEMBLE CONSENSUS KEYWORDS (COMBINED RANKING) ---")
        for item in results['combined']:
            lines.append(f"  #{item.get('rank', 0):02d}  {item.get('keyword', ''):<35} [Score: {item.get('fused_score', 0.0):.4f}] (Votes: {item.get('votes', 1)}/3)")
        lines.append("")
        
    if results.get('tfidf'):
        lines.append("--- TF-IDF EXTRACTED KEYWORDS ---")
        for item in results['tfidf']:
            lines.append(f"  #{item.get('rank', 0):02d}  {item.get('keyword', ''):<35} [Score: {item.get('score', 0.0):.4f}]")
        lines.append("")
        
    if results.get('rake'):
        lines.append("--- RAKE EXTRACTED KEYPHRASES ---")
        for item in results['rake']:
            lines.append(f"  #{item.get('rank', 0):02d}  {item.get('keyword', ''):<35} [Score: {item.get('score', 0.0):.4f}]")
        lines.append("")
        
    if results.get('textrank'):
        lines.append("--- TEXTRANK GRAPH-BASED KEYWORDS ---")
        for item in results['textrank']:
            lines.append(f"  #{item.get('rank', 0):02d}  {item.get('keyword', ''):<35} [Score: {item.get('score', 0.0):.4f}]")
        lines.append("")
        
    lines.append("=" * 65)
    lines.append("Generated by KeyMind Intelligent Keyword & Keyphrase Extraction System")
    lines.append("=" * 65)
    
    report_str = "\n".join(lines)
    safe_name = "".join([c for c in doc_name if c.isalnum() or c in (' ', '_', '-')]).rstrip()
    return Response(
        report_str,
        mimetype="text/plain",
        headers={"Content-disposition": f"attachment; filename=KeyMind_Report_{safe_name}.txt"}
    )


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"🚀 KeyMind Flask Server running on http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
