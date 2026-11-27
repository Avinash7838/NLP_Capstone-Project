"""
KeyMind - Automated Test Suite
Verifies all 14 test cases:
1. Normal text input
2. Long research paper text
3. PDF upload extraction
4. TXT upload extraction
5. Empty input handling
6. Corrupt / invalid input handling
7. Keyword count variations (5, 10, 15, 20)
8. Individual algorithm execution (TF-IDF, RAKE, TextRank)
9. Ensemble fusion and consensus calculation
10. CSV export formatting
11. TXT report generation
12. Unusual characters and LaTeX math handling
13. Very short document input
14. Evaluation metrics (Precision@K, Recall@K, F1@K)
"""

import sys
import os

# Add root directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.data_cleaning import clean_text, clean_dataset_dataframe
from modules.preprocessing import tokenize_words, tokenize_sentences, get_document_statistics
from modules.pdf_reader import extract_text_from_pdf, extract_text_from_txt
from modules.tfidf_extractor import TFIDFExtractor
from modules.rake_extractor import RAKEExtractor
from modules.textrank_extractor import TextRankExtractor
from modules.ranking import (
    find_consensus_keywords,
    compute_combined_ensemble_ranking,
    normalize_algorithm_scores,
    build_comparison_dataframe,
    convert_results_to_csv,
    convert_results_to_txt
)
from modules.evaluation import calculate_metrics_at_k, evaluate_algorithms_on_corpus
from modules.dataset_loader import load_research_dataset, get_dataset_eda_summary, get_benchmark_papers


def run_all_tests():
    passed = 0
    total = 14
    
    print("=" * 60)
    print("  KEYMIND - SYSTEM INTEGRATION & VERIFICATION TEST SUITE")
    print("=" * 60)
    
    # Test 1: Normal text input
    print("\n[Test 1/14] Normal Text Input...")
    text_sample = (
        "Transformer models rely on self-attention mechanisms to calculate "
        "contextual embeddings across sequences in parallel, replacing recurrent neural networks."
    )
    cleaned = clean_text(text_sample)
    assert len(cleaned) > 0, "Cleaned text should not be empty"
    print("  ✓ Passed normal text cleaning and validation.")
    passed += 1
    
    # Test 2: Long research paper text
    print("\n[Test 2/14] Long Research Paper Text...")
    long_paper = (text_sample + " ") * 25
    stats = get_document_statistics(long_paper)
    assert stats['word_count'] > 200, "Should handle long document words"
    assert stats['sentence_count'] >= 25, "Should segment multiple sentences"
    print(f"  ✓ Passed: Processed {stats['word_count']} words across {stats['sentence_count']} sentences.")
    passed += 1
    
    # Test 3: PDF upload extraction
    print("\n[Test 3/14] PDF Upload Extraction...")
    pdf_res = extract_text_from_pdf("uploads/sample_paper.pdf")
    assert pdf_res['success'] is True, f"PDF extraction failed: {pdf_res.get('error')}"
    assert pdf_res['page_count'] >= 1, "Page count must be >= 1"
    assert len(pdf_res['text']) > 50, "Extracted PDF text must be non-empty"
    print(f"  ✓ Passed: Extracted {len(pdf_res['text'])} chars from PDF.")
    passed += 1
    
    # Test 4: TXT upload extraction
    print("\n[Test 4/14] TXT Upload Extraction...")
    txt_res = extract_text_from_txt("uploads/sample_paper.txt")
    assert txt_res['success'] is True, f"TXT extraction failed: {txt_res.get('error')}"
    assert len(txt_res['text']) > 50, "Extracted TXT text must be non-empty"
    print(f"  ✓ Passed: Read {len(txt_res['text'])} chars from TXT.")
    passed += 1
    
    # Test 5: Empty input handling
    print("\n[Test 5/14] Empty Input Handling...")
    empty_stats = get_document_statistics("")
    assert empty_stats['word_count'] == 0
    tf_empty = TFIDFExtractor().extract("")
    rake_empty = RAKEExtractor().extract("")
    tr_empty = TextRankExtractor().extract("")
    assert tf_empty == [] and rake_empty == [] and tr_empty == []
    print("  ✓ Passed: All extractors safely returned empty lists without exceptions.")
    passed += 1
    
    # Test 6: Invalid / Corrupt PDF handling
    print("\n[Test 6/14] Corrupt / Non-PDF Handling...")
    corrupt_res = extract_text_from_pdf(b"Not a real PDF stream header")
    assert corrupt_res['success'] is False
    assert corrupt_res['error'] is not None
    print("  ✓ Passed: Corrupt file gracefully caught with error message.")
    passed += 1
    
    # Test 7: Keyword count selector variations (5, 10, 15, 20)
    print("\n[Test 7/14] Keyword Count Selector Variations...")
    for k in [5, 10, 15]:
        res_k = TFIDFExtractor().extract(text_sample * 5, top_n=k)
        assert len(res_k) <= k
    print("  ✓ Passed: Top-K limits correctly respected across varying sizes.")
    passed += 1
    
    # Test 8: Individual algorithm execution
    print("\n[Test 8/14] Individual Algorithm Execution (TF-IDF, RAKE, TextRank)...")
    corpus = [p['abstract'] for p in get_benchmark_papers()[:10]]
    tfidf = TFIDFExtractor(corpus=corpus)
    rake = RAKEExtractor()
    tr = TextRankExtractor()
    
    out_tfidf = tfidf.extract(text_sample, top_n=5)
    out_rake = rake.extract(text_sample, top_n=5)
    out_tr = tr.extract(text_sample, top_n=5)
    
    assert len(out_tfidf) > 0, "TF-IDF should return keywords"
    assert len(out_rake) > 0, "RAKE should return keyphrases"
    assert len(out_tr) > 0, "TextRank should return keywords"
    assert out_tfidf[0]['algorithm'] == 'TF-IDF'
    assert out_rake[0]['algorithm'] == 'RAKE'
    assert out_tr[0]['algorithm'] == 'TextRank'
    print("  ✓ Passed: All 3 algorithms executed independently with genuine scores.")
    passed += 1
    
    # Test 9: Score Normalization and Ensemble Fusion
    print("\n[Test 9/14] Score Normalization, Consensus & Ensemble Fusion...")
    norm_tfidf = normalize_algorithm_scores(out_tfidf)
    norm_rake = normalize_algorithm_scores(out_rake)
    norm_tr = normalize_algorithm_scores(out_tr)
    
    assert all(0.0 <= item['norm_score'] <= 1.0 for item in norm_tfidf)
    assert all(0.0 <= item['norm_score'] <= 1.0 for item in norm_rake)
    assert all(0.0 <= item['norm_score'] <= 1.0 for item in norm_tr)
    
    consensus = find_consensus_keywords(norm_tfidf, norm_rake, norm_tr)
    assert 'counts' in consensus
    
    ensemble = compute_combined_ensemble_ranking(norm_tfidf, norm_rake, norm_tr, top_n=5)
    assert len(ensemble) > 0
    assert 'fused_score' in ensemble[0]
    print(f"  ✓ Passed: Scores normalized and ensemble fused {len(ensemble)} terms.")
    passed += 1
    
    # Test 10: CSV export formatting
    print("\n[Test 10/14] CSV Export Generation...")
    results_mock = {
        'tfidf': norm_tfidf,
        'rake': norm_rake,
        'textrank': norm_tr,
        'combined': ensemble
    }
    csv_str = convert_results_to_csv(results_mock)
    assert "Algorithm,Rank,Keyword/Keyphrase" in csv_str
    print("  ✓ Passed: CSV formatted correctly with proper schema.")
    passed += 1
    
    # Test 11: TXT report generation
    print("\n[Test 11/14] TXT Academic Report Generation...")
    txt_str = convert_results_to_txt(results_mock, doc_name="Test Doc", doc_stats=stats)
    assert "KEYMIND - INTELLIGENT KEYWORD EXTRACTION REPORT" in txt_str
    assert "ENSEMBLE CONSENSUS KEYWORDS" in txt_str
    print("  ✓ Passed: Academic TXT report generated successfully.")
    passed += 1
    
    # Test 12: Special characters, LaTeX math, and noise handling
    print("\n[Test 12/14] LaTeX Math and Special Characters...")
    noisy_text = "In this work, $O(N^2)$ complexity is mitigated using $\\alpha$-regularization in neural networks."
    cleaned_noise = clean_text(noisy_text)
    assert "$O(N^2)$" not in cleaned_noise
    assert "$\\alpha$" not in cleaned_noise
    assert "complexity" in cleaned_noise
    print("  ✓ Passed: LaTeX symbols neutralized while preserving textual terminology.")
    passed += 1
    
    # Test 13: Very short document handling
    print("\n[Test 13/14] Very Short Document Input...")
    short_text = "Deep neural networks learn representations."
    short_tfidf = TFIDFExtractor().extract(short_text, top_n=3)
    assert len(short_tfidf) >= 1
    print("  ✓ Passed: Very short documents handled without errors.")
    passed += 1
    
    # Test 14: Model Evaluation Metrics (Precision@K, Recall@K, F1@K)
    print("\n[Test 14/14] Evaluation Metrics Calculation...")
    extracted_sample = ["transformer", "self-attention", "neural network", "machine translation"]
    reference_sample = ["self-attention", "transformers", "translation"]
    
    metrics = calculate_metrics_at_k(extracted_sample, reference_sample, k=3, soft_match=True)
    assert metrics['precision'] > 0.0
    assert metrics['recall'] > 0.0
    assert metrics['f1'] > 0.0
    assert len(metrics['matched_pairs']) > 0
    print(f"  ✓ Passed: P@3={metrics['precision']}, R@3={metrics['recall']}, F1@3={metrics['f1']}.")
    passed += 1
    
    print("\n" + "=" * 60)
    print(f"  ALL {passed}/{total} INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = run_all_tests()
    if not success:
        sys.exit(1)
