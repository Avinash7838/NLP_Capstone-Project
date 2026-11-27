"""
KeyMind - Model Evaluation Module
Calculates formal IR metrics (Precision@K, Recall@K, F1@K) against
human-annotated author reference keywords from seminal research papers.
Includes exact matching and token-level soft/partial overlap matching.
"""

from typing import List, Dict, Any, Set, Tuple
import pandas as pd
import numpy as np


def normalize_term(term: str) -> str:
    """Normalizes term for evaluation comparison (lowercase, stripped, singularized)."""
    if not term:
        return ""
    import re
    t = term.lower().strip()
    t = re.sub(r'[\-_/]+', ' ', t)
    t = re.sub(r'\s{2,}', ' ', t).strip()
    return t


def match_keyword(extracted_term: str, reference_term: str, soft_match: bool = True) -> bool:
    """
    Checks whether an extracted candidate matches a ground-truth reference keyword.
    - Exact match: identical after normalization
    - Soft match: token overlap (Jaccard >= 0.5) or substring containment
      e.g. 'attention mechanism' matches 'self-attention', 'transformer model' matches 'transformers'
    """
    ext_norm = normalize_term(extracted_term)
    ref_norm = normalize_term(reference_term)
    
    if ext_norm == ref_norm:
        return True
    
    if not soft_match:
        return False
        
    # Substring containment
    if len(ref_norm) >= 4 and (ref_norm in ext_norm or ext_norm in ref_norm):
        return True
        
    # Token Jaccard similarity
    ext_tokens = set(ext_norm.split())
    ref_tokens = set(ref_norm.split())
    
    if ext_tokens and ref_tokens:
        overlap = len(ext_tokens & ref_tokens)
        union = len(ext_tokens | ref_tokens)
        if overlap / union >= 0.5:
            return True
            
    return False


def calculate_metrics_at_k(
    extracted_keywords: List[str],
    reference_keywords: List[str],
    k: int = 10,
    soft_match: bool = True
) -> Dict[str, Any]:
    """
    Computes Precision@K, Recall@K, and F1@K for a single document.
    """
    top_k = extracted_keywords[:k]
    if not top_k or not reference_keywords:
        return {
            'k': k,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'matched_count': 0,
            'matched_pairs': [],
            'extracted_count': len(top_k),
            'reference_count': len(reference_keywords)
        }
        
    matched_pairs = []
    matched_refs = set()
    
    for ext in top_k:
        for ref in reference_keywords:
            if ref not in matched_refs and match_keyword(ext, ref, soft_match=soft_match):
                matched_pairs.append({'extracted': ext, 'reference': ref})
                matched_refs.add(ref)
                break
                
    tp = len(matched_pairs)
    precision = tp / float(len(top_k)) if top_k else 0.0
    recall = tp / float(len(reference_keywords)) if reference_keywords else 0.0
    
    if precision + recall > 0:
        f1 = 2.0 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0
        
    return {
        'k': k,
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'matched_count': tp,
        'matched_pairs': matched_pairs,
        'extracted_count': len(top_k),
        'reference_count': len(reference_keywords)
    }


def evaluate_algorithms_on_corpus(
    benchmark_docs: List[Dict[str, Any]],
    k_values: List[int] = [5, 10, 15],
    soft_match: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs comprehensive benchmark evaluation across all three algorithms on a set of
    ground-truth labelled documents.
    Returns:
    1. Summary metrics DataFrame grouped by Algorithm and K
    2. Detailed document-level metrics dictionary
    """
    from modules.tfidf_extractor import TFIDFExtractor
    from modules.rake_extractor import RAKEExtractor
    from modules.textrank_extractor import TextRankExtractor
    
    corpus_texts = [doc['abstract'] for doc in benchmark_docs]
    tfidf = TFIDFExtractor(corpus=corpus_texts)
    rake = RAKEExtractor()
    textrank = TextRankExtractor()
    
    results_records = []
    doc_details = {}
    
    for doc in benchmark_docs:
        doc_id = doc.get('id', doc.get('title', 'Unknown'))
        text = doc['abstract']
        refs = doc.get('reference_keywords', [])
        
        # Extract keywords
        max_k = max(k_values)
        tfidf_ext = [item['keyword'] for item in tfidf.extract(text, top_n=max_k)]
        rake_ext = [item['keyword'] for item in rake.extract(text, top_n=max_k)]
        tr_ext = [item['keyword'] for item in textrank.extract(text, top_n=max_k)]
        
        doc_details[doc_id] = {
            'title': doc.get('title', ''),
            'reference_keywords': refs,
            'extractions': {
                'TF-IDF': tfidf_ext,
                'RAKE': rake_ext,
                'TextRank': tr_ext
            },
            'metrics': {}
        }
        
        for k in k_values:
            for algo_name, ext_list in [('TF-IDF', tfidf_ext), ('RAKE', rake_ext), ('TextRank', tr_ext)]:
                m = calculate_metrics_at_k(ext_list, refs, k=k, soft_match=soft_match)
                results_records.append({
                    'Document_ID': doc_id,
                    'Algorithm': algo_name,
                    'K': k,
                    'Precision@K': m['precision'],
                    'Recall@K': m['recall'],
                    'F1@K': m['f1'],
                    'Matches': m['matched_count'],
                    'Total_Refs': len(refs)
                })
                
    df_results = pd.DataFrame(results_records)
    
    # Calculate aggregate summary across documents
    summary_df = df_results.groupby(['Algorithm', 'K'])[['Precision@K', 'Recall@K', 'F1@K']].mean().reset_index()
    summary_df['Precision@K'] = summary_df['Precision@K'].round(4)
    summary_df['Recall@K'] = summary_df['Recall@K'].round(4)
    summary_df['F1@K'] = summary_df['F1@K'].round(4)
    
    return summary_df, doc_details
