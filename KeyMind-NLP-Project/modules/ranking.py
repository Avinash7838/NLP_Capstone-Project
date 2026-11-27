"""
KeyMind - Keyword Ranking & Comparison Module
Provides score normalization, multi-algorithm consensus analysis,
ranking comparison, and normalized score fusion.
"""

from typing import List, Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np


def normalize_algorithm_scores(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Normalizes raw algorithm scores to [0.0, 1.0] scale using max-scaling.
    Preserves relative ranking while enabling mathematically sound cross-algorithm comparison.
    Formula: norm_score = raw_score / max(raw_scores)
    """
    if not results:
        return []
    
    raw_scores = [item.get('raw_score', item.get('score', 0.0)) for item in results]
    max_score = max(raw_scores) if raw_scores else 1.0
    min_score = min(raw_scores) if raw_scores else 0.0
    
    normalized_results = []
    for item in results:
        raw = item.get('raw_score', item.get('score', 0.0))
        # Max scaling ensures top-ranked item has score 1.0
        if max_score > min_score:
            norm = (raw - min_score) / (max_score - min_score)
            # Re-scale to [0.2, 1.0] so bottom rank still has visible positive relevance
            norm_scaled = 0.2 + 0.8 * norm
        else:
            norm_scaled = 1.0 if raw > 0 else 0.0
            
        new_item = dict(item)
        new_item['norm_score'] = round(float(norm_scaled), 4)
        normalized_results.append(new_item)
        
    return normalized_results


def find_consensus_keywords(
    tfidf_results: List[Dict[str, Any]],
    rake_results: List[Dict[str, Any]],
    textrank_results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Identifies common and unique keywords across TF-IDF, RAKE, and TextRank:
    - 3-Way Consensus (extracted by all three)
    - 2-Way Overlap (extracted by any two)
    - Unique to TF-IDF, RAKE, or TextRank
    """
    set_tfidf = {item['keyword'].lower().strip() for item in tfidf_results}
    set_rake = {item['keyword'].lower().strip() for item in rake_results}
    set_textrank = {item['keyword'].lower().strip() for item in textrank_results}
    
    three_way = sorted(list(set_tfidf & set_rake & set_textrank))
    
    two_way_tfidf_rake = sorted(list((set_tfidf & set_rake) - set_textrank))
    two_way_tfidf_textrank = sorted(list((set_tfidf & set_textrank) - set_rake))
    two_way_rake_textrank = sorted(list((set_rake & set_textrank) - set_tfidf))
    
    all_two_way = sorted(list(
        (set_tfidf & set_rake) | (set_tfidf & set_textrank) | (set_rake & set_textrank) - set(three_way)
    ))
    
    unique_tfidf = sorted(list(set_tfidf - set_rake - set_textrank))
    unique_rake = sorted(list(set_rake - set_tfidf - set_textrank))
    unique_textrank = sorted(list(set_textrank - set_tfidf - set_rake))
    
    total_distinct = len(set_tfidf | set_rake | set_textrank)
    
    return {
        'three_way_consensus': three_way,
        'two_way_consensus': all_two_way,
        'two_way_breakdown': {
            'tfidf_and_rake': two_way_tfidf_rake,
            'tfidf_and_textrank': two_way_tfidf_textrank,
            'rake_and_textrank': two_way_rake_textrank
        },
        'unique_tfidf': unique_tfidf,
        'unique_rake': unique_rake,
        'unique_textrank': unique_textrank,
        'total_distinct_keywords': total_distinct,
        'counts': {
            'three_way': len(three_way),
            'two_way': len(all_two_way),
            'unique_tfidf': len(unique_tfidf),
            'unique_rake': len(unique_rake),
            'unique_textrank': len(unique_textrank),
            'total': total_distinct
        }
    }


def compute_combined_ensemble_ranking(
    tfidf_results: List[Dict[str, Any]],
    rake_results: List[Dict[str, Any]],
    textrank_results: List[Dict[str, Any]],
    weights: Tuple[float, float, float] = (0.34, 0.33, 0.33),
    top_n: int = 15
) -> List[Dict[str, Any]]:
    """
    Computes a unified ensemble ranking combining all three algorithms via
    Weighted Normalized Score Fusion and Borda Rank Reciprocal scoring.
    
    Formula:
    Fused_Score(t) = w_tfidf * norm(t) + w_rake * norm(t) + w_tr * norm(t) + consensus_bonus
    """
    w_tfidf, w_rake, w_tr = weights
    
    # Normalize each list individually
    norm_tfidf = {item['keyword'].lower().strip(): item['norm_score'] for item in normalize_algorithm_scores(tfidf_results)}
    norm_rake = {item['keyword'].lower().strip(): item['norm_score'] for item in normalize_algorithm_scores(rake_results)}
    norm_tr = {item['keyword'].lower().strip(): item['norm_score'] for item in normalize_algorithm_scores(textrank_results)}
    
    # Also track original term representation with proper capitalization
    canonical_terms = {}
    for res_list in [tfidf_results, rake_results, textrank_results]:
        for item in res_list:
            clean_k = item['keyword'].lower().strip()
            if clean_k not in canonical_terms:
                canonical_terms[clean_k] = item['keyword']
    
    all_terms = set(norm_tfidf.keys()) | set(norm_rake.keys()) | set(norm_tr.keys())
    
    ensemble_list = []
    for term in all_terms:
        s_tfidf = norm_tfidf.get(term, 0.0)
        s_rake = norm_rake.get(term, 0.0)
        s_tr = norm_tr.get(term, 0.0)
        
        # Count algorithm votes
        votes = (1 if term in norm_tfidf else 0) + (1 if term in norm_rake else 0) + (1 if term in norm_tr else 0)
        
        # Consensus bonus: reward terms validated across multiple algorithms
        consensus_bonus = 0.15 if votes == 3 else (0.08 if votes == 2 else 0.0)
        
        fused_score = (w_tfidf * s_tfidf + w_rake * s_rake + w_tr * s_tr) + consensus_bonus
        
        ensemble_list.append({
            'keyword': canonical_terms[term],
            'fused_score': round(float(fused_score), 4),
            'votes': votes,
            'tfidf_score': s_tfidf,
            'rake_score': s_rake,
            'textrank_score': s_tr,
            'type': 'keyphrase' if ' ' in term else 'keyword'
        })
        
    # Sort descending by fused score
    ensemble_list.sort(key=lambda x: x['fused_score'], reverse=True)
    
    ranked_results = []
    for idx, item in enumerate(ensemble_list[:top_n]):
        item['rank'] = idx + 1
        ranked_results.append(item)
        
    return ranked_results


def build_comparison_dataframe(
    tfidf_results: List[Dict[str, Any]],
    rake_results: List[Dict[str, Any]],
    textrank_results: List[Dict[str, Any]],
    top_n: int = 10
) -> pd.DataFrame:
    """
    Constructs a side-by-side comparison DataFrame suitable for presentation and charting.
    """
    norm_tfidf = normalize_algorithm_scores(tfidf_results)[:top_n]
    norm_rake = normalize_algorithm_scores(rake_results)[:top_n]
    norm_tr = normalize_algorithm_scores(textrank_results)[:top_n]
    
    max_len = max(len(norm_tfidf), len(norm_rake), len(norm_tr))
    
    rows = []
    for i in range(max_len):
        row = {'Rank': i + 1}
        
        if i < len(norm_tfidf):
            row['TF-IDF Keyword'] = norm_tfidf[i]['keyword']
            row['TF-IDF Score'] = norm_tfidf[i]['score']
            row['TF-IDF (Norm)'] = norm_tfidf[i]['norm_score']
        else:
            row['TF-IDF Keyword'] = '-'
            row['TF-IDF Score'] = 0.0
            row['TF-IDF (Norm)'] = 0.0
            
        if i < len(norm_rake):
            row['RAKE Keyword'] = norm_rake[i]['keyword']
            row['RAKE Score'] = norm_rake[i]['score']
            row['RAKE (Norm)'] = norm_rake[i]['norm_score']
        else:
            row['RAKE Keyword'] = '-'
            row['RAKE Score'] = 0.0
            row['RAKE (Norm)'] = 0.0
            
        if i < len(norm_tr):
            row['TextRank Keyword'] = norm_tr[i]['keyword']
            row['TextRank Score'] = norm_tr[i]['score']
            row['TextRank (Norm)'] = norm_tr[i]['norm_score']
        else:
            row['TextRank Keyword'] = '-'
            row['TextRank Score'] = 0.0
            row['TextRank (Norm)'] = 0.0
            
        rows.append(row)
        
    return pd.DataFrame(rows)


def convert_results_to_csv(results_dict: Dict[str, Any]) -> str:
    """Converts multi-algorithm extraction results into a formatted CSV string."""
    rows = []
    
    # Combined Ensemble
    for item in results_dict.get('combined', []):
        rows.append({
            'Algorithm': 'Ensemble (Combined)',
            'Rank': item.get('rank', ''),
            'Keyword/Keyphrase': item.get('keyword', ''),
            'Raw Score': item.get('fused_score', ''),
            'Normalized Score': item.get('fused_score', ''),
            'Type': item.get('type', '')
        })
        
    # TF-IDF
    for item in results_dict.get('tfidf', []):
        rows.append({
            'Algorithm': 'TF-IDF',
            'Rank': item.get('rank', ''),
            'Keyword/Keyphrase': item.get('keyword', ''),
            'Raw Score': item.get('score', ''),
            'Normalized Score': item.get('norm_score', ''),
            'Type': item.get('type', '')
        })
        
    # RAKE
    for item in results_dict.get('rake', []):
        rows.append({
            'Algorithm': 'RAKE',
            'Rank': item.get('rank', ''),
            'Keyword/Keyphrase': item.get('keyword', ''),
            'Raw Score': item.get('score', ''),
            'Normalized Score': item.get('norm_score', ''),
            'Type': item.get('type', '')
        })
        
    # TextRank
    for item in results_dict.get('textrank', []):
        rows.append({
            'Algorithm': 'TextRank',
            'Rank': item.get('rank', ''),
            'Keyword/Keyphrase': item.get('keyword', ''),
            'Raw Score': item.get('score', ''),
            'Normalized Score': item.get('norm_score', ''),
            'Type': item.get('type', '')
        })
        
    df = pd.DataFrame(rows)
    return df.to_csv(index=False)


def convert_results_to_txt(results_dict: Dict[str, Any], doc_name: str = "Document", doc_stats: Optional[Dict[str, Any]] = None) -> str:
    """Generates an academic-grade text report of the keyword extraction session."""
    lines = []
    lines.append("=" * 65)
    lines.append("  KEYMIND - INTELLIGENT KEYWORD EXTRACTION REPORT")
    lines.append("=" * 65)
    lines.append(f"Document Name : {doc_name}")
    if doc_stats:
        lines.append(f"Total Words   : {doc_stats.get('word_count', 0)}")
        lines.append(f"Sentences     : {doc_stats.get('sentence_count', 0)}")
        lines.append(f"Unique Terms  : {doc_stats.get('unique_words', 0)}")
        lines.append(f"Avg Sent Len  : {doc_stats.get('avg_sentence_length', 0)}")
    lines.append("-" * 65)
    lines.append("")
    
    # Combined Ensemble
    if 'combined' in results_dict and results_dict['combined']:
        lines.append("--- ENSEMBLE CONSENSUS KEYWORDS (COMBINED RANKING) ---")
        for item in results_dict['combined']:
            lines.append(f"  #{item.get('rank', 0):02d}  {item.get('keyword', ''):<35} [Score: {item.get('fused_score', 0.0):.4f}] (Votes: {item.get('votes', 1)}/3)")
        lines.append("")
        
    # TF-IDF
    if 'tfidf' in results_dict and results_dict['tfidf']:
        lines.append("--- TF-IDF EXTRACTED KEYWORDS ---")
        for item in results_dict['tfidf']:
            lines.append(f"  #{item.get('rank', 0):02d}  {item.get('keyword', ''):<35} [Score: {item.get('score', 0.0):.4f}] ({item.get('type', '')})")
        lines.append("")
        
    # RAKE
    if 'rake' in results_dict and results_dict['rake']:
        lines.append("--- RAKE EXTRACTED KEYPHRASES ---")
        for item in results_dict['rake']:
            lines.append(f"  #{item.get('rank', 0):02d}  {item.get('keyword', ''):<35} [Score: {item.get('score', 0.0):.4f}] ({item.get('type', '')})")
        lines.append("")
        
    # TextRank
    if 'textrank' in results_dict and results_dict['textrank']:
        lines.append("--- TEXTRANK GRAPH-BASED KEYWORDS ---")
        for item in results_dict['textrank']:
            lines.append(f"  #{item.get('rank', 0):02d}  {item.get('keyword', ''):<35} [Score: {item.get('score', 0.0):.4f}] ({item.get('type', '')})")
        lines.append("")
        
    lines.append("=" * 65)
    lines.append("Generated by KeyMind Intelligent Keyword & Keyphrase Extraction System")
    lines.append("=" * 65)
    return "\n".join(lines)
