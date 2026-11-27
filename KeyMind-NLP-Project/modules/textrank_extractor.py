"""
KeyMind - TextRank Keyword & Keyphrase Extraction Module
Implements Mihalcea & Tarau (2004) graph-based ranking algorithm:
1. Lexical node filtering (nouns and adjectives)
2. Co-occurrence graph construction with sliding window
3. NetworkX PageRank centrality calculation
4. Multi-word phrase reconstruction from adjacent ranked keywords
"""

import string
import re
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional
import networkx as nx

from modules.preprocessing import (
    tokenize_sentences,
    get_stopwords,
    lemmatize_word
)
from modules.data_cleaning import clean_text


class TextRankExtractor:
    """
    Graph-based TextRank keyword and keyphrase extractor using NetworkX PageRank.
    """

    def __init__(
        self,
        window_size: int = 4,
        damping_factor: float = 0.85,
        max_iter: int = 100,
        min_word_length: int = 3
    ):
        self.window_size = window_size
        self.damping_factor = damping_factor
        self.max_iter = max_iter
        self.min_word_length = min_word_length

    def _extract_tokens_by_sentence(self, text: str, stopwords: set) -> List[List[str]]:
        """
        Tokenizes text into sentences and filters tokens to eligible content words.
        """
        sentences = tokenize_sentences(text)
        tokenized_sentences = []

        for sent in sentences:
            words = re.findall(r'\b[A-Za-z][A-Za-z0-9_\-]*[A-Za-z0-9]\b|\b[A-Za-z]\b', sent)
            filtered = []
            for w in words:
                w_lower = w.lower().strip(string.punctuation)
                if len(w_lower) >= self.min_word_length and not w_lower.isdigit():
                    if w_lower not in stopwords:
                        lemma = lemmatize_word(w_lower)
                        if lemma not in stopwords and len(lemma) >= self.min_word_length:
                            filtered.append(lemma)
            if filtered:
                tokenized_sentences.append(filtered)

        return tokenized_sentences

    def _build_cooccurrence_graph(
        self,
        tokenized_sentences: List[List[str]]
    ) -> Tuple[nx.Graph, Dict[Tuple[str, str], int]]:
        """
        Constructs an undirected weighted co-occurrence graph within a sliding window.
        """
        graph = nx.Graph()
        cooccurrences = defaultdict(int)

        for sent_tokens in tokenized_sentences:
            num_tokens = len(sent_tokens)
            for i in range(num_tokens):
                w1 = sent_tokens[i]
                graph.add_node(w1)
                
                # Sliding context window
                window_end = min(i + self.window_size, num_tokens)
                for j in range(i + 1, window_end):
                    w2 = sent_tokens[j]
                    if w1 != w2:
                        edge = tuple(sorted([w1, w2]))
                        cooccurrences[edge] += 1

        for (u, v), weight in cooccurrences.items():
            graph.add_edge(u, v, weight=weight)

        return graph, cooccurrences

    def _reconstruct_keyphrases(
        self,
        text: str,
        word_scores: Dict[str, float],
        top_words: set,
        stopwords: set
    ) -> List[Tuple[str, float]]:
        """
        Extracts multi-word phrases by finding sequences of adjacent top-ranked words in original text.
        """
        sentences = tokenize_sentences(text)
        phrases = defaultdict(float)

        for sent in sentences:
            tokens = re.findall(r'\b[A-Za-z0-9_\-]+\b', sent.lower())
            curr_phrase = []
            
            for token in tokens:
                lemma = lemmatize_word(token)
                if lemma in top_words and token not in stopwords:
                    curr_phrase.append(lemma)
                else:
                    if len(curr_phrase) >= 2:
                        phrase_str = " ".join(curr_phrase)
                        # Average/sum score of component words
                        score = sum(word_scores.get(w, 0.0) for w in curr_phrase)
                        if score > phrases[phrase_str]:
                            phrases[phrase_str] = score
                    curr_phrase = []
                    
            if len(curr_phrase) >= 2:
                phrase_str = " ".join(curr_phrase)
                score = sum(word_scores.get(w, 0.0) for w in curr_phrase)
                if score > phrases[phrase_str]:
                    phrases[phrase_str] = score

        return sorted(phrases.items(), key=lambda x: x[1], reverse=True)

    def extract(
        self,
        text: str,
        top_n: int = 10,
        return_graph_stats: bool = False
    ) -> Any:
        """
        Extracts top-N keywords and keyphrases using graph-based TextRank.
        """
        if not text or not text.strip():
            return ([], {}) if return_graph_stats else []

        cleaned = clean_text(text, preserve_case=False)
        stopwords = get_stopwords(include_academic=True)

        tokenized_sentences = self._extract_tokens_by_sentence(cleaned, stopwords)
        if not tokenized_sentences:
            return ([], {}) if return_graph_stats else []

        graph, cooccurrences = self._build_cooccurrence_graph(tokenized_sentences)
        
        if graph.number_of_nodes() == 0:
            return ([], {}) if return_graph_stats else []

        # Run PageRank centrality
        try:
            pagerank_scores = nx.pagerank(
                graph,
                alpha=self.damping_factor,
                max_iter=self.max_iter,
                weight='weight'
            )
        except Exception:
            # Fallback to degree centrality if PageRank fails to converge
            deg = nx.degree_centrality(graph)
            pagerank_scores = deg

        # Sort individual words
        sorted_words = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)
        top_word_set = {w for w, _ in sorted_words[: max(top_n * 2, 20)]}

        # Multi-word keyphrase reconstruction
        candidate_phrases = self._reconstruct_keyphrases(
            cleaned,
            pagerank_scores,
            top_word_set,
            stopwords
        )

        # Merge keyphrases and single keywords
        all_candidates = []
        seen = set()

        # Add top phrases
        for phrase, score in candidate_phrases[:top_n]:
            if phrase not in seen:
                seen.add(phrase)
                all_candidates.append({
                    'keyword': phrase,
                    'score': score,
                    'raw_score': score,
                    'type': 'keyphrase'
                })

        # Add single keywords
        for word, score in sorted_words:
            if word not in seen:
                seen.add(word)
                all_candidates.append({
                    'keyword': word,
                    'score': score,
                    'raw_score': score,
                    'type': 'keyword'
                })

        # Sort combined results by score
        all_candidates.sort(key=lambda x: x['score'], reverse=True)

        results = []
        for idx, item in enumerate(all_candidates[:top_n]):
            results.append({
                'rank': idx + 1,
                'keyword': item['keyword'],
                'score': round(float(item['score']), 4),
                'raw_score': float(item['score']),
                'algorithm': 'TextRank',
                'type': item['type']
            })

        graph_stats = {
            'nodes': graph.number_of_nodes(),
            'edges': graph.number_of_edges(),
            'density': round(nx.density(graph), 4) if graph.number_of_nodes() > 1 else 0.0,
            'top_central_nodes': [w for w, _ in sorted_words[:5]]
        }

        if return_graph_stats:
            return results, graph_stats
        return results
