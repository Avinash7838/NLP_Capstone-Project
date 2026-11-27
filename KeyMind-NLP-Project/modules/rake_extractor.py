"""
KeyMind - RAKE (Rapid Automatic Keyword Extraction) Module
Faithfully implements the Rose et al. (2010) graph-of-words scoring algorithm:
1. Candidate phrase generation using stopwords and delimiters
2. Word co-occurrence matrix construction
3. Word degree and frequency calculation: score(w) = deg(w) / freq(w)
4. Keyphrase score computation by summing constituent word scores
"""

import string
from collections import defaultdict
from typing import List, Dict, Any, Tuple

from modules.preprocessing import (
    tokenize_sentences,
    get_stopwords
)
from modules.data_cleaning import clean_text


class RAKEExtractor:
    """
    Rapid Automatic Keyword Extraction implementation with robust phrase scoring.
    """

    def __init__(self, max_phrase_length: int = 4, min_char_length: int = 3):
        self.max_phrase_length = max_phrase_length
        self.min_char_length = min_char_length

    def _generate_candidate_phrases(self, text: str, stopwords: set) -> List[List[str]]:
        """
        Segments text into candidate word sequences bounded by stopwords or punctuation.
        """
        sentences = tokenize_sentences(text)
        phrase_list = []

        for sentence in sentences:
            # Clean and extract tokens
            words = []
            # Tokenize into alphanumeric tokens with hyphens
            import re
            tokens = re.findall(r'[a-zA-Z0-9_\-]+|[^\w\s]', sentence)

            current_phrase = []
            for tok in tokens:
                t_lower = tok.lower().strip()
                is_delimiter = (
                    t_lower in stopwords or
                    t_lower in string.punctuation or
                    len(t_lower) == 0 or
                    t_lower.isdigit()
                )

                if not is_delimiter and len(t_lower) >= 2 and re.match(r'^[a-zA-Z]', t_lower):
                    current_phrase.append(t_lower)
                else:
                    if current_phrase:
                        if 1 <= len(current_phrase) <= self.max_phrase_length:
                            phrase_list.append(current_phrase)
                        current_phrase = []

            if current_phrase and 1 <= len(current_phrase) <= self.max_phrase_length:
                phrase_list.append(current_phrase)

        return phrase_list

    def _calculate_word_scores(self, phrase_list: List[List[str]]) -> Dict[str, float]:
        """
        Builds word frequency and word degree tables from candidate phrases.
        Score = degree(w) / frequency(w).
        """
        word_frequency = defaultdict(int)
        word_degree = defaultdict(int)

        for phrase in phrase_list:
            phrase_length = len(phrase)
            degree = phrase_length - 1
            for word in phrase:
                word_frequency[word] += 1
                word_degree[word] += degree

        for word in word_frequency:
            word_degree[word] += word_frequency[word]

        word_scores = {}
        for word in word_frequency:
            freq = word_frequency[word]
            deg = word_degree[word]
            word_scores[word] = deg / float(freq) if freq > 0 else 0.0

        return word_scores

    def _calculate_phrase_scores(
        self,
        phrase_list: List[List[str]],
        word_scores: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Scores each candidate phrase by summing the scores of its constituent words.
        """
        phrase_scores = defaultdict(float)
        for phrase in phrase_list:
            phrase_str = " ".join(phrase)
            score = sum(word_scores.get(w, 0.0) for w in phrase)
            # Take the maximum score if a phrase appears multiple times
            if score > phrase_scores[phrase_str]:
                phrase_scores[phrase_str] = score
        return phrase_scores

    def extract(self, text: str, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Extracts top-N keywords and keyphrases using RAKE.
        """
        if not text or not text.strip():
            return []

        cleaned = clean_text(text, preserve_case=False)
        stopwords = get_stopwords(include_academic=True)

        candidate_phrases = self._generate_candidate_phrases(cleaned, stopwords)
        if not candidate_phrases:
            return []

        word_scores = self._calculate_word_scores(candidate_phrases)
        phrase_scores = self._calculate_phrase_scores(candidate_phrases, word_scores)

        # Sort candidate phrases by score descending
        sorted_phrases = sorted(phrase_scores.items(), key=lambda item: item[1], reverse=True)

        results = []
        seen = set()
        rank = 1

        for phrase, score in sorted_phrases:
            if phrase in seen:
                continue
            if len(phrase) < self.min_char_length:
                continue

            seen.add(phrase)
            term_type = 'keyphrase' if ' ' in phrase else 'keyword'
            results.append({
                'rank': rank,
                'keyword': phrase,
                'score': round(float(score), 4),
                'raw_score': float(score),
                'algorithm': 'RAKE',
                'type': term_type,
                'word_count': len(phrase.split())
            })
            rank += 1
            if len(results) >= top_n:
                break

        return results
