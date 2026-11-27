"""
KeyMind - TF-IDF Keyword Extraction Module
Supports both single-document extraction (sentence-level reference) and
corpus-based TF-IDF using the research paper corpus.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from modules.preprocessing import tokenize_sentences, get_stopwords
from modules.data_cleaning import clean_text


class TFIDFExtractor:
    """
    Extracts topical keywords and keyphrases using Term Frequency - Inverse Document Frequency.
    """

    def __init__(self, corpus: Optional[List[str]] = None, ngram_range: tuple = (1, 2)):
        self.ngram_range = ngram_range
        self.corpus = corpus
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.corpus_fitted = False
        
        if self.corpus and len(self.corpus) > 1:
            self._fit_corpus()

    def _fit_corpus(self):
        """Fits TfidfVectorizer against the reference corpus."""
        stopwords = list(get_stopwords(include_academic=True))
        max_df_val = 0.90 if len(self.corpus) >= 10 else 1.0
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            stop_words=stopwords,
            min_df=1,
            max_df=max_df_val,
            sublinear_tf=True,
            token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z0-9_\-]{2,}\b'
        )
        self.vectorizer.fit(self.corpus)
        self.corpus_fitted = True

    def extract(
        self,
        text: str,
        top_n: int = 10,
        use_corpus_if_available: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Extracts top-N keywords/phrases and their relevance scores.
        """
        if not text or not text.strip():
            return []

        cleaned = clean_text(text, preserve_case=False)
        stopwords = list(get_stopwords(include_academic=True))

        if use_corpus_if_available and self.corpus_fitted and self.vectorizer is not None:
            # Corpus-level IDF scoring
            try:
                tfidf_matrix = self.vectorizer.transform([cleaned])
                feature_names = self.vectorizer.get_feature_names_out()
                scores = tfidf_matrix.toarray()[0]
                
                # Sort indices descending
                top_indices = scores.argsort()[::-1]
                
                results = []
                rank = 1
                for idx in top_indices:
                    score = float(scores[idx])
                    if score <= 0.0:
                        break
                    term = feature_names[idx]
                    # Filter out short or pure numeric noise
                    if len(term) < 3 or term.isdigit():
                        continue
                    
                    term_type = 'keyphrase' if ' ' in term else 'keyword'
                    results.append({
                        'rank': rank,
                        'keyword': term,
                        'score': round(score, 4),
                        'raw_score': score,
                        'algorithm': 'TF-IDF',
                        'type': term_type,
                        'mode': 'Corpus-IDF'
                    })
                    rank += 1
                    if len(results) >= top_n:
                        break
                return results
            except Exception:
                # Fall back to single-document extraction
                pass

        # Single-document TF-IDF extraction
        sentences = tokenize_sentences(text)
        if len(sentences) < 2:
            # If text is a single sentence or short paragraph, split by punctuation
            import re
            parts = [p.strip() for p in re.split(r'[,;.\n]+', text) if len(p.strip()) > 15]
            sentences = parts if len(parts) >= 2 else [cleaned, cleaned]

        doc_vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            stop_words=stopwords,
            min_df=1,
            sublinear_tf=True,
            token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z0-9_\-]{2,}\b'
        )

        try:
            tfidf_mat = doc_vectorizer.fit_transform(sentences)
            feature_names = doc_vectorizer.get_feature_names_out()
            # Mean score across sentences in the document
            mean_scores = np.asarray(tfidf_mat.mean(axis=0)).ravel()
            
            top_indices = mean_scores.argsort()[::-1]
            results = []
            rank = 1
            for idx in top_indices:
                score = float(mean_scores[idx])
                if score <= 0.0:
                    break
                term = feature_names[idx]
                if len(term) < 3 or term.isdigit():
                    continue
                
                term_type = 'keyphrase' if ' ' in term else 'keyword'
                results.append({
                    'rank': rank,
                    'keyword': term,
                    'score': round(score, 4),
                    'raw_score': score,
                    'algorithm': 'TF-IDF',
                    'type': term_type,
                    'mode': 'Single-Doc'
                })
                rank += 1
                if len(results) >= top_n:
                    break
            return results
        except Exception as e:
            return []
