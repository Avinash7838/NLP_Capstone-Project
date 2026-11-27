"""
KeyMind - Text Preprocessing Module
Implements sentence and word tokenization, academic stopword removal,
lemmatization, POS-aware candidate phrase segmentation, and lexical statistics.
"""

import re
import os
import string
from typing import List, Dict, Any, Set, Tuple

# Pre-compiled regex patterns for resilient fallbacks
REGEX_SENTENCES = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s+')
REGEX_WORDS = re.compile(r'\b[A-Za-z][A-Za-z0-9_\-\']*[A-Za-z0-9]\b|\b[A-Za-z]\b')

# Re-export clean_text for convenience
from modules.data_cleaning import clean_text

# Set local workspace nltk_data path
LOCAL_NLTK_DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "nltk_data")

# Comprehensive fallback stopword list
FALLBACK_STOPWORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'aren',
    'aren\'t', 'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but',
    'by', 'can', 'cannot', 'could', 'couldn', 'couldn\'t', 'd', 'did', 'didn', 'didn\'t', 'do', 'does',
    'doesn', 'doesn\'t', 'doing', 'don', 'don\'t', 'down', 'during', 'each', 'few', 'for', 'from',
    'further', 'had', 'hadn', 'hadn\'t', 'has', 'hasn', 'hasn\'t', 'have', 'haven', 'haven\'t', 'having',
    'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'i', 'if', 'in', 'into', 'is',
    'isn', 'isn\'t', 'it', 'it\'s', 'its', 'itself', 'just', 'll', 'm', 'ma', 'me', 'mightn', 'mightn\'t',
    'more', 'most', 'mustn', 'mustn\'t', 'my', 'myself', 'needn', 'needn\'t', 'no', 'nor', 'not', 'now',
    'o', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over', 'own',
    're', 's', 'same', 'shan', 'shan\'t', 'she', 'she\'s', 'should', 'should\'ve', 'shouldn', 'shouldn\'t',
    'so', 'some', 'such', 't', 'than', 'that', 'that\'ll', 'the', 'their', 'theirs', 'them', 'themselves',
    'then', 'there', 'these', 'they', 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 've',
    'very', 'was', 'wasn', 'wasn\'t', 'we', 'were', 'weren', 'weren\'t', 'what', 'when', 'where', 'which',
    'while', 'who', 'whom', 'why', 'will', 'with', 'won', 'won\'t', 'wouldn', 'wouldn\'t', 'y', 'you',
    'you\'d', 'you\'ll', 'you\'re', 'you\'ve', 'your', 'yours', 'yourself', 'yourselves'
}

# Academic and scientific meta-words that don't represent topical keywords
ACADEMIC_STOPWORDS = {
    'abstract', 'paper', 'article', 'propose', 'proposed', 'proposes', 'proposing', 'author', 'authors',
    'et', 'al', 'study', 'studies', 'approach', 'approaches', 'method', 'methods', 'methodology',
    'result', 'results', 'experimental', 'experiment', 'experiments', 'evaluation', 'evaluate', 'evaluates',
    'using', 'based', 'show', 'shows', 'shown', 'demonstrate', 'demonstrates', 'demonstrated',
    'present', 'presents', 'presented', 'introduce', 'introduces', 'introduced', 'discuss', 'discusses',
    'conclusion', 'conclusions', 'section', 'table', 'figure', 'fig', 'reference', 'references',
    'performance', 'achieve', 'achieves', 'achieved', 'conduct', 'conducted', 'compare', 'compared',
    'state', 'art', 'state-of-the-art', 'recent', 'recently', 'various', 'several', 'significant',
    'significantly', 'novel', 'effective', 'efficient', 'efficiently', 'overall', 'respectively'
}

_NLTK_INITIALIZED = False
_STOPWORDS_SET = None
_LEMMATIZER = None


def ensure_nltk_resources():
    """Dynamically ensures NLTK resources are loaded with resilient fallbacks."""
    global _NLTK_INITIALIZED, _STOPWORDS_SET, _LEMMATIZER
    if _NLTK_INITIALIZED:
        return
    
    try:
        import nltk
        if os.path.exists(LOCAL_NLTK_DATA) and LOCAL_NLTK_DATA not in nltk.data.path:
            nltk.data.path.insert(0, LOCAL_NLTK_DATA)
            
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        
        try:
            _STOPWORDS_SET = set(stopwords.words('english')) | ACADEMIC_STOPWORDS
        except Exception:
            _STOPWORDS_SET = set(FALLBACK_STOPWORDS) | ACADEMIC_STOPWORDS
        
        try:
            _LEMMATIZER = WordNetLemmatizer()
            _LEMMATIZER.lemmatize("networks")
        except Exception:
            _LEMMATIZER = None
            
        _NLTK_INITIALIZED = True
    except ImportError:
        _STOPWORDS_SET = set(FALLBACK_STOPWORDS) | ACADEMIC_STOPWORDS
        _LEMMATIZER = None
        _NLTK_INITIALIZED = True


def get_stopwords(include_academic: bool = True) -> Set[str]:
    """Returns the effective stopword set."""
    ensure_nltk_resources()
    if include_academic:
        return _STOPWORDS_SET or (set(FALLBACK_STOPWORDS) | ACADEMIC_STOPWORDS)
    else:
        return (_STOPWORDS_SET - ACADEMIC_STOPWORDS) if _STOPWORDS_SET else set(FALLBACK_STOPWORDS)


def tokenize_sentences(text: str) -> List[str]:
    """Splits text into sentences using NLTK sent_tokenize with regex fallback."""
    if not text or not text.strip():
        return []
    
    ensure_nltk_resources()
    try:
        from nltk.tokenize import sent_tokenize
        sentences = sent_tokenize(text)
        return [s.strip() for s in sentences if s.strip()]
    except Exception:
        sentences = REGEX_SENTENCES.split(text)
        return [s.strip() for s in sentences if s.strip()]


def lemmatize_word(word: str, pos: str = 'n') -> str:
    """Lemmatizes a single word using WordNetLemmatizer or fallback rules."""
    ensure_nltk_resources()
    if _LEMMATIZER is not None:
        try:
            return _LEMMATIZER.lemmatize(word.lower(), pos=pos)
        except Exception:
            pass
    
    # Safe rule-based fallback for simple English plurals
    w = word.lower()
    if w.endswith('ies') and len(w) > 4:
        return w[:-3] + 'y'
    if w.endswith('es') and len(w) > 3 and (w.endswith('sses') or w.endswith('shes') or w.endswith('ches') or w.endswith('xes')):
        return w[:-2]
    if w.endswith('s') and not w.endswith('ss') and len(w) > 3:
        return w[:-1]
    return w


def tokenize_words(
    text: str,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    min_length: int = 2
) -> List[str]:
    """
    Tokenizes text into cleaned, normalized words.
    Filters out noise, numbers-only tokens, and optionally stopwords.
    """
    if not text or not text.strip():
        return []
    
    ensure_nltk_resources()
    stopwords_set = get_stopwords(include_academic=True) if remove_stopwords else set()
    
    # Extract candidate word tokens
    raw_tokens = REGEX_WORDS.findall(text)
    cleaned_tokens = []
    
    for token in raw_tokens:
        token_clean = token.lower().strip(string.punctuation)
        if len(token_clean) < min_length:
            continue
        # Skip pure numbers
        if token_clean.isdigit():
            continue
        # Skip if stopword
        if remove_stopwords and token_clean in stopwords_set:
            continue
        
        # Lemmatize if requested
        if lemmatize:
            token_clean = lemmatize_word(token_clean)
        
        if len(token_clean) >= min_length and token_clean not in stopwords_set:
            cleaned_tokens.append(token_clean)
            
    return cleaned_tokens


def extract_candidate_phrases(text: str, max_phrase_len: int = 4) -> List[str]:
    """
    Extracts candidate multi-word keyphrases by splitting on stopwords and punctuation.
    Follows classic RAKE and TextRank candidate extraction principles.
    """
    if not text or not text.strip():
        return []
    
    ensure_nltk_resources()
    stopwords_set = get_stopwords(include_academic=True)
    
    # Break into sentences first
    sentences = tokenize_sentences(text)
    candidate_phrases = []
    
    for sentence in sentences:
        # Replace non-alphanumeric (except hyphens) with delimiter
        words_in_sent = re.findall(r'[a-zA-Z0-9_\-]+|[^\w\s]', sentence)
        
        current_phrase = []
        for token in words_in_sent:
            t_lower = token.lower().strip()
            
            # Check if token is delimiter / punctuation / stopword
            is_stop = (t_lower in stopwords_set) or (t_lower in string.punctuation) or (t_lower.isdigit())
            
            if not is_stop and len(t_lower) > 1 and re.match(r'^[a-zA-Z]', t_lower):
                current_phrase.append(t_lower)
            else:
                if current_phrase:
                    if 1 <= len(current_phrase) <= max_phrase_len:
                        phrase_str = " ".join(current_phrase)
                        candidate_phrases.append(phrase_str)
                    current_phrase = []
        
        if current_phrase and 1 <= len(current_phrase) <= max_phrase_len:
            candidate_phrases.append(" ".join(current_phrase))
            
    return candidate_phrases


def get_document_statistics(text: str) -> Dict[str, Any]:
    """
    Computes linguistic metrics for the given document:
    - Total character count
    - Total word count (all words including stopwords)
    - Sentence count
    - Unique word count (vocabulary size)
    - Average sentence length (in words)
    - Lexical diversity (Type-Token Ratio)
    """
    if not text or not text.strip():
        return {
            'character_count': 0,
            'word_count': 0,
            'sentence_count': 0,
            'unique_words': 0,
            'avg_sentence_length': 0.0,
            'lexical_diversity': 0.0
        }
    
    sentences = tokenize_sentences(text)
    all_words = re.findall(r'\b[A-Za-z0-9_\-]+\b', text)
    clean_words = [w.lower() for w in all_words if len(w) > 1 and not w.isdigit()]
    
    char_count = len(text)
    word_count = len(all_words)
    sent_count = max(len(sentences), 1 if word_count > 0 else 0)
    unique_words = len(set(clean_words))
    
    avg_sent_len = round(word_count / sent_count, 1) if sent_count > 0 else 0.0
    ttr = round(unique_words / len(clean_words), 3) if clean_words else 0.0
    
    return {
        'character_count': char_count,
        'word_count': word_count,
        'sentence_count': sent_count,
        'unique_words': unique_words,
        'avg_sentence_length': avg_sent_len,
        'lexical_diversity': ttr
    }
