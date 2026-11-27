"""
KeyMind - Data Cleaning Module
Handles data validation, missing value elimination, duplicate detection,
special character removal, LaTeX symbol neutralization, and text normalization.
"""

import re
import html
import unicodedata
from typing import Optional, List, Tuple
import pandas as pd


def normalize_whitespace(text: str) -> str:
    """Replaces multiple whitespace characters, tabs, and newlines with a single space."""
    if not text or not isinstance(text, str):
        return ""
    # Replace carriage returns and newlines with space
    text = re.sub(r'[\r\n\t]+', ' ', text)
    # Collapse multiple spaces into one
    return re.sub(r'\s{2,}', ' ', text).strip()


def strip_latex_and_urls(text: str) -> str:
    """
    Neutralizes inline LaTeX math equations (e.g. $O(N^2)$, $\alpha$),
    HTML entities, and URLs commonly found in scientific papers.
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Unescape HTML entities (&amp; -> &, &lt; -> <, etc.)
    text = html.unescape(text)
    
    # Remove HTML tags if present (<p>, <br>, etc.)
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Remove URLs (http://, https://, ftp://, www.)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove arXiv ID patterns (e.g. arXiv:2104.12345v1 or abs/2104.12345)
    text = re.sub(r'arXiv:\s*[\d\.]+(?:v\d+)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'doi:\s*10\.\d{4,9}/[-._;()/:A-Za-z0-9]+', '', text, flags=re.IGNORECASE)
    
    # Remove inline LaTeX math like $E=mc^2$ or $$ ... $$
    text = re.sub(r'\$\$.*?\$\$', ' ', text)
    text = re.sub(r'\$.*?\$', ' ', text)
    
    # Remove backslash LaTeX commands like \mathcal{O}, \textbf{...}
    text = re.sub(r'\\[a-zA-Z]+(?:\{.*?\})?', ' ', text)
    
    return text


def clean_text(raw_text: str, preserve_case: bool = False) -> str:
    """
    Primary text cleaning pipeline for user input documents.
    Preserves original technical structure while removing noise and encoding anomalies.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ""
    
    # Strip LaTeX, URLs, and HTML noise
    cleaned = strip_latex_and_urls(raw_text)
    
    # Normalize unicode (decompose accents, ligature cleanup)
    cleaned = unicodedata.normalize('NFKD', cleaned)
    
    # Replace non-standard dashes/quotes with standard ASCII equivalents
    cleaned = re.sub(r'[\u2010\u2011\u2012\u2013\u2014\u2015]', '-', cleaned)
    cleaned = re.sub(r'[\u2018\u2019\u201B]', "'", cleaned)
    cleaned = re.sub(r'[\u201C\u201D\u201F]', '"', cleaned)
    cleaned = re.sub(r'[\u2026]', '...', cleaned)
    
    # Remove control characters and non-printable characters
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch)[0] != 'C' or ch in '\n\t ')
    
    # Normalize whitespaces
    cleaned = normalize_whitespace(cleaned)
    
    if not preserve_case:
        return cleaned
    return cleaned


def clean_dataset_dataframe(
    df: pd.DataFrame,
    text_columns: Optional[List[str]] = None,
    id_column: Optional[str] = None
) -> Tuple[pd.DataFrame, dict]:
    """
    Cleans a research paper dataset:
    - Removes empty / all-null rows
    - Deduplicates based on text / id columns
    - Strips whitespace & noise from text columns
    - Returns cleaned DataFrame and audit summary dictionary
    """
    audit = {
        'initial_rows': len(df),
        'missing_values_handled': 0,
        'duplicates_removed': 0,
        'empty_rows_dropped': 0,
        'final_rows': 0
    }
    
    if df is None or df.empty:
        audit['final_rows'] = 0
        return pd.DataFrame(), audit
    
    df_clean = df.copy()
    
    # Identify default text columns if not provided
    if text_columns is None:
        text_columns = [col for col in ['abstract', 'title', 'summary', 'text'] if col in df_clean.columns]
    
    # Count missing values
    audit['missing_values_handled'] = int(df_clean.isnull().sum().sum())
    
    # Drop rows where all critical text columns are null
    if text_columns:
        df_clean = df_clean.dropna(subset=text_columns, how='all')
    else:
        df_clean = df_clean.dropna(how='all')
    
    # Clean string contents in text columns
    for col in text_columns:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).apply(lambda x: clean_text(x, preserve_case=True))
            # Treat empty strings as NA
            df_clean = df_clean[df_clean[col].str.strip().str.len() > 15]
    
    # Deduplication
    initial_after_na = len(df_clean)
    if id_column and id_column in df_clean.columns:
        df_clean = df_clean.drop_duplicates(subset=[id_column], keep='first')
    elif text_columns:
        df_clean = df_clean.drop_duplicates(subset=text_columns, keep='first')
    else:
        df_clean = df_clean.drop_duplicates(keep='first')
    
    audit['duplicates_removed'] = initial_after_na - len(df_clean)
    audit['empty_rows_dropped'] = audit['initial_rows'] - len(df_clean) - audit['duplicates_removed']
    audit['final_rows'] = len(df_clean)
    
    df_clean.reset_index(drop=True, inplace=True)
    return df_clean, audit
