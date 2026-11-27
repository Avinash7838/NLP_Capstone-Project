"""
KeyMind - Document Ingestion & PDF Reader Module
Supports extracting text from PDF and TXT files, handling multi-page academic
papers, extracting document metadata, and gracefully catching corruption.
"""

import io
from typing import Dict, Any, Union


def extract_text_from_pdf(file_source: Union[str, bytes, io.BytesIO]) -> Dict[str, Any]:
    """
    Extracts text and page metadata from a PDF file path or byte stream.
    Uses pypdf with robust fallbacks and character cleanups.
    """
    result = {
        'success': False,
        'text': '',
        'page_count': 0,
        'metadata': {},
        'error': None
    }
    
    try:
        from pypdf import PdfReader
        
        if isinstance(file_source, (bytes, bytearray)):
            stream = io.BytesIO(file_source)
        elif isinstance(file_source, io.BytesIO):
            stream = file_source
        elif hasattr(file_source, 'read'):
            # Streamlit UploadedFile
            stream = io.BytesIO(file_source.read())
        else:
            # File path string
            stream = open(file_source, 'rb')
        
        reader = PdfReader(stream)
        
        # Check encryption
        if reader.is_encrypted:
            try:
                reader.decrypt('')
            except Exception:
                result['error'] = "The PDF document is password-protected or encrypted."
                return result
        
        page_texts = []
        num_pages = len(reader.pages)
        result['page_count'] = num_pages
        
        for idx, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text() or ''
                if page_text.strip():
                    page_texts.append(page_text)
            except Exception as page_err:
                # Log page extraction error but continue with remaining pages
                continue
        
        full_text = "\n\n".join(page_texts).strip()
        
        if not full_text:
            result['error'] = "No selectable text could be extracted from this PDF. It may contain scanned images."
            return result
        
        # Extract metadata if available
        meta = reader.metadata
        if meta:
            result['metadata'] = {
                'title': getattr(meta, 'title', None) or 'Unknown Title',
                'author': getattr(meta, 'author', None) or 'Unknown Author',
                'creator': getattr(meta, 'creator', None) or 'Unknown',
            }
        
        result['text'] = full_text
        result['success'] = True
        return result
        
    except ImportError:
        result['error'] = "PDF processing library (pypdf) is not installed."
        return result
    except Exception as e:
        result['error'] = f"Failed to read PDF document: {str(e)}"
        return result


def extract_text_from_txt(file_source: Union[str, bytes, io.BytesIO]) -> Dict[str, Any]:
    """
    Extracts text from a TXT file source with multi-encoding fallback (UTF-8, Latin-1, CP1252).
    """
    result = {
        'success': False,
        'text': '',
        'error': None
    }
    
    try:
        raw_bytes = b''
        if isinstance(file_source, (bytes, bytearray)):
            raw_bytes = bytes(file_source)
        elif hasattr(file_source, 'read'):
            raw_bytes = file_source.read()
            if isinstance(raw_bytes, str):
                result['text'] = raw_bytes.strip()
                result['success'] = True
                return result
        elif isinstance(file_source, str):
            with open(file_source, 'rb') as f:
                raw_bytes = f.read()
        
        # Try encodings in order of prevalence
        encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1']
        decoded_text = None
        
        for enc in encodings:
            try:
                decoded_text = raw_bytes.decode(enc)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if decoded_text is None:
            decoded_text = raw_bytes.decode('utf-8', errors='replace')
        
        result['text'] = decoded_text.strip()
        result['success'] = True
        return result
        
    except Exception as e:
        result['error'] = f"Failed to read TXT document: {str(e)}"
        return result
