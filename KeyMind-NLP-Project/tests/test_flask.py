"""
KeyMind - Automated Flask API Test Script
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app


def test_flask_app():
    print("Testing KeyMind Flask application...")
    client = app.test_client()

    # Test 1: GET /
    print("\n[Test 1] GET / (Home Page)...")
    res = client.get('/')
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    assert b"KeyMind" in res.data
    assert b"Intelligent NLP System" in res.data
    print("  ✓ Home page rendered successfully!")

    # Test 2: GET /api/sample/transformer
    print("\n[Test 2] GET /api/sample/transformer...")
    res = client.get('/api/sample/transformer')
    assert res.status_code == 200
    data = res.get_json()
    assert data['success'] is True
    assert "Transformer" in data['title']
    print(f"  ✓ Sample retrieved: '{data['title']}'")

    # Test 3: POST /api/extract (JSON payload)
    print("\n[Test 3] POST /api/extract (JSON with Attention abstract)...")
    payload = {
        'text': (
            'The dominant sequence transduction models are based on complex recurrent or convolutional neural networks '
            'in an encoder-decoder configuration. In this work, we propose the Transformer, a model architecture eschewing '
            'recurrence and relying entirely on an attention mechanism to draw global dependencies between input and output.'
        ),
        'doc_name': 'Transformer Paper Test',
        'top_k': 5,
        'algorithm': 'all',
        'use_corpus': True
    }
    res = client.post('/api/extract', json=payload)
    assert res.status_code == 200, f"Extraction failed with code {res.status_code}: {res.data}"
    ext_data = res.get_json()
    assert ext_data['success'] is True
    assert 'results' in ext_data
    assert len(ext_data['results']['tfidf']) > 0
    assert len(ext_data['results']['rake']) > 0
    assert len(ext_data['results']['textrank']) > 0
    assert len(ext_data['results']['combined']) > 0
    print(f"  ✓ Extraction succeeded in {ext_data['execution_time']}s!")
    print(f"    - Ensemble Top: {ext_data['results']['combined'][0]['keyword']} (Score: {ext_data['results']['combined'][0]['fused_score']})")
    print(f"    - TF-IDF Top: {ext_data['results']['tfidf'][0]['keyword']}")
    print(f"    - RAKE Top: {ext_data['results']['rake'][0]['keyword']}")
    print(f"    - TextRank Top: {ext_data['results']['textrank'][0]['keyword']}")

    # Test 4: POST /api/download/csv
    print("\n[Test 4] POST /api/download/csv...")
    res_csv = client.post('/api/download/csv', json=ext_data)
    assert res_csv.status_code == 200
    assert "text/csv" in res_csv.content_type
    assert b"Algorithm,Rank,Keyword" in res_csv.data
    print("  ✓ CSV generation and download header validated!")

    # Test 5: POST /api/download/txt
    print("\n[Test 5] POST /api/download/txt...")
    res_txt = client.post('/api/download/txt', json=ext_data)
    assert res_txt.status_code == 200
    assert "text/plain" in res_txt.content_type
    assert b"KEYMIND - INTELLIGENT KEYWORD EXTRACTION REPORT" in res_txt.data
    print("  ✓ TXT report generation validated!")

    print("\n" + "=" * 50)
    print("  ALL FLASK BACKEND & API TESTS PASSED 100%!")
    print("=" * 50)
    return True


if __name__ == '__main__':
    test_flask_app()
