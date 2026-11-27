/**
 * KeyMind - Client-side Application Controller
 * Handles asynchronous extraction, responsive tabs, sample loading,
 * results rendering, and 1-click downloads.
 */

let currentInputMode = 'text';
let activeResultsData = null;

// ============================================================
// INPUT TABS & SAMPLE LOADER
// ============================================================
function switchInputTab(mode) {
    currentInputMode = mode;
    document.querySelectorAll('.km-tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelectorAll('.km-tab-pane').forEach(pane => pane.classList.remove('active'));

    event.currentTarget.classList.add('active');
    document.getElementById(`pane-${mode}`).classList.add('active');
}

function handleFileSelected(input, type) {
    const file = input.files[0];
    const displayId = type === 'pdf' ? 'pdfFileName' : 'txtFileName';
    if (file) {
        document.getElementById(displayId).innerHTML = `✓ Selected: <strong>${file.name}</strong> (${(file.size / 1024).toFixed(1)} KB)`;
    }
}

function handleCountChange() {
    const select = document.getElementById('keywordCount');
    const customContainer = document.getElementById('customCountContainer');
    if (select.value === 'custom') {
        customContainer.style.display = 'block';
    } else {
        customContainer.style.display = 'none';
    }
}

async function loadSample(sampleId) {
    try {
        const response = await fetch(`/api/sample/${sampleId}`);
        const data = await response.json();
        if (data.success) {
            // Switch to text pane
            document.querySelectorAll('.km-tab-btn')[0].click();
            document.getElementById('inputText').value = data.text;
            document.getElementById('inputText').dataset.docName = data.title;
            // Scroll to textarea
            document.getElementById('extractorSection').scrollIntoView({ behavior: 'smooth' });
        }
    } catch (e) {
        showError('Could not load sample: ' + e);
    }
}

function clearAll() {
    document.getElementById('inputText').value = '';
    delete document.getElementById('inputText').dataset.docName;
    document.getElementById('pdfInput').value = '';
    document.getElementById('txtInput').value = '';
    document.getElementById('pdfFileName').innerHTML = '';
    document.getElementById('txtFileName').innerHTML = '';
    document.getElementById('resultsSection').style.display = 'none';
    document.getElementById('errorBanner').style.display = 'none';
    activeResultsData = null;
}

function showError(msg) {
    const banner = document.getElementById('errorBanner');
    banner.innerText = msg;
    banner.style.display = 'block';
}

function hideError() {
    document.getElementById('errorBanner').style.display = 'none';
}

// ============================================================
// MAIN EXTRACTION WORKFLOW (AJAX)
// ============================================================
async function runExtraction() {
    hideError();

    // Determine top_k
    const countSelect = document.getElementById('keywordCount').value;
    const topK = countSelect === 'custom' 
        ? parseInt(document.getElementById('customCountSlider').value) 
        : parseInt(countSelect);

    const algo = document.getElementById('algorithmChoice').value;
    const useCorpus = document.getElementById('useCorpusCheck').checked;

    const formData = new FormData();
    formData.append('algorithm', algo);
    formData.append('top_k', topK);
    formData.append('use_corpus', useCorpus);

    let docName = 'Manual Input';

    if (currentInputMode === 'text') {
        const textVal = document.getElementById('inputText').value.trim();
        if (!textVal || textVal.length < 15) {
            showError('⚠️ Please enter at least 15 characters of document text.');
            return;
        }
        formData.append('text', textVal);
        docName = document.getElementById('inputText').dataset.docName || 'Manual Text Input';
        formData.append('doc_name', docName);
    } else if (currentInputMode === 'pdf') {
        const pdfFile = document.getElementById('pdfInput').files[0];
        if (!pdfFile) {
            showError('⚠️ Please select a PDF file first.');
            return;
        }
        formData.append('file', pdfFile);
        docName = pdfFile.name;
    } else if (currentInputMode === 'txt') {
        const txtFile = document.getElementById('txtInput').files[0];
        if (!txtFile) {
            showError('⚠️ Please select a TXT file first.');
            return;
        }
        formData.append('file', txtFile);
        docName = txtFile.name;
    }

    // Show loading
    document.getElementById('loadingIndicator').style.display = 'flex';
    document.getElementById('extractBtn').disabled = true;

    try {
        const response = await fetch('/api/extract', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!data.success) {
            showError(data.error || 'Failed to extract keywords.');
            return;
        }

        activeResultsData = data;
        renderResults(data);

        // Smooth scroll to results
        document.getElementById('resultsSection').style.display = 'block';
        document.getElementById('resultsSection').scrollIntoView({ behavior: 'smooth' });

    } catch (err) {
        showError('Network or server error during extraction: ' + err.message);
    } finally {
        document.getElementById('loadingIndicator').style.display = 'none';
        document.getElementById('extractBtn').disabled = false;
    }
}

// ============================================================
// RESULTS RENDERING
// ============================================================
function renderResults(data) {
    const res = data.results || {};
    const stats = data.stats || {};

    // Header info
    const algoName = data.selected_algo === 'all' 
        ? 'All 3 Algorithms (TF-IDF, RAKE, TextRank)' 
        : (data.selected_algo === 'tfidf' ? 'TF-IDF' : (data.selected_algo === 'rake' ? 'RAKE' : 'TextRank'));

    document.getElementById('resDocName').innerText = `📄 ${data.doc_name}`;
    document.getElementById('resDocMeta').innerHTML = `
        Source: <strong style="color:#F1F5F9;">${data.doc_source}</strong> &bull; 
        Algorithm: <strong style="color:#00F5D4;">${algoName}</strong> &bull; 
        Extracted: <strong style="color:#F1F5F9;">Top-${data.top_k}</strong> &bull; 
        Latency: <strong style="color:#F1F5F9;">${data.execution_time}s</strong>
    `;

    // Metrics grid
    document.getElementById('resMetricsGrid').innerHTML = `
        <div class="km-metric-box">
            <div class="km-metric-value">${(stats.word_count || 0).toLocaleString()}</div>
            <div class="km-metric-label">Total Words</div>
        </div>
        <div class="km-metric-box">
            <div class="km-metric-value">${(stats.sentence_count || 0).toLocaleString()}</div>
            <div class="km-metric-label">Sentences</div>
        </div>
        <div class="km-metric-box">
            <div class="km-metric-value">${(stats.unique_words || 0).toLocaleString()}</div>
            <div class="km-metric-label">Unique Terms</div>
        </div>
        <div class="km-metric-box">
            <div class="km-metric-value">${stats.avg_sentence_length || 0}</div>
            <div class="km-metric-label">Avg Words / Sent</div>
        </div>
    `;

    // Render keyword lists
    renderKeywordRows('ensembleKeywordsList', res.combined || [], true);
    renderKeywordRows('tfidfKeywordsList', res.tfidf || [], false);
    renderKeywordRows('rakeKeywordsList', res.rake || [], false);
    renderKeywordRows('textrankKeywordsList', res.textrank || [], false);

    // Render comparison
    renderComparison(res);

    // Switch to first tab (ensemble if available, else first populated)
    if (res.combined && res.combined.length > 0) {
        switchResultTab('ensemble');
    } else if (res.tfidf && res.tfidf.length > 0) {
        switchResultTab('tfidf');
    } else if (res.rake && res.rake.length > 0) {
        switchResultTab('rake');
    } else {
        switchResultTab('textrank');
    }
}

function renderKeywordRows(containerId, list, isEnsemble) {
    const container = document.getElementById(containerId);
    if (!list || list.length === 0) {
        container.innerHTML = `<div style="color:#94A3B8; font-style:italic; padding:0.6rem 0;">No results generated for this algorithm.</div>`;
        return;
    }

    const maxScore = Math.max(...list.map(i => i.norm_score || i.score || i.fused_score || 1.0));

    let html = '';
    list.forEach(item => {
        const score = item.fused_score !== undefined ? item.fused_score : item.score;
        const norm = item.norm_score !== undefined ? item.norm_score : (score / (maxScore || 1));
        const pct = Math.min(Math.max(norm * 100, 15), 100);

        let voteTag = '';
        if (isEnsemble && item.votes) {
            const badgeColor = item.votes === 3 ? '#F59E0B' : (item.votes === 2 ? '#00F5D4' : '#3A86FF');
            voteTag = `<span class="km-kw-tag" style="color:${badgeColor}; border:1px solid ${badgeColor}40;">${item.votes}/3 Votes</span>`;
        } else if (item.type) {
            voteTag = `<span class="km-kw-tag">${item.type}</span>`;
        }

        html += `
            <div class="km-kw-row">
                <span class="km-kw-rank">#${String(item.rank).padStart(2, '0')}</span>
                <span class="km-kw-name">${item.keyword}</span>
                <div class="km-kw-bar-wrap">
                    <div class="km-kw-bar" style="width: ${pct}%;"></div>
                </div>
                <span class="km-kw-score">${Number(score).toFixed(4)}</span>
                ${voteTag}
            </div>
        `;
    });

    container.innerHTML = html;
}

function renderComparison(res) {
    const consensus = res.consensus || {};
    const tableData = res.comparison_table || [];

    // Consensus chips
    const threeWay = consensus.three_way_consensus || [];
    const twoWay = consensus.two_way_consensus || [];

    let cHtml = '';
    if (threeWay.length > 0) {
        cHtml += `<div style="width:100%; margin-bottom:0.4rem; font-size:0.82rem; font-weight:600; color:#FBBF24;">⭐ Validated by All 3 Algorithms:</div>`;
        threeWay.forEach(t => {
            cHtml += `<span class="km-chip" style="border-color:#F59E0B; color:#FDBA74;">⭐ ${t}</span>`;
        });
    }
    if (twoWay.length > 0) {
        cHtml += `<div style="width:100%; margin:0.6rem 0 0.4rem 0; font-size:0.82rem; font-weight:600; color:#00F5D4;">✓ Validated by 2 Algorithms:</div>`;
        twoWay.forEach(t => {
            cHtml += `<span class="km-chip" style="border-color:#00F5D4; color:#2DD4BF;">✓ ${t}</span>`;
        });
    }
    if (threeWay.length === 0 && twoWay.length === 0) {
        cHtml = `<div style="color:#94A3B8; font-style:italic;">No direct string consensus detected (algorithms isolated different multi-word phrasing).</div>`;
    }

    document.getElementById('consensusBox').innerHTML = cHtml;

    // Table rows
    const tbody = document.getElementById('comparisonTableBody');
    if (!tableData || tableData.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:#94A3B8;">Run extraction with 'All Algorithms' to view side-by-side comparison.</td></tr>`;
        return;
    }

    let tHtml = '';
    tableData.forEach(row => {
        tHtml += `
            <tr>
                <td><strong>#${row.Rank}</strong></td>
                <td style="color:#93C5FD;">${row['TF-IDF Keyword'] || '-'}</td>
                <td><code>${Number(row['TF-IDF Score'] || 0).toFixed(4)}</code></td>
                <td style="color:#2DD4BF;">${row['RAKE Keyword'] || '-'}</td>
                <td><code>${Number(row['RAKE Score'] || 0).toFixed(2)}</code></td>
                <td style="color:#C084FC;">${row['TextRank Keyword'] || '-'}</td>
                <td><code>${Number(row['TextRank Score'] || 0).toFixed(4)}</code></td>
            </tr>
        `;
    });
    tbody.innerHTML = tHtml;
}

function switchResultTab(tabName) {
    const tabMapping = {
        'ensemble': 0,
        'comparison': 1,
        'tfidf': 2,
        'rake': 3,
        'textrank': 4
    };

    document.querySelectorAll('.km-res-tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelectorAll('.km-res-pane').forEach(pane => pane.classList.remove('active'));

    const btns = document.querySelectorAll('.km-res-tab-btn');
    const idx = tabMapping[tabName] || 0;
    if (btns[idx]) btns[idx].classList.add('active');

    const pane = document.getElementById(`pane-res-${tabName}`);
    if (pane) pane.classList.add('active');
}

// ============================================================
// DOWNLOADS (CSV & TXT)
// ============================================================
async function downloadFile(format) {
    if (!activeResultsData) {
        showError('No active results to download. Please extract keywords first.');
        return;
    }

    const endpoint = format === 'csv' ? '/api/download/csv' : '/api/download/txt';

    try {
        const response = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(activeResultsData)
        });

        if (!response.ok) throw new Error('Download failed on server');

        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.style.display = 'none';
        a.href = url;
        const ext = format === 'csv' ? 'csv' : 'txt';
        const docSafe = (activeResultsData.doc_name || 'Document').replace(/[^a-zA-Z0-9_\-]/g, '_');
        a.download = `KeyMind_${docSafe}.${ext}`;
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
    } catch (e) {
        showError('Error downloading file: ' + e.message);
    }
}
