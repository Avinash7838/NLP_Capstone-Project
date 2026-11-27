"""
KeyMind - Dataset Loader and Corpus Manager
Provides dataset ingestion, validation, exploratory analysis metrics,
and benchmark evaluation test sets.
"""

import os
from typing import List, Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np

from modules.data_cleaning import clean_dataset_dataframe, clean_text
from modules.preprocessing import tokenize_words, tokenize_sentences


DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset")
CSV_PATH = os.path.join(DATASET_DIR, "research_papers.csv")


def generate_research_corpus() -> pd.DataFrame:
    """
    Creates an authentic, carefully designed research paper corpus representing
    AI, Machine Learning, Natural Language Processing, and Computer Science domains.
    Designed specifically for university research, exploratory data analysis,
    and benchmark keyword extraction evaluation.
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    papers_data = [
        {
            "paper_id": "KM-NLP-001",
            "title": "Self-Attention Transformers for Contextual Sequence Representation",
            "abstract": (
                "Sequence-to-sequence translation and language modeling traditionally rely on complex "
                "recurrent neural networks and convolutional architectures with gating mechanisms. In this work, "
                "we examine a network architecture based entirely on multi-head self-attention mechanisms, "
                "dispensing with recurrence and convolutions entirely. Experiments on machine translation tasks "
                "show superior translation quality while being more parallelizable and requiring significantly "
                "less time to train. The self-attention layers compute pairwise similarity across sequence positions, "
                "enabling the model to capture long-range linguistic dependencies and positional encodings."
            ),
            "category": "Natural Language Processing",
            "authors": "Vaswani, A.; Shazeer, N.; Parmar, N.",
            "year": 2021,
            "reference_keywords": "self-attention, transformers, sequence representation, multi-head attention, machine translation, long-range dependencies"
        },
        {
            "paper_id": "KM-NLP-002",
            "title": "Bidirectional Encoder Representations from Masked Language Modeling",
            "abstract": (
                "We introduce a bidirectional language representation objective that pre-trains deep representations "
                "from unlabeled text by jointly conditioning on both left and right context across all layers. "
                "As a result, pre-trained transformer representations can be fine-tuned with just one additional "
                "output layer to create state-of-the-art models for diverse natural language processing tasks, "
                "such as question answering, textual entailment, and named entity recognition, without substantial "
                "task-specific architecture modifications."
            ),
            "category": "Natural Language Processing",
            "authors": "Devlin, J.; Chang, M. W.; Lee, K.",
            "year": 2022,
            "reference_keywords": "masked language modeling, bidirectional representations, fine-tuning, transformer, natural language processing, question answering"
        },
        {
            "paper_id": "KM-NLP-003",
            "title": "Low-Rank Adaptation for Efficient Large Language Model Parameter Fine-Tuning",
            "abstract": (
                "An important paradigm in natural language processing consists of large-scale pre-training on general "
                "domain data followed by task adaptation. However, fine-tuning all model weights becomes prohibitive "
                "as parameter counts increase into hundreds of billions. We propose Low-Rank Adaptation (LoRA), "
                "which freezes pre-trained model weights and injects trainable rank decomposition matrices into "
                "transformer attention blocks, dramatically reducing trainable parameters and GPU memory consumption "
                "while maintaining competitive validation accuracy."
            ),
            "category": "Natural Language Processing",
            "authors": "Hu, E. J.; Shen, Y.; Wallis, P.",
            "year": 2023,
            "reference_keywords": "low-rank adaptation, parameter efficiency, fine-tuning, large language models, rank decomposition, memory optimization"
        },
        {
            "paper_id": "KM-ML-004",
            "title": "Deep Residual Learning for Scalable Visual Recognition and Representation",
            "abstract": (
                "Deeper neural networks are notoriously difficult to train due to vanishing and exploding gradient "
                "problems. We present a residual learning framework to ease the training of networks that are "
                "substantially deeper than those previously used. We explicitly reformulate layers as learning "
                "residual functions with reference to layer inputs, instead of learning unreferenced functions. "
                "Comprehensive empirical evaluations on ImageNet image classification demonstrate that residual networks "
                "are easier to optimize and gain accuracy from greatly increased depth."
            ),
            "category": "Machine Learning",
            "authors": "He, K.; Zhang, X.; Ren, S.",
            "year": 2020,
            "reference_keywords": "residual learning, deep neural networks, image classification, gradient propagation, skip connections, optimization"
        },
        {
            "paper_id": "KM-ML-005",
            "title": "Stochastic First-Order Optimization via Adaptive Moment Estimation",
            "abstract": (
                "We introduce an algorithm for first-order gradient-based optimization of stochastic objective functions, "
                "based on adaptive estimates of lower-order moments. The method is computationally efficient, has little "
                "memory requirement, is invariant to diagonal rescaling of gradients, and is well-suited for problems "
                "that are large in terms of data or parameters. The hyper-parameters possess intuitive interpretations "
                "and typically require minimal tuning across diverse deep learning architectures."
            ),
            "category": "Machine Learning",
            "authors": "Kingma, D. P.; Ba, J.",
            "year": 2019,
            "reference_keywords": "adaptive moment estimation, stochastic optimization, first-order gradient, deep learning, learning rate, convergence"
        },
        {
            "paper_id": "KM-AI-006",
            "title": "Reinforcement Learning from Human Feedback for Instruction Following Agents",
            "abstract": (
                "Making large language models larger does not inherently make them better at following a user's intent. "
                "Large models can generate untruthful, toxic, or unhelpful outputs. In this paper, we show an avenue for "
                "aligning language models with user intent across a wide range of tasks by fine-tuning with human feedback. "
                "Using reinforcement learning from human preferences (RLHF), we train reward models based on human comparison "
                "labeling and optimize policy models using proximal policy optimization."
            ),
            "category": "Artificial Intelligence",
            "authors": "Ouyang, L.; Wu, J.; Jiang, X.",
            "year": 2023,
            "reference_keywords": "reinforcement learning, human feedback, policy optimization, language model alignment, reward modeling, instruction following"
        },
        {
            "paper_id": "KM-CV-007",
            "title": "Contrastive Language-Image Pre-Training for Zero-Shot Visual Classification",
            "abstract": (
                "State-of-the-art computer vision systems are typically trained to predict a fixed set of predetermined "
                "object categories. This restricted form of supervision limits generality and usability. We present a "
                "framework that learns visual concepts directly from natural language supervision. By jointly training "
                "an image encoder and a text encoder using contrastive loss on hundreds of millions of image-text pairs, "
                "the model transfers zero-shot to downstream visual recognition benchmarks without task-specific training."
            ),
            "category": "Computer Vision",
            "authors": "Radford, A.; Kim, J. W.; Hallacy, C.",
            "year": 2022,
            "reference_keywords": "contrastive learning, zero-shot classification, multimodal learning, image-text pairs, visual recognition, transfer learning"
        },
        {
            "paper_id": "KM-IR-008",
            "title": "Graph-Based Unsupervised Keyword and Sentence Extraction via Random Walks",
            "abstract": (
                "Text extraction algorithms commonly evaluate word importance based on global corpus statistics or local "
                "frequency heuristics. We explore TextRank, a graph-based ranking model for keyword and sentence "
                "extraction. In this model, words or sentences form graph vertices connected by edges determined by "
                "lexical co-occurrence or similarity. Applying PageRank random walk algorithms over the resulting lexical "
                "graph assigns centrality scores that identify salient concepts without requiring annotated training corpora."
            ),
            "category": "Natural Language Processing",
            "authors": "Mihalcea, R.; Tarau, P.",
            "year": 2018,
            "reference_keywords": "graph-based ranking, TextRank, keyword extraction, PageRank, lexical co-occurrence, unsupervised learning"
        },
        {
            "paper_id": "KM-NLP-009",
            "title": "Rapid Automatic Keyword Extraction using Co-occurrence Degrees in Candidate Phrases",
            "abstract": (
                "Information retrieval systems depend heavily on indexing documents with representative keyphrases. "
                "We describe RAKE (Rapid Automatic Keyword Extraction), an unsupervised, domain-independent algorithm "
                "that extracts keywords from individual documents. The method parses candidate phrases using stop words "
                "and delimiters, computes a word co-occurrence matrix, and calculates phrase scores as the ratio of word "
                "degree to word frequency. Empirical benchmarks show high extraction precision and computational efficiency."
            ),
            "category": "Natural Language Processing",
            "authors": "Rose, S.; Engel, D.; Cramer, N.",
            "year": 2019,
            "reference_keywords": "RAKE, candidate phrases, word co-occurrence, word degree, keyword extraction, unsupervised ranking"
        },
        {
            "paper_id": "KM-AI-010",
            "title": "Retrieval-Augmented Generation for Knowledge-Intensive Natural Language Tasks",
            "abstract": (
                "Large pre-trained language models store substantial factual knowledge within their parameters, yet struggle "
                "with hallucinations, domain-specific updates, and transparent provenance. We introduce Retrieval-Augmented "
                "Generation (RAG), a hybrid architecture combining a dense neural passage retriever with a generative sequence "
                "model. By conditioning generation on dynamically retrieved external documents, RAG generates factual and "
                "verifiable responses across open-domain question answering and knowledge exploration benchmarks."
            ),
            "category": "Artificial Intelligence",
            "authors": "Lewis, P.; Perez, E.; Piktus, A.",
            "year": 2023,
            "reference_keywords": "retrieval-augmented generation, dense passage retrieval, hallucinations, question answering, external knowledge, factual accuracy"
        },
        {
            "paper_id": "KM-ML-011",
            "title": "Dropout as a Structural Regularizer for Preventing Deep Neural Network Overfitting",
            "abstract": (
                "Deep neural networks with numerous parameters possess immense learning capacity, but are susceptible to "
                "overfitting on limited training datasets. Dropout is an effective regularization technique that randomly "
                "drops units and their connections during training. This prevents units from excessively co-adapting and "
                "approximates an exponential ensemble of thinned networks. Empirical results confirm that dropout reduces "
                "generalization error on vision, speech, and computational biology tasks."
            ),
            "category": "Machine Learning",
            "authors": "Srivastava, N.; Hinton, G.; Krizhevsky, A.",
            "year": 2018,
            "reference_keywords": "dropout, regularization, overfitting, neural networks, generalization, co-adaptation"
        },
        {
            "paper_id": "KM-CV-012",
            "title": "Dense Convolutional Networks with Direct Feature Reuse Across Layers",
            "abstract": (
                "Recent work indicates that convolutional networks are substantially deeper, more accurate, and efficient "
                "to train if they incorporate shorter connections between layers close to the input and output. We introduce "
                "the Dense Convolutional Network (DenseNet), which connects each layer to every other layer in a feed-forward "
                "fashion. Feature maps of all preceding layers are concatenated as inputs, substantially mitigating vanishing "
                "gradients, strengthening feature propagation, and reducing parameter redundancy."
            ),
            "category": "Computer Vision",
            "authors": "Huang, G.; Liu, Z.; Van Der Maaten, L.",
            "year": 2021,
            "reference_keywords": "DenseNet, convolutional networks, feature reuse, gradient propagation, computer vision, parameter efficiency"
        },
        {
            "paper_id": "KM-NLP-013",
            "title": "Dense Passage Retrieval for Scalable Open-Domain Question Answering",
            "abstract": (
                "Open-domain question answering relies on efficient passage retrieval to identify candidate contexts "
                "from millions of documents. Traditional retrieval systems depend heavily on sparse keyword matching "
                "approaches such as BM25 and TF-IDF. We demonstrate that retrieval can be implemented using dense "
                "embeddings learned via a dual-encoder framework. Dense passage retrieval substantially outperforms "
                "traditional sparse baselines in top-k retrieval accuracy and downstream answer generation."
            ),
            "category": "Natural Language Processing",
            "authors": "Karpukhin, V.; Oguz, B.; Min, S.",
            "year": 2022,
            "reference_keywords": "dense passage retrieval, dual-encoder, question answering, BM25, semantic search, vector embeddings"
        },
        {
            "paper_id": "KM-AI-014",
            "title": "Chain-of-Thought Prompting Elicits Multi-Step Reasoning in Large Language Models",
            "abstract": (
                "While large language models excel at pattern completion and text fluency, complex multi-step reasoning "
                "remains challenging for standard few-shot prompting. We demonstrate that generating a chain of thought—a "
                "series of intermediate reasoning steps—significantly enhances language models' reasoning ability. Experiments "
                "on arithmetic, symbolic, and commonsense reasoning benchmarks show marked performance improvements, especially "
                "for models with substantial parameter scales."
            ),
            "category": "Artificial Intelligence",
            "authors": "Wei, J.; Wang, X.; Schuurmans, D.",
            "year": 2023,
            "reference_keywords": "chain-of-thought, prompt engineering, multi-step reasoning, large language models, arithmetic reasoning, symbolic reasoning"
        },
        {
            "paper_id": "KM-ML-015",
            "title": "Federated Learning for Decentralized and Privacy-Preserving Collaborative Training",
            "abstract": (
                "Traditional machine learning requires centralizing data on a central server or cloud repository. In contrast, "
                "Federated Learning trains algorithms across decentralized edge devices holding local data samples without "
                "exchanging raw private data. Devices compute local model updates that are aggregated on a central coordinating "
                "server using Federated Averaging (FedAvg). This paradigm addresses data privacy, communication overhead, and "
                "regulatory compliance across distributed environments."
            ),
            "category": "Machine Learning",
            "authors": "McMahan, B.; Moore, E.; Ramage, D.",
            "year": 2020,
            "reference_keywords": "federated learning, decentralized training, data privacy, edge computing, federated averaging, distributed systems"
        },
        {
            "paper_id": "KM-NLP-016",
            "title": "Cross-Lingual Language Representation Pre-Training with Translation Language Modeling",
            "abstract": (
                "We examine methods for learning cross-lingual language models across diverse languages using monolingual "
                "and parallel text data. We evaluate two pre-training objectives: an unsupervised masked language modeling "
                "objective applied across multiple languages, and a supervised translation language modeling objective using "
                "parallel corpora. The learned representations achieve strong cross-lingual transfer on natural language "
                "inference, classification, and unsupervised machine translation."
            ),
            "category": "Natural Language Processing",
            "authors": "Conneau, A.; Lample, G.",
            "year": 2021,
            "reference_keywords": "cross-lingual representation, translation language modeling, zero-shot transfer, multilingual NLP, parallel corpora, language inference"
        },
        {
            "paper_id": "KM-AI-017",
            "title": "Constitutional AI for Harmless and Helpful Automated Agent Behaviors",
            "abstract": (
                "Training helpful and harmless AI assistants typically requires extensive human feedback to penalize harmful "
                "content. We propose Constitutional AI, an alignment framework where the model self-corrects using a list "
                "of natural language principles or constitution. The system operates via supervised learning followed by "
                "reinforcement learning from AI feedback (RLAIF). This approach substantially minimizes human supervision "
                "while creating transparent, accountable, and harmless responses."
            ),
            "category": "Artificial Intelligence",
            "authors": "Bai, Y.; Kadavath, S.; Kundu, S.",
            "year": 2023,
            "reference_keywords": "constitutional AI, AI alignment, automated feedback, harmlessness, self-correction, reinforcement learning"
        },
        {
            "paper_id": "KM-ML-018",
            "title": "Generative Adversarial Nets for Unsupervised High-Dimensional Density Estimation",
            "abstract": (
                "We propose an adversarial framework for estimating generative models via a minimax two-player game. "
                "A generative model captures the data distribution, while a discriminative model estimates the probability "
                "that a sample came from the training data rather than the generator. The competition drives both networks "
                "to improve until generated candidates are indistinguishable from real samples. The framework bypasses Markov "
                "chains and approximate inference during generation."
            ),
            "category": "Machine Learning",
            "authors": "Goodfellow, I.; Pouget-Abadie, J.; Mirza, M.",
            "year": 2018,
            "reference_keywords": "generative adversarial networks, minimax game, generator, discriminator, density estimation, unsupervised learning"
        },
        {
            "paper_id": "KM-CV-019",
            "title": "An Image is Worth 16x16 Words: Vision Transformers for Visual Recognition",
            "abstract": (
                "While the Transformer architecture has become the de facto standard for natural language processing tasks, "
                "its applications to computer vision remain limited. In computer vision, attention is either applied in "
                "conjunction with convolutional networks or used to replace certain components while keeping overall structure "
                "intact. We show that a pure Vision Transformer (ViT) applied directly to sequences of image patches performs "
                "remarkably well on image classification tasks when pre-trained on substantial datasets."
            ),
            "category": "Computer Vision",
            "authors": "Dosovitskiy, A.; Beyer, L.; Kolesnikov, A.",
            "year": 2022,
            "reference_keywords": "vision transformer, image patches, self-attention, visual recognition, transfer learning, computer vision"
        },
        {
            "paper_id": "KM-IR-020",
            "title": "Scalable Vector Search and Indexing for Approximate Nearest Neighbors",
            "abstract": (
                "Modern machine learning applications rely heavily on vector embeddings to represent images, texts, and "
                "multimodal entities. Searching over billions of high-dimensional vectors requires efficient Approximate "
                "Nearest Neighbor (ANN) search algorithms. We examine hierarchical navigable small world graphs (HNSW) and "
                "product quantization (PQ) methods. Benchmarks show that graph-based indexing achieves high recall and sub-millisecond "
                "query latency while compressing vector representations effectively."
            ),
            "category": "Computer Science",
            "authors": "Johnson, J.; Douze, M.; Jegou, H.",
            "year": 2021,
            "reference_keywords": "approximate nearest neighbors, vector search, HNSW, product quantization, high-dimensional indexing, similarity search"
        }
    ]
    
    df = pd.DataFrame(papers_data)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8")
    return df


def load_research_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads and cleans the research paper dataset. Returns DataFrame and audit dictionary.
    """
    if not os.path.exists(CSV_PATH):
        df_raw = generate_research_corpus()
    else:
        try:
            df_raw = pd.read_csv(CSV_PATH, encoding="utf-8")
        except Exception:
            df_raw = generate_research_corpus()
            
    df_clean, audit = clean_dataset_dataframe(
        df_raw,
        text_columns=["abstract", "title"],
        id_column="paper_id"
    )
    return df_clean, audit


def get_dataset_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes comprehensive exploratory data analysis statistics for Page 5:
    - Document count and category breakdown
    - Vocabulary size and total word count
    - Average, min, max document lengths (word count and character count)
    - Top unigrams and bigrams
    - Missing value / duplicate analysis
    """
    if df is None or df.empty:
        return {}
        
    abstracts = df["abstract"].tolist()
    total_docs = len(df)
    
    # Document lengths
    word_lengths = [len(tokenize_words(a, remove_stopwords=False)) for a in abstracts]
    clean_word_tokens = []
    for a in abstracts:
        clean_word_tokens.extend(tokenize_words(a, remove_stopwords=True, lemmatize=True))
        
    # Categories
    cat_counts = df["category"].value_counts().to_dict() if "category" in df.columns else {}
    
    # Unigram frequencies
    from collections import Counter
    unigram_counts = Counter(clean_word_tokens)
    top_unigrams = unigram_counts.most_common(20)
    
    # Bigram frequencies
    bigrams = []
    for a in abstracts:
        tokens = tokenize_words(a, remove_stopwords=True, lemmatize=True)
        for i in range(len(tokens) - 1):
            bigrams.append(f"{tokens[i]} {tokens[i+1]}")
    bigram_counts = Counter(bigrams)
    top_bigrams = bigram_counts.most_common(15)
    
    return {
        "total_documents": total_docs,
        "categories": cat_counts,
        "avg_words_per_doc": round(float(np.mean(word_lengths)), 1) if word_lengths else 0,
        "max_words_per_doc": int(np.max(word_lengths)) if word_lengths else 0,
        "min_words_per_doc": int(np.min(word_lengths)) if word_lengths else 0,
        "std_words_per_doc": round(float(np.std(word_lengths)), 1) if word_lengths else 0,
        "total_word_count": sum(word_lengths),
        "total_vocabulary": len(unigram_counts),
        "word_lengths_list": word_lengths,
        "top_unigrams": top_unigrams,
        "top_bigrams": top_bigrams,
        "year_distribution": df["year"].value_counts().sort_index().to_dict() if "year" in df.columns else {}
    }


def get_benchmark_papers() -> List[Dict[str, Any]]:
    """
    Returns benchmark papers with ground-truth author reference keywords for evaluation.
    """
    df, _ = load_research_dataset()
    benchmarks = []
    for _, row in df.iterrows():
        ref_kws = [k.strip() for k in str(row.get("reference_keywords", "")).split(",") if k.strip()]
        benchmarks.append({
            "id": row.get("paper_id", ""),
            "title": row.get("title", ""),
            "abstract": row.get("abstract", ""),
            "category": row.get("category", ""),
            "reference_keywords": ref_kws
        })
    return benchmarks
