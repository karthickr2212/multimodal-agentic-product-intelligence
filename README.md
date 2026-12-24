
# Multimodal Agentic Product Intelligence System

## Overview

An end-to-end Multimodal Agentic AI system designed
to identify matching and duplicate product listings
using image, text, audio and video inputs.

## Problem Statement

E-commerce platforms contain multiple listings of
identical products with different images and descriptions.

This project aims to build an intelligent system that
understands multiple input modalities, retrieves similar
products, evaluates matches and explains its decisions.

## Technology Stack

- Python
- CLIP
- OpenCV
- FAISS
- LangGraph
- OpenAI API
- RAG
- Streamlit

## Project Status

Day 1 - Project initialization and environment setup.

## Dataset

Shopee Product Matching Dataset:
https://www.kaggle.com/competitions/shopee-product-matching/data

## Project Scope

- Image-based product matching
- Text-based product matching
- Audio-based product search
- Video-based product search
- Agentic workflow and tool calling
- RAG-based explanations
- Evaluation and guardrails

## Baseline Evaluation - TF-IDF

Dataset: Shopee Product Matching

Catalogue subset: 2,000 products
Evaluation queries: 100
Retrieval: TF-IDF + Cosine Similarity
Top K: 5

| Metric | Score |
|--------|-------|
| Hit Rate@5 | 0.9600 |
| Precision@5 | 0.2740 |
| Recall@5 | 0.9425 |
| MRR | 0.8839 |

These are preliminary results obtained using the first 100 eligible queries
from a 2,000-product subset. The baseline will be compared against
image embeddings, semantic text embeddings, and multimodal fusion.

## Baseline Evaluation - CLIP Image Retrieval

Model: openai/clip-vit-base-patch32

Catalogue subset: 2,000 products
Evaluation queries: 100
Embedding dimension: 512
Similarity: Cosine similarity
Top K: 5

| Metric | Score |
|--------|-------|
| Hit Rate@5 | 0.8600 |
| Precision@5 | 0.2380 |
| Recall@5 | 0.8292 |
| MRR | 0.8287 |

CLIP image retrieval performed slightly worse than TF-IDF title
retrieval on this preliminary evaluation set. This suggests that
product titles contain useful identifying information. Combining
text and image representations may improve retrieval performance.

## Day 6 - Audio-Based Product Retrieval

Implemented audio-based product retrieval using Faster-Whisper
and CLIP text embeddings.

Pipeline:
- Accept audio query
- Convert speech to text using Faster-Whisper
- Generate 512-dimensional CLIP text embedding
- Compare against catalogue embeddings using cosine similarity
- Retrieve top 5 matching products

Tested with 2,000 catalogue products.

Example query:
"Find a women's black handbag with shoulder strap."

Successfully retrieved semantically similar handbag and
crossbody bag products.

Current limitations:
- Speech transcription errors
- Multilingual catalogue challenges
- Semantic similarity does not guarantee exact product matching