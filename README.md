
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

## Day 7 - Video-Based Product Retrieval

Implemented video-based product retrieval using OpenCV
and CLIP image embeddings.

Pipeline:
- Accept product video as input
- Extract 5 evenly distributed video frames using OpenCV
- Generate 512-dimensional CLIP embeddings for each frame
- Aggregate frame embeddings using mean pooling
- Normalize the video-level embedding
- Compare against catalogue image embeddings
- Retrieve top 5 visually similar products

Test results:
- Total video frames: 237
- Extracted frames: 5
- Catalogue products: 2,000
- Top similarity score: 0.8481
- Top 3 results were bag-related products

Current limitations:
- Requires clear product visibility
- Background and unrelated objects may affect retrieval
- External test videos do not provide exact-match ground truth
- No temporal action understanding

## Day 8 – Tool Calling AI Agent

- Integrated Anthropic Claude API.
- Converted CLIP text retrieval into a reusable tool.
- Registered retrieval tool using a JSON input schema.
- Implemented LLM-based tool selection.
- Implemented the complete tool-calling execution loop.
- Generated grounded natural language responses using
  retrieved catalogue data.
- Successfully tested end-to-end product retrieval.

## Day 9 – LangGraph Multi-Tool Agent

- Implemented a stateful LangGraph workflow.
- Created an LLM reasoning node and tool execution node.
- Implemented conditional tool routing.
- Registered semantic product search and exact ID lookup.
- Tested dynamic tool selection.
- Reduced redundant tool executions through prompt
  optimization.
- Successfully tested both retrieval paths.

## Day 10 – RAG Pipeline

Implemented an explicit LangGraph-based Retrieval-Augmented
Generation pipeline for grounded product recommendations.

Architecture:
- User query
- CLIP text embedding
- Semantic catalogue retrieval
- Top-5 evidence retrieval
- Claude grounded generation

Features:
- Mandatory retrieval before generation
- Evidence-based product recommendations
- Handling of missing catalogue information
- LLM token usage tracking
- Fixed LangGraph workflow

Limitations:
- Text-based retrieval only
- Limited catalogue metadata
- No automated grounding evaluation yet

### Grounding Test

Query: Find a women's handbag under 500 rupees.

The pipeline correctly identified missing pricing metadata,
rejected unsupported price claims, detected an irrelevant
retrieved product, and highlighted catalogue language mismatch.

## Day 11 – Guardrails

Implemented programmatic guardrails for the RAG pipeline.

### Features

- User input validation
- Similarity threshold filtering
- Missing pricing metadata detection
- Generated product ID validation
- Automatic abstention
- Human-review decision routing
- LLM token consumption optimization

### Test Results

| Scenario | Result | Tokens |
|---|---|---:|
| Missing price metadata | Insufficient evidence | 0 |
| Valid product query | Human review | 831 |
| Empty query | Invalid input | 0 |

The current similarity threshold of 0.75 is experimental
and requires calibration using labeled evaluation data.