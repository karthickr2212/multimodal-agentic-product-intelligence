# Multimodal Agentic Product Intelligence System

An AI-powered product discovery and catalogue intelligence system that retrieves relevant products using text, images, audio, and video, with LLM-based reasoning, guardrails, evaluation, and human feedback.

## Problem Statement

E-commerce catalogues contain visually and semantically similar product listings. Identifying relevant products requires understanding product titles, visual characteristics, and contextual information.

This project explores how multimodal retrieval and agentic AI can support product discovery and human-assisted matching.

## Architecture

```text
Text ───────────────────┐
Image ──────────────────┤
Audio → Speech-to-Text ─┤
Video → Frame Extraction┘
            ↓
       CLIP Embeddings
            ↓
     Catalogue Retrieval
            ↓
     Similarity Guardrails
            ↓
   ┌────────┴─────────┐
   ↓                  ↓
Approved Evidence   Abstention
   ↓
Claude Reasoning
   ↓
Output Validation
   ↓
Streamlit Interface
   ↓
Human Feedback
```

## Features

- TF-IDF text retrieval
- CLIP image retrieval
- CLIP text retrieval
- Multimodal similarity fusion
- Audio-based product search
- Video-based product search
- Claude tool calling
- LangGraph agent orchestration
- Retrieval-augmented generation
- Input, retrieval, and output guardrails
- Similarity threshold calibration
- Human feedback collection
- Retrieval evaluation framework

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Text baseline | TF-IDF |
| Multimodal embeddings | OpenAI CLIP |
| Audio processing | Faster-Whisper |
| Video processing | OpenCV |
| LLM | Anthropic Claude |
| Agent orchestration | LangGraph |
| Retrieval | Cosine similarity |
| Frontend | Streamlit |
| Evaluation | scikit-learn, unittest |
| Feedback storage | CSV |

## Dataset

Shopee Product Matching dataset from Kaggle.

The dataset contains 34,250 training records with product images, titles, and label groups.

The current prototype uses the first 2,000 products for retrieval experiments.

Audio and video are supported as query modalities; they are not native modalities of the Shopee training dataset.

## Retrieval Benchmark

Preliminary evaluation on 100 eligible queries from a 2,000-product catalogue.

| Model | Hit Rate@5 | Precision@5 | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| TF-IDF | 0.96 | 0.274 | 0.9425 | 0.8839 |
| CLIP Image | 0.86 | 0.238 | 0.8292 | 0.8287 |
| CLIP Text | 0.84 | 0.228 | 0.8092 | 0.7224 |
| Multimodal Fusion (50/50) | 0.97 | 0.266 | 0.9400 | 0.9333 |

The equal-weight multimodal fusion achieved the highest Hit Rate and MRR in the initial experiments. TF-IDF achieved slightly higher Precision and Recall.

## Guardrails

- Validate user input.
- Filter candidates using a similarity threshold.
- Prevent unsupported pricing claims.
- Validate generated product IDs against retrieved evidence.
- Abstain when sufficient evidence is unavailable.
- Retain raw candidates for human review.

The experimental similarity threshold is 0.85, selected using a calibration subset.

## Human Feedback

Users can classify retrieved candidates as:

- Match
- Not Match
- Unsure

Feedback is stored for analysis and future model improvement. It represents user-perceived relevance, not necessarily verified duplicate-product labels.

## Project Structure

```text
multimodal-agentic-product-intelligence/
├── src/
│   ├── agents/
│   ├── audio/
│   ├── evaluation/
│   ├── feedback/
│   ├── guardrails/
│   ├── retrieval/
│   ├── tools/
│   └── video/
├── data/
│   ├── raw/
│   ├── processed/
│   └── feedback/
├── streamlit_app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/karthickr2212/multimodal-agentic-product-intelligence.git
cd multimodal-agentic-product-intelligence

python -m venv myenv
python -m pip install -r requirements.txt
```

Download the Shopee Product Matching dataset from Kaggle and place the required files under `data/raw/`.

Configure the Anthropic API key in a local `.env` file:

```text
ANTHROPIC_API_KEY=your_api_key
```

Generate the required catalogue embeddings before launching the application.

## Run the Application

```bash
python -m streamlit run streamlit_app.py
```

The application supports direct retrieval and AI-assisted search.

## Evaluation

Run the retrieval evaluation harness:

```bash
python -m src.evaluation.evaluation_harness
```

Run guardrail regression tests:

```bash
python -m unittest discover -s src/evaluation -p "test_*.py" -v
```

Analyze collected feedback:

```bash
python -m src.evaluation.feedback_analysis
```

## Limitations

- Retrieval experiments use a subset of the full dataset.
- The evaluation sample is small and not group-independent.
- CLIP may miss product-specific identifiers.
- Similarity scores are not probabilities.
- Audio transcription and video frame selection can introduce errors.
- The feedback sample is currently too small to establish accuracy.
- The system is a prototype and requires further validation before production deployment.

## Future Improvements

- Evaluate on the full catalogue.
- Introduce group-aware train and evaluation splits.
- Add dedicated duplicate-product classification.
- Integrate a vector database.
- Support image and video queries directly in the agent workflow.
- Expand automated tests and guardrails.
- Incorporate verified human feedback into model improvement.
- Deploy the application to a cloud environment.