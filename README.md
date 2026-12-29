# Multimodal Agentic Product Intelligence System

An AI-powered product discovery prototype that explores text, image, audio and video retrieval, with Claude reasoning, LangGraph orchestration, guardrails, evaluation and human feedback.

## Problem statement

E-commerce catalogues contain visually and semantically similar listings. This project explores how multimodal retrieval and agentic AI can support product discovery and human-assisted product matching.

## Architecture

``` mermaid
flowchart TD
    U[User] --> UI[Streamlit]
    UI --> D[Direct text retrieval]
    UI --> R[Fixed RAG workflow]
    UI --> A[Dynamic LangGraph agent]
    D --> T[CLIP text retrieval]
    R --> T
    A --> S[Search products tool]
    S --> T
    A --> I[Exact product ID lookup tool]
    R --> G[Retrieval guardrails]
    S --> G
    G --> E[Approved evidence]
    E --> C[Claude reasoning]
    E --> X[Insufficient evidence / abstention]
    I --> C
    C --> V[Output validation]
    V --> UI
    X --> UI
    D --> UI
    UI --> F[Human feedback]
```

The current Streamlit interface supports text-based queries in three modes. Image, audio, video and multimodal fusion retrieval are implemented as separate experimental modules.

### Search modes

  ---------------------------------------------------------------------------------------------------------------------------
  Mode                                Workflow
  ----------------------------------- ---------------------------------------------------------------------------------------
  Direct Retrieval                    CLIP text embeddings, cosine similarity and ranked candidates; no Claude call

  AI-Assisted Search                  Fixed retrieval, guardrail and conditional Claude generation workflow

  Agentic Search                      Claude dynamically selects catalogue search and exact-ID lookup tools using LangGraph
  ---------------------------------------------------------------------------------------------------------------------------

### Dynamic agent workflow

1.  Validate user input.
2.  Claude selects an appropriate tool.
3.  Retrieve and verify catalogue evidence.
4.  Allow exact ID lookup only for user-supplied or previously approved IDs.
5.  Generate a grounded response when evidence is available.
6.  Validate product IDs, image filenames and explicitly stated similarity scores.
7.  Return a human-review decision or abstain.
8.  Display tool inputs, outputs, statuses and call IDs in the execution trace.

## Features

-   TF-IDF text retrieval baseline
-   CLIP image and text retrieval
-   Weighted multimodal similarity fusion
-   Audio retrieval using Faster-Whisper transcription
-   Video retrieval using OpenCV frame extraction
-   Dynamic Claude tool calling and LangGraph orchestration
-   Fixed retrieval-augmented generation workflow
-   Input, retrieval and output guardrails
-   Similarity threshold calibration
-   Agent execution tracing and evidence inspection
-   Human feedback collection
-   Retrieval evaluation and automated regression tests

## Technology stack

  Component               Technology
  ----------------------- ------------------------
  Programming             Python
  Text baseline           TF-IDF
  Multimodal embeddings   OpenAI CLIP
  Audio                   Faster-Whisper
  Video                   OpenCV
  LLM                     Anthropic Claude
  Agent orchestration     LangGraph
  Retrieval               Cosine similarity
  Frontend                Streamlit
  Evaluation              scikit-learn, unittest
  Feedback storage        CSV

## Dataset

[Shopee Product Matching](https://www.kaggle.com/competitions/shopee-product-matching) contains 34,250 training records with product images, titles and label groups identifying matching listings.

The current prototype uses the first 2,000 products. Audio and video are additional query modalities, not native modalities of the Shopee training dataset.

## Retrieval benchmark

Preliminary evaluation on 100 eligible queries from a 2,000-product catalogue.

  Model                         Hit Rate@5   Precision@5   Recall@5      MRR
  --------------------------- ------------ ------------- ---------- --------
  TF-IDF                              0.96         0.274     0.9425   0.8839
  CLIP Image                          0.86         0.238     0.8292   0.8287
  CLIP Text                           0.84         0.228     0.8092   0.7224
  Multimodal Fusion (50/50)           0.97         0.266     0.9400   0.9333

Equal-weight fusion achieved the highest Hit Rate and MRR in the initial experiment. TF-IDF achieved slightly higher Precision and Recall.

The Day 12 evaluation harness produced a CLIP text MRR of 0.7153; the earlier Day 4 run produced 0.7224. This discrepancy remains unresolved and should be investigated before treating the results as reproducible.

### Similarity threshold calibration

The experimental threshold of **0.85** was selected using 50 calibration queries and checked on 50 validation queries.

  ---------------------------------------------------------------------------------------
  Threshold     Candidate precision   Recall within top 5             F1   Query coverage
  ----------- --------------------- --------------------- -------------- ----------------
  0.75                       0.2682                0.9833         0.4214             1.00

  0.85                       0.4886                0.7167         0.5811             0.74
  ---------------------------------------------------------------------------------------

The higher threshold improved measured precision but reduced recall and coverage. These are preliminary results, not production performance guarantees.

## Guardrails and evidence verification

-   Reject empty or oversized queries.
-   Filter semantic retrieval candidates using the calibrated similarity threshold.
-   Abstain when required pricing information is unavailable.
-   Restrict catalogue ID lookups to authorized IDs.
-   Validate generated product IDs, image filenames and explicit similarity scores against verified evidence.
-   Preserve raw candidates for human inspection in the applicable UI workflows.
-   Require human review rather than treating similarity as proof of an exact match.

The response checks do not comprehensively verify all natural-language product attributes.

## Testing and observability

The latest local regression run passed **22/22 automated tests**, including invalid inputs, unauthorized lookups, fabricated scores, hallucinated IDs and image filenames, and insufficient evidence.

The Streamlit agent execution trace displays selected tools, arguments, tool results, execution status and verified evidence. It does not currently provide live streaming, complete latency telemetry or comprehensive token-cost monitoring.

## Human feedback

Users can label retrieved candidates as:

-   Match
-   Not Match
-   Unsure

Feedback is stored locally for analysis and future model improvement. It represents user-perceived relevance, not necessarily verified duplicate-product labels.

## Project structure

``` text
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

``` bash
git clone https://github.com/karthickr2212/multimodal-agentic-product-intelligence.git
cd multimodal-agentic-product-intelligence

python -m venv myenv
```

Activate the environment:

``` cmd
myenv\Scripts\activate
```

``` bash
python -m pip install -r requirements.txt
```

Download the Shopee dataset from Kaggle and place `train.csv` and the `train_images/` directory under `data/raw/`.

Configure the Anthropic API key in a local `.env` file:

``` text
ANTHROPIC_API_KEY=your_api_key
```

Generate catalogue embeddings:

``` bash
python -m src.retrieval.clip_embeddings
python -m src.retrieval.clip_text_embeddings
```

Keep API keys, raw datasets and generated embeddings out of version control.

## Run the application

``` bash
python -m streamlit run streamlit_app.py
```

Example queries:

  -----------------------------------------------------------------------------------------------------------------------------
  Mode                                Query
  ----------------------------------- -----------------------------------------------------------------------------------------
  Direct Retrieval                    `Cnk croc effect chain strap crossbody bag`

  AI-Assisted Search                  `Women's black handbag with shoulder strap`

  Agentic Search                      `train_1220997311`

  Agentic Search                      `Find a women's handbag and tell me the image filename of the closest matching product`

  Agentic Search                      `Women's handbag under 500 rupees`
  -----------------------------------------------------------------------------------------------------------------------------

## Evaluation

Run the retrieval evaluation harness:

``` bash
python -m src.evaluation.evaluation_harness
```

Run all automated regression tests:

``` bash
python -m unittest discover -s src/evaluation -p "test_*.py" -v
```

Analyze collected feedback:

``` bash
python -m src.evaluation.feedback_analysis
```

## Limitations

-   Retrieval experiments use only a subset of the full catalogue.
-   Evaluation queries are not group-independent.
-   The CLIP text MRR discrepancy requires investigation.
-   CLIP may miss product-specific identifiers and fine-grained attributes.
-   Similarity scores are not probabilities or proof of duplicate identity.
-   Audio transcription and video frame selection can introduce errors.
-   Image, audio and video queries are not integrated into the dynamic agent UI.
-   Feedback is too limited to establish reliable accuracy.
-   The system is a prototype, not a production-ready duplicate matching service.

## Future improvements

-   Evaluate the full catalogue with group-aware splits.
-   Add a dedicated duplicate-product classifier.
-   Integrate a vector database and scalable indexing.
-   Integrate image, audio and video inputs into the agent workflow.
-   Improve attribute-level grounding and response validation.
-   Expand automated integration tests and observability.
-   Incorporate verified human feedback into model improvement.
-   Deploy the application to a cloud environment.
