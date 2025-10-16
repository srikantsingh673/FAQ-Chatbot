# FAQ Chatbot

A conversational FAQ chatbot for answering Python-related questions using semantic search and rephrasing. It leverages sentence embeddings, vector similarity search, and a language model to provide concise, fact-based answers from a curated FAQ dataset.

## Features
- Semantic search over FAQ questions using embeddings and FAISS
- Rephrasing answers using a language model (Hugging Face API)
- Strict fact-based responses (no hallucination)
- Easy extensibility for other FAQ datasets

## How It Works
1. **Embeddings**: FAQ questions are embedded using `sentence-transformers`.
2. **Vector Search**: User queries are matched to relevant FAQs using cosine similarity via FAISS.
3. **Rephraser**: Top relevant answers are rephrased into a concise, natural response using a language model.

## Project Structure
```
FAQ_Chatbot/
├── main.py                # Entry point for running the chatbot
├── gen.py                 # (Optional) Utility or generation script
├── requirements.txt       # Python dependencies
├── data/
│   └── python_faq.csv     # FAQ dataset (CSV)
└── chatbot/
    ├── __init__.py
    ├── chatbot.py         # ChatBot class (main logic)
    ├── embedder.py        # Sentence embedding logic
    ├── knowledge_base.py  # FAQ loading & vector search
    └── rephraser.py       # Answer rephrasing via LLM
```

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/srikantsingh673/FAQ-Chatbot.git
   cd FAQ-Chatbot
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the chatbot interactively:
```bash
python main.py
```
Type your Python-related question and get concise answers. Type `quit` to exit.

## Customization
- To use a different FAQ dataset, replace `data/python_faq.csv` with your own CSV (columns: `question`, `answer`).
- For rephraser, set your Hugging Face API token in `chatbot/rephraser.py`.

## Dependencies
- pandas
- sentence-transformers
- faiss-cpu
- transformers
- torch
- (Optional) bitsandbytes, hf-xet, openai

