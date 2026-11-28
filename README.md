# DocuMind

A Streamlit PDF question-answering prototype using LangChain, Hugging Face sentence embeddings, Chroma, and Gemini.

`app.py` loads a PDF, splits text into 1,000-character chunks with 200-character overlap, builds an ephemeral Chroma collection, retrieves three chunks per question, and supplies their text to the configured Gemini model. Chat state is stored in the Streamlit session.

## Local setup

Create a Python virtual environment, install `requirements.txt`, and run:

```bash
streamlit run app.py
```

The application requests a Google API key through a password input. Provider calls may incur charges. Use non-sensitive PDFs; retrieved document context is sent to the model provider. No key or document was submitted during this review.

## Status and limitations

Prototype with no checked-in automated tests, quality evaluation, or verified live deployment URL. Dependencies are unpinned; model availability and a clean installation were not verified. Retrieval-augmented output can still be wrong. The implementation does not establish durable document storage, tenant isolation, or production data-retention controls.
