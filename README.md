# Customer Support Agent

A local RAG starter for answering customer support questions from policy documents.

## Run the policy RAG prototype

1. Add policy PDFs to `data/policies/`.
2. In a Python 3.12 environment, install the prototype dependencies.

   ```powershell
   python -m pip install -r requirements.txt transformers sentence-transformers langchain-text-splitters langchain-huggingface langchain-openrouter chromadb
   ```

3. Set `OPENROUTER_API_KEY` in your environment and run the CLI from the project root.

   ```powershell
   python src/rag.py
   ```

The CLI retrieves policy passages and asks OpenRouter for an answer with PDF page citations.
