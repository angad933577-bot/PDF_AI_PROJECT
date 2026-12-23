# PDF AI RAG Project

A simple Retrieval-Augmented Generation (RAG) application that indexes a PDF into ChromaDB using HuggingFace embeddings and answers questions using Groq's LLM (`ChatGroq`).

## Setup

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the project root and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **Index your PDF:**
   Place your PDF in the project directory (update the filename in `index.py` if needed) and run:
   ```bash
   python index.py
   ```

5. **Ask questions:**
   ```bash
   python main.py
   ```
