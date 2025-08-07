This is a simple Retrieval-Augmented Generation (RAG) system built using **LangChain** and **OpenAI** APIs. The system allows you to upload a PDF document, extract the text, embed it into a vector store, and ask questions based on the document content.

 - Accepts PDF document as knowledge source  
- Uses OpenAI for language generation (via `.env` API key)  
- Embeds text using LangChain's embedding models  
- Stores and retrieves chunks using FAISS or Chroma (vector DB)  
- Simple, modular codebase  
- `.gitignore` and `.env` support for API key protection
