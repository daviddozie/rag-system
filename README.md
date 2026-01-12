# RAG System

### Environment Variables (.env)
- HF_API_KEY=your_huggingface_api_key
- GEMINI_API_KEY=your_google_gemini_api_key

- EMBED_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
- LLM_MODEL_NAME=gemini-2.5-flash
- RAG_DATA_DIR=./rag_data
- CHROMA_DB_HOST=http://localhost:8000
- CHUNK_LENGTH=500
- PORT=3000

### Run Environment Server
```
node main.js
```

### You can check if it’s running by:
```
curl http://localhost:3000/health
```

### You should get:
```
 {"status":"ok"}
```

### Upload File(Context):
```
curl -X POST http://localhost:3000/upload \
-F "files=@text.txt"
```

### Prompt
```
curl -X POST http://localhost:3000/prompt \
    -H "Content-Type: application/json" \
    -d '{"query":"Summarize the document"}'
```