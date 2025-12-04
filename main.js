import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import { ChromaClient } from 'chromadb';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { InferenceClient } from '@huggingface/inference';
import fs from 'fs/promises';
import path from 'path';
import { createRequire } from 'module';
import mammoth from 'mammoth';
import XLSX from 'xlsx';
import { readFileSync } from 'fs';

const require = createRequire(import.meta.url);
const pdfParse = require('pdf-parse');

const app = express();
app.use(express.json());

const HF_API_KEY = process.env.HF_API_KEY;
const EMBED_MODEL_NAME = process.env.EMBED_MODEL_NAME || 'sentence-transformers/all-MiniLM-L6-v2';
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const LLM_MODEL_NAME = process.env.LLM_MODEL_NAME || 'gemini-2.5-flash';
const CHROMA_DB_HOST = process.env.CHROMA_DB_HOST || 'http://localhost:8000';
const RAG_DATA_DIR = process.env.RAG_DATA_DIR || './rag_data';
const CHUNK_LENGTH = parseInt(process.env.CHUNK_LENGTH) || 500;
const PORT = process.env.PORT || 3000;

const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);
const hf = new InferenceClient(HF_API_KEY);

let vectorStore = {
    documents: [],
    embeddings: [],
    metadatas: [],
    ids: []
};
let useInMemory = false;
let chromaClient;
let collection = null;

const storage = multer.diskStorage({
    destination: async (req, file, cb) => {
        await fs.mkdir(RAG_DATA_DIR, { recursive: true });
        cb(null, RAG_DATA_DIR);
    },
    filename: (req, file, cb) => {
        cb(null, `${Date.now()}-${file.originalname}`);
    }
});
const upload = multer({ storage });

function cosineSimilarity(a, b) {
    const dotProduct = a.reduce((sum, val, i) => sum + val * b[i], 0);
    const magnitudeA = Math.sqrt(a.reduce((sum, val) => sum + val * val, 0));
    const magnitudeB = Math.sqrt(b.reduce((sum, val) => sum + val * val, 0));
    return dotProduct / (magnitudeA * magnitudeB);
}

class HuggingFaceEmbeddingFunction {
    async generate(texts) {
        return await getEmbeddings(texts);
    }
}

async function initCollection() {
    try {
        chromaClient = new ChromaClient({ path: CHROMA_DB_HOST });
        collection = await chromaClient.getOrCreateCollection({
            name: 'rag_documents',
            embeddingFunction: new HuggingFaceEmbeddingFunction(),
            metadata: { 'hnsw:space': 'cosine' }
        });
        console.log(`ChromaDB initialized at ${CHROMA_DB_HOST}`);
        useInMemory = false;
    } catch (error) {
        console.log('Using in-memory vector store');
        useInMemory = true;
    }
}

async function getEmbeddings(texts) {
    const inputTexts = Array.isArray(texts) ? texts : [texts];

    const embeddings = await hf.featureExtraction({
        model: EMBED_MODEL_NAME,
        inputs: inputTexts
    });

    return Array.isArray(embeddings[0]) ? embeddings : [embeddings];
}

function semanticChunk(text, chunkLength) {
    const sentences = text.match(/[^.!?]+[.!?]+/g) || [text];
    const chunks = [];
    let currentChunk = '';

    for (const sentence of sentences) {
        if ((currentChunk + sentence).length <= chunkLength) {
            currentChunk += sentence;
        } else {
            if (currentChunk) chunks.push(currentChunk.trim());
            currentChunk = sentence;
        }
    }

    if (currentChunk) chunks.push(currentChunk.trim());
    return chunks.filter(chunk => chunk.length > 0);
}

async function extractText(filePath) {
    const ext = path.extname(filePath).toLowerCase();

    if (ext === '.txt' || ext === '.md') {
        return await fs.readFile(filePath, 'utf-8');
    }

    if (ext === '.pdf') {
        const dataBuffer = readFileSync(filePath);
        const data = await pdfParse(dataBuffer);
        return data.text;
    }

    if (ext === '.docx') {
        const result = await mammoth.extractRawText({ path: filePath });
        return result.value;
    }

    if (['.xlsx', '.xls', '.csv'].includes(ext)) {
        const workbook = XLSX.readFile(filePath);
        let text = '';
        workbook.SheetNames.forEach(sheetName => {
            const sheet = workbook.Sheets[sheetName];
            text += XLSX.utils.sheet_to_csv(sheet) + '\n\n';
        });
        return text;
    }

    if (['.html', '.htm'].includes(ext)) {
        const html = await fs.readFile(filePath, 'utf-8');
        return html.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim();
    }

    if (ext === '.json') {
        const content = await fs.readFile(filePath, 'utf-8');
        const json = JSON.parse(content);
        return JSON.stringify(json, null, 2);
    }

    if (ext === '.rtf') {
        const content = await fs.readFile(filePath, 'utf-8');
        return content.replace(/\\[a-z]{1,32}(-?\d{1,10})?[ ]?|\\'[0-9a-f]{2}|[{}]|\\\n|\r\n/gi, '')
            .replace(/\s+/g, ' ').trim();
    }

    if (ext === '.xml') {
        return await fs.readFile(filePath, 'utf-8');
    }

    const codeExts = ['.js', '.py', '.java', '.cpp', '.c', '.cs', '.go', '.rs',
        '.php', '.rb', '.swift', '.kt', '.ts', '.jsx', '.tsx'];
    if (codeExts.includes(ext)) {
        return await fs.readFile(filePath, 'utf-8');
    }

    const content = await fs.readFile(filePath, 'utf-8');
    if (content.match(/[\x00-\x08\x0E-\x1F]/)) {
        throw new Error(`Unsupported binary file type: ${ext}`);
    }
    return content;
}

async function processDocument(filePath, chunkLength = CHUNK_LENGTH) {
    const text = await extractText(filePath);
    const chunks = semanticChunk(text, chunkLength);

    if (chunks.length === 0) return 0;

    const embeddings = await getEmbeddings(chunks);
    const ids = chunks.map((_, i) => `${path.basename(filePath)}_chunk_${i}_${Date.now()}`);
    const metadatas = chunks.map((_, i) => ({
        source: path.basename(filePath),
        chunk_index: i,
        chunk_length: chunkLength
    }));

    if (useInMemory) {
        vectorStore.documents.push(...chunks);
        vectorStore.embeddings.push(...embeddings);
        vectorStore.metadatas.push(...metadatas);
        vectorStore.ids.push(...ids);
    } else {
        await collection.add({
            ids,
            embeddings,
            documents: chunks,
            metadatas
        });
    }

    return chunks.length;
}

app.post('/upload', upload.array('files'), async (req, res) => {
    try {
        if (!req.files || req.files.length === 0) {
            return res.status(400).json({ error: 'No files uploaded' });
        }

        const results = [];
        for (const file of req.files) {
            try {
                const chunksCount = await processDocument(file.path);
                results.push({
                    filename: file.originalname,
                    chunks: chunksCount
                });
            } catch (error) {
                results.push({
                    filename: file.originalname,
                    error: error.message
                });
            }
        }

        res.json({
            message: 'Files processed',
            files: results
        });
    } catch (error) {
        console.error('Upload error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/prompt', async (req, res) => {
    try {
        const { query } = req.body;

        if (!query) {
            return res.status(400).json({ error: 'Query is required' });
        }

        const queryEmbedding = await getEmbeddings([query]);
        let context;

        if (useInMemory) {
            const similarities = vectorStore.embeddings.map((emb, idx) => ({
                index: idx,
                similarity: cosineSimilarity(queryEmbedding[0], emb)
            }));

            similarities.sort((a, b) => b.similarity - a.similarity);
            const topResults = similarities.slice(0, 5);
            context = topResults.map(r => vectorStore.documents[r.index]).join('\n\n');
        } else {
            const results = await collection.query({
                queryEmbeddings: [queryEmbedding[0]],
                nResults: 5
            });
            context = results.documents[0].join('\n\n');
        }

        const model = genAI.getGenerativeModel({ model: LLM_MODEL_NAME });
        const prompt = `Context:\n${context}\n\nQuestion: ${query}\n\nProvide a clear, well-formatted answer based on the context. Use proper paragraphs and formatting for readability. output in markdown format.`;

        const result = await model.generateContent(prompt);
        const answer = result.response.text();

        res.json({
            query,
            answer
        });
    } catch (error) {
        console.error('Prompt error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/rechunk', async (req, res) => {
    try {
        const { chunk_length } = req.body;

        if (!chunk_length || chunk_length <= 0) {
            return res.status(400).json({ error: 'Valid chunk_length is required' });
        }

        if (useInMemory) {
            vectorStore = {
                documents: [],
                embeddings: [],
                metadatas: [],
                ids: []
            };
        } else {
            await chromaClient.deleteCollection({ name: 'rag_documents' });
            await initCollection();
        }

        const files = await fs.readdir(RAG_DATA_DIR);
        const results = [];

        for (const file of files) {
            const filePath = path.join(RAG_DATA_DIR, file);
            const stats = await fs.stat(filePath);

            if (stats.isFile()) {
                try {
                    const chunksCount = await processDocument(filePath, chunk_length);
                    results.push({
                        filename: file,
                        chunks: chunksCount
                    });
                } catch (error) {
                    results.push({
                        filename: file,
                        error: error.message
                    });
                }
            }
        }

        res.json({
            message: 'Documents rechunked successfully',
            chunk_length,
            files: results
        });
    } catch (error) {
        console.error('Rechunk error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.get('/health', (req, res) => {
    res.json({ status: 'ok' });
});

async function startServer() {
    try {
        await fs.mkdir(RAG_DATA_DIR, { recursive: true });
        await initCollection();

        app.listen(PORT, () => {
            console.log(`RAG Server running on port ${PORT}`);
            console.log(`Storage: ${useInMemory ? 'In-Memory' : 'ChromaDB'}`);
            console.log(`Chunk length: ${CHUNK_LENGTH}`);
            console.log(`Data directory: ${RAG_DATA_DIR}`);
            console.log(`Embedding model: ${EMBED_MODEL_NAME}`);
            console.log(`LLM model: ${LLM_MODEL_NAME}`);
        });
    } catch (error) {
        console.error('Failed to start server:', error);
        process.exit(1);
    }
}

startServer();