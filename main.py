from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import torch
import os
import shutil
from paddleocr import PaddleOCR
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sentence_transformers import SentenceTransformer
import faiss
import re
import fitz  # PyMuPDF
from PIL import Image
import numpy as np
import io

# Initialize models
# FIX: Removed 'rec=False' from constructor. Control recognition in .ocr() call instead.
ocr = PaddleOCR(use_angle_cls=True, lang='en', det_db_box_thresh=0.5, det_db_unclip_ratio=2)

flan_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-large")
flan_model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-large", device_map="cpu")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# FastAPI app
app = FastAPI()

# In-memory store for current image processing session
session_data = {"text": "", "chunks": [], "index": None}

# Utility functions
def extract_text_from_image(image_data):
    """
    Extracts text from an image using PaddleOCR.
    image_data can be a file path or a numpy array.
    """
    # rec=True is required to get actual text for your RAG system
    #result = ocr.ocr(image_data, cls=True, rec=True)
    #result = ocr.ocr(image_data, rec=True)
    result = ocr.ocr(image_data)
    
    if not result or result[0] is None:
        return ""
    
    # Correctly parse the PaddleOCR nested list structure: [ [[box], (text, score)], ... ]
    extracted_lines = []
    for line in result[0]:
        text_content = line[1][0]
        confidence = line[1][1]
        if confidence > 0.60:  # Adjusted threshold to 0.60 to be more inclusive for documents
            extracted_lines.append(text_content)
            
    return ' '.join(extracted_lines)

def preprocess_text(text):
    return re.sub(r"\n{2,}", "\n", text).strip()

def chunk_text(text, chunk_size=512, overlap=100):
    tokens = flan_tokenizer(text, return_tensors="pt")["input_ids"][0]
    chunks = []
    for i in range(0, len(tokens), chunk_size - overlap):
        chunk_tokens = tokens[i : i + chunk_size]
        chunks.append(flan_tokenizer.decode(chunk_tokens, skip_special_tokens=True))
    return chunks

def build_faiss_index(text_chunks):
    if not text_chunks:
        return None, []
    embeddings = embed_model.encode(text_chunks, convert_to_numpy=True)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, text_chunks

def retrieve_relevant_chunks(query, index, text_chunks, top_k=2):
    if index is None:
        return []
    query_embedding = embed_model.encode([query], convert_to_numpy=True)
    _, indices = index.search(query_embedding, top_k)
    return [text_chunks[idx] for idx in indices[0] if 0 <= idx < len(text_chunks)]

def extract_answer(context, question):
    input_text = f"context: {context} question: {question}"
    inputs = flan_tokenizer(input_text, return_tensors="pt", truncation=True, max_length=1024)
    outputs = flan_model.generate(**inputs, max_new_tokens=200)
    return flan_tokenizer.decode(outputs[0], skip_special_tokens=True)

# Routes
@app.post("/upload-Document/")
async def upload_document(file: UploadFile = File(...)):
    pdf_path = f"temp_{file.filename}"
    with open(pdf_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                pix = page.get_pixmap(dpi=300)
                image_bytes = pix.tobytes("png")
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                image_np = np.array(image)
                
                page_text = extract_text_from_image(image_np)
                text += page_text + "\n"
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

    text = preprocess_text(text)
    chunks = chunk_text(text)
    index, chunks = build_faiss_index(chunks)

    session_data.update({"text": text, "chunks": chunks, "index": index})

    return {"message": "PDF processed", "text_length": len(text), "ocr_text": text[:500] + "..."}

@app.post("/upload-Image/")
async def upload_image(file: UploadFile = File(...)):
    image_path = f"temp_{file.filename}"
    with open(image_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        text = extract_text_from_image(image_path)
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

    text = preprocess_text(text)
    chunks = chunk_text(text)
    index, chunks = build_faiss_index(chunks)

    session_data.update({"text": text, "chunks": chunks, "index": index})

    return {"message": "Image processed", "text_length": len(text), "ocr_text": text}

@app.post("/ask/")
async def ask_question(question: str = Form(...)):
    if not session_data["text"]:
        return JSONResponse(status_code=400, content={"error": "No document uploaded or OCR failed."})

    relevant_chunks = retrieve_relevant_chunks(question, session_data["index"], session_data["chunks"])
    context = "\n".join(relevant_chunks)
    answer = extract_answer(context, question)
    return {"question": question, "answer": answer}
