from PyPDF2 import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
import streamlit as st


def read_pdf(file_path):
    reader = PdfReader(file_path)
    full_text = ''
    for page in reader.pages:
        full_text += page.extract_text()
    return full_text

def chunk_text(text, chunk_size=500, overlap=50):
    # Simple sliding window chunking
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


# Initialize ChromaDB & embedding model
client = chromadb.Client()
collection = client.get_or_create_collection('bye_laws_chunks')
embedder = SentenceTransformer('all-MiniLM-L6-v2')  # Small, but effective embedding model

# Prepare PDF for chunk insertion
pdf_path = 'bye_laws.pdf'  # replace with actual file path
text = read_pdf(pdf_path)
chunks = chunk_text(text)

# Embedding & Storing in ChromaDB
for idx, chunk in enumerate(chunks):
    embedding = embedder.encode(chunk).tolist()
    collection.upsert(ids=[str(idx)], embeddings=[embedding], documents=[chunk])





groq_api_key = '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'  # Set your Groq API Key
groq_client = Groq(api_key=groq_api_key)

def groq_generate(prompt):
    response = groq_client.chat.completions.create(
        model="llama3-70b-8192",  # Or your preferred model
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
def semantic_retrieve(query, k=3):
    query_embedding = embedder.encode(query).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    return [doc for doc in results['documents'][0]]

def rag_answer(user_query):
    top_chunks = semantic_retrieve(user_query)
    context = "\n\n".join(top_chunks)
    prompt = f"Given the following BYE-LAWS content:\n{context}\n\nAnswer this question directly for a housing society member in Dombivli, India:\n{user_query}"
    answer = groq_generate(prompt)
    return answer



st.title("Ask your Society BYE-LAWS (RAG-QA Demo)")

user_question = st.text_input("Ask a question about the BYE-LAWS of Cooperative Housing Society:")

if user_question:
    with st.spinner("Generating..."):
        response = rag_answer(user_question)
        st.markdown(f"**Answer:** {response}")
