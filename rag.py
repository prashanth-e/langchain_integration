
from langchain_community.document_loaders import PyMuPDFLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter

# from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

from utils import get_llm,custom_prompt


from langchain.chains import RetrievalQA

def load_and_split_pdf(doc_path):
    # ---- STEP 1: Load PDF and  Split Text into Chunks ----
    
    # Load the PDF document
    loader = PyMuPDFLoader(doc_path)
    docs = loader.load()
    print(f'Loaded {len(docs)} documents')
    # Split the text into smaller chunks for better processing
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=20)
    splits = text_splitter.split_documents(docs) # <class 'langchain_core.documents.base.Document'>
    print(f'Split documents :{len(splits)}, {type(splits)}')

    for i, split in enumerate(splits):
        split.metadata['chunk_id'] = i +1  
        split.metadata['fileName'] = doc_path.split('/')[-1]  
        formatted_chunk = f"{split.page_content}\nChunk ID: {split.metadata['chunk_id']}\nFile Name: {split.metadata['fileName']}"
        split.page_content = formatted_chunk  
    
    return splits

def create_embeddings():
    # ---- STEP 2: Create Embeddings ----
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={'device': "cpu"})
    print("type of embeddings :", type(embeddings))
    
    return embeddings


def load_or_create_vector_store(splits, embeddings, index_path="faiss_index"):
    if os.path.exists(index_path):
        print("Loading existing FAISS index...")
        vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        print("Creating new FAISS index...")
        vectorstore = FAISS.from_documents(splits, embeddings)
        vectorstore.save_local(index_path)

    retriever = vectorstore.as_retriever(search_type="similarity")
    
    return retriever


def build_rag_chain():
    doc_path="./docs/S9_Guideline.pdf"
    index_path="faiss_index"
    splits = load_and_split_pdf(doc_path)
    embeddings = create_embeddings()
    retriever = load_or_create_vector_store(splits, embeddings, index_path=index_path)

    qa_chain = RetrievalQA.from_chain_type(
        llm=get_llm(),
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": custom_prompt},
        return_source_documents=True,
    )
    return qa_chain
