
from langchain_community.document_loaders import PyMuPDFLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter

# from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_huggingface import HuggingFaceEmbeddings

from datetime import datetime

import streamlit as st

from gtts import gTTS

# from  tempfile import NamedTemporaryFile

import tempfile
from langchain_community.vectorstores import FAISS

from langchain_llm_integration import qa_chain_from_llm_and_retriever
import os



doc_path = f"./docs/S9_Guideline.pdf"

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
    embeddings1 = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={'device': "cpu"})
    print("type of embeddings :", type(embeddings1))
    
    return embeddings1


def load_or_create_vector_store(splits, embeddings1, index_path="faiss_index"):
    if os.path.exists(index_path):
        print("Loading existing FAISS index...")
        vectorstore1 = FAISS.load_local(index_path, embeddings1, allow_dangerous_deserialization=True)
    else:
        print("Creating new FAISS index...")
        vectorstore1 = FAISS.from_documents(splits, embeddings1)
        vectorstore1.save_local(index_path)

    return vectorstore1

def create_vector_store(splits):
    # ---- STEP 3: Embed with HuggingFace ----
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={'device': "cpu"})
    print("type of embeddings :", type(embeddings))

    # ---- STEP 4: Create FAISS Vector Store ----
    vectorstore = FAISS.from_documents(splits, embeddings)
    print("Vectorstore index size:", vectorstore.index.ntotal)
    print("Vectorstore index dimension:", vectorstore.index.d)

    # Save the vector store to disk
    vectorstore.save_local("faiss_index")
    
    return vectorstore

def retrieve_documents(vectorstore):
    # ---- STEP 5: Create a Retriever ----
    retriever = vectorstore.as_retriever(search_type="similarity")
    
    return retriever


if __name__ == "__main__":
    try:
        print("Execution started...", datetime.now())
        st.title("📚 PDF Q&A using LangChain + HuggingFace + FAISS")
        splits=load_and_split_pdf(doc_path)
        # Language selection
        lang = st.selectbox("Choose language for audio:", ["en", "es", "fr", "de", "hi","te"])

        st.write(f"✅ Loaded and split into {len(splits)} chunks.")
        # print("PDF loaded and split successfully.")

        # vectorstore = create_vector_store(splits)
        print("Vector store created successfully.")
        
        # retriever = retrieve_documents(vectorstore)
        embeddings1 = create_embeddings()
        print("Embeddings created successfully.")
        vectorstore1 = load_or_create_vector_store(splits, embeddings1)
        print("Vector store loaded or created successfully.")
        retriever1 = vectorstore1.as_retriever(search_type="similarity")

        qa_chain = qa_chain_from_llm_and_retriever(retriever1)
         # Ask Question
        query = st.text_input("Ask a question about the PDF:", placeholder="e.g., Summarize the book")

        if query:
            with st.spinner("Thinking..."):
                # ✅ Fix: extract string from dict
    
                answer = qa_chain.invoke(query)
                if isinstance(answer, dict):
                    answer_text = answer.get("answer") or answer.get("result") or str(answer)
                else:
                    answer_text = answer
                st.markdown("### 📖 Answer")
                st.write(answer_text)

                # Debug: Show type to catch issues
                st.markdown(f"**Debug Info:** type(answer) ={type(answer_text)}")


                try:
                    # ✅ Make sure the text is a plain string
                    if not isinstance(answer_text, str):
                        raise ValueError("Answer must be a string")

                    # Generate TTS
                    tts = gTTS(text=answer_text.strip(), lang=lang)

                    # Use a temp file path
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmpfile:
                        temp_path = tmpfile.name

                    tts.save(temp_path)
                    st.audio(temp_path, format="audio/mp3")

                except Exception as e:
                    st.error(f"⚠️ An error occurred during audio generation: {e}")
        

        # query = "Are juvenile animal studies required before including pediatric populations in anticancer drug trials under ICH S9?"
        
        # # query ="summarize the book"
        # answer = qa_chain.invoke(query)
        
        # # query1  = "what is the purpose of ICH S9 guideline?"

        # print("Question:", query)
        # print("Answer:\n", answer["result"])

        # # Optionally print sources used
        # for doc in answer["source_documents"]:

        #     print(f"Source: [{doc.metadata.get('source').split('/')[-1]}-{doc.metadata.get('chunk_number')}]")

        print("\nExecution completed successfully.", datetime.now())
    except Exception as e:
        print(f"An error occurred: {e}")    

        #chunking strt
        #retrviever chunk number
        #



"""
pdf_qa_app/
│
├── app.py                         # 🔹 Entry point for Streamlit UI
│
├── config/
│   └── settings.py                # ⚙️ Configs like model names, paths, device, etc.
│
├── utils/
│   ├── pdf_loader.py              # 📄 Load and split PDFs
│   ├── embeddings.py              # 🔢 Embedding model logic
│   ├── vectorstore.py             # 📦 FAISS vector store logic
│   └── qa_chain.py                # 💬 QA chain creation logic
│
├── data/
│   └── faiss_index/               # 📁 Persisted vector store files (optional)
│
├── requirements.txt               # 📦 Project dependencies
└── README.md                      # 📘 Project overview and instructions

"""