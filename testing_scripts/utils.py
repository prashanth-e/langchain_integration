

from langchain_community.llms import ollama

from langchain.prompts import PromptTemplate

def get_llm():

    return  ollama.Ollama(
    base_url="http://127.0.0.1:11434",
    model="llama3.2" , # must match output of `ollama list   
    temperature=0.7)


template = """You are a helpful assistant. Use the provided context and chat history to answer the question.
                        Consider Chat History before answering the question, get only chat history related answers from context.
                        Each piece of context starts with its fileName 
                        Each piece of context contains chunk_id in square brackets after the fileName.
                        Cite the source of **each distinct fact** using the fileName and chunk_id reference in square brackets (e.g., [filename.pdf-0]).
 
                        If multiple facts come from different chunks, cite each one separately in the answer.
                        Do not return in markdown format. Return plain string.
                        Strictly Answer should be returned based on the context provided. If not present return as Context not available.
 
 
                        Context:
                        {context}
 
                        Question:
                        {question}
 
                        Answer with inline citations:"""



custom_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=template)

