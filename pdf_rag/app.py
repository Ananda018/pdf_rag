import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

#Load environment variables (OpenAI key)
load_dotenv()


#  Cache PDF → Embeddings → FAISS

@st.cache_resource(show_spinner=False)
def load_pdf_index():
    PDF_PATH = "document.pdf"  # file inside repo
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    text = " ".join([doc.page_content.replace('\n', ' ') for doc in docs])

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.create_documents([text])

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    return retriever

retriever = load_pdf_index()


#  LLM & Prompt setup

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

prompt = PromptTemplate(
    template=(
        "You are a helpful assistant. Use ONLY this context to answer.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    ),
    input_variables=["context", "question"]
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})
main_chain = parallel_chain | prompt | llm | StrOutputParser()


#  Streamlit UI

st.set_page_config(page_title="Chat with PDF", page_icon="📘", layout="centered")

st.title("📘 Chat with Our Document")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask about the document..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = main_chain.invoke(question)
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
