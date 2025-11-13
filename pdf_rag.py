# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# from langchain_community.vectorstores import FAISS
# from langchain_core.prompts import PromptTemplate
# from langchain_community.document_loaders import PyPDFLoader
# from dotenv import load_dotenv
# load_dotenv()

# loader=PyPDFLoader("C:\\Users\\User\\Downloads\\20240716890312078.pdf")

# transcript_list=loader.load()
# #print(transcript_list)
# transcript = " ".join([chunks.page_content for chunks in transcript_list])
# #print(transcript)


# spliter= RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
# chunks=spliter.create_documents([transcript])
# #print(chunks)

# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# vector_store = FAISS.from_documents(chunks, embeddings)


# retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
# retriever.invoke('who is ananda')
# #print(result)


# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
# prompt = PromptTemplate(
#     template="""
#       You are a helpful assistant.
#       Answer ONLY from the provided transcript context.
#       If the context is insufficient, just say you don't know.

#       {context}
#       Question: {question}
#     """,
#     input_variables = ['context', 'question']
# )


# #question          = "is the topic of Ananda discussed in this pdf? if yes then what was discussed"
# #retrieved_docs    = retriever.invoke(question)

# #context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

# #final_prompt = prompt.invoke({"context": context_text, "question": question})

# #answer = llm.invoke(final_prompt)
# #print(answer.content)

# from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
# from langchain_core.output_parsers import StrOutputParser

# def format_docs(retrieved_docs):
#   context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
#   return context_text


# parallel_chain = RunnableParallel({
#     'context': retriever | RunnableLambda(format_docs),
#     'question': RunnablePassthrough()
# })

# parser = StrOutputParser()
# main_chain = parallel_chain | prompt | llm | parser
# result=main_chain.invoke('what topic is discussed in this pdf?')
# print(result)





from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

#  simple text cleaning function to remove line breaks, multiple spaces, etc.
def clean_text(text):
    text = text.replace('\n', ' ').replace('\r', ' ')
    return " ".join(text.split())

# Load PDF
loader = PyPDFLoader("C:\\Users\\User\\Downloads\\20240716890312078.pdf")
transcript_list = loader.load()

# clean each page before joining to improve embedding consistency
transcript = " ".join([clean_text(chunk.page_content) for chunk in transcript_list])

#  use token-based splitter instead of character-based one
#     → prevents cutting off mid-sentence and aligns with model token limits
splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=800,     #  slightly reduced for better overlap handling
    chunk_overlap=100
)
chunks = splitter.create_documents([transcript])

# Create embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Create FAISS vector store
vector_store = FAISS.from_documents(chunks, embeddings)

#  Optional improvement (commented out):
# Save the FAISS index to avoid recomputing embeddings every run
# vector_store.save_local("faiss_index")
# To reload later:
# vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

# Create retriever
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# Create LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

#   prompt 
prompt = PromptTemplate(
    template="""
You are a helpful assistant analyzing a document.
Use ONLY the context below to answer the question.
If the context does not contain the answer, say:
"I don’t know based on the provided document."

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=['context', 'question']
)

#  Helper: format retrieved docs into a single text block
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

#  Changed: RunnableParallel structure to run retriever and pass-through in parallel
parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

# Parser for LLM output
parser = StrOutputParser()

#  Changed: simplified chain pipeline using the composable pattern
main_chain = parallel_chain | prompt | llm | parser

# Run query
result = main_chain.invoke("What topic is discussed in this PDF?")
print(result)
