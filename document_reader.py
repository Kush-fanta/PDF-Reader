import streamlit as st
import os
from operator import itemgetter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
import tempfile
import traceback


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "baidu/ernie-5.5-flash-preview:free"
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-8b:free"


def get_secret(name):
    """Read a value from Streamlit secrets, falling back to environment variables."""
    try:
        value = st.secrets.get(name)
    except Exception:  # st.secrets raises when no secrets.toml exists
        value = None
    return value or os.getenv(name)


def describe_api_error(exc: Exception) -> str | None:
    """Plain-language message for common OpenRouter/API failures, or None if it's something else.

    Also checks the exception's direct cause/context, in case the API error was wrapped (e.g. by LangGraph).
    """
    for err in (exc, exc.__cause__, exc.__context__):
        if err is None:
            continue
        status = getattr(err, "status_code", None) or getattr(getattr(err, "response", None), "status_code", None)
        name = type(err).__name__
        if status == 429 or "RateLimit" in name:
            return ("The AI service is busy right now: the shared free quota has been used up. "
                    "Please try again in a few minutes, or paste your own OpenRouter API key in the sidebar.")
        if status in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
            return "The OpenRouter API key was rejected. Check the key in the sidebar or the app's secrets."
        if status == 402 or "InsufficientCredits" in name:
            return "The OpenRouter account is out of credits for this model. Try again later or use your own key."
        if status in (502, 503) or "APIConnection" in name or "APITimeout" in name or "InternalServer" in name:
            return "The AI service didn't respond. Please try again in a moment."
    return None


@st.cache_resource
def get_llm(api_key, model):
    return ChatOpenAI(model=model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0.7)


@st.cache_resource
def get_embeddings(api_key, model):
    # check_embedding_ctx_length=False sends raw strings; otherwise tiktoken token IDs
    # are sent, which non-OpenAI embedding models reject.
    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},  # plain float vectors; widest OpenRouter provider support
    )


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever, llm, prompt):
    """{"input": question} -> {"input", "context": [Document], "answer": str}"""
    answer_chain = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
        | prompt
        | llm
        | StrOutputParser()
    )
    return RunnableParallel(
        input=itemgetter("input"),
        context=itemgetter("input") | retriever,
    ).assign(answer=answer_chain)


# ✅ Streamlit app
st.title("PDF Question Answering with OpenRouter")

LLM_MODEL = get_secret("OPENROUTER_MODEL") or DEFAULT_LLM_MODEL
EMBED_MODEL = get_secret("OPENROUTER_EMBED_MODEL") or DEFAULT_EMBED_MODEL

# ✅ API key: Streamlit secrets / environment first, sidebar input as fallback
# The app's own key (secrets / env) is the default; a key typed in the sidebar overrides it.
default_api_key = get_secret("OPENROUTER_API_KEY")
st.sidebar.subheader("API Key")
user_api_key = st.sidebar.text_input(
    "OpenRouter API Key (optional)" if default_api_key else "Enter your OpenRouter API Key",
    type="password",
    help="Optional: use your own key. Leave empty to use the app's built-in key." if default_api_key else None,
).strip()
openrouter_api_key = user_api_key or default_api_key
if user_api_key:
    st.sidebar.caption("Using your OpenRouter API key.")
elif default_api_key:
    st.sidebar.caption("Using the app's built-in OpenRouter key.")

# ✅ Check if the API key is provided
if not openrouter_api_key:
    st.warning("Please enter your OpenRouter API key in the sidebar (or add it to Streamlit secrets) to proceed.")
    st.stop()  # Stop the app if the API key is not provided

# ✅ Initialize the LLM and embeddings (OpenRouter)
try:
    llm = get_llm(openrouter_api_key, LLM_MODEL)
    embeddings = get_embeddings(openrouter_api_key, EMBED_MODEL)
except Exception as e:
    st.error(f"Failed to initialize OpenRouter clients: {e}")
    st.stop()

# ✅ Define the prompt template
prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.
    <context>
    {context}
    <context>
    Question:{input}
    """
)

# ✅ Function to create vector embeddings from a PDF file
def create_vector_embeddings(pdf_file):
    """Embed the PDF into a FAISS index in session state. Returns True on success."""
    try:
        # Save the uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf_file.getvalue())
            tmp_file_path = tmp_file.name

        # Load the PDF file
        loader = PyPDFLoader(tmp_file_path)
        docs = loader.load()

        # Split the documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        final_documents = text_splitter.split_documents(docs)

        # Convert document text into a list before passing to FAISS
        texts = [doc.page_content for doc in final_documents]

        # Store embeddings in FAISS
        vectors = FAISS.from_texts(texts, embeddings)

        # Save in session state
        st.session_state.vectors = vectors
        st.session_state.final_documents = final_documents

        os.unlink(tmp_file_path)  # Cleanup temp file
        return True
    except Exception as e:
        api_msg = describe_api_error(e)
        if api_msg:
            st.warning(api_msg)
            return False
        st.error(f"Failed to create vector embeddings: {e}")
        st.stop()

# ✅ File uploader
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

# ✅ Button to create vector embeddings
if uploaded_file and st.button("Create Vector Embeddings"):
    if create_vector_embeddings(uploaded_file):
        st.write("✅ Vector Database is ready!")

# ✅ User input for questions
user_prompt = st.text_input("Enter your question about the document")

# ✅ Process the question if vector database is ready
if user_prompt and "vectors" in st.session_state:
    retriever = st.session_state.vectors.as_retriever()
    retrieval_chain = build_rag_chain(retriever, llm, prompt)

    # ✅ Get the response
    try:
        response = retrieval_chain.invoke({'input': user_prompt})
    except Exception as e:
        api_msg = describe_api_error(e)
        if api_msg:
            st.warning(api_msg)
        else:
            st.error(f"Failed to answer the question: {e}")
            with st.expander("Technical details"):
                st.code(traceback.format_exc())
    else:
        st.write("Answer:", response['answer'])

        # ✅ Display document similarity search results
        with st.expander("Document Similarity Search"):
            for i, doc in enumerate(response['context']):
                st.write(f"Document {i+1}:")
                st.write(doc.page_content)
                st.write("-------------------------------")