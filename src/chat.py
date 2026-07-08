import streamlit as st
from chromadb import PersistentClient
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from config_loader import load_config
from model_loader import load_model
from rag_pipeline import (
    load_pdfs_from_folder,
    chunk_documents,
    embed_chunks,
)


@st.cache_resource
def initialize_rag(config: dict) -> None:
    """Initialize RAG pipeline with caching"""
    documents = load_pdfs_from_folder()

    if not documents:
        st.warning("No PDF documents found in the data directory.")
        return

    chunks = chunk_documents(documents)

    if not chunks:
        st.warning("No chunks generated from documents.")
        return

    embed_chunks(chunks)
    st.success(f"RAG initialized successfully with {len(chunks)} chunks!")


@st.cache_resource
def get_model_components(config: dict):
    """Load model and tokenizer with caching"""
    return load_model()


def retrieve_context(
    question: str,
    config: dict,
    top_k: int = 5,
) -> str:
    """Retrieve relevant context from vector database"""
    embedding_model = SentenceTransformer(
        config["EMBEDDING_MODEL_ID"]
    )

    embedding = embedding_model.encode(
        question,
        convert_to_numpy=True,
    ).tolist()

    client = PersistentClient(
        path=config["CHROMADB_DIR"],
        settings=Settings(anonymized_telemetry=False),
    )

    collection = client.get_collection("docs")

    results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
    )

    return "\n\n".join(results["documents"][0])


def generate_response(model, tokenizer, prompt: str) -> str:
    """Generate response using the model"""
    messages = [
        {"role": "user", "content": prompt},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=1012)
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
    return response


def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="RAG Chat Assistant",
        page_icon="🤖",
        layout="wide"
    )

    st.title("🤖 RPG Expert Chat Assistant")
    st.markdown("Ask questions about RPG rules and mechanics!")

    # Initialize session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Load configuration
    with st.spinner("Loading configuration..."):
        config = load_config()

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask your question about RPG rules..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Initialize RAG and model on first message
        if "initialized" not in st.session_state:
            with st.spinner("Initializing RAG pipeline (this may take a minute)..."):
                initialize_rag(config)
                model, tokenizer = get_model_components(config)
                st.session_state.model = model
                st.session_state.tokenizer = tokenizer
                st.session_state.initialized = True
        else:
            model = st.session_state.model
            tokenizer = st.session_state.tokenizer

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Retrieve context
                context = retrieve_context(prompt, config)

                # Build prompt
                full_prompt = f"""
                # ROLE
                    You are an role playing game expert.

                    Always prioritize the retrieved context when answering.

                    If the answer cannot be found in the retrieved context,
                    use your own knowledge but clearly indicate that the information
                    was not found in the documents.

                    Be concise, accurate and well-structured.

                # CONTEXT

                The following text was retrieved from a document database.

                {context}

                # TASK

                Answer the user's request, using the retrieved context as the primary source.
                
                The user's request can be a question or a request like 'Explaing this...', 'Resume this..' for example.

                If the context contains only part of the answer:
                - Complete the answer using your own knowledge.
                - Clearly indicate which information comes from your own knowledge.

                If the context does not contain the answer:
                - State that the information was not found in the retrieved documents.
                - Then answer using your general knowledge.

                # USER REQUEST

                {prompt}

                # OUTPUT

                Produce:
                1. A complete answer.
                2. A well-structured explanation.
                3. Bullet points or numbered lists when appropriate.
                4. Markdown formatting.

                # CHECKLIST

                Before answering, verify:
                - The retrieved context was analyzed.
                - Information from multiple retrieved passages was combined when relevant.
                - No facts were invented as if they came from the documents.
                - The answer is complete and detailed.
                - The response directly answers the user's question.
                """

                # Generate and display response
                response = generate_response(model, tokenizer, full_prompt)
                st.markdown(response)

        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

    # Sidebar with additional information
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This is a RAG (Retrieval-Augmented Generation) chat assistant for RPG rules and mechanics.
        
        **Features:**
        - Retrieves relevant information from PDF documents
        - Uses Qwen 2.5-1.5B-Instruct model for responses
        - Context-aware answers with citation of sources
        
        **Model:** Qwen2.5-1.5B-Instruct
        **Embeddings:** all-MiniLM-L6-v2
        """)

        st.header("Chat Controls")
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()