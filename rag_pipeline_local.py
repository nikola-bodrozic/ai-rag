import os
import config_utils as cu
import ollama
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# SQLite database connection string for persistent chat history
DB_PATH = "sqlite:///chat_history.db"

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Returns SQLite-backed chat message history for the given session ID."""
    return SQLChatMessageHistory(
        session_id=session_id, 
        connection=DB_PATH
    )

def find_image_in_documents(query: str) -> str:
    """Checks if the user is asking about an image file inside the documents folder."""
    if not os.path.exists(cu.DOCS_FOLDER):
        return None
    
    valid_extensions = (".png", ".jpg", ".jpeg")
    for file in os.listdir(cu.DOCS_FOLDER):
        if file.lower().endswith(valid_extensions):
            if file.lower() in query.lower() or "image" in query.lower() or "picture" in query.lower() or "photo" in query.lower():
                return os.path.join(cu.DOCS_FOLDER, file)
    return None

def main():
    try:
        client = QdrantClient(url="http://localhost:6333")
        embeddings = OllamaEmbeddings(model=cu.EMBEDDING_MODEL)
        
        # Ensure collection exists
        if not cu.ensure_collection(client):
            print("❌ Failed to ensure collection exists. Exiting.")
            return
        
        # Sync documents
        cu.sync_documents(client, embeddings)
        
        # Create vector store once and reuse it
        vector_store = QdrantVectorStore(
            client=client, 
            collection_name=cu.COLLECTION_NAME, 
            embedding=embeddings
        )
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        
        # Using llava for unified text RAG + vision support
        llm = ChatOllama(model="llava")
        
        # 1. Setup History-Aware Retriever
        context_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        context_q_prompt = ChatPromptTemplate.from_messages([
            ("system", context_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, context_q_prompt
        )
        
        # 2. Setup Question-Answering Chain
        qa_system_prompt = (
            "You are a helpful assistant. Answer using this context:\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        
        # 3. Wrap with Message History Management (backed by SQLite)
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )
        
        print("\n🚀 LOCAL HYBRID RAG + VISION SYSTEM READY")
        print(f"📚 Document folder: {cu.DOCS_FOLDER}")
        print(f"💾 Index file: {cu.INDEX_FILE}")
        print(f"🗄️ Chat DB: chat_history.db")
        print(f"👁️ Model: llava (Multimodal & Text RAG Active)")
        print("Type 'exit' or 'quit' to stop\n")
        
        session_id = "default_user_session"
        config = {"configurable": {"session_id": session_id}}
        
        while True:
            try:
                question = input("🙋 Question: ").strip()
                if question.lower() in ['exit', 'quit']:
                    break
                if not question:
                    print("⚠️ Please enter a question.")
                    continue
                
                print("💭 Thinking...")
                
                # Check if an image file matches the request
                image_path = find_image_in_documents(question)
                
                if image_path:
                    print(f"🖼️ Found matching image: {image_path}")
                    
                    # Use native ollama client for stable vision processing with llava
                    response = ollama.chat(
                        model='llava',
                        messages=[{
                            'role': 'user',
                            'content': question,
                            'images': [image_path]
                        }]
                    )
                    print(f"🤖 Answer: {response['message']['content']}\n")
                else:
                    # Standard text RAG flow via conversational chain
                    response = conversational_rag_chain.invoke(
                        {"input": question}, 
                        config
                    )
                    print(f"🤖 Answer: {response['answer']}\n")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                continue
                
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        return

if __name__ == "__main__":
    main()