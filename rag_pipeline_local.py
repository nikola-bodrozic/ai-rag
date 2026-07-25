import config_utils as cu
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# In-memory session store for chat histories
# (Tip: Replace with SQLChatMessageHistory if you want MySQL persistence)
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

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
        
        llm = OllamaLLM(model="gemma2:2b")
        
        # 1. Setup History-Aware Retriever (reformulates follow-up questions using chat history)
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
        
        # 3. Wrap with Message History Management
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )
        
        print("\n🚀 LOCAL RAG SYSTEM WITH CHAT MEMORY READY (Shared Collection)")
        print(f"📚 Document folder: {cu.DOCS_FOLDER}")
        print(f"💾 Index file: {cu.INDEX_FILE}")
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