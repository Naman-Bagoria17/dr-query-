from flask import Flask, render_template, jsonify, request
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from src.prompt import *
import os
import json


app = Flask(__name__)

load_dotenv()

PINECONE_API_KEY=os.environ.get('PINECONE_API_KEY')

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

embeddings = download_hugging_face_embeddings()

index_name = "medical-chatbot" 
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k":3})

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)



@app.route("/")
def index():
    return render_template('chat.html')



@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    api_key = request.form.get("api_key", "").strip()
    history_raw = request.form.get("history", "[]")
    
    if not api_key:
        return "Please enter your OpenAI API key to use the chatbot.", 400

    try:
        try:
            history_data = json.loads(history_raw)
        except Exception:
            history_data = []

        chat_history = []
        for msg_dict in history_data:
            role = msg_dict.get("role")
            content = msg_dict.get("content", "")
            if role == "user":
                chat_history.append(HumanMessage(content=content))
            elif role == "assistant":
                chat_history.append(AIMessage(content=content))

        print("Chat History received on server:", chat_history)

        chatModel = ChatOpenAI(
            model="gpt-4o",
            api_key=api_key
        )

        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        history_aware_retriever = create_history_aware_retriever(
            chatModel, retriever, contextualize_q_prompt
        )

        question_answer_chain = create_stuff_documents_chain(chatModel, prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        
        response = rag_chain.invoke({"input": msg, "chat_history": chat_history})
        return str(response["answer"])
    except Exception as e:
        error_msg = str(e)
        if "AuthenticationError" in error_msg or "invalid_api_key" in error_msg or "Incorrect API key" in error_msg:
            return "Authentication Error: The provided OpenAI API key is invalid or could not be verified.", 400
        return "An error occurred while processing your request with OpenAI.", 500



if __name__ == '__main__':
    app.run(host="0.0.0.0", port= 8080, debug= True)
