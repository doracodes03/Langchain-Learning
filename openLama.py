from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import streamlit as st
import os
from dotenv import load_dotenv, find_dotenv

# 1. Load the variables from the .env file into os.environ
load_dotenv(find_dotenv(), override=True)
os.environ["LANGCHAIN_TRACING_V2"] = "true"

# Only attempt to set the environment variable if getenv actually finds one
# This prevents the "TypeError" that causes Streamlit to blank out!
langchain_key = os.getenv("LANGCHAIN_API_KEY")
if langchain_key is not None:
    os.environ["LANGCHAIN_API_KEY"] = langchain_key

#prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Respond to the user query"),
    ("user", "Question: {question}")
])

#output parser
output_parser = StrOutputParser()

#ollama llm -> Notice we are using Ollama() now, NOT ChatGoogleGenerativeAI()!
llm = Ollama(model="llama3.2", temperature=0)

#chain
chain = prompt | llm | output_parser

#streamlit ui
st.title("Chatbot with Langchain and Ollama 🦙")
user_input = st.text_input("Ask a question")

if st.button("Send"):
    if user_input:
        with st.spinner("Thinking..."):
            try:
                # Streamlit has a built-in st.write_stream that makes streaming generated text super easy!
                st.write_stream(chain.stream({"question": user_input}))
            except Exception as e:
                st.error(f"Error connecting to Ollama! Make sure the Ollama app is running on your computer. Detailed error: {e}")
    else:
        st.warning("Please enter a question first.")