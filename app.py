from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import streamlit as st
import os
from dotenv import load_dotenv, find_dotenv

# 1. Load the variables from the .env file into os.environ
load_dotenv(find_dotenv(), override=True)

# Fallback: if you named it GEMINI_API_KEY in your .env, use that as the GOOGLE_API_KEY
if "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

os.environ["LANGCHAIN_TRACING_V2"] = "true"

## Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Respond to the user query"),
    ("user", "Question: {question}")
])

## Output Parser
output_parser = StrOutputParser()

## GEMINI LLM
# We use gemini-1.5-flash which is very fast and has a great free tier!
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

## Chain
chain = prompt | llm | output_parser

## Streamlit UI
st.title("Chatbot with Langchain and Gemini ♊")
user_input = st.text_input("Ask a question")

if st.button("Send"):
    if user_input:
        response = chain.invoke({"question": user_input})
        st.write(response)
    else:
        st.warning("Please enter a question first.")