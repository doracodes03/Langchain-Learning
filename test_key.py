import os
from dotenv import load_dotenv, find_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

try:
    load_dotenv(find_dotenv())
    if "GEMINI_API_KEY" in os.environ and "GOOGLE_API_KEY" not in os.environ:
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

    prompt = ChatPromptTemplate.from_messages([("system", "You are a helpful assistant."), ("user", "{question}")])
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
    chain = prompt | llm | StrOutputParser()
    res = chain.invoke({"question": "Say exactly 'OK'"})
    
    with open("test_out.txt", "w") as f:
        f.write("SUCCESS: " + res)
except Exception as e:
    with open("test_out.txt", "w") as f:
        f.write("ERROR: " + str(e))
