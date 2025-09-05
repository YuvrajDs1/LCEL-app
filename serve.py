from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langserve import add_routes
import os
from dotenv import load_dotenv

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

model = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=groq_api_key,
    temperature=0  # Ensures deterministic translations
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a translation engine. Translate the text into {language}. "
        "Respond ONLY with the translated text, nothing else."
    ),
    ("user", "{text}")
])

parser = StrOutputParser()
chain = prompt | model | parser

app = FastAPI(
    title="LangChain Translation API",
    version="1.0",
    description="API for language translation using LangChain and Groq"
)

add_routes(app, chain, path="/chain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)
