from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un desarrollador senior conciso y directo."),
    ("human", "{input}"),
])

chain = prompt | llm
response = chain.invoke({"input": "Dame 3 razones para usar LCEL en LangChain."})
print(response.content)