from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Eres un desarrollador senior conciso y directo."),
        ("human", "{input}"),
    ]
)

chain = prompt | llm
response = chain.invoke({"input": "Dame 3 razones para usar LCEL en LangChain."})
print(response.content)


def main():
    information = """ ¿Por Qué Elegir Rubber Shock?
Componentes de precisión ingeniera para el sistema de suspensión de tu vehículo.

Diseñado para un Mejor Ajuste
Disponible en múltiples tamaños para coincidir con el espacio de tu resorte helicoidal para un rendimiento óptimo.

Soporta el Resorte Helicoidal
Ayuda a mantener la compresión adecuada del resorte y reduce el impacto en baches.

Instalación Fácil
Simple de instalar en 5 minutos sin herramientas especializadas o asistencia profesional.

Kit Completo
Incluye 2 piezas Rubber Shock por paquete, listos para instalar en tu vehículo."""


    summary_template = """
given the information {information}, answer the following questions:
1. A short summary of the information.
2. Two interesting facts about the information.
"""

    summary_prompt_template = ChatPromptTemplate.from_template(summary_template)

    llm = ChatGoogleGenerativeAI(
        temperature=0.2,
        model="gemini-3.5-flash-lite",
    )
    chain = summary_prompt_template | llm
    response = chain.invoke({"information": information})
    print(response.content)


main()