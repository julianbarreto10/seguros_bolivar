from langchain.agents import AgentExecutor, create_react_agent
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader,TextLoader
from langchain.tools import Tool
from langchain.memory import ConversationBufferMemory
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import getpass
import os
import json
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import nltk



def agent_sg():

    os.environ["OPENAI_API_KEY"] = getpass.getpass()
    

    llm = ChatOpenAI(model="gpt-4o-mini")

    loader = DirectoryLoader("Agent_utils", glob="**/*.txt",loader_cls=lambda file_path: TextLoader(file_path, encoding="utf-8"))
    docs = loader.load()



    # 1 y 4 - Ingresos y porcentaje de crédito solicitado
    def ingresos_tool_json(input_str: str) -> str:
        """
        Recibe un JSON con salary y credito.
        Ejemplo de input: {"salary": 1800000, "credito": 400000}
        """
        data = json.loads(input_str)
        salary = data["salary"]
        credito = data["credito"]

        if salary > 1_000_000:
            response = "Sí, el cliente tiene ingresos superiores a 1,000,000"
            if credito > salary * 0.3:
                response += " y el crédito solicitado supera el 30% de sus ingresos"
            else:
                response += " y el crédito solicitado no supera el 30% de sus ingresos"
            return response
        else:
            return "No, el cliente no tiene ingresos superiores a 1,000,000"


    # 2 - Mora en últimos 6 meses
    def mora_tool(meses_mora: str) -> str:
        """Valida si el cliente tiene créditos en mora en los últimos 6 meses."""
        meses_mora = int(meses_mora)
        if meses_mora > 0:
            return f"No, el cliente tiene {meses_mora} meses en mora en los últimos 6 meses"
        else:
            return "Sí, el cliente no tiene créditos en mora en los últimos 6 meses"


    # 3 - Edad mínima
    def edad_tool(edad: str) -> str:
        edad = int(edad)
        """Valida si el cliente tiene al menos 21 años."""
        if edad >= 21:
            return "Sí, el cliente tiene la edad mínima requerida (21 años o más)"
        else:
            return "No, el cliente no cumple con la edad mínima de 21 años"


    # 5 - Experiencia laboral o negocio propio
    def experiencia_tool(anios_experiencia: str) -> str:
        """Valida si el cliente tiene al menos 1 año de experiencia laboral o negocio propio."""
        anios_experiencia = float(anios_experiencia)
        if anios_experiencia >= 1:
            return "Sí, el cliente tiene al menos 1 año de experiencia"
        else:
            return "No, el cliente no cumple con el mínimo de 1 año de experiencia"


    # 6 - Créditos activos
    def creditos_activos_tool(num_creditos: str) -> str:
        """Valida si el cliente tiene 2 o menos créditos activos."""
        num_creditos = int(num_creditos)
        if num_creditos <= 2:
            return "Sí, el cliente tiene 2 o menos créditos activos"
        else:
            return f"No, el cliente tiene {num_creditos} créditos activos, que supera el máximo permitido (2)"


    # 7 - Calificación crediticia
    def calificacion_tool(calificacion: str) -> str:
        """Valida si la calificación crediticia es 'Buena' o superior."""
        calificaciones_permitidas = ["Buena", "Muy buena", "Excelente"]
        if calificacion.strip().capitalize() in calificaciones_permitidas:
            return f"Sí, el cliente tiene una calificación crediticia {calificacion}"
        else:
            return f"No, la calificación crediticia del cliente es {calificacion}, inferior a 'Buena'"


    # 8 - Rechazos últimos 12 meses
    def rechazos_tool(rechazos: str) -> str:
        rechazos = int(rechazos)
        """Valida si el cliente tiene 2 o menos rechazos en los últimos 12 meses."""
        if rechazos <= 2:
            return "Sí, el cliente tiene 2 o menos rechazos en los últimos 12 meses"
        else:
            return f"No, el cliente tiene {rechazos} rechazos en los últimos 12 meses, que supera el máximo permitido (2)"
    
    # Convertimos cada función en una herramienta de LangChain
    ingresos_langchain_tool = Tool(
        name="ingresos_tool",
        func=ingresos_tool_json,
        description="Valida si el cliente tiene ingresos > 1,000,000 COP y si el crédito solicitado supera el 30% de sus ingresos. \
                    El input debe ser un JSON con salary y credito, por ejemplo: {\"salary\": 1800000, \"credito\": 400000}"
    )

    mora_langchain_tool = Tool(
        name="mora_tool",
        func=mora_tool,
        description="Valida si el cliente no tiene créditos en mora en los últimos 6 meses"
    )

    edad_langchain_tool = Tool(
        name="edad_tool",
        func=edad_tool,
        description="Valida si el cliente tiene 21 años o más"
    )

    experiencia_langchain_tool = Tool(
        name="experiencia_tool",
        func=experiencia_tool,
        description="Valida si el cliente tiene al menos 1 año de experiencia laboral o negocio propio"
    )

    creditos_activos_langchain_tool = Tool(
        name="creditos_activos_tool",
        func=creditos_activos_tool,
        description="Valida si el cliente tiene 2 o menos créditos activos"
    )

    calificacion_langchain_tool = Tool(
        name="calificacion_tool",
        func=calificacion_tool,
        description="Valida si el cliente tiene calificación crediticia 'Buena' o superior"
    )

    rechazos_langchain_tool = Tool(
        name="rechazos_tool",
        func=rechazos_tool,
        description="Valida si el cliente tiene 2 o menos rechazos en los últimos 12 meses"
    )


    # Lista de herramientas para pasarlas al agente
    tools = [
        ingresos_langchain_tool,
        mora_langchain_tool,
        edad_langchain_tool,
        experiencia_langchain_tool,
        creditos_activos_langchain_tool,
        calificacion_langchain_tool,
        rechazos_langchain_tool
    ]

    # Crear memoria compartida entre ambos agentes
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    with open('prompts/template.txt', 'r') as archivo:
        # Lee el contenido del archivo y lo guarda en una variable str
        template = archivo.read()


    prompt_agente = PromptTemplate(input_variables=["input", "chat_history", "tools", "tool_names","agent_scratchpad"],
    template=template)

    agent = create_react_agent(llm, tools, prompt_agente)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)



    # --- Flujo de interacción ---
    for i in docs:  
        response=agent_executor.invoke(
                {
                "input": str(i.page_content),
                # Notice that chat_history is a string, since this prompt is aimed at LLMs, not chat models
                "chat_history": memory.load_memory_variables({})["chat_history"]
                })
        
    return response
