# models/chatbot.py
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from dotenv import load_dotenv

load_dotenv()


class HRChatbot:
    def __init__(self, cv_vector_store, jd_vector_store=None):
        print("Initialisation du chatbot RH...")

        groq_api_key = os.environ.get("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY non définie dans .env")

        self.cv_vector_store = cv_vector_store
        self.chat_history = []

        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.2
        )

        self.retriever = cv_vector_store.as_retriever(search_kwargs={"k": 5})
        print("Chatbot RH prêt.")

    async def get_response(self, query: str, scoring_results: list = None) -> dict:
        # Enrichir la question avec le contexte de scoring
        enriched_query = query
        if scoring_results:
            scores_context = "\n".join([
                f"- {r['cv_name']}: score {r['score_final']}% (rang #{r['rang']})"
                for r in scoring_results[:5]
            ])
            enriched_query = f"{query}\n\n[Résultats scoring:\n{scores_context}]"

        # Récupérer les documents pertinents
        docs = self.retriever.invoke(enriched_query)

        # Construire le contexte à partir des documents
        context = "\n\n".join([
            f"[{doc.metadata.get('cv_name', 'Document')} - page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
            for doc in docs
        ])

        # Construire l'historique formaté
        history_text = ""
        for msg in self.chat_history[-6:]:  # Garder les 6 derniers messages
            if isinstance(msg, HumanMessage):
                history_text += f"RH: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_text += f"Assistant: {msg.content}\n"

        # Prompt complet
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Tu es un assistant RH expert. Tu analyses des CVs et réponds aux questions 
sur les candidats en te basant UNIQUEMENT sur les documents fournis.

Historique de conversation:
{history}

Documents CVs disponibles:
{context}

Règles:
- Cite le nom du CV source de tes informations
- Si l'info n'est pas dans les documents, dis-le clairement  
- Sois objectif et professionnel
- Ne fais pas de discrimination illégale"""),
            ("human", "{question}"),
        ])

        chain = prompt | self.llm | StrOutputParser()

        result = await chain.ainvoke({
            "question": enriched_query,
            "context": context,
            "history": history_text
        })

        # Mettre à jour l'historique
        self.chat_history.append(HumanMessage(content=query))
        self.chat_history.append(AIMessage(content=result))

        # Extraire les sources
        sources = []
        candidates = set()
        for doc in docs:
            if hasattr(doc, "metadata"):
                cv_name = doc.metadata.get("cv_name", "")
                page = doc.metadata.get("page", "")
                if cv_name:
                    candidates.add(cv_name)
                    label = f"{cv_name} (page {int(page)+1})" if page != "" else cv_name
                    sources.append(label)

        return {
            "answer": result,
            "sources": list(set(sources)),
            "candidates_mentionnes": list(candidates)
        }

    def reset_memory(self):
        self.chat_history = []
        print("Mémoire réinitialisée.")