# app/routes/chatbot.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from models.chatbot import HRChatbot
from app.routes.matcher import matcher_instance

router = APIRouter(tags=["chatbot"])
chatbot_instance = None


class QuestionRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {"example": {"text": "Quel candidat a le plus d'expérience en Python ?"}}


class ChatResponse(BaseModel):
    answer: str
    sources: Optional[List[str]] = None
    candidates_mentionnes: Optional[List[str]] = None


@router.post("/ask", response_model=ChatResponse, summary="5. Poser une question au chatbot RH")
async def ask_question(request: QuestionRequest):
    global chatbot_instance

    if matcher_instance.cv_vector_store is None:
        raise HTTPException(status_code=400, detail="Chargez d'abord des CVs via POST /api/upload-cvs")

    if chatbot_instance is None:
        chatbot_instance = HRChatbot(
            cv_vector_store=matcher_instance.cv_vector_store,
            jd_vector_store=matcher_instance.jd_vector_store
        )

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="La question est vide")

    try:
        response = await chatbot_instance.get_response(
            query=request.text,
            scoring_results=matcher_instance.results
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/reset-chat", summary="Réinitialiser la conversation")
async def reset_chat():
    global chatbot_instance
    if chatbot_instance:
        chatbot_instance.reset_memory()
    return {"message": "Conversation réinitialisée"}