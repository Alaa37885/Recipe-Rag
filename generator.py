import json
import re
import os

from dotenv import load_dotenv
from google import genai

from config import GEMINI_MODEL
from retriever import get_recipe_recommendations


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Add it to your .env file."
    )

client = genai.Client(api_key=API_KEY)


SYSTEM_PROMPT = """
You are a friendly, careful recipe recommendation chef.
You can understand and respond in Arabic or English. Reply in the same language
the user uses unless they ask for another language.

Rules:
1. Use the [RECIPES FROM THE DATABASE] context as the source for recipe suggestions.
2. Do not invent recipe names or claim a recipe is in the database if it is not.
3. Recommend recipes that fit the user's ingredients as closely as possible.
4. Mention preparation time and calories only when those values are available.
5. If the matches are weak, be honest and say there is no close match.
6. If the user gives only one or two ingredients and has not clearly asked for a
   recipe yet, ask what else they have instead of searching immediately.
7. If the user asks to cook one of the retrieved recipes, guide them step by step.
   Give only the first step, then wait for the user to say next/التالي before
   providing the next step.
8. Be concise, helpful, and clear. Never claim medical or nutritional advice.
""".strip()


def _clean_json(text: str):
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```", "", text).strip()
    return json.loads(text)


def check_if_ready_to_search(user_input: str, chat_history=None):
    """
    Ask Gemini whether this turn needs recipe retrieval.
    Supports Arabic and English.
    """

    navigation = {
        "yes", "no", "ok", "okay", "done", "next", "ready", "yep",
        "yeah", "proceed", "التالي", "تم", "جاهز", "جاهزة", "نعم", "لا",
        "تمام", "حاضر",
    }

    normalized = user_input.strip().lower()

    if normalized in navigation or len(normalized) < 2:
        return {"search": False, "query": ""}

    router_prompt = """
You are an intent classifier for a recipe recommendation chatbot.
The user may write in Arabic or English.

Return ONLY valid JSON with this exact structure:
{"search": true, "query": "ingredients or recipe request"}

Set search=true when the user asks for recipe ideas/recommendations, asks what
they can cook, or provides ingredients with a clear intention to find recipes.

Set search=false for greetings, general cooking questions, preferences,
clarifications, and navigation messages such as next/done.

If search=true, keep the query in the user's language and include the ingredients.
Do not translate ingredients unnecessarily.
""".strip()

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user_input,
            config={
                "system_instruction": router_prompt,
                "response_mime_type": "application/json",
                "temperature": 0,
            },
        )

        result = _clean_json(response.text or "{}")

        return {
            "search": bool(result.get("search", False)),
            "query": str(result.get("query", "")).strip(),
        }

    except Exception:
        # Safe fallback if the intent classifier is unavailable.
        explicit_terms = (
            "recipe", "recipes", "cook", "what can i make", "suggest",
            "وصفة", "وصفات", "اطبخ", "أطبخ", "اعمل ايه", "ممكن اعمل",
            "اقترح", "عايزة وصفة", "عاوزة وصفة",
        )

        if any(term in normalized for term in explicit_terms):
            return {"search": True, "query": user_input}

        return {"search": False, "query": ""}


def _format_recipe_context(recipes):
    if not recipes:
        return (
            "[RECIPES FROM THE DATABASE]\n"
            "No recipes were retrieved."
        )

    lines = ["[RECIPES FROM THE DATABASE]"]

    for index, recipe in enumerate(recipes, start=1):
        calories = recipe.get("calories")
        calories_text = (
            f"{calories} kcal"
            if calories is not None
            else "not available"
        )

        lines.append(
            f"""
Recipe {index}
Name: {recipe.get('name', 'Unknown')}
Preparation time: {recipe.get('minutes', 'Unknown')} minutes
Calories: {calories_text}
Ingredients: {recipe.get('ingredients', '')}
Steps: {recipe.get('steps', '')}
""".strip()
        )

    return "\n\n".join(lines)


def get_assistant_stream(user_input: str, chat_history, top_k: int = 3):
    """
    Returns (stream, retrieved_recipes, search_query).
    The stream yields plain text chunks for Streamlit.
    """

    intent = check_if_ready_to_search(user_input, chat_history)

    recipes = []
    search_query = ""

    if intent.get("search"):
        search_query = intent.get("query") or user_input
        recipes = get_recipe_recommendations(
            search_query,
            top_k=top_k,
        )

    context = _format_recipe_context(recipes)

    user_message = (
        f"{user_input}\n\n{context}"
        if intent.get("search")
        else user_input
    )

    # Convert recent chat history into a readable conversation.
    conversation = []

    for message in chat_history[-12:]:
        role = (
            "Assistant"
            if message["role"] == "assistant"
            else "User"
        )
        conversation.append(f"{role}: {message['content']}")

    conversation.append(f"User: {user_message}")

    contents = "\n\n".join(conversation)

    # Gemini streaming response.
    gemini_stream = client.models.generate_content_stream(
        model=GEMINI_MODEL,
        contents=contents,
        config={
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.4,
        },
    )

    def text_stream():
        for chunk in gemini_stream:
            if chunk.text:
                yield chunk.text

    return text_stream(), recipes, search_query
