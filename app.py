import streamlit as st

from config import (
    GEMINI_MODEL,
    PROCESSED_CSV_PATH,
    TOP_K_DEFAULT,
)
from generator import get_assistant_stream
from retriever import _get_collection


st.set_page_config(
    page_title="AI Chef | Recipe Assistant",
    page_icon="👩‍🍳",
    layout="wide",
)

st.title("👩‍🍳 AI Chef — Recipe Assistant")
st.caption(
    "Find recipes from the Food.com dataset using multilingual semantic search and RAG."
)

with st.sidebar:
    st.header("Settings")

    top_k = st.slider(
        "Number of recipes to retrieve",
        min_value=1,
        max_value=8,
        value=TOP_K_DEFAULT,
    )

    st.divider()
    st.subheader("System status")

    st.write(f"**LLM:** `{GEMINI_MODEL}`")

    st.write(
        f"**Processed data:** "
        f"{'Ready' if PROCESSED_CSV_PATH.exists() else 'Not found'}"
    )

    try:
        collection = _get_collection()
        st.success(
            f"Vector database ready ({collection.count():,} recipes)"
        )
    except Exception as exc:
        st.warning("Vector database is not available.")
        st.caption(str(exc))


if "messages" not in st.session_state:
    st.session_state.messages = []


def show_recipes(recipes):
    if not recipes:
        return

    st.markdown("#### 🍽️ Retrieved recipes")

    columns = st.columns(min(3, len(recipes)))

    for index, recipe in enumerate(recipes):
        with columns[index % len(columns)]:
            with st.container(border=True):
                st.markdown(
                    f"**{index + 1}. {recipe.get('name', 'Recipe')}**"
                )

                st.caption(
                    f"⏱️ {recipe.get('minutes', '—')} minutes"
                )

                calories = recipe.get("calories")

                st.caption(
                    f"🔥 {calories:g} kcal"
                    if calories is not None
                    else "🔥 Calories unavailable"
                )

                with st.expander("Ingredients and steps"):
                    st.markdown("**Ingredients**")
                    st.write(
                        recipe.get("ingredients", "Not available")
                    )

                    st.markdown("**Steps**")
                    st.text(
                        recipe.get("steps", "Not available")
                    )


# Replay previous conversation.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("recipes"):
            show_recipes(message["recipes"])


if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "Hello! 👋 Tell me what ingredients you have, and I’ll help you find "
            "recipes. You can write in Arabic or English.\n\n"
            "Example: `I have chicken, rice, and tomatoes. What can I cook?`"
        )


prompt = st.chat_input(
    "What ingredients do you have? / إيه المكونات المتاحة عندك؟"
)

if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking and searching the recipe collection..."):
                stream, recipes, search_query = get_assistant_stream(
                    user_input=prompt,
                    chat_history=[
                        {
                            "role": item["role"],
                            "content": item["content"],
                        }
                        for item in st.session_state.messages[:-1]
                    ],
                    top_k=top_k,
                )

            if search_query:
                st.caption(f"🔎 Searching for: {search_query}")

            if recipes:
                show_recipes(recipes)

            answer = st.write_stream(stream)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "recipes": recipes,
                }
            )

        except FileNotFoundError as exc:
            st.error(str(exc))

        except Exception as exc:
            st.error(
                "Something went wrong while connecting to Gemini. "
                "Check your API key, model availability, internet connection, "
                "and API quota."
            )
            st.exception(exc)
