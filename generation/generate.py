from llama_cpp import Llama

from app.config import get_settings


SETTINGS = get_settings()

def reply(context,query):
    llm = Llama(model_path=SETTINGS.chat_model_path, n_ctx=SETTINGS.chat_n_ctx)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant helping user interact with their notes. The input_text given to you is a context retrieved from the user's notes. The question is what the user wants to know. Retrieve relevant information from the input_text to answer the question and provide a concise answer. If the input_text does not contain relevant information, say you don't know. Always use the provided context and do not make up any information."
           
            ),
        },
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": context},
                {"type": "question", "text": query},
                ],
        }
    ]   
    response = llm.create_chat_completion(messages=messages, max_tokens=300, temperature=0.2)
    answer = response["choices"][0]["message"]["content"]
    return answer