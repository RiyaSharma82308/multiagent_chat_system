# Simple custom model client for autogen-agentchat 0.7.5
import openai

class OpenAIModelClient:
    def __init__(self, model="gpt-4o-mini"):
        self.model = model

    def create(self, messages):
        """
        AutoGen expects a client with a .create(messages) method.
        This method returns only a string (model response).
        """
        resp = openai.ChatCompletion.create(
            model=self.model,
            messages=messages
        )
        return resp["choices"][0]["message"]["content"]
