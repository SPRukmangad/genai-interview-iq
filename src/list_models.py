from groq import Groq

from config.settings import settings

client = Groq(api_key=settings.groq_api_key)

models = client.models.list()

print("\nAvailable models:\n")

for model in models.data:
    print(model.id)
