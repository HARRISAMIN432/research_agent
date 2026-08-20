from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.1-flash-lite', api_key=os.getenv('GOOGLE_API_KEY_1'))

print(model.invoke('Hey!').content)