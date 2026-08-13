from langchain_google_genai import ChatGoogleGenerativeAI
import requests as req
from langchain.tools import tool
from dotenv import load_dotenv
import os
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()
gemini_key=os.environ.get("GOOGLE_API_KEY")
client = ChatGoogleGenerativeAI(model="gemini-gemini-3.5-flash", google_api_key=gemini_key)

@tool
def get_products()->str:
  """
    Fetches the full product catalog from the Fake Store API.
    Use this for any question about products, prices, ratings, or categories.
    """
 

  url="https://fakestoreapi.com/products"
  res=req.get(url)
  if res.status_code==200:
    data=res.json()
    return data
  else:
    return "could not fetch products"



search_agent= create_agent(
    model =client,

    tools=[get_products],
    system_prompt=SystemMessage(
        """
         you are a products assistant in e commerce of fakestore api
         for any question given
         you must use the products custum tool and answer , dont rely on internal sources

        """
    )

)

question = input("enter your question: ")
res_agent=search_agent.invoke({
    "messages":[
        HumanMessage(content=question)
    ]
})

print(res_agent["messages"][-1].content[0]["text"])