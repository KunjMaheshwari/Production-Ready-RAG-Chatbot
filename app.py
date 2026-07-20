import os

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = "langchain-course"

from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3",
    temperature=0,
    base_url="http://localhost:11434"
)

response = llm.invoke("Tell me a joke")

from langchain_core.output_parsers import StrOutputParser

output_parser = StrOutputParser()
output_parser.invoke(response)

print("Response:", response)

chain = llm | output_parser
chain.invoke("What is selenium, tell me in one sentence")

from typing import List
from pydantic import BaseModel, Field

class MobileReview(BaseModel):
    phone_model: str = Field(description="Name and model of the phone")
    rating: float = Field(description="Overall rating out of 5")
    pros: List[str] = Field(description="List of positive aspects")
    cons: List[str] = Field(description="List of negative aspects")
    summary: str = Field(description="Brief summary of the review")


review_text = """
Just got my hands on the new Galaxy S21 and wow, this thing is slick! The screen is gorgeous,
colors pop like crazy. Camera's insane too, especially at night - my Insta game's never been
stronger. Battery life's solid, lasts me all day no problem.

Not gonna lie though, it's pretty pricey. And what's with ditching the charger? C'mon Samsung.
Also, still getting used to the new button layout, keep hitting Bixby by mistake.

Overall, I'd say it's a solid 4 out of 5. Great phone, but a few annoying quirks keep it from
being perfect. If you're due for an upgrade, definitely worth checking out!
"""

structured_line = llm.with_structured_output(MobileReview)
output = structured_line.invoke(review_text)
output

# output.pros

from langchain_core.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
prompt.invoke({ "topic": "programming" })

chain = prompt | llm | output_parser
chain.invoke({ "topic": "programming language" })

from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, SystemMessage

system_message = SystemMessage(content="You are a helpful assistant that translates English to French.")
human_message = HumanMessage(content="Translate the following sentence to French: 'Hello, how are you?'")
llm.invoke([system_message, human_message])

from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings

# Load Word document
loader = Docx2txtLoader("GreenGrow Innovations_ Company History.docx")

documents = loader.load()

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len
)

splits = text_splitter.split_documents(documents)

print(f"Number of chunks: {len(splits)}")

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector = embeddings.embed_query(splits[0].page_content)

print(f"Embedding dimension: {len(vector)}")
print(vector[:10])