from langchain_community.document_loaders import FireCrawlLoader
from firecrawl import Firecrawl
from dotenv import load_dotenv

load_dotenv()

urls = ["https://www.talentica.com/", "https://www.talentica.com/enterprise/", "https://www.talentica.com/startups/", "https://www.talentica.com/about-us/", " https://www.talentica.com/careers/"]
docs = []
for url in urls:
    loader = FireCrawlLoader(url=url, mode="scrape", params={
        "formats": ["markdown"],
        "onlyMainContent": True,
    },)
    response = loader.load()
    docs.extend(response)


from langchain_text_splitters import MarkdownTextSplitter

splitter = MarkdownTextSplitter()

splitted_docs = splitter.split_documents(docs)

for doc in splitted_docs:
    doc.metadata.pop("headings", None)
    doc.metadata.pop("jsonLd", None)
    doc.metadata.pop("alternates", None)


from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embeddings = OllamaEmbeddings(model="qwen3-embedding")
vectore_store = Chroma(collection_name="a2a_agent", embedding_function=embeddings, persist_directory="./a2a_agent_data")

vectore_store.add_documents(splitted_docs)

print("done")