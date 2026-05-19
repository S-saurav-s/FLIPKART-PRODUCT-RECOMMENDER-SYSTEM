from langchain_astradb import AstraDBVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from flipkart.config import Config

import pandas as pd


class DataIngestor:

    def __init__(self):

        self.embedding = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vstore = AstraDBVectorStore(
            embedding=self.embedding,
            collection_name="flipkart_recommender",
            api_endpoint=Config.ASTRA_DB_API_ENDPOINT,
            token=Config.ASTRA_DB_APPLICATION_TOKEN,
            namespace=Config.ASTRA_DB_KEYSPACE
        )

    def ingest(self, load_existing=True):

        if load_existing:
            return self.vstore

        # Load dataset
        df = pd.read_csv("data/flipkart_product.csv")

        documents = []

        for _, row in df.iterrows():

            product_name = str(row.get("ProductName", ""))
            price = str(row.get("Price", ""))
            rating = str(row.get("Rate", ""))
            summary = str(row.get("Summary", ""))
            review = str(row.get("Review", ""))

            # Text used for embeddings
            text = f"""
Product Name: {product_name}

Price: {price}

Rating: {rating}

Summary:
{summary}

Customer Review:
{review}
"""

            # Metadata for filtering/search
            metadata = {
                "product_name": product_name,
                "price": price,
                "rating": rating
            }

            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata
                )
            )

        # Store in AstraDB
        self.vstore.add_documents(documents)

        return self.vstore