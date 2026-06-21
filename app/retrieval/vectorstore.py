from langchain_chroma import Chroma

from app.config.settings import CHROMA_DB_DIR
from app.retrieval.embeddings import get_embedding_model


def get_vectorstore():

    embedding_model = get_embedding_model()

    vectorstore = Chroma(
        persist_directory=str(CHROMA_DB_DIR),
        embedding_function=embedding_model
    )

    return vectorstore