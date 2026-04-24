import chromadb
from chromadb.utils import embedding_functions
import os
import uuid

class ChromaSemanticMemory:
    def __init__(self):
        host = os.getenv("CHROMA_HOST", "localhost")
        port = os.getenv("CHROMA_PORT", "8000")
        api_key = os.getenv("OPENAI_API_KEY")
        
        # Sử dụng OpenAI Embedding Function thay vì model mặc định
        self.openai_ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key,
            model_name="text-embedding-3-small"
        )
        
        self.client = chromadb.HttpClient(host=host, port=port)
        self.collection = self.client.get_or_create_collection(
            name="agent_memory",
            embedding_function=self.openai_ef
        )

    def add_memory(self, text: str, metadata: dict = None):
        """Thêm một đoạn hội thoại hoặc thông tin vào bộ nhớ vector."""
        self.collection.add(
            documents=[text],
            metadatas=[metadata] if metadata else [{}],
            ids=[str(uuid.uuid4())]
        )

    def query_memory(self, query_text: str, n_results: int = 3):
        """Tìm kiếm các thông tin tương tự trong quá khứ."""
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        return results['documents'][0] if results['documents'] else []
