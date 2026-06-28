"""
rag.py — Retrieval-Augmented Generation (RAG) Pipeline
========================================================

Builds an in-memory FAISS vector store from the knowledge-base documents in
the `data/` directory, and exposes a `search()` method that returns the top-k
most relevant text chunks for a given customer query.

The retrieved chunks are injected as context into each department agent's
prompt, grounding the LLM's answers in real company documentation rather than
relying on hallucinated knowledge.

Documents indexed
-----------------
  data/company_policy.txt  — Refund, cancellation, and escalation policies
  data/pricing.txt         — Subscription plans, pricing, and billing details
  data/technical.txt       — Troubleshooting guides and technical procedures
  data/faq.txt             — Frequently asked questions across all departments

Assignment Reference: Task 6 — RAG Integration
"""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


# Resolve the data folder relative to THIS file so the pipeline works
# regardless of which directory the user runs the script from.
DATA_FOLDER = Path(__file__).parent / "data"

# HuggingFace embedding model (downloaded once, ~80 MB, cached locally).
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Number of chunks returned per search query.
TOP_K = 3


class RAGPipeline:
    """
    Encapsulates the complete Retrieval-Augmented Generation pipeline.

    On initialisation the pipeline:
      1. Loads all .txt documents from DATA_FOLDER.
      2. Splits them into overlapping chunks.
      3. Embeds the chunks with a sentence-transformer model.
      4. Indexes the embeddings in an in-memory FAISS vector store.

    Subsequent calls to `search()` perform semantic similarity lookup and
    return the concatenated text of the top-k most relevant chunks.
    """

    def __init__(self) -> None:
        """Build the vector store on instantiation."""
        self.retriever = self._build_vector_store()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_documents(self) -> list[Document]:
        """
        Read every .txt file in DATA_FOLDER and return a list of
        LangChain Document objects with file-name metadata.

        Returns
        -------
        list[Document]
            One Document per .txt file.

        Raises
        ------
        FileNotFoundError
            If DATA_FOLDER does not exist or contains no .txt files.
        """
        docs = []
        txt_files = list(Path(DATA_FOLDER).glob("*.txt"))

        if not txt_files:
            raise FileNotFoundError(
                f"No .txt files found in {DATA_FOLDER}. "
                "Please ensure the data/ directory contains the knowledge-base documents."
            )

        for file in txt_files:
            text = file.read_text(encoding="utf-8")
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": file.name},
                )
            )

        print(f"[RAG] Loaded {len(docs)} knowledge-base document(s): "
              f"{[f.name for f in txt_files]}")
        return docs

    def _build_vector_store(self):
        """
        Chunk, embed, and index all knowledge-base documents.

        Chunking parameters:
          - chunk_size=400  characters (larger than default to preserve context)
          - chunk_overlap=60 characters (overlap to avoid cutting sentences)

        Returns
        -------
        VectorStoreRetriever
            A LangChain retriever configured to return the top-k chunks.
        """
        docs = self._load_documents()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=60,
        )
        chunks = splitter.split_documents(docs)
        print(f"[RAG] Split into {len(chunks)} chunks for indexing.")

        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        db = FAISS.from_documents(chunks, embeddings)

        return db.as_retriever(search_kwargs={"k": TOP_K})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str) -> str:
        """
        Retrieve the most relevant knowledge-base chunks for `query`.

        Parameters
        ----------
        query : str
            The customer's support query (or a rephrased version of it).

        Returns
        -------
        str
            The concatenated text of the top-k most relevant chunks,
            separated by double newlines.  Returns an empty string if
            no relevant chunks are found.
        """
        results = self.retriever.invoke(query)

        if not results:
            return ""

        return "\n\n".join(doc.page_content for doc in results)