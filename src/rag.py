from pathlib import Path
from uuid import uuid4

from langchain_community.document_loaders import PyPDFLoader
from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool


def format_docs(docs):
    passages = []
    for doc in docs:
        filename = Path(doc.metadata["source"]).name
        page = doc.metadata.get("page_label") or doc.metadata["page"] + 1
        passages.append(f"[{filename}, PDF p. {page}]\n{doc.page_content}")
    return "\n\n".join(passages)


def build_policy_retriever(pdf_path: Path):
    candidates = pdf_path.glob("*") if pdf_path.is_dir() else [pdf_path]
    pdf_files = sorted(
        path for path in candidates if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found at {pdf_path}")

    policy_docs = []
    for policy_file in pdf_files:
        policy_docs.extend(PyPDFLoader(str(policy_file)).load())

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embd = HuggingFaceEmbeddings(model_name=model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=240,
        chunk_overlap=30,
    )
    splits = text_splitter.split_documents(policy_docs)

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embd,
        collection_name=f"policies-{uuid4().hex}",
    )
    return vectorstore.as_retriever(search_kwargs={"k": 4})


def build_policy_search_tool(retriever):
    @tool
    def search_policies(query: str) -> str:
        """Search customer support policies and return passages with PDF page citations."""
        return format_docs(retriever.invoke(query))

    return search_policies


def build_rag_chain(pdf_path: Path):
    from langchain_openrouter import ChatOpenRouter

    policy_search = build_policy_search_tool(build_policy_retriever(pdf_path))

    template = """Answer the customer support question based only on the following policy excerpts:
{context}

Use the supplied filename and page labels to cite supporting passages.
If the passages provide insufficient evidence, say so.

Question: {question}

"""
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOpenRouter(model="openrouter/free", temperature=0)

    return (
        {"context": policy_search, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


if __name__ == "__main__":
    question = input("Ask a customer support question: ").strip()
    if not question:
        raise SystemExit("Please enter a question.")

    policies_dir = Path(__file__).resolve().parents[1] / "data" / "policies"
    try:
        rag_chain = build_rag_chain(policies_dir)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    print(rag_chain.invoke(question))
