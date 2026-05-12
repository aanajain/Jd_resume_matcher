from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

def build_rag_pipeline(resume_pdf_path):
    loader = PyPDFLoader(resume_pdf_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)
    print(f"Resume split into {len(chunks)} chunks")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("FAISS vector store built")
    return vectorstore

def match_jd(vectorstore, job_description):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    relevant_chunks = retriever.invoke(job_description)
    resume_context = "\n\n".join([doc.page_content for doc in relevant_chunks])

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.3
    )

    match_prompt = PromptTemplate(
        input_variables=["resume", "jd"],
        template="""
You are a recruitment expert. Compare the resume and job description below.

RESUME:
{resume}

JOB DESCRIPTION:
{jd}

Return a JSON with exactly these keys:
- matched_skills: list of skills in both resume and JD
- missing_skills: list of skills in JD but not in resume
- match_percentage: integer 0-100
- summary: one sentence verdict

Return only valid JSON, nothing else.
"""
    )

    cover_prompt = PromptTemplate(
        input_variables=["resume", "jd"],
        template="""
You are a professional cover letter writer.

Based on this resume:
{resume}

And this job description:
{jd}

Write a compelling 3-sentence cover letter opening paragraph tailored to this role.
"""
    )

    match_chain = match_prompt | llm
    cover_chain = cover_prompt | llm

    match_result = match_chain.invoke({"resume": resume_context, "jd": job_description})
    cover_letter = cover_chain.invoke({"resume": resume_context, "jd": job_description})

    return match_result.content, cover_letter.content

if __name__ == "__main__":
    resume_path = "resumes/Aana Jain  (2).pdf"
    jd = """
    We are looking for an AI/ML intern with experience in Python,
    machine learning, deep learning, NLP, LLMs, LangChain, RAG,
    prompt engineering, Flask APIs, and model deployment.
    """

    print("Building RAG pipeline...")
    vectorstore = build_rag_pipeline(resume_path)

    print("Matching JD...")
    match_result, cover_letter = match_jd(vectorstore, jd)

    print("\n===== MATCH ANALYSIS =====")
    print(match_result)
    print("\n===== COVER LETTER =====")
    print(cover_letter)