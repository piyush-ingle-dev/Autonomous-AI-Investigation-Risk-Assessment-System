import os
import json
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(page_title="Investigation and Risk Assessment")
st.title("Document Investigation and Risk Assessment")
st.write("Upload documents and images. The system checks them for inconsistencies and produces a risk report.")


# ---------- helpers ----------

def ask(prompt, image=None):
    client = genai.Client(api_key=API_KEY)
    contents = [prompt, image] if image else [prompt]
    response = client.models.generate_content(model=MODEL, contents=contents)
    return response.text


def parse_json(text):
    text = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except Exception:
        return None


def read_file(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")
    # otherwise treat it as an image and let the AI read the text
    image = Image.open(file)
    return ask("Write out all the text you can see in this image exactly as it appears.", image)


# ---------- agent 1: extractor ----------

def extractor_agent(doc_name, text):
    prompt = f"""You are reading a document called {doc_name}.
Pull out the facts below and return ONLY valid JSON, nothing else.
{{
  "document_type": "",
  "names": [],
  "dates": [],
  "amounts": [],
  "id_numbers": [],
  "addresses": [],
  "key_claims": []
}}

Document text:
{text[:6000]}"""
    data = parse_json(ask(prompt))
    return data if isinstance(data, dict) else {"error": "could not extract facts"}


# ---------- agent 2: inconsistency checker ----------

def checker_agent(all_facts):
    prompt = f"""Below are facts extracted from several documents.
Find inconsistencies between them, for example different spellings of a name,
dates that do not make sense, amounts that do not match, or an ID that changes.
Return ONLY a JSON list. Each item must look like this:
{{"issue": "short title", "severity": "low or medium or high",
  "documents": ["file names involved"], "detail": "what does not match"}}
If nothing is inconsistent, return [].

Facts:
{json.dumps(all_facts, indent=2)}"""
    raw = parse_json(ask(prompt))
    findings = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            severity = str(item.get("severity", "low")).lower()
            if severity not in ("low", "medium", "high"):
                severity = "low"
            findings.append({
                "issue": item.get("issue", "Unnamed issue"),
                "severity": severity,
                "documents": item.get("documents", []),
                "detail": item.get("detail", ""),
            })
    return findings


# ---------- evidence retrieval ----------

def make_chunks(documents, size=80):
    chunks = []
    for name, text in documents.items():
        words = text.split()
        for i in range(0, len(words), size):
            chunks.append((name, " ".join(words[i:i + size])))
    return chunks


def find_evidence(issue, chunks, top_k=3):
    if not chunks:
        return []
    query = issue["issue"] + " " + issue["detail"]
    texts = [c[1] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1])[0]
    best = scores.argsort()[::-1][:top_k]
    return [(chunks[i][0], chunks[i][1]) for i in best if scores[i] > 0]


# ---------- agent 3: risk assessor ----------

POINTS = {"high": 25, "medium": 12, "low": 5}


def risk_agent(findings):
    score = min(100, sum(POINTS[f["severity"]] for f in findings))
    if score >= 60:
        level = "High"
    elif score >= 30:
        level = "Medium"
    else:
        level = "Low"

    if findings:
        summary_prompt = f"""Write a short explanation (under 120 words) of why this case
got a {level} risk rating with a score of {score}/100.
Use only the findings below. Plain language, no speculation.

Findings:
{json.dumps(findings, indent=2)}"""
        summary = ask(summary_prompt)
    else:
        summary = "No inconsistencies were found in the uploaded documents."
    return score, level, summary


# ---------- report ----------

def build_report(files, score, level, summary, findings, evidence_map):
    lines = ["# Investigation Report", ""]
    lines.append(f"**Documents reviewed:** {', '.join(files)}")
    lines.append(f"**Risk score:** {score}/100 ({level})")
    lines.append("")
    lines.append("## Summary")
    lines.append(summary)
    lines.append("")
    lines.append("## Findings")
    if not findings:
        lines.append("No inconsistencies found.")
    for i, f in enumerate(findings, 1):
        lines.append(f"### {i}. {f['issue']} ({f['severity']})")
        lines.append(f"Documents: {', '.join(f['documents'])}")
        lines.append(f"Detail: {f['detail']}")
        for src, snippet in evidence_map.get(i, []):
            lines.append(f"- Evidence from {src}: \"{snippet}\"")
        lines.append("")
    lines.append("## How the score was calculated")
    lines.append("High finding = 25 points, medium = 12, low = 5. Total is capped at 100.")
    lines.append("Below 30 is Low, 30 to 59 is Medium, 60 and above is High.")
    return "\n".join(lines)


# ---------- the app ----------

uploaded = st.file_uploader(
    "Upload files", type=["pdf", "txt", "png", "jpg", "jpeg"], accept_multiple_files=True
)

if st.button("Run investigation"):
    if not API_KEY:
        st.error("Gemini API key not found. Add GEMINI_API_KEY to the .env file and restart the app.")
    elif len(uploaded) < 2:
        st.warning("Upload at least two files so they can be compared.")
    else:
        try:
            documents, facts = {}, {}

            with st.status("Reading files...") as status:
                for f in uploaded:
                    documents[f.name] = read_file(f)
                status.update(label="Extracting facts...")
                for name, text in documents.items():
                    facts[name] = extractor_agent(name, text)
                status.update(label="Checking for inconsistencies...")
                findings = checker_agent(facts)
                status.update(label="Searching for evidence...")
                chunks = make_chunks(documents)
                evidence_map = {i: find_evidence(f, chunks) for i, f in enumerate(findings, 1)}
                status.update(label="Assessing risk...")
                score, level, summary = risk_agent(findings)
                status.update(label="Done", state="complete")

            st.header(f"Risk: {level} ({score}/100)")
            st.write(summary)

            st.subheader("Findings")
            if not findings:
                st.success("No inconsistencies found.")
            for i, f in enumerate(findings, 1):
                with st.expander(f"{i}. {f['issue']} ({f['severity']})"):
                    st.write(f["detail"])
                    st.caption("Documents: " + ", ".join(f["documents"]))
                    for src, snippet in evidence_map.get(i, []):
                        st.markdown(f"**{src}:** {snippet}")

            with st.expander("Extracted facts per document"):
                st.json(facts)

            report = build_report(list(documents.keys()), score, level, summary, findings, evidence_map)
            st.download_button("Download report", report, file_name="investigation_report.md")

        except Exception as e:
            st.error(f"Something went wrong while running the investigation: {e}")