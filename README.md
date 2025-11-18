
# RAG PDF App mit FastAPI, Inngest, Gemini, Qdrant und Streamlit

Diese README erklärt ausführlich und anfängerfreundlich:

- Welche Dateien es gibt und wie sie zusammenhängen  
- Welche Technologien verwendet werden  
- Welche Voraussetzungen du brauchst  
- Welche Befehle du ausführen musst, um das Projekt wieder zu starten  

Ziel: Du kannst in ein paar Monaten diese README lesen und **ohne Nachdenken** alles wieder zum Laufen bringen.


---

## 1. Überblick: Was macht die Anwendung?

Die Anwendung ist eine kleine **RAG-App** (Retrieval-Augmented Generation – Beantwortung von Fragen mithilfe von Dokumenten):

1. Du **lädst ein PDF** im Streamlit-Frontend hoch.  
2. Im Hintergrund wird ein **Inngest-Event** ausgelöst.
3. Eine Inngest-Funktion (in `main.py`) liest das PDF, zerlegt es in Text‑**Chunks**, berechnet **Embeddings** mit **Gemini** und speichert sie in **Qdrant** (Vector Database).  
4. Danach kannst du im Frontend eine **Frage** stellen.  
5. Die Frage wird wieder als Inngest-Event gesendet.  
6. Eine zweite Inngest-Funktion sucht passende Textstellen in Qdrant, baut damit einen Prompt und fragt **Gemini (LLM)** nach einer Antwort.  
7. Das Ergebnis (Antwort + Quellen) wird im Frontend angezeigt.

Kurz:  
**PDF rein → Vektoren in Qdrant → Frage stellen → relevante Stellen suchen → Gemini generiert Antwort aus diesen Stellen.**


---

## 2. Dateien und ihre Rollen

### 2.1 `custom_types.py`

Enthält **Pydantic-Modelle** – das sind „Datenklassen mit Typprüfung“. Sie beschreiben die Strukturen, die zwischen den Komponenten hin- und hergehen.

Wichtige Modelle:

- `RAGChunkAndSrc`
  - Felder:
    - `chunks: list[str]` → Liste der Text‑Chunks aus dem PDF  
    - `source_id: str` → Kennung des Dokuments (z. B. Dateiname)
  - Wird im Ingest-Flow genutzt:
    - `_load(...)` in `main.py` baut dieses Objekt  
    - `_upsert(...)` nimmt es entgegen und speichert die Chunks in Qdrant

- `RAGUpsertResult`
  - Feld:
    - `ingested: int` → Wie viele Chunks wurden gespeichert?
  - Rückgabe des Ingest-Schritts, damit du später im Inngest-Run siehst, ob alles geklappt hat.

- `RAGSearchResult`
  - Felder:
    - `contexts: list[str]` → gefundene Text‑Chunks aus Qdrant  
    - `sources: list[str]` → Quellen (z. B. Dateinamen)

- `RAQQueryResult`
  - Feld:
    - `answer: str` → Antwort von Gemini  
    - `sources: list[str]` → benutzte Quellen  
    - `num_contexts: int` → wie viele Kontexte wurden verwendet?
  - Dieses Modell passt zur Struktur der Query‑Antwort, wird aktuell aber nicht direkt verwendet (du gibst ein Dict zurück). Kann später zur Typisierung genutzt werden.


---

### 2.2 `data_loader.py`

Zuständig für:

- **PDF laden**
- in **Chunks** zerlegen
- **Embeddings** mit Gemini berechnen

Wichtige Teile:

```python
from google import genai
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 3072
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)
```

- `genai.Client()` → verbindet sich mit der Gemini‑API (nutzt `GEMINI_API_KEY` aus `.env`)
- `PDFReader()` → liest PDFs und extrahiert Texte pro Seite
- `SentenceSplitter(...)` → teilt lange Texte in kleinere Stücke (Chunks)

Funktion zum PDF‑Laden und Chunken:

```python
def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks
```

- Liest PDF von `path`
- sammelt alle `d.text`
- teilt mit `splitter` in viele Chunks

Funktion zum Embedding:

```python
def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
    )
    return [emb.values for emb in response.embeddings]
```

- Nimmt eine Liste Texte → ruft Gemini Embedding‑Modell auf → gibt Liste von Vektoren zurück
- Wird beim Ingest für alle Chunks und beim Query für die Frage verwendet


---

### 2.3 `vector_database.py`

Kapselt den Zugriff auf **Qdrant** (Vektordatenbank).

```python
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
```

Klasse:

```python
class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs", dim=3072):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
```

- Baut einen Qdrant‑Client auf `http://localhost:6333`
- Legt (falls nötig) eine Collection `"docs"` an mit:
  - Vektordimension `dim=3072` (muss zu `EMBED_DIM` passen)
  - Distanzmetrik `COSINE`

Einfügen/Upsert:

```python
def upsert(self, ids, vectors, payloads):
    points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
    self.client.upsert(self.collection, points=points)
```

- `ids` → eindeutige IDs pro Chunk  
- `vectors` → Embeddings (Listen von Floats)  
- `payloads` → zusätzliche Infos (`source`, `text`)

Suche:

```python
def search(self, query_vector, top_k: int = 5):
    results = self.client.search(
        collection_name=self.collection,
        query_vector=query_vector,
        with_payload=True,
        limit=top_k
    )
    contexts = []
    sources = set()
    for r in results:
        payload = getattr(r, "payload", None) or {}
        text = payload.get("text", "")
        source = payload.get("source", "")
        if text:
            contexts.append(text)
            sources.add(source)
    return {"contexts": contexts, "sources": list(sources)}
```

- Sucht die `top_k` ähnlichsten Vektoren zum `query_vector`
- Gibt Texte (`contexts`) und eindeutige Quellen (`sources`) zurück


---

### 2.4 `main.py`

Dies ist der **Backend‑Kern**:

- FastAPI‑App
- Inngest‑Funktionen (Ingest + Query)
- Gemini‑Client für das LLM

Imports und Konfiguration:

```python
import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
import uuid
import os

from data_loader import load_and_chunk_pdf, embed_texts
from vector_database import QdrantStorage
from custom_types import RAGChunkAndSrc, RAGSearchResult, RAGUpsertResult

from google import genai
from google.genai import types

load_dotenv()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

inngest_client = inngest.Inngest(
    app_id="app_using_rag",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)
```

- FastAPI + Inngest werden eingerichtet
- `GEMINI_MODEL` und `GEMINI_API_KEY` kommen aus `.env`
- `app_id="app_using_rag"` muss mit dem Frontend identisch sein

#### Ingest‑Funktion

```python
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf_function(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        if not chunks:
            raise ValueError(f"Keine Chunks für Quelle '{source_id}' – PDF leer oder Pfad falsch?")
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id} : {i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()
```

Ablauf:

1. Event `"rag/ingest_pdf"` kommt vom Frontend.  
2. `_load` liest `pdf_path` aus `ctx.event.data`, ruft `load_and_chunk_pdf` auf, baut `RAGChunkAndSrc`.  
3. `_upsert`:
   - prüft, ob es Chunks gibt  
   - berechnet Embeddings (`embed_texts`)  
   - erzeugt stabile UUIDs für jeden Chunk  
   - speichert in Qdrant (`QdrantStorage().upsert(...)`)  
4. Inngest Steps:
   - `"load-and-chunk"`  
   - `"embed-and-upsert"`  
5. Rückgabe: dict mit `{"ingested": ...}`

#### Query‑Funktion

```python
@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))
    found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult)

    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    prompt = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question:{question}\n"
        "Answer concisely using the context above."
    )

    result = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=1024,
        )
    )
    answer = (result.text or "").strip()
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}
```

Ablauf:

1. Event `"rag/query_pdf_ai"` kommt vom Frontend mit `question` und `top_k`.
2. `_search`:
   - baut Query‑Embedding aus der Frage  
   - sucht ähnliche Vektoren in Qdrant  
   - gibt `RAGSearchResult` zurück  
3. Kontext wird zu einem großen Textblock `context_block` zusammengebaut.
4. Prompt mit Kontext + Frage wird an Gemini `generate_content` gesendet.
5. Antwort + Quellen werden zurückgegeben.

Am Ende:

```python
application = FastAPI()
inngest.fast_api.serve(application, inngest_client, [rag_ingest_pdf_function, rag_query_pdf_ai])
```

- erzeugt FastAPI‑App
- verbindet sie mit Inngest, damit der Inngest Dev Server die Funktionen aufrufen kann


---

### 2.5 `streamlit_app.py`

Dies ist dein **Frontend**.

Zwei Hauptbereiche:

1. **PDF‑Upload und Ingest**
2. **Frage stellen und Antwort anzeigen**

#### Inngest‑Client im Frontend

```python
@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="app_using_rag", is_production=False)
```

- `app_id` muss mit `main.py` übereinstimmen.

#### PDF‑Upload‑Flow

- Datei hochladen:
  ```python
  uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)
  ```
- Speichern:
  ```python
  path = save_uploaded_pdf(uploaded)
  ```
- Event senden:
  ```python
  asyncio.run(send_rag_ingest_event(path))
  ```

`send_rag_ingest_event`:

```python
async def send_rag_ingest_event(pdf_path: Path) -> None:
    client = get_inngest_client()
    await client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name,
            },
        )
    )
```

#### Query‑Flow

Formular:

```python
with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", ...)
    submitted = st.form_submit_button("Ask")
```

Wenn `submitted`:

1. Event senden:
   ```python
   event_id = asyncio.run(send_rag_query_event(question.strip(), int(top_k)))
   ```

2. Warten, bis Inngest‑Run fertig ist:
   ```python
   output = wait_for_run_output(event_id)
   answer = output.get("answer", "")
   sources = output.get("sources", [])
   ```

`send_rag_query_event`:

```python
async def send_rag_query_event(question: str, top_k: int) -> None:
    client = get_inngest_client()
    result = await client.send(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={"question": question, "top_k": top_k},
        )
    )
    return result[0]
```

`wait_for_run_output`:

- fragt die Inngest Dev API (`/events/{id}/runs`) regelmäßig ab
- wartet, bis der Run Status `"Completed"`/`"Success"` etc. hat
- gibt `run["output"]` zurück – das ist genau das Dict aus `rag_query_pdf_ai`


---

### 2.6 `requirement.txt`

Enthält alle Python-Pakete, die du installieren musst:

```text
fastapi
inngest 
llama-index-core
llama-index-readers-file
python-dotenv
qdrant-client 
uvicorn
streamlit
google-genai
llama-index-llms-google-genai
```


---

## 3. Voraussetzungen (Environment & Tools)

1. **Python 3.11** (passt zu deiner aktuellen Nutzung)
2. **uv** oder **pip** – du verwendest aktuell `uv`, kannst aber auch pip nutzen.
3. **Docker** (für Qdrant lokal, empfohlen)
4. **Node.js + npm** (für Inngest Dev Server, weil `npx inngest-cli dev` genutzt wird)
5. **Google Gemini API Key**
   - In Google AI Studio erstellen
   - Als `GEMINI_API_KEY` in `.env` eintragen
6. **Inngest CLI** (per `npx` – keine globale Installation nötig)


---

## 4. `.env` einrichten

Lege im Projektverzeichnis eine Datei `.env` an:

```env
# Google / Gemini
GEMINI_API_KEY=dein_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash   # oder ein anderes gültiges Modell

# Inngest Dev API (optional, Standard passt meist)
INNGEST_API_BASE=http://127.0.0.1:8288/v1
```

Wichtig: Der Modellname (`GEMINI_MODEL`) muss wirklich existieren und die Methode `generateContent` unterstützen (zur Not per `client.models.list()` testen).


---

## 5. Python-Umgebung erstellen und Pakete installieren

### Variante A: mit `uv` (so wie du es begonnen hast)

Im Projektverzeichnis:

```bash
uv venv .venv
source .venv/bin/activate     # Linux / macOS
# oder
.venv\Scripts\activate      # Windows

uv pip install -r requirement.txt
```

### Variante B: klassisch mit `pip`

```bash
python -m venv .venv
source .venv/bin/activate     # Linux / macOS
# oder
.venv\Scripts\activate      # Windows

pip install -r requirement.txt
```


---

## 6. Qdrant starten

Am einfachsten mit Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

- Qdrant lauscht dann auf `http://localhost:6333`
- `vector_database.py` ist standardmäßig auf genau diese URL eingestellt.


---

## 7. Backend (FastAPI + Inngest-Endpunkt) starten

Im aktivierten Virtualenv:

```bash
uvicorn main:application --reload
```

- Startet FastAPI unter `http://127.0.0.1:8000`
- Inngest wird über `inngest.fast_api.serve(...)` unter `/api/inngest` eingebunden.

Du kannst im Browser testen:

- `http://127.0.0.1:8000/docs` → FastAPI Swagger UI


---

## 8. Inngest Dev Server starten

In einem **zweiten Terminal** (Python‑Env kann hier egal sein):

```bash
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest
```

- Der Dev Server lauscht standardmäßig auf `http://127.0.0.1:8288/v1`
- Deine `streamlit_app.py` benutzt genau diese URL für `INNGEST_API_BASE` (Default)


---

## 9. Streamlit-Frontend starten

In einem **dritten Terminal** (mit aktiviertem Virtualenv):

```bash
streamlit run streamlit_app.py
```

- Standardmäßig erreichbar unter `http://localhost:8501`

Ablauf:

1. Oben PDF hochladen → Event `"rag/ingest_pdf"` → Inngest → `rag_ingest_pdf_function` → Qdrant.
2. Unten Frage eingeben → Event `"rag/query_pdf_ai"` → Inngest → `rag_query_pdf_ai` → Gemini → Antwort zurück → Streamlit zeigt Antwort + Quellen.


---

## 10. Kurz-Checkliste: „Wie starte ich alles nochmal?“

Wenn du in ein paar Monaten zurückkommst, mach einfach:

1. **Repo/Projekt öffnen**  
2. **Virtualenv aktivieren** oder neu erstellen:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   pip install -r requirement.txt
   ```
3. **`.env` prüfen**:
   - `GEMINI_API_KEY` gesetzt?
   - `GEMINI_MODEL` gesetzt?
4. **Qdrant starten**:
   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```
5. **FastAPI starten**:
   ```bash
   uvicorn main:application --reload
   ```
6. **Inngest Dev Server starten** (neues Terminal):
   ```bash
   npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest
   ```
7. **Streamlit starten** (weiteres Terminal):
   ```bash
   streamlit run streamlit_app.py
   ```
8. **Im Browser**:
   - `http://localhost:8501` → PDF hochladen und Fragen stellen.

Wenn irgendwas nicht funktioniert, diese Punkte checken:

- Läuft Qdrant? (`localhost:6333`)
- Läuft FastAPI? (`localhost:8000/docs`)
- Läuft Inngest Dev? (`localhost:8288/v1`)
- Ist `app_id` in `streamlit_app.py` und `main.py` gleich (`app_using_rag`)?
- Stimmen die Event‑Namen (`rag/ingest_pdf`, `rag/query_pdf_ai`)?


---

Viel Erfolg – mit dieser README solltest du die Anwendung jederzeit wieder zum Laufen bringen können.
