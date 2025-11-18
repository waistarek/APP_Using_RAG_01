import logging 
# `logging` ist das eingebaute Logging-Modul von Python.
# Hiermit kannst du z. B. Debug- oder Fehlermeldungen in der Konsole ausgeben.
# In diesem Projekt wird es benutzt, um Inngest einen Logger zu übergeben.

from fastapi import FastAPI 
# `FastAPI` ist das Webframework, mit dem du deine Anwendung als HTTP-API bereitstellst.
# In dieser Datei erstellst du eine FastAPI-App (`application`), die dann von `uvicorn`
# gestartet wird und u. a. den Inngest-Endpunkt `/api/inngest` bereitstellt.

import inngest 
import inngest.fast_api
# `inngest` ist das Python-SDK von Inngest.
# Inngest ist ein Event-/Workflow-System, mit dem du asynchrone Funktionen
# (Workflows) definierst, die durch Events ausgelöst werden.
#
# `inngest.fast_api` enthält Hilfsfunktionen, um deine Inngest-Funktionen
# an eine FastAPI-App zu binden (z. B. `serve(...)` unten).

from inngest.experimental import ai 
# Dieses Modul wurde ursprünglich für die OpenAI-Adapter in Inngest verwendet.
# In deiner aktuellen Version nutzt du aber direkt den Gemini-Client,
# daher wird `ai` in diesem Skript nicht mehr aktiv verwendet.

from dotenv import load_dotenv 
# `load_dotenv` lädt Umgebungsvariablen aus einer `.env`-Datei.
# Damit kannst du z. B. API-Keys (wie `GEMINI_API_KEY`) und Konfiguration
# ohne Hardcoding im Code verwalten.

import uuid 
# `uuid` wird genutzt, um eindeutige IDs zu generieren.
# In deinem Fall erzeugst du daraus stabile IDs für die Chunks,
# die du in Qdrant speicherst.

import os
# `os` erlaubt den Zugriff auf Umgebungsvariablen und andere Betriebssystemfunktionen.
# Du liest z. B. `GEMINI_MODEL` und `GEMINI_API_KEY` aus den Umgebungsvariablen.

import datetime 
# `datetime` wäre für Zeitstempel etc. da, wird in dieser Datei aktuell aber nicht genutzt.

from data_loader import load_and_chunk_pdf, embed_texts
# Aus `data_loader.py` importierst du zwei Kernfunktionen:
#   - `load_and_chunk_pdf(path)`: liest ein PDF, extrahiert Text und zerlegt ihn in Chunks.
#   - `embed_texts(texts)`: erzeugt Embeddings (Vektoren) für eine Liste von Texten über Gemini.
# Diese Funktionen bilden den "Datenvorbereitungs"-Teil deines RAG-Workflows.

from vector_database import QdrantStorage
# `QdrantStorage` ist eine Hilfsklasse (in `vector_database.py`), die sich um die
# Kommunikation mit Qdrant kümmert:
#   - Collection anlegen (falls nicht vorhanden)
#   - Vektoren (Embeddings) upserten
#   - Vektoren basierend auf einer Query suchen

from custom_types import RAGChunkAndSrc, RAGSearchResult, RAGUpsertResult, RAQQueryResult
# Aus `custom_types.py` importierst du Pydantic-Modelle, die als "Datenverträge" dienen:
#   - `RAGChunkAndSrc`: Kombination aus Text-Chunks und `source_id`.
#   - `RAGUpsertResult`: Ergebnis des Ingest-/Upsert-Schritts (Anzahl der Chunks).
#   - `RAGSearchResult`: Ergebnis einer semantischen Suche in Qdrant (Kontexte + Quellen).
#   - `RAQQueryResult`: theoretisches Endergebnis einer RAG-Anfrage (Antwort + Quellen + Anzahl Kontexte).
# In diesem File nutzt du aktuell `RAGChunkAndSrc`, `RAGSearchResult` und `RAGUpsertResult` aktiv.


from google import genai
from google.genai import types
# `genai` ist das Python-SDK von Google AI (Gemini).
# Über `genai.Client` sprichst du den LLM-Dienst an (z. B. `generate_content`).
# `types` enthält Konfigurationsklassen wie `GenerateContentConfig`.

load_dotenv()
# Lädt die Umgebungsvariablen aus der `.env`-Datei.
# Wichtig: Hier müssen z. B. `GEMINI_API_KEY` und optional `GEMINI_MODEL` gesetzt sein.
# Danach können sie über `os.getenv(...)` bzw. `os.environ[...]` gelesen werden.


# Gemini-Konfiguration
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
# `GEMINI_MODEL` ist der Modellname, den du für den Aufruf von `generate_content` verwendest.
# Du liest ihn zuerst aus der Umgebungsvariablen `GEMINI_MODEL`.
# Falls diese nicht gesetzt ist, nimmst du `"gemini-2.5-flash"` als Standard.
# Wichtig: Der Name muss ein wirklich existierendes Modell sein, das von deinem
# Gemini-Account genutzt werden darf.

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
# Erzeugt einen Gemini-Client mit dem API-Schlüssel aus `GEMINI_API_KEY`.
# Dieser Client wird später in der Query-Funktion genutzt, um Antworten
# aus den Kontexten zu generieren.


inngest_client = inngest.Inngest(
app_id="app_using_rag",
logger=logging.getLogger("uvicorn"), 
is_production=False, 
serializer=inngest.PydanticSerializer()
)
# Hier erzeugst du den Inngest-Client:
#   - `app_id="app_using_rag"`: Name deiner Inngest-Applikation. WICHTIG:
#     Die gleiche `app_id` muss im Frontend verwendet werden (`streamlit_app.py`),
#     damit Events und Functions zueinander passen.
#   - `logger=logging.getLogger("uvicorn")`: Inngest nutzt den uvicorn-Logger,
#     damit Logs in der gleichen Konsole erscheinen wie deine FastAPI-App.
#   - `is_production=False`: Dev-Modus; gut für lokale Entwicklung.
#   - `serializer=inngest.PydanticSerializer()`: Inngest weiß damit, wie es
#     deine Pydantic-Modelle (z. B. `RAGChunkAndSrc`) sicher serialisiert
#     und wieder deserialisiert, wenn Steps ausgeführt werden.


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
# Diese Dekoration registriert eine Inngest-Funktion:
#   - `fn_id="RAG: Ingest PDF"`: Anzeigename im Inngest-Dashboard.
#   - `trigger=inngest.TriggerEvent(event="rag/ingest_pdf")`:
#       Die Funktion wird ausgeführt, wenn ein Event mit dem Namen
#       `"rag/ingest_pdf"` an Inngest geschickt wird.
#       Dieses Event wird z. B. aus deinem Frontend (Streamlit) gesendet:
#       `inngest.Event(name="rag/ingest_pdf", data={...})`.


async def rag_ingest_pdf_function(ctx : inngest.Context):
    # Dies ist die eigentliche Inngest-Funktion, die PDF-Daten
    # in deinen Vektorspeicher (Qdrant) ingestet.
    # `ctx` ist der Kontext von Inngest und enthält u. a.:
    #   - `ctx.event`: das auslösende Event mit `data` (z. B. `pdf_path`)
    #   - `ctx.step`: API, um Steps mit `ctx.step.run(...)` auszuführen.

    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        # Interne Hilfsfunktion (synchron), die:
        #   1. Den Pfad zur PDF-Datei aus dem Event liest.
        #   2. Das PDF lädt und in Text-Chunks zerlegt (`load_and_chunk_pdf`).
        #   3. Das Ergebnis als `RAGChunkAndSrc` zurückgibt.

        pdf_path = ctx.event.data["pdf_path"]
        # Aus dem Event (z. B. aus dem Frontend gesendet) wird
        # der Schlüssel `pdf_path` aus `data` gelesen.
        # Beispiel-Event:
        #   { "name": "rag/ingest_pdf", "data": { "pdf_path": "C:/foo.pdf" } }

        source_id = ctx.event.data.get("source_id", pdf_path)
        # Optional kann eine explizite `source_id` im Event angegeben werden.
        # Wenn nicht, wird der Dateipfad (`pdf_path`) als `source_id` verwendet.
        # Diese `source_id` wird später in Qdrant gespeichert, damit du weißt,
        # aus welchem Dokument ein Chunk stammt.

        chunks = load_and_chunk_pdf(pdf_path)
        # Ruft deine Funktion aus `data_loader.py` auf:
        #   - PDF wird gelesen.
        #   - Text wird extrahiert.
        #   - Text wird in Chunks zerteilt.
        # Rückgabewert ist eine Liste von Text-Strings (Chunks).

        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)
        # Verpackt `chunks` und `source_id` in ein Pydantic-Modell.
        # Vorteil:
        #   - Klare Struktur.
        #   - Automatische Validierung.
        #   - Inngest kann diese Struktur mit dem PydanticSerializer sauber handhaben.


    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        # Zweite Hilfsfunktion:
        #   - Nimmt ein `RAGChunkAndSrc` entgegen.
        #   - Embeddet die Chunks über Gemini.
        #   - Speichert Embeddings + Metadaten in Qdrant (`QdrantStorage().upsert(...)`).
        #   - Gibt ein `RAGUpsertResult` mit der Anzahl der Chunks zurück.

        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id 

        if not chunks:
        # Entweder einfach 0 zurückgeben:
        # return RAGUpsertResult(ingested=0)

        # oder explizit Fehler werfen, dann siehst du das Problem früh:
            raise ValueError(f"Keine Chunks für Quelle '{source_id}' – PDF leer oder Pfad falsch?")
        # Sicherungslogik:
        #   - Wenn keine Chunks erzeugt werden konnten (z. B. weil das PDF
        #     nur Bilder enthält oder der Pfad falsch ist), wird ein Fehler
        #     geworfen.
        #   - Dadurch siehst du direkt im Inngest-Run, dass bei diesem Dokument
        #     etwas nicht stimmt.

        vecs = embed_texts(chunks)
        # Wandelt alle Text-Chunks in Embedding-Vektoren um:
        #   - Ruft `embed_texts` aus `data_loader.py`.
        #   - Verwendet das Gemini-Embedding-Modell `gemini-embedding-001`.
        #   - Ergebnis: Liste von Float-Listen, eine pro Chunk.

        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id} : {i}")) for i in range(len(chunks))]
        # Erzeugt stabile IDs für jeden Chunk:
        #   - `uuid.uuid5` erstellt eine UUID basierend auf einem Namen (hier: Kombination
        #     aus `source_id` und Index `i`).
        #   - Dadurch bekommst du für denselben (Dokument, Index)-Eintrag wieder die
        #     gleiche UUID, falls du ihn erneut ingestest. Das ist für `upsert`
        #     praktisch (aktualisieren statt duplizieren).

        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        # Payloads sind Zusatzinformationen, die in Qdrant zu jedem Vektor gespeichert werden.
        # Hier speicherst du:
        #   - `source`: Quelle (z. B. Pfad der PDF).
        #   - `text`: der eigentliche Text des Chunks.
        # Diese Infos brauchst du später, wenn du Treffer zurück an den Nutzer gibst.

        QdrantStorage().upsert(ids, vecs, payloads)
        # Hier rufst du deine Qdrant-Hilfsklasse auf:
        #   - Stellt sicher, dass die Collection existiert.
        #   - Schreibt die Vektoren (`vecs`) mit den IDs (`ids`)
        #     und Payloads (`payloads`) in Qdrant.
        # Damit ist der Ingest-Schritt abgeschlossen: die Inhalte sind nun
        # im Vektorspeicher und können bei Queries gefunden werden.

        return RAGUpsertResult(ingested=len(chunks))
        # Gibt ein `RAGUpsertResult` zurück, das die Anzahl der ingesteten
        # Chunks enthält. Dieses Modell wird in `ctx.step.run` unten
        # wieder in ein Dictionary konvertiert und landet im Run-Output.


    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    # Inngest-Step 1: "load-and-chunk"
    #   - Führt `_load(ctx)` in einem eigenen Step aus.
    #   - Der Name `"load-and-chunk"` taucht im Inngest-Dashboard auf.
    #   - `output_type=RAGChunkAndSrc` sagt Inngest, dass der Rückgabewert
    #     in dieses Pydantic-Modell deserialisiert werden soll.
    #   - `chunks_and_src` ist danach eine Instanz von `RAGChunkAndSrc`.

    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    # Inngest-Step 2: "embed-and-upsert"
    #   - Führt `_upsert(chunks_and_src)` aus.
    #   - Der Name `"embed-and-upsert"` bildet den zweiten sichtbaren Step.
    #   - `output_type=RAGUpsertResult` sorgt für typisierte Rückgabe.
    #   - `ingested` ist danach eine Instanz von `RAGUpsertResult`.

    return ingested.model_dump()
    # `model_dump()` wandelt das Pydantic-Modell in ein normales Python-`dict` um.
    # Dieses Dict ist der eigentliche Rückgabewert der Inngest-Funktion und wird
    # im Inngest-Run gespeichert. Du kannst es im Dashboard und über die API auslesen.


@inngest_client.create_function(
fn_id="RAG: Query PDF",
trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")

)
# Registriert eine zweite Inngest-Funktion:
#   - `fn_id="RAG: Query PDF"`: Anzeigename im Inngest-Dashboard.
#   - `event="rag/query_pdf_ai"`: Diese Funktion wird ausgelöst, wenn ein
#     Event mit genau diesem Namen gesendet wird.
# Das Query-Event wird z. B. aus deinem Streamlit-Frontend gesendet, wenn der Nutzer
# eine Frage zu den inges­teten PDFs stellt.


async def rag_query_pdf_ai(ctx: inngest.Context):
    # Diese Funktion führt den eigentlichen RAG-Query-Flow aus:
    #   1. Frage (`question`) aus dem Event lesen.
    #   2. Text der Frage embedden und in Qdrant nach ähnlichen Chunks suchen.
    #   3. Die gefundenen Kontexte mit der Frage an Gemini schicken.
    #   4. Antwort und Quellen zurückgeben.

    def _search(question: str, top_k: int=5) -> RAGSearchResult:
        # Hilfsfunktion für die Suche in Qdrant:
        #   - Wandelt die Frage in einen Embedding-Vektor um.
        #   - Sucht in Qdrant nach den `top_k` ähnlichsten Chunks.
        #   - Verpackt das Ergebnis in `RAGSearchResult`.

        query_vec = embed_texts([question])[0]
        # Erzeugt Embeddings für eine Liste mit einem Eintrag `[question]`.
        # Rückgabe ist `list[list[float]]`, daher `[0]`, um den ersten (und einzigen)
        # Vektor zu nehmen.
        # Dieser Vektor dient als Query-Vektor für die Vektor-Suche in Qdrant.

        store = QdrantStorage()
        # Erzeugt eine Instanz von `QdrantStorage`, die sich um die Kommunikation
        # mit der Qdrant-Instanz kümmert (HTTP-Client, Collection etc.).

        found = store.search(query_vec, top_k)
        # Führt eine semantische Suche in Qdrant aus:
        #   - `query_vec`: Embedding der Frage.
        #   - `top_k`: Anzahl der zurückzugebenden Treffer.
        # `found` ist hier ein Dictionary mit zwei Keys:
        #   - `"contexts"`: Liste der gefundenen Text-Chunks.
        #   - `"sources"`: Liste der zugehörigen Quellen.

        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])
        # Verpackt das Suchergebnis in ein Pydantic-Modell.
        # Dieses wird dann im Inngest-Step genutzt, um typisierte Daten zu haben.

    question = ctx.event.data["question"]
    # Die Benutzerfrage wird aus dem Event gelesen.
    # Das Event wird z. B. aus deinem Streamlit-Frontend gesendet:
    #   { "name": "rag/query_pdf_ai", "data": { "question": "...", "top_k": 5 } }

    top_k = int(ctx.event.data.get("top_k", 5))
    # Wie viele Kontexte möchtest du maximal zurückbekommen?
    # Der Wert kommt ebenfalls aus dem Event (`data["top_k"]`), Standard ist 5.

    found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult)
    # Inngest-Step `"embed-and-search"`:
    #   - Führt `_search(question, top_k)` aus.
    #   - `output_type=RAGSearchResult` sorgt für typisiertes Ergebnis.
    #   - `found` ist danach eine Instanz von `RAGSearchResult` mit:
    #       - `found.contexts`: Liste der gefundenen Text-Chunks.
    #       - `found.sources`: Liste der zugehörigen Quellen.

    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    # Baut einen großen Textblock aus allen Kontexten auf, der später an Gemini
    # übergeben wird. Jeder Kontext wird mit einem Bullet-Point `- ` versehen
    # und mit einer Leerzeile getrennt.
    #
    # Ergebnis sieht ungefähr so aus:
    #   - Kontext 1 Text ...
    #
    #   - Kontext 2 Text ...
    #
    #   - Kontext 3 Text ...

    prompt = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question:{question}\n"
        "Answer concisely using the context above."
    )
    # `prompt` ist die Eingabe für das generative Modell (LLM).
    # Du sagst dem Modell explizit:
    #   - Nutze NUR den gegebenen Kontext.
    #   - Beantworte die Frage kurz und präzise.
    # Dieser Prompt wird als `contents` an `generate_content` weitergegeben.


    result = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
             temperature=0.2,
              max_output_tokens=1024,
            )
          )
    # Hier rufst du das LLM (Gemini) auf:
    #   - `model=GEMINI_MODEL`: z. B. "gemini-2.5-flash" (oder ein anderer Name).
    #   - `contents=prompt`: dein Prompt mit Kontext und Frage als String.
    #   - `config=GenerateContentConfig(...)`:
    #       * `temperature=0.2`: geringe Zufälligkeit -> eher deterministische Antworten.
    #       * `max_output_tokens=1024`: maximale Länge der Antwort.
    #
    # Rückgabe `result` ist ein Objekt des Gemini-SDKs, das u. a. `text` enthält,
    # also den generierten Antworttext des Modells.

    answer = (result.text or "").strip()
    # Hier extrahierst du den Antworttext:
    #   - `result.text` ist der generierte Text (kann theoretisch `None` sein).
    #   - `or ""` stellt sicher, dass du mit einem leeren String weiterarbeitest,
    #     falls `result.text` `None` ist.
    #   - `strip()` entfernt führende und nachfolgende Leerzeichen/Zeilenumbrüche.

    
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}
    # Die Funktion gibt ein Dictionary zurück, das die wichtigsten Infos für
    # das Frontend enthält:
    #   - `"answer"`: die generierte Antwort von Gemini.
    #   - `"sources"`: Liste der Quellen (z. B. Pfade der PDFs) aus `found`.
    #   - `"num_contexts"`: Anzahl der Kontexte, die tatsächlich in `context_block`
    #     enthalten waren.
    #
    # Dieses Ergebnis kann im Inngest-Run angeschaut und im Streamlit-Frontend
    # dargestellt werden (z. B. Antwort anzeigen, darunter die Quellen listen).


application = FastAPI()
# Erzeugt die FastAPI-Applikation.
# Diese App:
#   - wird von `uvicorn` gestartet (z. B. `uvicorn main:application --reload`)
#   - dient als HTTP-Server
#   - und integriert über `inngest.fast_api.serve` den Inngest-Endpunkt.


inngest.fast_api.serve(application, inngest_client, [rag_ingest_pdf_function, rag_query_pdf_ai])
# Diese Funktion verbindet deine FastAPI-App mit Inngest:
#   - `application`: die oben erzeugte FastAPI-Instanz.
#   - `inngest_client`: dein Inngest-Client mit `app_id="app_using_rag"`.
#   - `[rag_ingest_pdf_function, rag_query_pdf_ai]`: Liste der Inngest-Funktionen,
#     die bereitgestellt werden sollen.
#
# `serve(...)` richtet unter `/api/inngest` einen HTTP-Endpunkt ein, über den
# der Inngest Dev Server (z. B. `npx inngest-cli dev -u http://localhost:8000/api/inngest`)
# deine Funktionen aufrufen kann.
#
# Ablauf im Zusammenspiel:
#   1. Du startest FastAPI: `uvicorn main:application --reload`.
#   2. Du startest den Inngest Dev Server: `npx inngest-cli dev -u http://localhost:8000/api/inngest`.
#   3. Dein Streamlit-Frontend sendet Events (`rag/ingest_pdf`, `rag/query_pdf_ai`) an Inngest.
#   4. Inngest ruft über `/api/inngest` deine Funktionen `rag_ingest_pdf_function`
#      bzw. `rag_query_pdf_ai` auf.
#   5. Ergebnisse werden im Inngest-Run gespeichert und vom Frontend wieder abgeholt.
