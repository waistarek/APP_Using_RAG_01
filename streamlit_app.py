import asyncio
# `asyncio` ist das Standardmodul in Python für asynchrone Programmierung.
# Hier wird es verwendet, um asynchrone Funktionen (`async def ...`)
# aus synchronem Code heraus auszuführen (z. B. `asyncio.run(...)`).

from pathlib import Path
# `Path` ist ein komfortabler Dateipfad-Typ aus dem `pathlib`-Modul.
# Er erleichtert das Arbeiten mit Pfaden (z. B. `uploads_dir / file.name`).

import time
# `time` wird hier für einfache Pausen (`time.sleep`) und für das Messen
# von Zeitdauern (in `wait_for_run_output`) genutzt.

import streamlit as st
# `streamlit` ist das Framework für dein Frontend.
# Alles, was mit `st.*` beginnt, steuert die Oberfläche:
#   - Überschriften
#   - Formulare
#   - Buttons
#   - Dateiupload usw.

import inngest
# Das Inngest-Python-SDK. Damit sendest du von der Streamlit-App Events
# an deine Inngest-Funktionen im Backend (in `main.py`).

from dotenv import load_dotenv
# Lädt Umgebungsvariablen aus einer `.env`-Datei.
# Das ist praktisch, um z. B. die Inngest-API-URL oder andere Konfigurationen
# von außen zu steuern.

import os
# Zugriff auf Betriebssystem-Funktionen und Umgebungsvariablen (`os.getenv`).

import requests
# `requests` ist eine einfache HTTP-Client-Bibliothek.
# Hier wird sie genutzt, um direkt auf die HTTP-API des Inngest Dev Servers
# zuzugreifen (z. B. `/events/{id}/runs` abfragen).


load_dotenv()
# Liest die `.env`-Datei ein, damit Umgebungsvariablen wie `INNGEST_API_BASE`
# zur Verfügung stehen, bevor die Streamlit-App weiterläuft.


st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")
# Grundeinstellungen für die Streamlit-Seite:
#   - `page_title`: Titel oben im Browser-Tab.
#   - `page_icon`: Emoji/Icon im Tab.
#   - `layout="centered"`: Inhalt wird in der Mitte ausgerichtet.


@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    # Diese Funktion erzeugt genau EINEN Inngest-Client und cached ihn.
    # Durch den `@st.cache_resource`-Decorator wird der Client nur einmal
    # angelegt und bei weiteren Aufrufen wiederverwendet.
    # Das ist effizienter und verhindert unnötige Neu-Verbindungen.
    return inngest.Inngest(app_id="app_using_rag", is_production=False)
    # `app_id="app_using_rag"`:
    #   - muss exakt zur `app_id` im Backend (`main.py`) passen,
    #     damit Events und Funktionen in derselben Inngest-App landen.
    # `is_production=False`:
    #   - bedeutet Dev-Modus, passend zum lokalen Inngest Dev Server.


def save_uploaded_pdf(file) -> Path:
    # Diese Funktion speichert eine hochgeladene PDF-Datei lokal ab und
    # gibt den Pfad dazu zurück.
    # Sie wird im oberen Teil der Seite aufgerufen, wenn der Nutzer eine
    # PDF-Datei über das Upload-Widget auswählt.

    uploads_dir = Path("uploads")
    # `uploads_dir` ist der Basisordner, in dem alle hochgeladenen PDFs
    # gespeichert werden sollen.

    uploads_dir.mkdir(parents=True, exist_ok=True)
    # Stellt sicher, dass der Ordner existiert:
    #   - `parents=True`: legt auch übergeordnete Ordner an, falls nötig.
    #   - `exist_ok=True`: kein Fehler, wenn der Ordner schon existiert.

    file_path = uploads_dir / file.name
    # Der endgültige Pfad zur Datei:
    #   - Ordner `uploads/`
    #   - plus der Original-Dateiname des Uploads.

    file_bytes = file.getbuffer()
    # `file.getbuffer()` holt die Roh-Bytes des hochgeladenen Files.
    # Streamlit liefert hier ein File-like-Objekt.

    file_path.write_bytes(file_bytes)
    # Speichert die Bytes unter `file_path` auf dem lokalen Dateisystem.

    return file_path
    # Gibt den Pfad zurück, damit dieser später an das Backend (Inngest-Event)
    # weitergegeben werden kann.


async def send_rag_ingest_event(pdf_path: Path) -> None:
    # Diese asynchrone Funktion sendet ein Inngest-Event, um ein PDF
    # im Backend zu ingestieren.
    # Sie wird direkt nach dem Upload aufgerufen.

    client = get_inngest_client()
    # Holt den (gecachedten) Inngest-Client.

    await client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name,
            },
        )
    )
    # Sendet ein Event an Inngest:
    #   - `name="rag/ingest_pdf"`:
    #       * Muss exakt zu dem Event passen, auf das deine Inngest-Funktion
    #         `rag_ingest_pdf_function` in `main.py` hört.
    #   - `data`:
    #       * `pdf_path`: absoluter Pfad zur gespeicherten PDF-Datei.
    #       * `source_id`: ein Name für die Quelle (hier der Dateiname).
    # Im Backend liest `rag_ingest_pdf_function` diese Werte aus `ctx.event.data`
    # und startet dann den Ingest-Prozess in Qdrant.


st.title("Upload a PDF to Ingest")
# Überschrift für den ersten Abschnitt:
#   - Hier geht es um das Hochladen und Ingestieren von PDFs.

uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)
# Datei-Upload-Widget:
#   - Beschriftung: "Choose a PDF".
#   - `type=["pdf"]`: nur PDF-Dateien sind erlaubt.
#   - `accept_multiple_files=False`: es kann immer nur eine Datei gleichzeitig gewählt werden.
# Rückgabe:
#   - `uploaded` ist entweder `None` (noch nichts hochgeladen)
#   - oder ein File-Objekt, sobald der Nutzer eine Datei gewählt hat.


if uploaded is not None:
    # Dieser Block wird ausgeführt, sobald der Nutzer eine PDF-Datei ausgewählt hat.

    with st.spinner("Uploading and triggering ingestion..."):
        # Zeigt einen Lade-/Spinner-Indikator mit dieser Nachricht an,
        # solange der Code in diesem `with`-Block läuft.

        path = save_uploaded_pdf(uploaded)
        # Speichert die hochgeladene Datei lokal im Ordner `uploads/`
        # und erhält den Pfad als `Path`-Objekt.

        # Kick off the event and block until the send completes
        asyncio.run(send_rag_ingest_event(path))
        # Führt die asynchrone Funktion `send_rag_ingest_event` synchron aus.
        # `asyncio.run(...)` startet intern eine Event-Loop, führt die async-Funktion aus
        # und wartet, bis sie fertig ist.
        # Ergebnis: Das Ingest-Event wird an Inngest gesendet.

        # Small pause for user feedback continuity
        time.sleep(0.3)
        # Kleine Pause (300 ms), damit die Nutzererfahrung etwas "ruhiger" wirkt
        # und der Statuswechsel (Spinner -> Erfolgsmeldung) nicht zu abrupt ist.

    st.success(f"Triggered ingestion for: {path.name}")
    # Zeigt eine grüne Erfolgsmeldung an, dass das Ingest-Event ausgelöst wurde.

    st.caption("You can upload another PDF if you like.")
    # Kleine Zusatznachricht unter der Erfolgsmeldung.


st.divider()
# Horizontale Trennlinie zwischen dem Upload-Bereich und dem Query-Bereich.

st.title("Ask a question about your PDFs")
# Überschrift für den zweiten Abschnitt:
#   - Hier stellt der Nutzer Fragen zu den zuvor ingestierten PDFs.


async def send_rag_query_event(question: str, top_k: int) -> None:
    # Diese asynchrone Funktion sendet ein Inngest-Event,
    # um eine RAG-Anfrage im Backend auszulösen.
    # Sie wird aufgerufen, wenn der Nutzer über das Formular eine Frage sendet.

    client = get_inngest_client()
    # Inngest-Client wie oben.

    result = await client.send(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={
                "question": question,
                "top_k": top_k,
            },
        )
    )
    # Sendet ein Event mit:
    #   - `name="rag/query_pdf_ai"`:
    #       * Muss exakt zum Trigger der Inngest-Funktion `rag_query_pdf_ai`
    #         in `main.py` passen.
    #   - `data`:
    #       * `question`: die Frage des Nutzers.
    #       * `top_k`: wie viele Kontext-Chunks aus Qdrant geholt werden sollen.
    #
    # `client.send(...)` liefert eine Liste von Event-IDs zurück (hier meist genau eine).
    # Diese ID brauchst du, um später den zugehörigen Inngest-Run abzufragen.

    return result[0]
    # Gibt die erste (und einzige) Event-ID zurück.
    # Diese ID wird später in `wait_for_run_output` verwendet, um das Ergebnis
    # des entsprechenden Runs abzufragen.


def _inngest_api_base() -> str:
    # Liefert die Basis-URL für die Inngest-HTTP-API.
    # Standardmäßig ist das die URL des lokalen Inngest Dev Servers.

    # Local dev server default; configurable via env
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")
    # Wenn die Umgebungsvariable `INNGEST_API_BASE` gesetzt ist, wird diese verwendet.
    # Sonst wird `"http://127.0.0.1:8288/v1"` als Standard angenommen.
    # Das ist genau die URL, unter der der Dev Server (`npx inngest-cli dev`)
    # typischerweise lauscht.


def fetch_runs(event_id: str) -> list[dict]:
    # Diese Funktion fragt beim Inngest-Dev-Server per HTTP nach,
    # welche Runs (Workflows) zu einem bestimmten Event existieren.

    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    # Baut die URL:
    #   z. B. "http://127.0.0.1:8288/v1/events/<EVENT_ID>/runs"

    resp = requests.get(url)
    # Führt einen HTTP-GET-Request auf die URL aus.

    resp.raise_for_status()
    # Wenn der HTTP-Status-Code kein Erfolg (2xx) war, wird hier eine Exception geworfen.
    # Damit bekommst du sofort mit, wenn z. B. der Inngest-Dev-Server nicht läuft
    # oder die URL falsch ist.

    data = resp.json()
    # Wandelt die JSON-Antwort in ein Python-Dictionary um.

    return data.get("data", [])
    # Die relevante Information steckt im Feld `"data"`:
    #   - Das ist eine Liste von Run-Objekten (Workflows), die zu diesem Event
    #     gehören.
    # Falls `"data"` nicht existiert, wird eine leere Liste zurückgegeben.


def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
    # Diese Funktion wartet darauf, dass der Inngest-Run zu einem Event
    # fertig ist (z. B. `Completed`) und gibt dann dessen Output zurück.
    #
    # Vorgehen:
    #   1. Regelmäßig (`poll_interval_s`) mit `fetch_runs` nachsehen, ob ein Run existiert.
    #   2. Wenn ein Run gefunden wird:
    #       - falls Status "Completed" o. ä.: Output zurückgeben.
    #       - falls Status "Failed" oder "Cancelled": Fehler werfen.
    #   3. Wenn `timeout_s` überschritten ist, Timeout-Fehler werfen.

    start = time.time()
    # Startzeit merken, um den Timeout zu überwachen.

    last_status = None
    # Merkt sich den letzten bekannten Status (nur zu Informationszwecken beim Timeout).

    while True:
        runs = fetch_runs(event_id)
        # Holt die Liste der Runs zu dieser Event-ID.

        if runs:
            # Wenn mindestens ein Run existiert:

            run = runs[0]
            # Hier wird der erste Run genommen. In den meisten Fällen gibt es
            # ohnehin nur einen Run pro Event.

            status = run.get("status")
            # Status aus dem Run-Objekt auslesen (z. B. "Pending", "Running",
            # "Completed", "Failed" etc.).

            last_status = status or last_status
            # Falls `status` `None` ist, behalte den letzten bekannten Status.
            # Das ist vor allem für die Timeout-Meldung relevant.

            if status in ("Completed", "Succeeded", "Success", "Finished"):
                # Wenn der Run erfolgreich abgeschlossen wurde,
                # wird der Output zurückgegeben.

                return run.get("output") or {}
                # `run["output"]` ist ein Dictionary, das deine Inngest-Funktion
                # in `main.py` zurückgegeben hat.
                # Falls kein Output vorhanden ist, wird ein leeres Dict zurückgegeben.

            if status in ("Failed", "Cancelled"):
                # Wenn der Run fehlgeschlagen oder abgebrochen ist,
                # wird ein Fehler geworfen, damit du das im Frontend mitbekommst.

                raise RuntimeError(f"Function run {status}")

        if time.time() - start > timeout_s:
            # Prüft, ob die Wartezeit den Timeout überschritten hat.

            raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")
            # Wenn ja, wird ein TimeoutError geworfen, der Informationen
            # über den letzten bekannten Status enthält.

        time.sleep(poll_interval_s)
        # Wenn der Run noch nicht fertig ist und der Timeout nicht erreicht wurde,
        # wartet die Funktion kurz (`poll_interval_s` Sekunden) und versucht es erneut.


with st.form("rag_query_form"):
    # Hier definierst du ein Formular für den Query-Teil.
    # Alles, was innerhalb dieses `with`-Blocks steht, gehört zum Formular
    # mit der Kennung `"rag_query_form"`.

    question = st.text_input("Your question")
    # Texteingabefeld für die Frage des Nutzers.
    # Rückgabe ist ein String (leer, wenn nichts eingegeben wurde).

    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
    # Zahlenfeld für `top_k`:
    #   - `min_value=1`: mindestens 1 Kontext.
    #   - `max_value=20`: maximal 20 Kontexte.
    #   - `value=5`: Standardwert ist 5.
    #   - `step=1`: in Schritten von 1 erhöhen/verringern.

    submitted = st.form_submit_button("Ask")
    # Button, um das Formular abzusenden.
    # `submitted` ist `True`, wenn der Button in diesem Durchlauf gedrückt wurde.

    if submitted and question.strip():
        # Nur wenn das Formular abgeschickt wurde UND die Frage nicht leer ist
        # (nach Entfernen von Leerzeichen), wird die Anfrage ausgelöst.

        with st.spinner("Sending event and generating answer..."):
            # Spinner, der anzeigen soll, dass jetzt Arbeit im Hintergrund passiert
            # (Event senden, auf Antwort des Backends warten, etc.).

            # Fire-and-forget event to Inngest for observability/workflow
            event_id = asyncio.run(send_rag_query_event(question.strip(), int(top_k)))
            # Wie beim Ingest: die asynchrone Funktion `send_rag_query_event`
            # wird mit `asyncio.run` synchron aufgerufen.
            # Ergebnis ist eine `event_id` (String), die das ausgelöste Event
            # eindeutig identifiziert.

            # Poll the local Inngest API for the run's output
            output = wait_for_run_output(event_id)
            # Wartet, bis der Inngest-Run, der durch dieses Event gestartet wurde,
            # fertig ist und gibt dann seinen Output zurück.
            # Output ist ein Dictionary mit Feldern wie:
            #   - "answer"
            #   - "sources"
            #   - "num_contexts"
            # (genau das, was `rag_query_pdf_ai` in `main.py` zurückgibt).

            answer = output.get("answer", "")
            # Die eigentliche Antwort aus dem Output-Dict lesen.
            # Falls das Feld nicht existiert, wird ein leerer String verwendet.

            sources = output.get("sources", [])
            # Liste der Quellen (z. B. Dateinamen der PDFs), aus denen
            # die Antwortkontexte stammen. Falls das Feld fehlt, wird eine
            # leere Liste verwendet.

        st.subheader("Answer")
        # Überschrift für den Ergebnis-Bereich.

        st.write(answer or "(No answer)")
        # Zeigt die Antwort an. Wenn `answer` leer ist, wird "(No answer)" angezeigt.

        if sources:
            # Wenn es Quellen gibt, werden sie unterhalb der Antwort angezeigt.

            st.caption("Sources")
            # Kleiner Untertitel "Sources".

            for s in sources:
                st.write(f"- {s}")
                # Jede Quelle wird in einer neuen Zeile mit einem Bullet angezeigt.
                # So kann der Nutzer sehen, aus welchen Dateien die Antwort
                # abgeleitet wurde.
