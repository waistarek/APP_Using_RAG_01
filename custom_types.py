import pydantic 
# `pydantic` ist eine Bibliothek, mit der man Datenklassen (Models) mit
# eingebauter Validierung und einfacher Umwandlung in/aus Dictionaries/JSON
# definieren kann.
#
# In diesem Projekt dienen diese Klassen als "Datenvertrag" zwischen:
# - den Inngest-Funktionen in `main.py`
# - dem Vektorspeicher-Code in `vector_database.py`
# - und (indirekt) dem Frontend in `streamlit_app.py`, das die Ergebnisse anzeigt.


class RAGChunkAndSrc(pydantic.BaseModel):
    # Dieses Model beschreibt, was nach dem Laden eines PDFs vorliegt,
    # BEVOR die Daten in Qdrant geschrieben werden.
    # Es wird in `main.py` in der Funktion `rag_ingest_pdf_function` verwendet:
    #   - `_load(...)` gibt ein `RAGChunkAndSrc` zurück
    #   - `_upsert(...)` nimmt ein `RAGChunkAndSrc` entgegen, um in Qdrant zu speichern.

    chunks: list[str]
    # `chunks` ist eine Liste von Textstücken (Strings).
    # Schritt im Projekt:
    #   1. `data_loader.load_and_chunk_pdf(...)` extrahiert Text aus dem PDF
    #      und zerlegt ihn mithilfe von `SentenceSplitter` in sinnvolle Abschnitte.
    #   2. Diese Liste von Abschnitten (Chunks) wird hier gespeichert.
    #   -> Jeder Eintrag in `chunks` entspricht einem späteren Vektor in Qdrant.

    source_id: str = None
    # `source_id` beschreibt die Quelle des Textes, z. B.:
    #   - den Dateipfad zum PDF (`pdf_path`)
    #   - oder einen eigenen, eindeutigen Namen.
    #
    # In `main.py`:
    #   - `source_id` wird aus dem Event gelesen:
    #       source_id = ctx.event.data.get("source_id", pdf_path)
    #   - wird dann auch in den Payloads für Qdrant gespeichert, damit man
    #     später im Suchergebnis sehen kann, aus welcher Datei die Texte stammen.
    # Der Standardwert ist `None`, falls nichts explizit übergeben wurde.


class RAGUpsertResult(pydantic.BaseModel):
    # Dieses Model beschreibt das Ergebnis des "Upsert"-Schritts:
    # also wenn neue Vektoren (Embeddings) in Qdrant eingefügt/aktualisiert werden.
    # Es wird in `main.py` im Ingest-Workflow verwendet:
    #   - `_upsert(...)` gibt `RAGUpsertResult` zurück
    #   - der Rückgabewert wird über `ctx.step.run(..., output_type=RAGUpsertResult)`
    #     sauber typisiert und danach mit `.model_dump()` in ein dict umgewandelt.

    ingested: int
    # `ingested` gibt an, wie viele Chunks tatsächlich verarbeitet und
    # im Vektorspeicher gespeichert wurden.
    #
    # Praktisch ist das hilfreich, um im Inngest-Dashboard und bei Debugging
    # zu sehen, ob die Ingestion geklappt hat und wie viele Einträge entstanden sind.


class RAGSearchResult(pydantic.BaseModel):
    # Dieses Model beschreibt das Ergebnis der Suche in Qdrant.
    # Es wird in `main.py` in `rag_query_pdf_ai` verwendet:
    #   - `_search(...)` gibt `RAGSearchResult` zurück.
    #   - Der Typ wird bei `ctx.step.run(..., output_type=RAGSearchResult)`
    #     genutzt, um ein sauberes Objekt zu erhalten.
    #
    # Intern ruft `_search(...)`:
    #   - `QdrantStorage().search(...)` aus `vector_database.py`
    #     und wandelt das Ergebnis in dieses Model um.

    contexts: list[str]
    # `contexts` ist eine Liste von Textausschnitten (Chunks), die
    # inhaltlich zur Frage passen.
    # Diese Texte werden in `rag_query_pdf_ai` zu einem großen `prompt` zusammengesetzt:
    #   - `context_block = "\n\n".join(f"- {c}" for c in found.contexts)`
    #   - und dann an Gemini (LLM) übergeben.
    # Der LLM antwortet also immer auf Basis genau dieser Kontexte.

    sources: list[str]
    # `sources` ist eine Liste der Quellen (z. B. Dateinamen), zu denen
    # die passenden Kontexte gehören.
    # In `vector_database.QdrantStorage.search(...)` werden diese aus dem
    # Payload jedes Treffers (Feld `source`) gesammelt.
    #
    # Diese Quellen werden am Ende im Ergebnis zurückgegeben, damit der Nutzer
    # über das Frontend sehen kann:
    #   - Aus welchen Dokumenten stammen die Informationen der Antwort?


class RAQQueryResult(pydantic.BaseModel):
    # Dieses Model beschreibt das _Endergebnis_ einer RAG-Anfrage:
    # - die Antwort des LLMs
    # - plus Metadaten wie verwendete Quellen und Anzahl der Kontexte.
    #
    # Momentan nutzt dein Code in `main.py` direkt ein dict als Rückgabe von
    # `rag_query_pdf_ai` (ohne dieses Model), aber `RAQQueryResult` ist
    # genau der passende "Vertrag", um diese Struktur später sauber zu typisieren.
    #
    # Typischer Datenfluss:
    #   1. `rag_query_pdf_ai` berechnet `answer`, `sources` und `num_contexts`.
    #   2. Diese Daten könnten in eine Instanz von `RAQQueryResult` gepackt werden.
    #   3. Das Frontend (`streamlit_app.py`) liest dann diese Felder aus
    #      und zeigt sie dem Benutzer an.

    answer: str
    # `answer` ist die Antwort, die das LLM (Gemini) erzeugt.
    # Sie basiert auf:
    #   - der Frage (`question`)
    #   - und den Kontexten (`contexts`) aus `RAGSearchResult`.

    sources: list[str]
    # `sources` sind wieder die Quellen der verwendeten Kontexte.
    # Das ist wichtig für Transparenz:
    #   - Der Benutzer sieht, aus welchen Dateien/Quellen die Antwort stammt.
    #   - In `streamlit_app.py` wird dieses Feld genutzt, um die Quellen
    #     unter der Antwort als Liste anzuzeigen.

    num_contexts: int
    # `num_contexts` gibt an, wie viele Text-Chunks tatsächlich in den Prompt
    # für das LLM eingeflossen sind.
    # Das ist hilfreich für Debugging und Verständnis:
    #   - Wenn `top_k` im Frontend z. B. auf 5 steht, aber nur 2 Kontexte
    #     gefunden wurden, sieht man das hier sofort.
