from google import genai
# `genai` ist das offizielle Python-SDK für Google AI / Gemini.
# Über dieses Modul sprichst du den Gemini-Dienst an:
#   - für Embeddings (Vektoren) von Texten
#   - und auch für generative Modelle (LLM), falls du möchtest.
# In dieser Datei nutzt du den Client speziell für Text-Embeddings.

from llama_index.readers.file import PDFReader
# `PDFReader` ist ein Hilfsmodul aus LlamaIndex.
# Es liest eine PDF-Datei ein und gibt eine Liste von "Dokumenten" zurück,
# die in der Regel jeweils den Text einer Seite enthalten.
# Diese Dokumente haben normalerweise ein Attribut `text`, aus dem du
# den extrahierten Klartext bekommst.

from llama_index.core.node_parser import SentenceSplitter
# `SentenceSplitter` ist ein Text-Chunker aus LlamaIndex.
# Er nimmt längere Texte und teilt sie in kleinere Abschnitte (Chunks),
# damit diese:
#   - in das Kontextfenster deines LLM passen
#   - sich besser für die semantische Suche (RAG) eignen.

from dotenv import load_dotenv
# `load_dotenv` lädt Umgebungsvariablen aus einer `.env`-Datei.
# In deinem Projekt liegt dort unter anderem der `GEMINI_API_KEY`,
# mit dem sich das `genai.Client()`-Objekt bei Google AI authentifiziert.

load_dotenv()
# Hier wird die `.env`-Datei direkt beim Import dieser Datei eingelesen.
# Dadurch stehen alle Umgebungsvariablen (insbesondere `GEMINI_API_KEY`)
# schon zur Verfügung, bevor der Gemini-Client erstellt wird.


client = genai.Client()
# Erzeugt eine Client-Instanz für die Gemini-API.
# Dieser Client liest automatisch den API-Key aus der Umgebung
# (z. B. `GEMINI_API_KEY`), den du über `.env` gesetzt hast.
# Dieses `client`-Objekt wird weiter unten in `embed_texts(...)` benutzt,
# um Embeddings für Textlisten anzufragen.

EMBED_MODEL = "gemini-embedding-001"
# Name des Embedding-Modells, das du benutzen möchtest.
# Dieses Modell konvertiert Texte in Zahlenvektoren (Embeddings).
# Wichtig:
#   - Der Modellname muss tatsächlich für deinen API-Account verfügbar sein.
#   - Die Dimension (Anzahl Zahlen im Vektor) muss zu deiner Qdrant-Collection
#     passen. In `vector_database.py` benutzt du z. B. `dim=3072`.

EMBED_DIM = 3072
# Erwartete Dimension der Embeddings des gewählten Modells.
# Diese Zahl ist wichtig für den Vektorspeicher (Qdrant):
#   - In `vector_database.QdrantStorage` wird eine Collection
#     mit genau dieser Dimension angelegt.
#   - Die Vektoren, die `embed_texts(...)` liefert, müssen diese Dimension haben;
#     sonst würde Qdrant einen Fehler werfen.

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)
# Instanz des `SentenceSplitter`, der zusammenhängende Texte in kleinere
# Chunks zerteilt:
#   - `chunk_size=1000`: Zielgröße eines Chunks (z. B. Zeichenanzahl).
#   - `chunk_overlap=200`: Überlappung zwischen zwei Chunks; so geht nicht
#     jeder Satz genau an der Chunk-Grenze verloren, sondern wird ggf. in
#     zwei Chunks wiederholt. Das verbessert den semantischen Zusammenhang.
#
# Dieser `splitter` wird unten in `load_and_chunk_pdf(...)` verwendet,
# um die aus dem PDF extrahierten Texte für RAG vorzubereiten.


def load_and_chunk_pdf(path: str):
    # Diese Funktion übernimmt den kompletten "Load + Chunk"-Schritt:
    #   1. Einlesen der PDF-Datei von `path` mit `PDFReader`.
    #   2. Ausgabe einiger Debug-Infos (wie viele Seiten, wie viel Text).
    #   3. Extraktion des Texts aus den PDF-Dokumenten.
    #   4. Aufteilung der Texte in kleinere Chunks mit dem `SentenceSplitter`.
    #   5. Rückgabe einer Liste von Text-Chunks.
    #
    # In `main.py` wird diese Funktion in `rag_ingest_pdf_function` aufgerufen:
    #   - `_load(...)` ruft `load_and_chunk_pdf(pdf_path)` auf
    #   - und verpackt das Ergebnis in das Pydantic-Modell `RAGChunkAndSrc`.

    print(f"[DEBUG] Lese PDF: {path}")
    # Debug-Ausgabe, damit du im Terminal siehst, welches konkrete PDF
    # gerade verarbeitet wird. Sehr hilfreich, wenn mehrere Dateien getestet werden
    # oder sich ein Pfad als falsch herausstellt.

    docs = PDFReader().load_data(file=path)
    # `PDFReader().load_data(file=path)` liest das PDF und baut eine Liste
    # von "Dokument"-Objekten, typischerweise eines pro Seite.
    # Jedes dieser Objekte sollte ein Feld `text` haben, in dem der extrahierte
    # Klartext der Seite steht.

    print(f"[DEBUG] Anzahl docs: {len(docs)}")
    # Debug-Ausgabe: zeigt, wie viele Dokumente (z. B. Seiten) gefunden wurden.
    # Wenn hier `0` steht, konnte der Reader entweder nichts laden oder das PDF
    # ist leer / unlesbar.

    for i, d in enumerate(docs):
        print(f"[DEBUG] Doc {i}: type={type(d)}, text_len={len(getattr(d, 'text', '') or '')}")
        # Für jede Seite / jedes Dokument werden hier zusätzliche Infos ausgegeben:
        #   - `type(d)`: zeigt den konkreten Datentyp der Dokumentinstanz.
        #   - `text_len`: Länge des Textes in Zeichen (`len(d.text)`).
        #
        # Wenn `text_len` immer `0` ist, ist das ein Hinweis darauf, dass:
        #   - das PDF nur Bilder enthält (Scan ohne OCR)
        #   - oder der Reader aus irgendeinem Grund keinen Text extrahieren konnte.

    texts = [d.text for d in docs if getattr(d, "text", None)]
    # Aus allen Dokumenten werden jetzt nur die `text`-Felder gesammelt,
    # die wirklich Text enthalten:
    #   - `getattr(d, "text", None)` prüft, ob `d.text` existiert.
    #   - Nur wenn `d.text` nicht `None` und nicht leer ist, wird er übernommen.
    # Ergebnis: `texts` ist eine Liste von Strings, meist einer pro Seite.

    chunks = []
    # Leere Liste, in der nachher alle Text-Chunks gesammelt werden.

    for t in texts:
        # Hier wird jeder vollständige Text (z. B. Seiteninhalt) in kleinere
        # Stücke aufgeteilt.
        chunks.extend(splitter.split_text(t))
        # `splitter.split_text(t)` gibt eine Liste von Chunks zurück.
        # Mit `extend(...)` hängen wir diese Chunks an die `chunks`-Liste an.
        #
        # Am Ende enthält `chunks` alle Text-Abschnitte des Dokuments,
        # bereit für:
        #   - Embedding (in `embed_texts`)
        #   - Speicherung in Qdrant
        #   - Verwendung als Kontext für das LLM.

    print(f"[DEBUG] Anzahl Chunks: {len(chunks)}")
    # Debug-Ausgabe: zeigt, wie viele Chunks insgesamt erzeugt wurden.
    # Wenn `0`, ist entweder kein Text im PDF vorhanden oder der Text war
    # zu kurz / fehlerhaft. In `main.py` wird dieser Fall explizit geprüft
    # und mit einer Fehlermeldung abgefangen.

    return chunks
    # Rückgabe: Liste von Strings (Text-Chunks).
    # Diese Liste wird in `main.py` weitergereicht, in `RAGChunkAndSrc` verpackt
    # und schließlich zusammen mit Embeddings in Qdrant gespeichert.


def embed_texts(texts:list[str]) -> list[list[float]]:
    # Diese Funktion nimmt eine Liste von Texten entgegen und gibt eine
    # Liste von Embedding-Vektoren zurück.
    #
    # Verwendung im Projekt:
    #   - In `main.py` im Ingest-Schritt `_upsert(...)`:
    #         vecs = embed_texts(chunks)
    #     -> diese Embeddings werden in Qdrant gespeichert.
    #
    #   - In `main.py` im Query-Schritt `_search(...)`:
    #         query_vec = embed_texts([question])[0]
    #     -> die Frage des Nutzers wird in einen Embedding-Vektor umgewandelt,
    #        um damit in Qdrant nach ähnlichen Text-Chunks zu suchen.

    if not texts:
        # Falls die Liste `texts` leer ist, gibt es nichts zu embedden.
        # Die Gemini-API würde bei einem Request mit `contents=[]`
        # einen Fehler zurückgeben (`INVALID_ARGUMENT`).
        #
        # Durch diese Abfrage wird dieser Sonderfall abgefangen:
        #   - Es wird einfach eine leere Liste zurückgegeben.
        #   - Der aufrufende Code kann dann selbst entscheiden,
        #     wie er mit "keine Embeddings" umgeht.
        #     (z. B. gar keinen Suchvorgang starten.)
        return []

    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
    )
    # Hier wird der eigentliche API-Call an Google AI ausgeführt:
    #   - `model=EMBED_MODEL`: welches Embedding-Modell verwendet werden soll.
    #   - `contents=texts`: Liste der Eingabetexte, für die Embeddings
    #     berechnet werden sollen.
    #
    # Die Antwort enthält u. a.:
    #   - `response.embeddings`: eine Liste von Embedding-Objekten.
    # Jedes Embedding-Objekt hat ein Feld `values` mit der eigentlichen
    # Zahlenliste (Vektor).

    return [emb.values for emb in response.embeddings]
    # Rückgabe: Liste von Vektoren (jeweils `list[float]`).
    # Die i-te Liste gehört zum i-ten Text aus `texts`.
    #
    # Beispiel:
    #   texts = ["Hallo", "Welt"]
    #   response.embeddings[0].values -> Embedding von "Hallo"
    #   response.embeddings[1].values -> Embedding von "Welt"
    #
    # Diese Vektoren werden in `vector_database.QdrantStorage.upsert(...)`
    # zusammen mit IDs und Payloads in Qdrant gespeichert und später
    # für semantische Suche wiederverwendet.
