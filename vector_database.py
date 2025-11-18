from qdrant_client import QdrantClient 
# `QdrantClient` ist der Python-Client für Qdrant.
# Qdrant ist ein Vektorspeicher (Vector Database), in dem du Embeddings
# (also Zahlenvektoren) speichern und später für semantische Suche verwenden kannst.

from qdrant_client.models import VectorParams, Distance, PointStruct 
# `VectorParams`: beschreibt, wie die Vektoren in einer Collection aufgebaut sind
#   (z. B. Dimension und Distanzmethode).
# `Distance`: enthält Konstanten für die Distanzmetrik (z. B. COSINE, EUCLID).
# `PointStruct`: Datenstruktur für einzelne Punkte/Einträge in Qdrant:
#   - ID
#   - Vektor (Embedding)
#   - Payload (zusätzliche Daten wie Text, Quelle usw.)


class QdrantStorage:
    # Diese Klasse kapselt alle Zugriffe auf Qdrant, damit dein übriger Code
    # (z. B. in `main.py`) nicht direkt mit dem Qdrant-Client arbeiten muss.
    #
    # Sie wird in zwei Haupt-Situationen verwendet:
    #   1. Beim Ingest:
    #       - `QdrantStorage().upsert(ids, vecs, payloads)`
    #       - Embeddings + Metadaten werden gespeichert.
    #   2. Beim Query:
    #       - `QdrantStorage().search(query_vec, top_k)`
    #       - passende Chunks werden basierend auf einem Query-Vektor gesucht.

    def __init__(self, url="http://localhost:6333", collection="docs", dim=3072):
        # Konstruktor: wird aufgerufen, wenn du `QdrantStorage()` erstellst.
        #
        # Parameter:
        #   - `url`: Adresse deiner Qdrant-Instanz.
        #       * Standard: `"http://localhost:6333"` (lokaler Docker-Container o. Ä.).
        #   - `collection`: Name der Qdrant-Collection, in der du speicherst/suchst.
        #       * Standard: `"docs"`.
        #   - `dim`: Dimension der Embeddings (Anzahl der Werte pro Vektor).
        #       * Muss zu deinem Embedding-Modell passen (in `data_loader.py`:
        #         `EMBED_DIM = 3072`).

        self.client = QdrantClient(url=url, timeout=30)
        # Erstellt einen Qdrant-Client, der mit der angegebenen URL spricht.
        # `timeout=30` bedeutet, dass Requests nach 30 Sekunden abbrechen,
        # wenn keine Antwort kommt.

        self.collection = collection
        # Speichert den Collection-Namen in der Instanz, damit er nicht ständig
        # neu übergeben werden muss.

        if not self.client.collection_exists(self.collection):
            # Prüft, ob die gewünschte Collection bereits in Qdrant existiert.
            # Falls nicht, wird sie jetzt angelegt.
            #
            # Das ist praktisch, weil du die Collection beim ersten Programmstart
            # automatisch erzeugst und später wiederverwendest.

            self.client.create_collection(
                 collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            # `create_collection` legt eine neue Collection an:
            #   - `collection_name`: der Name der Collection (z. B. "docs").
            #   - `vectors_config`:
            #       * `size=dim`: Dimension der Vektoren (z. B. 3072).
            #       * `distance=Distance.COSINE`: Distanzmetrik für die Ähnlichkeitssuche.
            #
            # COSINE-Distanz ist bei Text-Embeddings sehr üblich.


    def upsert(self, ids, vectors, payloads): 
        # Diese Methode schreibt (oder aktualisiert) Punkte in der Qdrant-Collection.
        #
        # Parameter:
        #   - `ids`: Liste von eindeutigen IDs (z. B. UUIDs für jeden Chunk).
        #   - `vectors`: Liste von Embeddings (jeweils `list[float]`).
        #   - `payloads`: Liste von Dictionaries mit Zusatzinformationen,
        #     z. B.:
        #       { "source": <Dokument-Quelle>, "text": <Chunk-Text> }
        #
        # In `main.py` wird diese Methode in `_upsert(...)` aufgerufen, nachdem:
        #   - `load_and_chunk_pdf` die Chunks erzeugt hat.
        #   - `embed_texts` die Embeddings berechnet hat.

        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]  
        # Erzeugt eine Liste von `PointStruct`-Objekten.
        # Jede Position `i` enthält:
        #   - `id`: eindeutige Kennung des Chunks.
        #   - `vector`: den Embedding-Vektor (z. B. 3072 Werte).
        #   - `payload`: Metadaten (Text + Quelle).
        #
        # Annahme: `ids`, `vectors` und `payloads` haben alle die gleiche Länge
        # und die Einträge sind indexweise aufeinander abgestimmt.

        self.client.upsert(self.collection, points=points)
        # Schickt die Punkte an Qdrant:
        #   - `self.collection`: Name der Collection (z. B. "docs").
        #   - `points=points`: die Liste der zu speichernden oder zu aktualisierenden
        #     Einträge.
        #
        # "Upsert" bedeutet:
        #   - wenn eine ID noch nicht existiert → neuer Eintrag.
        #   - wenn sie existiert → Eintrag wird aktualisiert.
        #
        # Damit kannst du denselben Chunk später erneut ingestieren und überschreibst
        # einfach den alten statt Duplikate zu erzeugen.


    def search(self, query_vector, top_k: int = 5):
        # Diese Methode sucht in Qdrant nach den "ähnlichsten" Vektoren
        # zu einem gegebenen Query-Vektor.
        #
        # Parameter:
        #   - `query_vector`: der Embedding-Vektor der Benutzerfrage.
        #       * In `main.py` kommt der von `embed_texts([question])[0]`.
        #   - `top_k`: wie viele Ergebnisse du maximal zurückbekommen möchtest.
        #       * Standard: 5.
        #
        # Rückgabe ist ein Dictionary mit:
        #   - `"contexts"`: Liste der gefundenen Text-Chunks.
        #   - `"sources"`: Liste der Quellen, aus denen diese Chunks stammen.

        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            with_payload=True,
            limit=top_k
        )
        # Führt die Suche in Qdrant aus:
        #   - `collection_name`: in welcher Collection gesucht wird.
        #   - `query_vector`: der Vektor, zu dem ähnliche Vektoren gesucht werden sollen.
        #   - `with_payload=True`: Qdrant soll nicht nur die Punkte, sondern auch
        #     ihre Payload-Daten zurückgeben (Text und Quelle).
        #   - `limit=top_k`: maximal `top_k` Treffer.
        #
        # `results` ist eine Liste von Objekten, die u. a. Felder wie:
        #   - `id`
        #   - `score` (Ähnlichkeit)
        #   - `payload` (deine gespeicherten Metadaten)
        # enthalten.


        contexts = []
        # Hier werden die gefundenen Text-Chunks gesammelt.

        sources = set()
        # `sources` ist ein Set, d. h. eine Menge ohne Duplikate.
        # So stellst du sicher, dass jede Quelle nur einmal gelistet wird,
        # auch wenn mehrere Chunks aus derselben Quelle kommen.


        for r in results:
            # Iteration über alle gefundenen Treffer (Punkte) aus Qdrant.

            payload = getattr(r, "payload", None) or {}
            # Sicherheitshalber:
            #   - `getattr(r, "payload", None)` holt die Payload, falls vorhanden.
            #   - `or {}`: wenn keine Payload vorhanden ist, nutze ein leeres Dict,
            #     damit `payload.get(...)` nicht crasht.

            text = payload.get("text", "")
            # Extrahiert den eigentlichen Text-Chunks aus der Payload.
            # In `upsert(...)` hast du diesen als `"text"` abgelegt.

            source = payload.get("source", "")
            # Extrahiert die Quelle (z. B. Dateiname oder ID des Dokuments),
            # die du beim Ingest unter `"source"` gespeichert hast.

            if text:
                # Nur wenn tatsächlich Text vorhanden ist (nicht leer):

                contexts.append(text)
                # Füge diesen Text-Chunk zur Liste der Kontexte hinzu.
                # Diese Liste wird später in `main.py` an Gemini übergeben,
                # um daraus eine Antwort zu generieren.

                sources.add(source)
                # Füge die Quelle zur Menge `sources` hinzu.
                # Durch die Verwendung eines Sets werden doppelte Einträge automatisch
                # vermieden (also z. B. nur einmal "mein_dokument.pdf", auch wenn
                # mehrere Chunks daraus gefunden wurden).


        return {"contexts": contexts, "sources": list(sources)}
        # Am Ende gibst du ein Dictionary mit zwei Einträgen zurück:
        #   - `"contexts"`: Liste der Text-Chunks, die als Kontext für das LLM
        #     genutzt werden sollen.
        #   - `"sources"`: Liste der eindeutigen Quellen, aus denen diese Chunks
        #     stammen.
        #
        # In `main.py` wird dieses Dict in `RAGSearchResult` umgewandelt:
        #   found = store.search(query_vec, top_k)
        #   return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])
        #
        # Und später als Kontext in den Prompt für Gemini eingesetzt, sowie im
        # Frontend (`streamlit_app.py`) als Quellenliste angezeigt.
