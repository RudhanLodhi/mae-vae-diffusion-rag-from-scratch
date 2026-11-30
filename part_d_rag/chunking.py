"""Word-based overlapping chunking for PubMed abstracts (Part D.1)."""


def chunk_text(text, max_words=150, overlap=30):
    """Split a text string into overlapping chunks of at most `max_words` words.

    Args:
        text (str): Input abstract text.
        max_words (int): Maximum number of whitespace-delimited words per chunk.
        overlap (int): Number of words shared between consecutive chunks.

    Returns:
        list of str: Non-empty text chunks, each with at most `max_words` words.
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    step = max_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
    return chunks


def chunk_corpus(corpus, max_words=150, overlap=30):
    """Chunk every abstract in a BioASQ corpus while tracking each chunk's abstract ID.

    Args:
        corpus (dict): Mapping from abstract_id (int) to abstract text (str).
        max_words (int): Maximum words per chunk (default 150).
        overlap (int): Overlapping words between consecutive chunks (default 30).

    Returns:
        list of dict: List of chunk records with keys `chunk_id`, `abstract_id`, and `text`.
    """
    chunks = []
    for abstract_id in sorted(corpus.keys()):
        for piece in chunk_text(corpus[abstract_id], max_words=max_words, overlap=overlap):
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "abstract_id": int(abstract_id),
                    "text": piece,
                }
            )
    return chunks
