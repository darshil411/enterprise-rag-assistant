AMBIGUOUS_TERMS = [
    "it",
    "its",
    "they",
    "them",
    "this",
    "that",
    "those",
    "these",
    "what about",
    "how about"
]


def needs_query_rewrite(query):

    query_lower = query.lower()

    for term in AMBIGUOUS_TERMS:

        if term in query_lower:
            return True

    return False