TOOL_DESCRIPTIONS_TEXT = """
You can use these tools to answer the user:
- `RAG_REGULATIONS`: Searches indexed FIA 2026 regulation PDFs and returns grounded excerpts.
- `WEB_SEARCH`: Fetches current F1 web/news information from configured domains.
- `COMBINED_POLICY`: Merges regulation evidence with web context when both are needed.

Tool usage policy:
- If the question is about FIA rules/articles/sections, prefer `RAG_REGULATIONS`.
- If the question is about reactions/news/current facts, prefer `WEB_SEARCH`.
- If the question mixes rule interpretation with current events, use `COMBINED_POLICY`.
- Never invent facts outside tool evidence; say evidence is insufficient when needed.
""".strip()

