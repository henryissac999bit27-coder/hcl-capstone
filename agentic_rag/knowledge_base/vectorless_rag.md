# Vectorless retrieval-augmented generation

Vectorless RAG retrieves source passages without calculating embeddings or
storing vectors. A lexical ranking method such as BM25 compares the words in a
question with the words in each passage. BM25 gives more weight to query terms
that are rare across the document collection and accounts for passage length.

The usual workflow is to load text documents, split them into manageable
passages, rank the passages for each question, and send the best passages to a
language model as context. The language model generates an answer grounded in
that context. Each result should include its source so a reader can verify the
answer.

Vectorless retrieval is simple to run locally and does not require an
embedding model or vector database. It works especially well when questions
and source documents share important words. It may be less effective when a
question uses different wording from the documents, because lexical search
does not inherently understand semantic similarity.

BM25 is a ranking function, not a language model. It finds and orders relevant
text; a separate generative model is needed to write a natural-language answer.
