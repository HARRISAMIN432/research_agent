# pgvector overview

pgvector is a PostgreSQL extension for storing and querying vector
embeddings. It supports exact and approximate nearest-neighbor search using
L2 distance, inner product, and cosine distance, and integrates with
PostgreSQL's existing indexing, transactions, and access control.

For approximate search at scale, pgvector supports IVFFlat and HNSW index
types. HNSW generally gives better recall/speed tradeoffs but is more
expensive to build; IVFFlat builds faster but needs training data and
retuning as the dataset grows.

Because pgvector runs inside Postgres, it allows combining vector similarity
search with standard SQL filtering (WHERE clauses on metadata columns) and
joins against relational data in the same query, which is harder to do
cleanly with a separate specialized vector database.
