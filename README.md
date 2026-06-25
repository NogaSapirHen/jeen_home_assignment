# Project structure
.
├── index_documents.py     # CLI: extract -> chunk -> embed -> store
├── search.py              # CLI: embed query -> vector similarity search
├── docker-compose.yml     # PostgreSQL 16 + pgvector (one-command DB)
├── requirements.txt
├── .env.example           # copy to .env and fill in
└── src/
    ├── config.py          # loads & validates environment settings
    ├── errors.py          # typed exceptions, one per failure mode
    ├── extraction.py      # PDF/DOCX -> clean text (factory by extension)
    ├── chunking.py        # the three chunking strategies (Strategy pattern)
    ├── embeddings.py      # Gemini embedding client (batching, retries, L2 norm)
    ├── database.py        # pgvector storage + similarity search
    └── cli.py             # shared error-handling wrapper for the CLIs

# Installation 

## 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

## 2. Start PostgreSQL + pgvector (Docker)

```bash
docker compose up -d        # or: docker-compose up -d
```

(This starts a Postgres 16 container (database `documents`, user/password
`postgres`/`postgres`) on `localhost:5432` with pgvector ready to use.
The application creates the table, extension, and index automatically on first run.)

# Alternative (no Docker): use any PostgreSQL instance where you can run
`CREATE EXTENSION vector;`, then point `POSTGRES_URL` at it.

# 3. Configure environment variables



| Variable          | Description                                                        | Example                                                      |
|-------------------|--------------------------------------------------------------------|--------------------------------------------------------------|
| `GEMINI_API_KEY`  | Your Gemini API key (kept out of source control).                  | `AIza...`                                                    |
| `EMBEDDING_MODEL` | Embedding model name.                                              | `gemini-embedding-001`                                       |
| `EMBEDDING_DIM`   | Output dimension: `768`, `1536`, or `3072`.                        | `768`                                                        |
| `POSTGRES_URL`    | PostgreSQL connection string.                                     | `postgresql://postgres:postgres@localhost:5432/documents`    |

> **Why `EMBEDDING_DIM=768`?** `gemini-embedding-001` returns 3072 dims by
> default, but pgvector's HNSW/IVFFlat indexes only support ≤ 2000 dims.
> 768 keeps the index fast and storage small. Truncated dimensions are not
> unit-length from the API, so the code L2-normalizes them for correct cosine
> similarity. 
**Note:** the embedding column dimension is fixed when the table is
> first created; to change `EMBEDDING_DIM` later, drop and recreate the table.

---

# Example run & sample output

### Indexing

```text
$ python index_documents.py --file ./docs/example.docx --strategy paragraph
Extracting text from: ./docs/example.docx
Created 6 chunk(s) using the 'paragraph' strategy.
Generating embeddings with gemini-embedding-001 (768 dims)...
Done. Indexed 6 chunk(s) from 'example.docx'.
```

### Search

```text
$ python search.py --query "login issue"
Top 5 result(s) for: "login issue"

#1  similarity=0.7155  [example.docx | paragraph | id=2]
    Login issues: If a user cannot log in, first confirm the email and password are correct. Many login problems are caused by an expired session or a locked account after too many failed attempts. Resetting the password usually resolves the issue.

#2  similarity=0.6708  [example.docx | paragraph | id=3]
    Password reset: Users can reset their password from the login page by clicking Forgot Password. A reset link is emailed and expires after 30 minutes. If the email does not arrive, check the spam folder.

#3  similarity=0.6635  [example.docx | paragraph | id=5]
    Account lockout: After five failed login attempts the account is locked for fifteen minutes as a security measure. Administrators can unlock an account manually from the admin panel.

#4  similarity=0.6348  [example.docx | paragraph | id=1]
    Customer Support Knowledge Base

#5  similarity=0.5955  [example.docx | paragraph | id=6]
    Two-factor authentication: Enabling two-factor authentication adds a one-time code at sign in. If a user loses access to their authenticator, support can disable 2FA after verifying identity.
```

### The same results, straight from the database

```text
$ docker exec pgvector-db psql -U postgres -d documents \
    -c "SELECT id, filename, split_strategy, left(chunk_text, 45) AS chunk_preview, created_at FROM document_chunks ORDER BY id;"

 id |   filename   | split_strategy |                 chunk_preview                 |          created_at
----+--------------+----------------+-----------------------------------------------+------------------------------
  1 | example.docx | paragraph      | Customer Support Knowledge Base               | 2026-06-23 07:13:13.45916+00
  2 | example.docx | paragraph      | Login issues: If a user cannot log in, first  | 2026-06-23 07:13:13.45916+00
  3 | example.docx | paragraph      | Password reset: Users can reset their passwor | 2026-06-23 07:13:13.45916+00
  4 | example.docx | paragraph      | Billing and invoices: Charges appear on the f | 2026-06-23 07:13:13.45916+00
  5 | example.docx | paragraph      | Account lockout: After five failed login atte | 2026-06-23 07:13:13.45916+00
  6 | example.docx | paragraph      | Two-factor authentication: Enabling two-facto | 2026-06-23 07:13:13.45916+00
(6 rows)
```

---

## Database schema

The table is created automatically on first run:

```sql
CREATE TABLE document_chunks (
    id             SERIAL PRIMARY KEY,
    chunk_text     TEXT        NOT NULL,
    embedding      vector(768) NOT NULL,
    filename       TEXT        NOT NULL,
    split_strategy TEXT        NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- HNSW index for fast approximate cosine search
CREATE INDEX document_chunks_embedding_idx
    ON document_chunks USING hnsw (embedding vector_cosine_ops);
```

Search ranks rows by cosine distance (`<=>`) and reports `similarity = 1 - distance`
(1.0 = identical, higher is better).

---

## Error handling

The CLIs handle these cases with a single-line message and a non-zero
exit code — never a stack trace, never a leaked key:

| Case                       | Message (example)                                                |
|----------------------------|------------------------------------------------------------------|
| Missing file               | `Error: File not found: ./docs/nope.pdf`                          |
| Unsupported file type      | `Error: Unsupported file type '.txt'. Supported types: .docx, .pdf.` |
| Document with no text      | `Error: No extractable text found in '...'. ...`                 |
| Embedding API failure      | `Error: Gemini embedding request failed after 3 attempts: ...`   |
| Database connection failure| `Error: Could not connect to PostgreSQL: connection timeout ...` |
| No search results          | `No results found for: "..."`                                    |

