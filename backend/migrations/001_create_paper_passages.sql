CREATE TABLE paper_passages (
    passage_id text PRIMARY KEY,
    paper_id text NOT NULL,
    page_number integer NOT NULL CHECK (page_number > 0),
    page_label text,
    section_heading text,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    content text NOT NULL,
    embedding vector(1536),
    search_document tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (paper_id, chunk_index)
);

CREATE INDEX paper_passages_search_idx ON paper_passages USING gin (search_document);
CREATE INDEX paper_passages_embedding_idx ON paper_passages USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX paper_passages_paper_idx ON paper_passages (paper_id, chunk_index);
