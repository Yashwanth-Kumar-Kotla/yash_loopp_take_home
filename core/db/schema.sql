CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TYPE tier AS ENUM ('free', 'pro', 'enterprise');
CREATE TYPE contract_status AS ENUM ('active', 'expired', 'suspended');
CREATE TYPE session_mode AS ENUM ('text', 'voice');

CREATE TABLE customers (
  id               TEXT PRIMARY KEY,
  email            TEXT NOT NULL UNIQUE,
  name             TEXT NOT NULL,
  tier             tier NOT NULL,
  contract_status  contract_status NOT NULL,
  contract_end     DATE NOT NULL,
  verification_pin CHAR(4) NOT NULL,
  account_fields   JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE orders (
  id            TEXT PRIMARY KEY,
  customer_id   TEXT NOT NULL REFERENCES customers(id),
  product       TEXT NOT NULL,
  amount_cents  INT NOT NULL CHECK (amount_cents >= 0),
  purchased_at  TIMESTAMPTZ NOT NULL,
  status        TEXT NOT NULL DEFAULT 'paid'
);

CREATE TABLE refunds (
  id               TEXT PRIMARY KEY DEFAULT ('RF-' || substr(gen_random_uuid()::text, 1, 8)),
  order_id         TEXT NOT NULL REFERENCES orders(id),
  amount_cents     INT NOT NULL CHECK (amount_cents > 0),
  reason           TEXT NOT NULL,
  idempotency_key  TEXT NOT NULL UNIQUE,
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE sessions (
  id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
  mode               session_mode NOT NULL DEFAULT 'text',
  state              JSONB NOT NULL DEFAULT '{}'::jsonb,
  summary            TEXT NOT NULL DEFAULT '',
  token_budget_used  INT NOT NULL DEFAULT 0,
  escalated          BOOLEAN NOT NULL DEFAULT false
);

CREATE SEQUENCE ticket_seq START 1042;
CREATE TABLE tickets (
  id           TEXT PRIMARY KEY DEFAULT ('T-' || nextval('ticket_seq')),
  session_id   UUID NOT NULL REFERENCES sessions(id),
  customer_id  TEXT REFERENCES customers(id),
  priority     TEXT NOT NULL,
  reason_code  TEXT NOT NULL,
  summary      TEXT NOT NULL,
  payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE documents (
  id                SERIAL PRIMARY KEY,
  slug              TEXT NOT NULL UNIQUE,
  title             TEXT NOT NULL,
  doc_type          TEXT NOT NULL,
  applies_to_tiers  TEXT[] NOT NULL,
  version           TEXT NOT NULL,
  effective_date    DATE NOT NULL,
  content_hash      TEXT NOT NULL DEFAULT ''   -- sha256(file + chunker version + embed model), fix #6
);

CREATE TABLE chunks (
  id                TEXT PRIMARY KEY,           -- "{slug}#{ordinal}"
  document_id       INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ordinal           INT NOT NULL,
  heading_path      TEXT NOT NULL,
  content           TEXT NOT NULL,
  token_count       INT NOT NULL,
  applies_to_tiers  TEXT[] NOT NULL,
  embedding         VECTOR(1536) NOT NULL,
  tsv               TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', heading_path || ' ' || content)) STORED
);
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX chunks_tiers_gin ON chunks USING gin (applies_to_tiers);

CREATE TABLE messages (
  id           BIGSERIAL PRIMARY KEY,
  session_id   UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  turn_id      UUID NOT NULL,
  role         TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
  mode         session_mode NOT NULL,
  content      TEXT NOT NULL DEFAULT '',
  tool_name    TEXT,
  tool_call_id TEXT,
  tool_args    JSONB,
  tool_result  JSONB,
  interrupted  BOOLEAN NOT NULL DEFAULT false,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX messages_session_idx ON messages (session_id, id);

CREATE TABLE turns (
  turn_id     UUID PRIMARY KEY,
  session_id  UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  status      TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'done', 'failed', 'interrupted')),
  outcome     JSONB,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE spans (
  id           TEXT PRIMARY KEY,
  trace_id     TEXT NOT NULL,
  session_id   UUID NOT NULL,
  parent_id    TEXT,
  kind         TEXT NOT NULL,
  name         TEXT NOT NULL,
  started_at   TIMESTAMPTZ NOT NULL,
  duration_ms  DOUBLE PRECISION NOT NULL,
  attrs        JSONB NOT NULL DEFAULT '{}'::jsonb,
  seq          BIGSERIAL   -- insertion order: live trace streams poll by this, not started_at
);
CREATE INDEX spans_session_idx ON spans (session_id, seq);
