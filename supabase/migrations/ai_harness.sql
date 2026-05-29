-- ─────────────────────────────────────────────────────────────────────────────
-- AI Harness — Supabase Migration
-- Run once in your Supabase SQL editor.
-- ─────────────────────────────────────────────────────────────────────────────

-- Enable pgvector extension (needed for embeddings)
create extension if not exists vector;

-- ── AI Flows ──────────────────────────────────────────────────────────────────
create table if not exists ai_flows (
  id             uuid primary key default gen_random_uuid(),
  user_id        text not null,
  name           text not null,
  description    text,
  engine_type    text not null check (engine_type in ('prompt','chain','rag','agent')),
  provider       jsonb not null,          -- ModelRouterConfig
  engine_config  jsonb not null,          -- engine-specific config (user-defined)
  webhook_token  text unique not null,
  is_active      boolean default true,
  created_at     timestamptz default now(),
  updated_at     timestamptz default now()
);

-- ── Execution Logs ────────────────────────────────────────────────────────────
create table if not exists ai_flow_executions (
  id             uuid primary key default gen_random_uuid(),
  flow_id        uuid references ai_flows(id) on delete cascade,
  user_id        text not null,
  input          jsonb,
  output         jsonb,
  model_used     text,
  tokens_input   int default 0,
  tokens_output  int default 0,
  cost_usd       numeric(10,6) default 0,
  cache_hit      boolean default false,
  duration_ms    int default 0,
  status         text default 'success',
  error          text,
  created_at     timestamptz default now()
);

-- ── RAG Documents ─────────────────────────────────────────────────────────────
create table if not exists ai_flow_documents (
  id           uuid primary key default gen_random_uuid(),
  flow_id      uuid references ai_flows(id) on delete cascade,
  user_id      text not null,
  filename     text,
  file_type    text,
  chunk_count  int default 0,
  status       text default 'ready',
  created_at   timestamptz default now()
);

-- ── Embeddings (RAG chunks + semantic cache) ──────────────────────────────────
create table if not exists ai_embeddings (
  id         bigserial primary key,
  flow_id    uuid references ai_flows(id) on delete cascade,
  content    text not null,
  embedding  vector(1536),               -- adjust dim if using a different model
  metadata   jsonb default '{}'
);

create index if not exists ai_embeddings_flow_idx
  on ai_embeddings (flow_id);

create index if not exists ai_embeddings_ivfflat
  on ai_embeddings using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

-- ── Semantic Cache ────────────────────────────────────────────────────────────
create table if not exists ai_semantic_cache (
  id         bigserial primary key,
  flow_id    uuid,
  input      text,
  output     text,
  embedding  vector(1536),
  expires_at double precision
);

create index if not exists ai_cache_flow_idx  on ai_semantic_cache (flow_id);
create index if not exists ai_cache_ivfflat
  on ai_semantic_cache using ivfflat (embedding vector_cosine_ops)
  with (lists = 50);

-- ── RPC: match_documents (used by RAG engine) ─────────────────────────────────
create or replace function match_documents(
  query_embedding vector(1536),
  flow_id_filter  uuid,
  match_count     int default 4
)
returns table (
  id         bigint,
  content    text,
  metadata   jsonb,
  similarity float
)
language sql stable
as $$
  select
    id,
    content,
    metadata,
    1 - (embedding <=> query_embedding) as similarity
  from ai_embeddings
  where flow_id = flow_id_filter
  order by embedding <=> query_embedding
  limit match_count;
$$;

-- ── RPC: match_semantic_cache ─────────────────────────────────────────────────
create or replace function match_semantic_cache(
  query_embedding vector(1536),
  flow_id_filter  uuid,
  match_threshold float default 0.95,
  match_count     int   default 1
)
returns table (
  id         bigint,
  output     text,
  similarity float
)
language sql stable
as $$
  select
    id,
    output,
    1 - (embedding <=> query_embedding) as similarity
  from ai_semantic_cache
  where
    flow_id    = flow_id_filter
    and expires_at > extract(epoch from now())
    and 1 - (embedding <=> query_embedding) >= match_threshold
  order by embedding <=> query_embedding
  limit match_count;
$$;
