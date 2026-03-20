-- AgentX Supabase PostgreSQL schema
-- Core checkpoint table requested: thread_id, checkpoint_id, binary state

create extension if not exists "pgcrypto";

create table if not exists agentx_checkpoints (
    id bigserial primary key,
    thread_id text not null,
    checkpoint_id text not null,
    state_blob bytea not null,
    state_json jsonb,
    created_at timestamptz not null default now(),
    unique (thread_id, checkpoint_id)
);

create index if not exists idx_agentx_checkpoints_thread_created
    on agentx_checkpoints (thread_id, created_at desc);

create table if not exists agentx_task_runs (
    task_id text primary key,
    user_id uuid,
    thread_id text not null,
    checkpoint_id text not null,
    agent_type text not null,
    status text not null,
    input_data text not null default '',
    secondary_input_data text not null default '',
    source_metadata jsonb not null default '{}'::jsonb,
    llm_metadata jsonb not null default '{}'::jsonb,
    output_data text not null default '',
    errors jsonb not null default '[]'::jsonb,
    execution_time_ms double precision,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

alter table if exists agentx_task_runs
    add column if not exists user_id uuid;

alter table if exists agentx_task_runs
    add column if not exists input_data text not null default '';

alter table if exists agentx_task_runs
    add column if not exists secondary_input_data text not null default '';

alter table if exists agentx_task_runs
    add column if not exists source_metadata jsonb not null default '{}'::jsonb;

alter table if exists agentx_task_runs
    add column if not exists llm_metadata jsonb not null default '{}'::jsonb;

create index if not exists idx_agentx_task_runs_thread_updated
    on agentx_task_runs (thread_id, updated_at desc);

create index if not exists idx_agentx_task_runs_user_thread_updated
    on agentx_task_runs (user_id, thread_id, updated_at desc);

create table if not exists agentx_logs (
    id bigserial primary key,
    task_id text not null,
    thread_id text not null,
    stage text not null,
    message text not null,
    details jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_agentx_logs_task_created
    on agentx_logs (task_id, created_at asc);

create table if not exists agentx_user_activity_logs (
    id bigserial primary key,
    user_id uuid not null,
    action text not null,
    status text not null default 'info',
    source text not null default 'web',
    thread_id text,
    task_id text,
    details jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_agentx_user_activity_logs_user_created
    on agentx_user_activity_logs (user_id, created_at desc);

create index if not exists idx_agentx_user_activity_logs_task_created
    on agentx_user_activity_logs (task_id, created_at desc);

create or replace function agentx_set_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists trg_agentx_task_runs_updated_at on agentx_task_runs;
create trigger trg_agentx_task_runs_updated_at
before update on agentx_task_runs
for each row
execute function agentx_set_updated_at();
