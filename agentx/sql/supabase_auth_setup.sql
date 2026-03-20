-- AgentX Supabase Auth + Credits Setup

create table if not exists public.profiles (
    user_id uuid primary key references auth.users(id) on delete cascade,
    email text not null,
    role text not null default 'user' check (role in ('admin', 'user')),
    credits integer not null default 1,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create or replace function public.handle_new_user_profile()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
    insert into public.profiles (user_id, email, role, credits)
    values (new.id, coalesce(new.email, ''), 'user', 1)
    on conflict (user_id) do nothing;
    return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
after insert on auth.users
for each row execute function public.handle_new_user_profile();

alter table public.profiles enable row level security;
alter table public.agentx_task_runs enable row level security;

-- Profiles: users can read only their own row
create policy if not exists "profiles_select_own"
on public.profiles
for select
using (auth.uid() = user_id);

-- Optional: users can update only their own profile (excluding role by client convention)
create policy if not exists "profiles_update_own"
on public.profiles
for update
using (auth.uid() = user_id)
with check (auth.uid() = user_id);

-- Thread history: users can only read their own runs
create policy if not exists "task_runs_select_own"
on public.agentx_task_runs
for select
using (auth.uid() = user_id);

-- Service role/backend inserts and updates are expected to bypass RLS.
