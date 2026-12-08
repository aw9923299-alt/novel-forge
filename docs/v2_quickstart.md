# V2.5+C author quickstart

The `novel-forge-v2` CLI owns a standalone narrative ledger in the
`novel_forge_v2` PostgreSQL schema. The CLI creates its nine tables idempotently
on first use. Committed chapters index entity history for targeted recall.
Blueprints can seed genre-specific clocks, progression, factions and payoff
debts. The Authority migration registry serves the Legacy V1 workflow.

## Prepare your environment

Run from the repository root. Point `NOVEL_FORGE_DATABASE_URL` at a dedicated
local PostgreSQL database with a role that can create schemas and tables in it.
Load the database URL and Provider API key through your shell environment.

```powershell
python -m pip install -e '.[postgres]'
novel-forge-v2 --help
```

For a disposable local server, the repository Compose recipe uses a
Docker-assigned loopback port. Set `NOVEL_FORGE_DATABASE_URL` using the database
name, credentials in the Compose configuration and the port shown below.

```powershell
$env:NOVEL_FORGE_QUALIFICATION_RUN_ID = 'v2-quickstart'
$env:NOVEL_FORGE_POSTGRES_TEST_DATABASE = 'novel_forge_v2_quickstart'
docker compose -p novel-forge-v2-quickstart -f compose.postgres-test.yml up -d --wait
docker compose -p novel-forge-v2-quickstart -f compose.postgres-test.yml port authority-postgres-test 5432
```

Use the `development` environment for direct local model calls. Set
`DEEPSEEK_API_KEY` through your local credential loader and select the models you
are authorized to use. The stage overrides below fall back to the default model.
For OpenAI install the existing `provider-openai` extra and configure OpenAI
credentials and model names for both Provider routes.

```powershell
$env:NOVEL_FORGE_ENVIRONMENT = 'development'
$env:NOVEL_FORGE_MODEL_PROVIDER = 'deepseek'
$env:NOVEL_FORGE_PLANNING_PROVIDER = 'deepseek'
$env:NOVEL_FORGE_V2_DEFAULT_MODEL = 'deepseek-flash'
$env:NOVEL_FORGE_V2_BLUEPRINT_MODEL = $env:NOVEL_FORGE_V2_DEFAULT_MODEL
$env:NOVEL_FORGE_V2_PLANNER_MODEL = $env:NOVEL_FORGE_V2_DEFAULT_MODEL
$env:NOVEL_FORGE_V2_SKELETON_MODEL = $env:NOVEL_FORGE_V2_PLANNER_MODEL
$env:NOVEL_FORGE_V2_AUDITOR_MODEL = $env:NOVEL_FORGE_V2_PLANNER_MODEL
$env:NOVEL_FORGE_V2_WRITER_MODEL = $env:NOVEL_FORGE_V2_DEFAULT_MODEL
$env:NOVEL_FORGE_V2_POLISHER_MODEL = $env:NOVEL_FORGE_V2_DEFAULT_MODEL
$env:NOVEL_FORGE_V2_EXTRACTOR_MODEL = $env:NOVEL_FORGE_V2_DEFAULT_MODEL
```

## Build and freeze a book

Write a premise and choose a style sample you may use. For staged blueprint
review, use `--step theme`, `--step outline` and `--step arcs` in order. Review
the draft JSON under the book workspace between steps. The freeze command validates
and saves the draft. The verify command checks the frozen files and their hash.

```powershell
$book = 'my-novel'
novel-forge-v2 blueprint draft $book --premise ./premise.md --title 'My Novel' --step all
novel-forge-v2 blueprint freeze $book --freeze-id first
novel-forge-v2 blueprint verify $book
novel-forge-v2 init $book --from-blueprint latest --style-anchor ./style.md
```

Use a new freeze ID for each revision. For a rolling outline, start with the first
volume arc and roll the next volume after committing its predecessor.

```powershell
novel-forge-v2 blueprint roll-volume $book --volume 2 --freeze-id volume-two
```

## Review, write and export

`run` pauses after planning so you can edit the chapter plan JSON in the
workspace. `--pause-skeleton` adds a review pause for the audited skeleton.
Use `--auto` for an uninterrupted run.

```powershell
novel-forge-v2 run $book 1 --pause-skeleton
novel-forge-v2 run $book 2 --auto
novel-forge-v2 export $book ./exports
```

To revise before committing a chapter, run the stages individually. Give a
focused instruction to `patch-scene` and use `--cascade` to invalidate later
scene drafts for regeneration. Export writes `manuscript.md` for committed
chapters.

```powershell
novel-forge-v2 plan $book 3
novel-forge-v2 skeleton $book 3
novel-forge-v2 draft $book 3 --auto
novel-forge-v2 patch-scene $book 3 2 --instruction 'Preserve the signed receipt and clarify the handover.'
novel-forge-v2 finalize $book 3
novel-forge-v2 export $book ./exports
```

Rollback removes chapter data after the selected checkpoint. Export and back up
the database before using it on a draft you want to recover.

```powershell
novel-forge-v2 rollback $book --to-chapter 2
```
