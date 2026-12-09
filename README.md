# Sustainability-aware AI calls: a prototype

A model-driven approach to recording what AI calls cost. Every request an activity makes (a model call, a tool call, a
workflow of several) returns its result **and** its consumption: energy measured on the machine, CO2 from the
carbon intensity of the grid at the hour of the call, and how each figure was obtained. One metamodel serves every
domain; a domain adds instances (activity types, objectives, observation rules, measurement instruments) and
annotations, not classes.

Three domains run on it here:

- **AIM-PRO learning scenarios.** A learner works with a Socratic tutor on a local model. The pages show what each
  answer cost, give feedback tied to green competencies, and an assessment agent and an educator turn the
  sessions into assessment and certification records (AIM-PRO aIm, Attempt and Certification Design metamodels).
  A tutor can also start a scenario from a brief: a workflow of tools and local models proposes it within an energy
  limit, and the tutor edits and saves it. Its own cost is recorded too (`data/designs/`).
- **A coding agent in VS Code.** An offline chat and task agent (local models only) that knows the open file,
  proposes changes as a diff, and records each command as a workflow of tool calls and model calls.
- **The agents of the AIM-PRO ALM prototype** ([aim-pro-eu/AIM-PRO-AILiteracy](https://github.com/aim-pro-eu/AIM-PRO-AILiteracy)).
  A local copy of their repository sends its model calls to `/alm/v1/chat/completions` here and its events to
  `/api/alm/events`; each run becomes a workflow of the lead's calls, the specialist steps and the retrievals.
  Local calls are measured, OpenRouter calls estimated from tokens (`alm.html`, `GET /api/alm/runs`).

**Read-only demo:** https://aim-pro-eu.github.io/aimpro-sustainability-prototype/ shows the recorded sessions,
class results, assessments, coding sessions and the metamodel. Asking the tutor, assessing and reviewing need the
local server and models.

## The metamodel

`models/core_metamodel.txt` (the same metamodel was built in Jjodel). Main classes:

- `Session` (actor, context, grid `zone`) contains `Activity`s; an `Activity` has an `ActivityType` and contains its
  requests, events and observations.
- `Request` is a `ModelCall`, a `ToolCall` (which can point to the model calls it `invokes`) or a `Workflow` of steps
  composed by `CompositionRule`s. Each returns a `Response` with a `Consumption`.
- `EnergyConsumptionMetric` names its `MeasurementInstrument` (IOReport counters, powermetrics, an estimate);
  `CO2EmissionMetric` uses a `CarbonIntensity` record of a `GridZone` for one hour. A second measurement of the same
  quantity `corroborates` the first and is not added to totals.
- `Objective` (linked to external frameworks through `ExternalRef`), `ObservationRule` (conditions as model elements),
  `SustainabilityConstraint`, `Annotation` for what only one domain records.

`models/instances/` holds the instance model of each article scenario (student session, tutor's design workflow, developer session,
ALM learning and preparation runs, plus an earlier VS Code chat), each self-contained; the same models are in the Jjodel project.

The 104 competencies of the AIM-PRO catalogue (Digital, Green, Resilience, Deep tech; the Jjodel model "AIM-PRO Catalogue")
are `Objective`s in `models/aimpro_model.json` and are listed in `models/catalogue.json`. A scenario can work on any of them;
only G01, G03, G06 and G23 have a GreenComp mapping and observation rules, so only they collect evidence in a session.

## Running it

Requirements: macOS on Apple silicon (energy is read from the chip's IOReport counters; elsewhere it is estimated),
Python 3 (standard library only), and [Ollama](https://ollama.com) with `gemma3:4b`, `qwen3.8:latest` and
`nomic-embed-text`.

```bash
python3 server.py            # http://127.0.0.1:8770
```

Optional parts:

- **Carbon intensity** comes only from [Electricity Maps](https://www.electricitymaps.com), hour by hour, lifecycle
  emission factors. Put an API token in `~/.config/aimpro/electricitymaps_token` (see `grid.json`). Calls are priced
  offline from a local cache (`data/grid_hourly`); `grid_hourly.py` is the only part that goes online, with zone codes
  and times. Without a token, calls get no CO2.
- **A second energy source**: a local InfluxDB fed by `powermetrics` through
  [powerapi-configurator](https://gitlab.inria.fr/qperez/powerapi-configurator) (macOS adaptation). See
  `measurement.json`; each call is also written back to InfluxDB and `grafana/aimpro_ai_calls.json` is a dashboard.
- **The ALM agents**: their repository is used through a local copy at `../alm-aimpro-copy` (beside this folder)
  (branch `aimpro-integration`, push disabled), started from upstream commit `7384f359d2b979b51fa8bd63d2e5986906eed4ab`.
  The bridge is `agent_system/aimpro.py` plus small hooks in their runtime. `aimpro_profile.sh` switches their agents
  between the profiles `aimpro-local` and `aimpro-openrouter`; `aimpro_runs.sh` runs the comparison questions and
  `aimpro_ask.sh` one question or teaching draft. They need `SEARCH_BACKEND=mock` (no Qdrant or PostgreSQL), and the seeded delivery must be activated with their CLI before a
  learning question counts as a LEARNING run. The scripts set `ALM_EVENT_LOG`, which `ask` needs to bind a run
  (without it every call is refused with `missing_run`). OpenRouter calls use free models only and read the key from
  `~/.config/aimpro/openrouter_token` (chmod 600), which you create yourself; the project never stores it.
- **The VS Code agent**: `vscode-extension/run_offline.sh [folder]` starts VS Code with the extension in an isolated,
  offline profile, talking to the server above.

## Layout

| Path | What it is |
|---|---|
| `server.py` | HTTP server, learner sessions, class views, the learning domain |
| `coremodel.py`, `conformance.py` | Instances of the metamodel and the conformance check run on every stored record |
| `gateway.py` | The coding domain: the gateway the VS Code extension calls |
| `designer.py` | The tutor's agentic workflow (tools that invoke models, revisions, a nested parallel workflow) |
| `agents.py` | Assessment and certification agents (aIm, Attempt, Certification Design records) |
| `alm_gateway.py`, `alm_events.py`, `alm_report.py` | The ALM domain: the model endpoint and constraints / their events / the run report |
| `tests/` | Tests of the ALM domain: `python3 -m unittest discover -s tests` |
| `grid_hourly.py` | Hourly carbon intensity from Electricity Maps |
| `external_meter.py` | The second energy source (InfluxDB) and the write-back |
| `static/` | The pages |
| `models/` | Metamodel, domain models, AIM-PRO definitions, instance models |
| `data/` | Recorded scenarios, sessions, assessment records and the hourly grid cache |
| `vscode-extension/` | The VS Code extension |
| `tools/build_pages.py` | Builds the read-only copy in `docs/` for GitHub Pages |

## Data

The recorded sessions use pseudonyms (`student-demo`, `developer-chat`, …). Carbon intensity data: Electricity Maps,
used for research; cite Electricity Maps when reusing it.

To refresh the online copy after new sessions: run the server, then `python3 tools/build_pages.py`, and commit `docs/`.
