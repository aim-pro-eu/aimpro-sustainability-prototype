# ALM agents as a third domain: design

Date: 2026-12-04. Status: implemented (2026-12-04).

## Goal

Apply the sustainability metamodel to the agents of the AIM-PRO ALM prototype
(`aim-pro-eu/AIM-PRO-AILiteracy`, read at commit `7384f35`, 2026-12-01): record every run of their agents as an
instance of the core metamodel, measure or estimate what each model call costs, enforce sustainability constraints,
and give the ALM application an API to read the result.

Scope: a demonstrator in a local copy of their repository (`../alm-aimpro-copy`, beside this folder, branch
`aimpro-integration`, push disabled). Nothing is sent back to their repository. The core
metamodel does not change; the ALM domain adds instances and annotations only.

## Where their agents call models

- `agent_system/runtime.py`, `LLMFactory`: builds every model client from a profile in `model.properties`
  (provider, model, `base_url`) and passes an `interceptor` (`RequestDeadline`) that sees each outgoing HTTP request.
- `agent_system/events.py`: every run writes content-free events bound to a `_Run` contextvar
  (`run_id`, `request_id`, `context_id`, `mode`): `run.started`, `run.finished`, `plan.decided`, `lead.call`,
  `worker.call`, `step.finished`, `retrieval`, `review`, `final.checked`, and `provider.call` (agent, model, tokens,
  duration) from the CrewAI event bus.
- `services/jobs/worker.py`: the job worker binds each job with `events.run(sink, request_id=…, context_id=…)`.
  Jobs are queued by their Authoring API (PREPARATION) and Learner API (LEARNING).

## Architecture

```text
ALM copy (own folder, Python 3.12 venv, their pinned requirements)
  CrewAI agents -> profile aimpro-local | aimpro-openrouter
                   base_url http://127.0.0.1:8770/alm/v1
                   headers X-ALM-Run, X-ALM-Request, X-ALM-Context, X-ALM-Mode, X-ALM-Agent
                -> alm_gateway.py: check constraints, forward, measure or estimate, check again, record
  events.emit   -> AimproEventLog -> POST /api/alm/events -> Session / Activity / Workflow structure
  application   -> GET /api/alm/runs[/{request_id}] -> consumption per run, step and agent
```

### Our side (aimpro_prototype, standard library only)

- `alm_gateway.py`: the ALM domain, beside `gateway.py` (coding) and `server.py` (learning).
- `models/alm_model.json`: ActivityTypes (PREPARATION, LEARNING), the five agent categories, constraints,
  observation rules, the cloud models with their active-parameter counts and the source of each count, the assumed
  grid zone for cloud calls (none by default).
- Routes: `POST /alm/v1/chat/completions` (OpenAI-compatible; non-streaming, their profiles set `stream = false`), `POST /api/alm/events`,
  `GET /api/alm/runs`, `GET /api/alm/runs/{request_id}`; page `static/alm.html`.
- The routes accept loopback callers only. The OpenRouter key is read from `~/.config/aimpro/openrouter_token`
  (chmod 600), never stored in the project; the user puts it there.
- Records in `data/alm/`, checked by the conformance check like the other domains.

### Their side (our copy only)

1. `model.properties`: profiles `aimpro-local` and `aimpro-openrouter` (provider `hosted_vllm`) with `base_url` = our
   endpoint.
2. `agent_system/aimpro.py` (new): `RunHeaders`, an interceptor chained with `RequestDeadline` in `LLMFactory` that adds
   the `X-ALM-*` headers from the run and agent contextvars; `post_event`; `install`, which tees each event to
   `/api/alm/events` when `ALM_EVENT_LOG` is set (called from `main.py`); `bind_cli`, which binds a run around their
   CLI commands.
3. `CrewAIWorker.run` and `Orchestrator._call` set an agent contextvar around the call; `events.py` gets the `agent`
   contextvar, `current()` and a `_tee` hook.
4. `learning/__main__.py` runs the CLI commands inside `bind_cli`; `services/jobs/worker.py` runs jobs inside
   `bind_job`. The generators (`generate-aimpro`, `generate-aimpro-syllabus`, `revise-aimpro-syllabus`,
   `generate-project-assessments`, `-teacher`, `-trainer`) and the runtime assessor (`propose-evaluation`) emit no run
   events, so both emit `run.started` and `run.finished` around them, set the mode (`MODES` in `aimpro.py`: LEARNING
   for the assessor, PREPARATION for the rest) and name the command or job kind as the agent. `ask` and learner request
   jobs keep their own binding: the orchestrator sets the context's mode. In the worker this applies only with
   `ALM_AIMPRO_EVENTS=1`, so their job event stream is unchanged otherwise.
5. `aimpro-local` counts as their `local` profile in the three places their code checks for it (`main.py`: the lead's
   context budget and shortened search text; `agent_system/authoring.py`: the authoring prompt budget).
6. `aimpro_profile.sh` switches the profile of all 19 agent definitions (the lead, 13 agents, 5 authoring designers);
   `aimpro_runs.sh` runs the comparison questions; `aimpro_ask.sh` runs one question or teaching draft;
   `tests/test_aimpro_bridge.py` tests the bridge.

Their agents, prompts and orchestration are unchanged.

## Mapping to the core metamodel

| ALM | Core instance | Notes |
|---|---|---|
| `context_id` | `Session` | actor `alm-<context_id>`, zone FR |
| `request_id` (a job) | `Activity` | type PREPARATION or LEARNING; intent from `run.started` as an annotation |
| `run_id` | `Workflow` in that activity | consumption composed by the shared CompositionRules |
| lead call | `ModelCall` | purpose `lead` |
| specialist step (`worker.call` to `step.finished`) | `ToolCall` `delegate: <agent>` | `invokes` the ModelCalls of that agent in the step |
| call at our endpoint | `ModelCall` + `Response` + `Consumption` | created at call time; events attach it to its step later |
| `retrieval` | `ToolCall` `search_documents` | energy estimated from duration, labelled |
| `review`, `final.checked`, finding codes | `Annotation` (source `alm`) | verdicts and codes only |
| agent category | `Annotation` on the step | curator, evaluator, teacher, trainer, socratic |

Attribution: the run contextvar gives run, request, context and mode; the agent contextvar gives the agent. When an
agent runs twice in one plan, its calls go to the step whose `worker.call`/`step.finished` interval contains them.
If the run contextvar does not reach the thread that sends the HTTP request, calls are matched by time within the
run and the record states it.

Privacy: prompts and answers are kept for local calls only. For OpenRouter calls only tokens and timings are kept.

## Measurement and estimates

- Local calls: energy measured with IOReport counters, idle subtracted; powermetrics (InfluxDB) corroborates and is
  not added to totals. CO2 from Electricity Maps, hourly, zone FR.
- OpenRouter calls: energy estimated as tokens x (measured Wh/token of the local reference model) x (active
  parameters of the cloud model / active parameters of the reference model). The method, the reference model and the
  parameter source are stored in `measurementSource`. The estimate ignores data-centre hardware and PUE. A model
  with no published parameter count gets no energy figure, only tokens.
- CO2 of cloud calls: Electricity Maps for the zone stated in `alm_model.json`, marked as assumed; no zone, no CO2.

## Constraints

`SustainabilityConstraint` instances in `alm_model.json`, scoped per mode, checked at the endpoint.

- Before a call: run consumption so far + estimate of this call against the limit. Actions: warn (record, pass),
  degrade (cap `max_tokens`), substitute (smaller local model: OpenRouter to qwen3.8, qwen3.8 to gemma3:4b),
  block (OpenAI-style error; their job ends FAILED with the reason recorded).
- After a call: an exceeded limit is recorded as a warning.
- Policy: LEARNING warns then substitutes; PREPARATION warns only. The Wh limits come from the measured runs (see
  Results).
- A substitute may fail their typed outputs (`WorkerOutput`, `SyllabusDraft`); the record shows it.

## API for the application side

- `GET /api/alm/runs?context=…`: runs with totals.
- `GET /api/alm/runs/{request_id}`: total Wh and g CO2 (each measured or estimated), per step and agent, constraint
  outcomes, conformance result.
- `GET /api/sessions/{id}/model` works for ALM sessions.
- `alm.html`: runs side by side, local and OpenRouter for the same request.

## Errors

- Ollama or OpenRouter unreachable: the error goes back to their agents unchanged; a failed ModelCall without energy
  is recorded.
- Event for an unknown run: kept and attached when the run's first call arrives.
- Event that does not validate: 400; their sink logs it (their code tolerates a failing event log).

## Tests

- Unit tests on our side, without their code: recorded event sequences and fake model replies; mapping, composition,
  each constraint action, streaming, loopback-only check.
- Comparison runs in their copy, example `scn01`: one LEARNING question and one PREPARATION syllabus job, each on
  `aimpro-local` and `aimpro-openrouter` (four runs). Run through their CLI (`python -m learning … ask`) and job
  worker with SQLite, without Keycloak or Postgres, if their CLI allows it; otherwise stop and report.
- Done when the four runs are recorded and conform, our report matches their `provider.call` token counts, and at
  least one constraint action appears in a run.

## Results (2026-12-04)

Set-up findings in their copy:

- `--policy` takes a policy JSON file. Learning runs use the delivery's policy; preparation runs use
  `policies/architecture-policy-1.json`.
- Their agents need a document-search backend; `SEARCH_BACKEND=mock` needs no Qdrant or PostgreSQL. Their CLI runs
  without Keycloak and Postgres.
- Their seed leaves the delivery context in PREPARATION. A question there is a preparation run. The delivery was
  activated with their CLI (`propose-activation`, `decide APPROVE`, `apply`), giving LEARNING.
- `generate-aimpro` needs a Jjodel megamodel export (`docs/resources/aimpro-megamodel-2026-11-02.json`).
- OpenRouter calls first failed with `CERTIFICATE_VERIFY_FAILED`: the python.org Python 3.14 has no root
  certificates. `alm_gateway._post` now uses the system certificates through `grid_hourly._tls()`.

Parameter source: `nvidia/nemotron-3.5-super-vl:free` has 12B active of 120B total parameters (model card
`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`, confirmed by the user). The reference model `qwen3.8:latest` has
27.3B, so the scale is 12/27.3 = 0.44. Cloud calls have no CO2, because no zone is assumed.

The four runs:

| Run | Their outcome | Model calls | Energy |
|---|---|---|---|
| learning question, local | PARTIAL_RESULT | 4 | 3.641 Wh measured, 0.25 g CO2 |
| learning question, OpenRouter | FAILURE (plan rejected twice by their policy) | 2 | 3.036 Wh estimated |
| teaching draft, local | PROPOSAL | 2 | 5.107 Wh measured, 0.36 g CO2 |
| teaching draft, OpenRouter | FAILURE (generator discarded the draft) | 2 | 4.113 Wh estimated |

For both learning runs the number of `provider.call` events in their log equals our ModelCalls, with equal tokens per
call (4/4 and 2/2). Their generators have no `provider.call` events. All records conform.

Calibrated limits: `C-ALM-LEARN-WARN` 1.82 Wh (0.5 x 3.641), `C-ALM-LEARN-SUB` 2.91 Wh (0.8 x 3.641),
`C-ALM-PREP-WARN` 4.09 Wh (0.8 x 5.107). A rerun of the local learning question gave WARN after call 2 (2.19 Wh) and
SUBSTITUTE before call 4: the lead's last call ran on `gemma3:4b` instead of `qwen3.8:latest`. The substitute wrote
30,441 output tokens (their semantic review failed with `LengthFinishReasonError`, the worker was rejected, the
response was FAILURE). That call used 2.457 Wh and the run used 5.578 Wh, against 3.641 Wh without substitution. A
smaller model without an output cap can use more energy than the model it replaces. SUBSTITUTE should be combined with
DEGRADE (a `max_tokens` cap) or check the expected output length.

## Coverage of their agents

All 19 agent definitions use the aimpro profiles. Live runs on the local model, one per command:

| Command | Their outcome | Calls | Energy |
|---|---|---|---|
| `ask` (lead, `lesson-explainer`) | answer | 4 | 3.641 Wh |
| `generate-aimpro` | proposal | 2 | 5.107 Wh |
| `generate-project-assessments` | proposal | 3 | 6.121 Wh |
| `generate-project-trainer` | proposal | 4 | 9.026 Wh |
| `generate-project-teacher` | failure: prompt plus output filled the 32,768-token window | 2 | 5.498 Wh |
| `propose-evaluation` (runtime assessor) | proposal, recorded as LEARNING | 1 | 0.208 Wh |

The teacher run used `aimpro-local` before it counted as their local profile. With their budget applied, the same
command is refused before any model call and records an empty run. `generate-aimpro-syllabus` and
`revise-aimpro-syllabus` were not run with a model: their policy authorizes the source scopes `wp3` and `delivery`, and
the mock search corpus has no document in either; both stop before the model call and record an empty run. Agents
other than the lead and `lesson-explainer` run only when a plan selects them; the run binding does not depend on the
agent.

Not covered: with a real search backend (Qdrant), their embedding calls go to `EMBEDDING_URL` directly and are neither
measured nor checked. Generator runs name the command as the agent, since their generators set no agent of their own.

## Open points

- A `max_tokens` cap on substituted calls, and a check of the expected output length.
- Both OpenRouter runs failed in their own checks (plan rejected, draft discarded), so the estimates cover failed runs.
- The syllabus commands and the embedding calls need their WP3 corpus.
