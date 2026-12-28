# Completion checklist

ModelMesh is finished when every box is ticked. A box is ticked only when the result exists in this repository, whether or not the result is favourable. Last updated 2026-12-29.

## Built

- [x] Unified API, provider adapters, retries, breakers and fallback (M1, M2)
- [x] Keys, quotas, accounting, feedback, caching (M3, M4)
- [x] Router training and evaluation code, checked on the pilot data (M6)
- [x] Dashboard and integration guide (M7, M8)

## Collect the full benchmark (1,200 questions per model)

- [x] `gemini-3.1-flash-lite`
- [x] `llama3.2:3b`
- [ ] `qwen3:4b` (18 answers being collected again, see `P1_PREREGISTRATION.md`)
- [ ] `gpt-oss-20b` (about 100 a day on the free plan)
- [ ] `gpt-oss-120b` (about 100 a day on the free plan)

## Judge the open-ended answers

- [ ] Judge assignment chosen, with an updated time estimate
- [ ] Model judging finished
- [ ] About 200 answers rated by the owner, and agreement with the judge reported
- [ ] 30 of those rated again at least 7 days later

## Router result

- [ ] Router trained on the full benchmark
- [ ] Evaluated once against the pre-registered criterion, and reported either way

## Test

- [ ] Gateway overhead load test
- [ ] Failure (chaos) load test
- [ ] Small real-provider load test
- [ ] Router overhead measured on an idle machine
- [ ] Dashboard checked in a real browser, phone width and dark theme included
- [ ] Combined run with Mezvuat

## Finish

- [ ] README brought up to date with the results
- [ ] Timed setup from a fresh clone, following the README
- [ ] All checks green and `main` updated
