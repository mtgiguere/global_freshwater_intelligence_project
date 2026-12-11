# The TDD Contract

The engineering guardrails for this project. Short on purpose: these are the rules,
and the "why" for each is one line. (The rules come from real bugs. The full write-up of
those bugs is in this file's git history if you ever want it.)

---

## 1. The Loop

For every behavior in `src/` (ingest, pipeline, models, API, utilities) and every
frontend component with logic:

1. Write **one** test describing **one** behavior. Run it. **Confirm RED.**
2. Write the minimum code to pass it. Run it. **Confirm GREEN.**
3. Refactor if needed, re-run, repeat.

- **Bug fix:** write a test that reproduces the bug (RED) before fixing it. The test stays.
- **Edge case you think of mid-implementation:** stop, write its test first.
- **Test that's immediately GREEN:** fine. The behavior was already guaranteed. Keep it
  as a regression guard if it adds anything, or drop it if another test already covers it.
- **No batch writing.** Writing all the tests up front gives you the design you planned.
  One at a time gives you the design the behavior demands, which is usually simpler.
  (AQUASTAT ingest: batch produced 5 public functions. Strict TDD produced 1.)

**Where strict RED/GREEN doesn't fit:** ML training loops, EDA notebooks, visual UI
layout. Say why in the PR. "It was faster" doesn't count.

**Tests written after the code** were never seen RED. Run mutation testing on that
code as the substitute (frontend: `npm run mutate -- --mutate <file>`; first time,
`npm ci --prefix tools/mutation`). Every surviving mutant gets a test, or a line in
the PR saying why it is equivalent (changes nothing observable). Not a CI gate.

## 2. Just-In-Time

Write only the code that a currently failing test demands. If you can't point to the
failing test that needs a function, don't write it yet. Speculative public functions
cost something to maintain and tend to get called the wrong way.

## 3. Test Red Flags

| Don't | Do instead | Why |
|-------|-----------|-----|
| `if len(result) > 0: assert ...` | Design the fixture so the result is never empty | The guard lets the test pass when the code is broken |
| `assert x is True` on pandas/numpy values | `assert x` / `assert not x` | `np.True_ is True` is False |
| Assertions that depend on a seed (`default_rng(42)`) | Hypothesis, or data built so the property holds | Holds for one seed, not for the behavior |
| `np.array(some_list)` where order matters | An explicit `{key: value}` mapping | Order assumptions drift silently |
| `test_uses_groupby()` | `test_adoption_year_is_first_crossing()` | Tests describe behavior, not mechanism |
| Two functions each tested alone | One contract test across the boundary | Column-name drift between producer and consumer |
| Happy path only | Empty input, NaN, zero rows | `pd.DataFrame([])` has zero *columns* too |

**Property tests:** for math and spatial code, ask "what must always be true?" For example,
the area-weighted mean of a uniform field must equal that field's value. That catches more
than a single hand-calculated expected number.

**Coverage ≠ verification.** Coverage shows which lines ran, not which behaviors were
checked.

## 4. Unit Tests Can't See Deployment

Mocked `fetch` + jsdom will pass even when the deployed app is broken. Example: the blank
map on GitHub Pages. Static paths started with `/` instead of `import.meta.env.BASE_URL`,
so every fetch 404'd on the sub-path, with 220 green tests and 97% coverage.

**Guardrail:** E2E tests (Playwright) run against the **production build served at the
real sub-path**. Golden paths to cover:

1. Map loads with coloured countries
2. Clicking a country shows the info bar with its CRS
3. Country Deep Dive renders a time-series chart
4. ML Futures shows all three forecast scores
5. Outcomes Explorer renders H1–H7
6. Country search selects a country and the panel updates

Two smoke tests in `dashboard/e2e/` cover all six (`npm run e2e`; it builds first;
`PW_CHANNEL=msedge` uses an installed Edge). CI runs them on every PR and on `main`.
Run them locally before changing `vite.config.ts`, `client.ts`, base paths, or the
deploy workflow.

## 5. Before Every Commit

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest --no-header -q
uv run pip-audit
cd dashboard && npm audit --audit-level=moderate   # when dashboard packages changed
cd dashboard && npm test               # when dashboard/ changed
cd dashboard && npm run e2e            # when build, base path, client.ts or deploy changed
# when analysis/ changed:
cd analysis && Rscript --vanilla -e ".libPaths(c(Sys.getenv('R_LIBS_USER'), .libPaths())); lintr::lint_package()"
```

If anything fails, fix it before committing. CI gates: Ruff clean · pip-audit clean ·
coverage ≥ 90%.

## 6. Comments Are for Everyone

The audience includes policymakers, researchers and journalists. For scientific code,
explain in plain language what it does, why this approach, the expected sign/result, and
the limitations. Long methodology comments are a feature. If a linter fights them,
reconfigure the linter (that's why `commented_code_linter` is off in `.lintr`).
