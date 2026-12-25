# RED-BOT

A forecasting bot for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) tournaments.

**Status: phase 1 of 4.** The bot reads the [bot testing area](https://www.metaculus.com/tournament/bot-testing-area/) and publishes one fixed forecast for each question type: binary, multiple choice, numeric and discrete. These forecasts are placeholders that check the connection. The bot does not predict anything yet, and it uses no AI models.

## Run it on GitHub

1. Create the bot account and its token on the [participation page](https://www.metaculus.com/futureeval/participate/). Use the bot's token, not your personal one.
2. In **Settings → Secrets and variables → Actions**, add that token as a secret named `METACULUS_TOKEN`.
3. In **Actions → Bot testing area**, press **Run workflow**. It reads and checks everything but sends nothing.
4. Run it again with **Send the fixed forecasts** ticked to publish.

The last line of the run says how many question types worked. A second run skips what is already done. If only the comment failed, it sends only the comment.

## Run it on a computer

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and an environment variable named `METACULUS_TOKEN`.

```
uv sync --locked
uv run pytest                     # uses a simulated site, not Metaculus
uv run python main.py             # sends nothing
uv run python main.py --publish
```

Options: `--per-type 2` takes two questions of each type, and `--repeat` forecasts again what is already done.

## Limits built into the code

- Only the bot testing area is allowed. Any other tournament stops with an error.
- The bot never starts by itself. Until January 31, 2027, [an empty run](.github/workflows/schedule_check.yml) starts every half hour to measure how late GitHub's schedule is. It has no keys and never calls Metaculus.
- Run logs are public, so they never show forecasts, reasoning or keys.
- Each forecast is checked against the site's rules before it is sent, and read back afterwards.

## Files

| File | What it does |
|---|---|
| `main.py` | Reads the options, runs the bot and prints the report |
| `red_bot/rules.py` | Which tournaments and question types are allowed |
| `red_bot/forecasts.py` | Makes the forecasts; fixed values for now |
| `red_bot/curves.py` | Smooth curves for numeric and discrete questions |
| `red_bot/motor.py` | The statistical motor and its rules; not used by the bot yet |
| `red_bot/record.py` | The numbers that rebuild a forecast, for the bot's comment; not used by the bot yet |
| `red_bot/checks.py` | Checks a forecast against the site's rules |
| `red_bot/site.py` | Talks to Metaculus |
| `red_bot/runner.py` | Handles one question at a time |
| `red_bot/quiet.py` | Keeps private text out of the logs |
| `tests/` | Tests, including the simulated site |
| `ANALYSIS_PLAN.md` | How we will judge the motor at the end of the season; a draft for now |
| `analyze.py` | Does what the plan says, on a file with the season's questions |
| `red_bot/analysis.py` | The rules and the arithmetic behind `analyze.py` |

MIT license.
