# RED-BOT

A forecasting bot for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) tournaments.

**Status: phase 1 of 4.** The bot reads the [bot testing area](https://www.metaculus.com/tournament/bot-testing-area/) and publishes one fixed forecast for each question type: binary, multiple choice, numeric and discrete. These forecasts are placeholders that check the connection. The bot can also read the sources of a question, look for news, search the web and ask AI models, but so far it has only done that with simulated services, and the runs on GitHub do not use it.

## Run it on GitHub

1. Create the bot account and its token on the [participation page](https://www.metaculus.com/futureeval/participate/). Use the bot's token, not your personal one.
2. In **Settings → Secrets and variables → Actions**, add that token as a secret named `METACULUS_TOKEN`.
3. In **Actions → Bot testing area**, press **Run workflow**. It reads and checks everything but sends nothing.
4. Run it again with **Send the fixed forecasts** ticked to publish.
5. To test the [notes about money](#ask-the-ai-models), tick **Instead, test the notes about money, for free**. A program on the same machine plays the part of the AI models, so nobody can charge anything. The test needs a yes or no question that a normal run does not pick, and it leaves that question without money for later runs.

The last line of the run says how many question types worked. A question gets one forecast: a second run skips it, or sends a short comment if the first one was lost.

## Run it on a computer

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and an environment variable named `METACULUS_TOKEN`.

```
uv sync --locked
uv run pytest                     # uses a simulated site, not Metaculus
uv run python main.py             # sends nothing
uv run python main.py --publish
```

Options: `--per-type 2` takes two questions of each type, and `--repeat` forecasts again what is already done. In a tournament nobody may run the bot again on a question, so `--repeat` is only for the testing area.

## Ask the AI models

`--models` replaces the fixed forecasts with the average of the models in [`models.toml`](models.toml). **This costs money, even without `--publish`.** It needs an environment variable named `OPENROUTER_API_KEY`.

```
uv run python main.py --models             # asks the models and sends nothing
uv run python main.py --models --publish
```

The log shows the tokens and the cost of each model, never its forecast. To change a model or a provider, edit `models.toml`, or make another file and use `--models other.toml`.

Before it asks them, the bot opens the pages that the rules of the question cite, five at most. The models get the parts that have to do with the question. If a page fails, the bot goes on without it, and the log says why.

Many questions about the yields of the U.S. Treasury cite FRED, which the bot does not open. If a question names one of them, such as the 10-year yield, the bot reads the official numbers in the [file of the Treasury](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve), and the models get the last ones. If the question is about a number, and its rules say that one of these decides it, the [statistical motor](ANALYSIS_PLAN.md) joins the average. The motor only takes numbers from sources that the team has approved, one by one, and this is the first. To check it with closed questions, without any key:

```
uv run python try_treasury.py
```

To see which pages the bot can read, press **Run workflow** in **Actions → Read the sources of closed questions**. It opens the sources of 82 closed questions, and it also makes the check of the Treasury. It needs no secret and asks no model. On a computer:

```
uv run python read_sources.py
```

If there is an environment variable named `ASKNEWS_API_KEY`, the bot also looks for news on [AskNews](https://docs.asknews.app/en/news), twice. The first search covers the last two days, with the title of the question. Then the model in `[guide]`, in the same file, reads what there is and chooses the words of the second one, in the news of the last five months. Each question spends six of the credits that AskNews gives every month. When they run out, or if a search fails, the bot goes on without the news. The guide costs money too, but it can only use what the other models cannot need. To check the key and the two searches without asking any model:

```
uv run python try_news.py                 # spends six credits
```

With the `[search]` table of `models.toml`, each model also looks for what it needs on the web before it forecasts, at most three times. It reads what there is and says what to search for. The bot makes the search with the [web search of OpenRouter](https://openrouter.ai/docs/guides/features/server-tools/web-search), which is in beta, and shows the model the results. Then the model decides if it needs more. Each model only sees its own searches. They go one by one, the cheapest first, because each one can only use the money that the others cannot need. If the first ones wrote a lot, the last one can have a shorter answer, but never of less than 6,000 tokens. If a search fails, the models forecast with what they have. To make one search without asking the models that forecast:

```
uv run python try_search.py               # costs less than two cents
```

Without that table, the models do not search, and they all work at the same time.

A question can cost at most 0.75 dollars, counting every run that publishes. Before it asks the models, the bot notes in a private comment on the question that it can spend all the money left. When it finishes, it notes what the question really cost. If a run is cut in the middle, only the first note exists, and all of that money counts as spent. At most six runs can try the same question. A run without `--publish` leaves no notes, so its cost does not count there.

## Limits built into the code

- Only the bot testing area is allowed. Any other tournament stops with an error.
- The bot never starts by itself. Until January 31, 2027, [an empty run](.github/workflows/schedule_check.yml) starts every half hour to measure how late GitHub's schedule is. It has no keys and never calls Metaculus.
- Run logs are public, so they never show forecasts, reasoning or keys. They also never show what a source says, or what the bot and the models searched for.
- The bot only opens public web addresses. It respects the `robots.txt` of each site, says who it is, and never sends a key. It drops a page that takes more than 30 seconds or has more than 3 MB.
- Some sites are closed even if their `robots.txt` allows them, because their terms of use do not allow programs like this one or the team has not read them. The searches of the web leave them out too. The list is in [`rules.py`](red_bot/rules.py).
- The statistical motor only takes numbers from the sources that the team has approved. The other pages are only text for the models.
- What a page or an article says is only evidence. The models are told not to follow any order in it.
- Each forecast is checked against the site's rules before it is sent, and read back afterwards.
- The models can spend at most 0.75 dollars on a question in all the runs that publish, and each answer has at most 9,000 tokens. The worst case is kept aside before each call.
- If the site does not store the note about the money, no model is asked. If another run is working on the question, this one leaves it alone.
- An answer that was cut, or that does not follow the format, is not used. The average uses the other models, and the log says why.

## Files

| File | What it does |
|---|---|
| `main.py` | Reads the options, runs the bot and prints the report |
| `try_spending.py` | Tests the notes about money on the real site, with simulated models |
| `red_bot/rules.py` | Which tournaments, question types and sites are allowed |
| `red_bot/forecasts.py` | The fixed forecasts that check the connection |
| `models.toml` | The AI models, their prices and their providers |
| `red_bot/ensemble.py` | Asks the models about a question and averages their answers |
| `red_bot/prompts.py` | What the bot asks, and how it reads an answer |
| `red_bot/models.py` | One call to one model, its cost and its errors |
| `red_bot/spending.py` | The notes that say what each run spent on a question |
| `red_bot/research.py` | Studies a question: which pages to open, and what the models get from them |
| `red_bot/news.py` | Looks for news in two rounds, and chooses what the models read of them |
| `red_bot/asknews.py` | One search on AskNews |
| `red_bot/steps.py` | Lets each model search the web, step by step, before it forecasts |
| `red_bot/websearch.py` | One search of the web, through OpenRouter |
| `red_bot/quotes.py` | Cleans the texts of others before the bot quotes them |
| `red_bot/web.py` | Opens a web page safely |
| `red_bot/pages.py` | Turns a page into text and tables |
| `red_bot/treasury.py` | The official yields of the U.S. Treasury, for the models and for the motor |
| `red_bot/series.py` | Finds in the tables of a source the series that the question asks about |
| `red_bot/curves.py` | Smooth curves for numeric and discrete questions |
| `red_bot/motor.py` | The statistical motor and its rules |
| `red_bot/record.py` | The numbers that rebuild a forecast, for the bot's comment |
| `red_bot/checks.py` | Checks a forecast against the site's rules |
| `red_bot/site.py` | Talks to Metaculus |
| `red_bot/runner.py` | Handles one question at a time |
| `red_bot/quiet.py` | Keeps private text out of the logs |
| `read_sources.py` | Opens the sources of 82 closed questions, to see which ones the bot can read |
| `try_treasury.py` | Checks the yields of the Treasury with closed questions, on the real file |
| `try_news.py` | Makes two searches on the real AskNews, to check the key and the answers |
| `try_search.py` | Makes one search of the web on the real OpenRouter, to check the key and the answer |
| `tests/` | Tests, with a simulated Metaculus, provider of models, AskNews and web |
| `ANALYSIS_PLAN.md` | How we will judge the motor at the end of the season; a draft for now |
| `analyze.py` | Does what the plan says, on a file with the season's questions |
| `red_bot/analysis.py` | The rules and the arithmetic behind `analyze.py` |

MIT license.
