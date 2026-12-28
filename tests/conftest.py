import pytest
from fake_models import KEY, FakeModels
from fake_news import FakeNews
from fake_site import TOKEN, FakeSite, conditional, post
from fake_treasury import FakeTreasury
from fake_web import FakeWeb

import main
from red_bot import treasury
from red_bot.models import Model

NAMES = ["one", "two", "three"]  # of the models


def typical_posts() -> list[dict]:
    """One question of each type, plus others that a run should leave alone."""
    return [
        post(1, "numeric"),
        post(2, "binary"),
        post(3, "discrete"),
        post(4, "multiple_choice"),
        post(5, "binary"),
        post(6, "date"),
        conditional(7, *(post(n, "binary") for n in (71, 72, 73, 74))),
    ]


@pytest.fixture
def start(monkeypatch):
    """Starts a fake site. Returns it with a function that runs the bot against it."""
    monkeypatch.setenv("METACULUS_TOKEN", TOKEN)
    monkeypatch.setattr("forecasting_tools.util.misc.time.sleep", lambda _: None)
    servers = []

    def begin(posts: list[dict] | None = None, **options):
        site = FakeSite(typical_posts() if posts is None else posts, **options)
        servers.append(site.server)

        def bot(*arguments: str, **more) -> int:
            return main.main(list(arguments), base_url=site.url, pause=0, **more)

        return site, bot

    yield begin
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def provider(monkeypatch):
    """A fake provider, with its key in the environment."""
    monkeypatch.setenv("FAKE_KEY", KEY)
    fake = FakeModels()
    yield fake
    fake.close()


@pytest.fixture
def three(provider) -> list[Model]:
    """Three models of the fake provider: 4 and 20 dollars per million tokens."""
    return [Model(n, f"maker/{n}", provider.url, "FAKE_KEY", 4, 20) for n in NAMES]


@pytest.fixture
def helper(provider) -> Model:
    """The model of the fake provider that searches the web."""
    options = {"reasoning": {"effort": "low"}}
    prices = {"input": 0.12, "output": 0.6, "tokens": 2_000, "fee": 0.007}
    return Model(
        "search", "maker/search", provider.url, "FAKE_KEY", options=options, **prices
    )


@pytest.fixture
def newsroom():
    """A fake AskNews."""
    fake = FakeNews()
    yield fake
    fake.close()


@pytest.fixture
def internet(monkeypatch):
    """The whole web, on this computer."""
    fake = FakeWeb(monkeypatch)
    yield fake
    fake.close()


@pytest.fixture
def official(internet, monkeypatch):
    """The Treasury, on this computer. The simulated web has no secure addresses."""
    file = treasury.FILE.replace("https://", "http://")
    monkeypatch.setattr(treasury, "FILE", file)
    return FakeTreasury(internet)


@pytest.fixture
def run(start, provider, tmp_path):
    """A site, a provider and the bot with three models of that provider."""

    def begin(posts=None, **options):
        site, bot = start(posts, **options)
        file = tmp_path / "models.toml"
        entry = '[[models]]\nname = "{0}"\nmodel = "maker/{0}"\nurl = "{1}"\n'
        entry += 'key = "FAKE_KEY"\ninput = 4\noutput = 20\n'
        file.write_text("\n".join(entry.format(n, provider.url) for n in NAMES))
        return site, lambda *arguments: bot("--models", str(file), *arguments)

    return begin
