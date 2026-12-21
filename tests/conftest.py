import pytest
from fake_site import TOKEN, FakeSite, conditional, post

import main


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

        def bot(*arguments: str) -> int:
            return main.main(list(arguments), base_url=site.url, pause=0)

        return site, bot

    yield begin
    for server in servers:
        server.shutdown()
        server.server_close()
