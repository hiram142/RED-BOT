"""The files of the Treasury with its daily yields, on the simulated web."""

from datetime import date, timedelta

from fake_web import FakeWeb, gives

from red_bot import treasury

NAMES = (
    "1 Mo,1.5 Month,2 Mo,3 Mo,4 Mo,6 Mo,1 Yr,2 Yr,3 Yr,5 Yr,7 Yr,10 Yr,20 Yr,30 Yr"
).split(",")


def number(name: str, day: date) -> str:
    """An invented yield, between 4.00 and 5.40, that moves a few hundredths a day."""
    return f"{4 + NAMES.index(name) / 10 + day.toordinal() * 7 % 11 / 100:.2f}"


class FakeTreasury:
    def __init__(self, web: FakeWeb):
        self.web = web

    def publish(self, last: date, known: dict[tuple[str, date], str] | None = None):
        """The files of two years, with every weekday until the last one, or with other
        numbers for some of them."""
        for year in (last.year - 1, last.year):
            days = [date(year, 1, 1) + timedelta(n) for n in range(366)]
            lines = [
                ",".join(
                    [f"{day:%m/%d/%Y}"]
                    + [(known or {}).get((n, day)) or number(n, day) for n in NAMES]
                )
                for day in reversed(days)
                if day.year == year and day <= last and day.weekday() < 5
            ]
            self.give(year, "\n".join([self.header(), *lines]))

    @staticmethod
    def header() -> str:
        return ",".join(["Date", *(f'"{name}"' for name in NAMES)])

    def give(self, year: int, text: str, kind: str = "text/csv") -> None:
        self.web.pages[treasury.FILE.format(year=year)] = gives(text, kind)
