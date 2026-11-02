"""The cached domestic results must load, normalise, and respect the cutoff."""

from datetime import date

import pytest

from ucl.config import season
from ucl.data.football_data import (
    EXTRA_LEAGUES, MAIN_LEAGUES, cached_files, load_results,
)
from ucl.data.manifest import CacheNameError
from ucl.models import gap


def test_cache_has_both_schemas():
    """Both football-data schemas are cached, wherever the prune left them.

    Counted across the caches rather than inside one: the weekly refresh fetches
    the current season into ``football_data_current`` and the prune then deletes
    the superseded copies from ``football_data``, so which directory holds a
    season moves over time. What must hold is that all 11 main divisions and
    all 7 extra-league files are present exactly once between them - which is
    what ``cached_files`` enforces by raising on a name in two caches.
    """
    names = [name for _, name in cached_files()]
    main = [n for n in names if not n.endswith("_all.csv")]
    extra = [n for n in names if n.endswith("_all.csv")]
    assert len(names) == len(set(names))
    assert {n.split("_")[0] for n in main} == set(MAIN_LEAGUES)
    assert {n.split("_")[0] for n in extra} == set(EXTRA_LEAGUES)
    # One file per division per season, so main grows by 11 a season.
    assert len(main) >= 66 and len(extra) == 7


def test_october_rows_of_the_current_season_are_filtered_out():
    # E0_2627.csv was downloaded in October 2026 and runs past the cutoff.
    cfg = season("2026-27")
    frame = load_results(cfg.cutoff_date, codes=["E0"])
    assert frame.date.max().date() < cfg.cutoff_date
    assert frame.date.max().date() >= date(2026, 8, 1)


def test_backtest_cutoffs_see_strictly_less_data():
    counts = {
        label: len(load_results(season(label).cutoff_date, codes=["E0"]))
        for label in ("2024-25", "2025-26", "2026-27")
    }
    assert counts["2024-25"] < counts["2025-26"] < counts["2026-27"]


def test_normalised_columns_and_types():
    frame = load_results(season("2024-25").cutoff_date, codes=["E0", "NOR"])
    assert {"date", "home", "away", "hg", "ag", "country", "league", "season"} <= set(frame.columns)
    assert frame.hg.dtype.kind == "i"
    assert set(frame.country) == {"ENG", "NOR"}
    assert frame.psch.notna().any()


def test_the_shot_columns_are_kept_for_the_main_leagues_only():
    """Shots, shots on target and corners: present in 11 leagues, nowhere else.

    The extra-league schema is goals and closing odds alone, so those files get
    the columns as NaN to keep one frame shape. Without this the GAP candidate
    would silently rate a Norwegian club on no data at all.
    """
    import pandas as pd

    from ucl.data.football_data import SHOT_COLUMNS

    frame = load_results(date(2027, 7, 1))
    columns = list(SHOT_COLUMNS.values())
    assert columns == ["shots_home", "shots_away", "sot_home", "sot_away",
                       "corners_home", "corners_away"]
    assert all(column in frame.columns for column in columns)

    complete = frame[columns].notna().all(axis=1)
    # A floor, not an equality: the in-season refresh adds rows every week.
    assert complete.sum() >= 33930

    main = frame.source_file.str.match(r"^[A-Z]+\d_")
    assert complete[~main].sum() == 0, "extra leagues have no shot data"
    assert complete[main].mean() > 0.95

    # All six are non-null on the same rows, so one coverage figure covers them.
    for column in columns:
        assert frame[column].notna().sum() == complete.sum()


def test_the_two_schemas_produce_the_same_columns():
    extra = load_results(date(2027, 7, 1), codes=["NOR"])
    main = load_results(date(2027, 7, 1), codes=["E0"])
    assert list(extra.columns) == list(main.columns)


def test_shots_on_target_can_exceed_shots_and_the_derived_count_is_floored():
    """football-data ships occasional shot typos, and the floor must hold.

    Shots off target is shots minus shots on target, so such a row goes
    negative and a negative count of attacking plays would send the GAP replay
    chasing an impossible observation. ``gap.prepare`` floors it at zero.

    This pins the **invariant**, not a row count. It used to assert exactly one
    such row (Newcastle v West Ham, 2021-08-15, 8 away shots and 9 on target),
    which held until the 2026-11-02 fetch brought in a second (Fiorentina v
    Atalanta, 2026-10-29, 2 away shots and 5 on target). A count of upstream
    typos is a property of a data pull, not of this code, so the assertion is
    on what the code does about them.
    """
    frame = load_results(date(2027, 7, 1))
    bad = frame[(frame.sot_home > frame.shots_home)
                | (frame.sot_away > frame.shots_away)]

    # The original row is in the frozen history cache, so it stays.
    assert ((bad.home == "Newcastle") & (bad.away == "West Ham")
            & (bad.date.dt.date == date(2021, 8, 15))).any(), (
        "the known 2021-08-15 typo disappeared, so this test no longer "
        "exercises the floor")

    # Rare enough that a flood would mean the schema moved, not a typo.
    assert len(bad) < 20, (
        f"{len(bad)} rows have more shots on target than shots; that is too "
        f"many to be typos and suggests the columns have been swapped")

    prepared = gap.prepare(frame)
    for side in ("home", "away"):
        derived = prepared[f"shots_off_{side}"].dropna()
        assert (derived >= 0).all(), f"shots_off_{side} went negative"
    # The floor actually fires on these rows rather than being dead code.
    floored = gap.prepare(bad)
    assert ((floored.shots_off_home == 0) | (floored.shots_off_away == 0)).all()


def test_the_shot_counts_are_plausible():
    frame = load_results(date(2027, 7, 1))
    for column in ("shots_home", "shots_away", "sot_home", "sot_away",
                   "corners_home", "corners_away"):
        values = frame[column].dropna()
        assert (values >= 0).all()
        assert values.max() < 60, column
        assert (values == values.round()).all(), f"{column} should be whole"


# --- a cache under a near-miss name ----------------------------------------

def test_a_near_miss_folder_raises_instead_of_reading_as_absent(tmp_path):
    """``football_data_current`` is optional, so absent must mean absent.

    On 2026-10-20 a fetch unzipped into ``football_data_current `` and the
    loader read the cache as absent - which it is allowed to be - so the run
    went on with domestic results that stopped in May.
    """
    (tmp_path / "football_data").mkdir()
    (tmp_path / "football_data_current ").mkdir()
    with pytest.raises(CacheNameError) as error:
        cached_files((tmp_path / "football_data", tmp_path / "football_data_current"))
    assert "'football_data_current '" in str(error.value)


def test_a_cache_that_is_simply_absent_still_loads(tmp_path):
    """The guard must not turn the optional cache into a required one."""
    cache = tmp_path / "football_data"
    cache.mkdir()
    assert cached_files((cache, tmp_path / "football_data_current")) == []

