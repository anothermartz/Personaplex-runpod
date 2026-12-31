from moshi.duet import TurnKeeper

BOTH = [True, True]


def talk(keeper, frames, a="", b="", running=BOTH):
    """Both agents write the same piece every third frame, if any."""
    for t in range(frames):
        word = t % 3 == 0
        keeper.update([a if word and keeper.held != 0 else "",
                       b if word and keeper.held != 1 else ""], running)


def test_long_turn_ends_at_a_sentence_then_comes_back():
    keeper = TurnKeeper(10)
    talk(keeper, 130, a=" word")
    assert keeper.held is None  # over the limit, but in the middle of a sentence
    keeper.update([".", ""], BOTH)
    assert keeper.held == 0 and not keeper.silent(0)
    talk(keeper, 30, b=" yes")  # ten words
    assert keeper.silent(0) and not keeper.silent(1)
    talk(keeper, keeper.PAUSE + 1)
    assert keeper.held is None


def test_never_ending_sentence_is_cut():
    keeper = TurnKeeper(10)
    talk(keeper, 125 + keeper.OVERTIME + 6, a=" and")
    assert keeper.held == 0


def test_other_one_stays_quiet():
    keeper = TurnKeeper(10)
    talk(keeper, 130, a=" word")
    keeper.update(["!", ""], BOTH)
    talk(keeper, keeper.GIVE_UP + 1)
    assert keeper.held is None


def test_a_yeah_is_not_enough():
    keeper = TurnKeeper(10)
    talk(keeper, 130, a=" word")
    keeper.update(["!", ""], BOTH)
    keeper.update(["", " Yeah"], BOTH)
    talk(keeper, keeper.PAUSE + 5)
    assert keeper.held == 0


def test_nudges():
    keeper = TurnKeeper(10)
    talk(keeper, 130, a=" word")
    keeper.update(["!", ""], BOTH)
    nudges = [keeper.update(["", ""], BOTH) for _ in range(keeper.GIVE_UP - 1)]
    assert nudges.count(1) == 1 and nudges.index(1) == keeper.NUDGE - 1
    # Both silent: the one who did not speak last goes first, then not again for a while.
    keeper = TurnKeeper(0)
    talk(keeper, 1, b=" bye.")
    nudges = [keeper.update(["", ""], BOTH) for _ in range(keeper.SILENCE + 10)]
    assert [n for n in nudges if n is not None] == [0]


def test_the_floor_passes_back_when_the_other_one_talks_too_long():
    keeper = TurnKeeper(10)
    talk(keeper, 130, a=" word")
    keeper.update(["?", ""], BOTH)
    talk(keeper, 130, b=" word.")
    assert keeper.held == 1


def test_short_turns_alone_and_no_limit_are_left_alone():
    keeper = TurnKeeper(10)
    for _ in range(10):
        talk(keeper, 60, a=" word.")
        talk(keeper, 20)
        assert keeper.held is None
    talk(keeper, 400, a=" word.", running=[True, False])
    assert keeper.held is None
    keeper = TurnKeeper(0)
    talk(keeper, 1000, a=" word.")
    assert keeper.held is None
