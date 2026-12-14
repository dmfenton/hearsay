from datetime import date

from hearsay.dates import notes, resolve

FRIDAY = date(2027, 1, 8)


def test_next_weekday_is_in_the_following_week():
    assert resolve("next Saturday", FRIDAY) == date(2027, 1, 16)
    assert resolve("next Monday", FRIDAY) == date(2027, 1, 11)


def test_plain_and_this_weekday_are_the_coming_one():
    assert resolve("Saturday", FRIDAY) == date(2027, 1, 9)
    assert resolve("this Saturday", FRIDAY) == date(2027, 1, 9)
    assert resolve("Friday", FRIDAY) == date(2027, 1, 15)


def test_notes_beside_the_message():
    assert notes("Hike next Saturday? 8am", FRIDAY) == " [next Saturday = Sat Jan 16]"
    assert notes("See you tomorrow", FRIDAY) == " [tomorrow = Sat Jan 9]"
    assert notes("No dates here", FRIDAY) == ""
