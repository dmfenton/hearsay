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


def test_a_date_gets_its_weekday():
    assert notes("Could we swap to the 27th?", FRIDAY) == " [the 27th = Wed Jan 27]"
    assert notes("The recital is on the 17th at 4", FRIDAY) == " [the 17th = Sun Jan 17]"
    assert notes("the 5th?", FRIDAY) == " [the 5th = Fri Feb 5]"
    assert notes("Dec 30 was fun", FRIDAY) == " [Dec 30 = Wed Dec 30]"


def test_a_weekday_beside_a_date_is_that_date():
    assert notes("How about Friday Jan 15?", date(2026, 12, 29)) == " [Friday Jan 15 = Fri Jan 15]"
    text = "Saturday the 16th instead?"
    assert notes(text, date(2026, 12, 30)) == " [Saturday the 16th = Sat Jan 16]"


def test_a_number_after_a_weekday_is_a_date_whatever_follows():
    assert notes("Monday the 18th now", FRIDAY) == " [Monday the 18th = Mon Jan 18]"
    assert notes("Sunday the 17th ok?", FRIDAY) == " [Sunday the 17th = Sun Jan 17]"
    assert notes("Saturday 23rd", FRIDAY) == " [Saturday 23rd = Sat Jan 23]"
    assert notes("Tuesday at 5", FRIDAY) == " [Tuesday = Tue Jan 12]"


def test_other_numbers_are_not_dates():
    for text in ("the 2nd time", "the 3rd floor", "you may 5 of us", "Feb 30", "the 32nd"):
        assert notes(text, FRIDAY) == ""


def test_a_month_day_is_the_coming_one():
    assert notes("Reunion is July 10", date(2026, 12, 30)) == " [July 10 = Sat Jul 10]"
