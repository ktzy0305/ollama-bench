from solution import reverse_string


def test_basic():
    assert reverse_string("hello") == "olleh"


def test_empty():
    assert reverse_string("") == ""


def test_single_char():
    assert reverse_string("a") == "a"


def test_palindrome():
    assert reverse_string("racecar") == "racecar"


def test_spaces():
    assert reverse_string("hello world") == "dlrow olleh"


def test_numbers_in_string():
    assert reverse_string("abc123") == "321cba"
