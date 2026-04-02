from solution import two_sum


def test_basic():
    result = two_sum([2, 7, 11, 15], 9)
    assert sorted(result) == [0, 1]


def test_unordered():
    result = two_sum([3, 2, 4], 6)
    assert sorted(result) == [1, 2]


def test_same_element_twice():
    result = two_sum([3, 3], 6)
    assert sorted(result) == [0, 1]


def test_negative_numbers():
    result = two_sum([-1, -2, -3, -4, -5], -8)
    assert sorted(result) == [2, 4]


def test_zero_target():
    result = two_sum([0, 4, 3, 0], 0)
    assert sorted(result) == [0, 3]
