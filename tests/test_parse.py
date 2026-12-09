import pytest

from color_creativity.parse import MALFORMED, OFF_LIST, normalize, parse
from color_creativity.xkcd import name_to_id, xkcd_names

IDS = name_to_id()


def test_every_name_parses_to_itself():
    for i, n in enumerate(xkcd_names()):
        assert parse(n) == i, n


@pytest.mark.parametrize("reply,name", [
    ("Teal", "teal"),
    ("teal", "teal"),
    ("TEAL", "teal"),
    ("Teal.", "teal"),
    ("**Teal**", "teal"),
    ("\"Teal\"", "teal"),
    ("Teal\nIt is a blue-green color.", "teal"),
    ("Light Blue", "light blue"),
    ("light-blue", "light blue"),
    ("Gray", "grey"),
    ("Light Gray.", "light grey"),
    ("Blue-Green", "blue green"),
    ("Blue/Green", "blue/green"),
    ("Blue / Green", "blue/green"),
    ("Bluegreen", "bluegreen"),
    ("Sure! Teal", "teal"),
    ("Here is a color: Teal", "teal"),
    ("A light blue", "light blue"),
    ("The color is teal.", "teal"),
])
def test_known_replies(reply, name):
    assert parse(reply) == IDS[name], (reply, normalize(reply))


@pytest.mark.parametrize("reply,status", [
    ("Electric Indigo", OFF_LIST),
    ("vermilion", OFF_LIST),          # xkcd spells it "vermillion"
    ("", MALFORMED),
    ("#FF0000", MALFORMED),
    ("I cannot think of a single color right now, sorry", MALFORMED),
    ("RGB(255, 0, 0)", MALFORMED),
])
def test_off_list_and_malformed(reply, status):
    assert parse(reply) == status, (reply, normalize(reply))
