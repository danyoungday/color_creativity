import numpy as np

from color_creativity.xkcd import delta_e2000, hex_to_rgb, srgb_to_lab, xkcd_hex, xkcd_names

# (Lab1, Lab2, dE00) from Sharma, Wu & Dalal (2005), including the hue-wraparound pairs 9-16.
SHARMA = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


def test_delta_e2000_matches_sharma_reference():
    lab1 = np.array([p[0] for p in SHARMA])
    lab2 = np.array([p[1] for p in SHARMA])
    expected = np.array([p[2] for p in SHARMA])
    np.testing.assert_allclose(delta_e2000(lab1, lab2), expected, atol=1e-4)
    np.testing.assert_allclose(delta_e2000(lab2, lab1), expected, atol=1e-4)  # symmetric


def test_srgb_to_lab_reference_points():
    lab = srgb_to_lab(hex_to_rgb(["#ffffff", "#000000", "#ff0000"]))
    np.testing.assert_allclose(lab[0], [100.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(lab[1], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(lab[2], [53.2408, 80.0925, 67.2032], atol=1e-2)


def test_xkcd_list():
    names, hexes = xkcd_names(), xkcd_hex()
    assert len(names) == 949 and len(set(names)) == 949
    assert all(h.startswith("#") and len(h) == 7 for h in hexes)
    assert sum("gray" in n for n in names) == 0 and sum("grey" in n for n in names) > 40
