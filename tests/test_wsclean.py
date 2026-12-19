import numpy as np

from crystalball.wsclean import import_from_wsclean

HEADER = ("Format = Name, Type, Ra, Dec, I, SpectralIndex, LogarithmicSI, "
          "ReferenceFrequency='1400000000.0', MajorAxis, MinorAxis, Orientation\n")


def _write(tmp_path, lines):
    path = tmp_path / "model.txt"
    path.write_text(HEADER + "".join(lines))
    return str(path)


def test_spectral_index_lists_of_different_lengths(tmp_path):
    filename = _write(tmp_path, [
        "s0c0,POINT,00:00:00.0,-30.00.00.0,1.0,[-0.7,-0.1],false,1400000000.0,,,\n",
        "s0c1,POINT,00:00:10.0,-30.00.00.0,0.5,[-0.7],false,1400000000.0,,,\n",
    ])
    model = import_from_wsclean(filename)
    # sorted by descending flux; the shorter list is padded with zeros
    np.testing.assert_array_equal(model.spi, [[-0.7, -0.1], [-0.7, 0.0]])
    assert model.spi.dtype == np.float64


def test_spectral_index_equal_lengths_unchanged(tmp_path):
    filename = _write(tmp_path, [
        "s0c0,POINT,00:00:00.0,-30.00.00.0,1.0,[-0.7,-0.1],false,1400000000.0,,,\n",
        "s0c1,POINT,00:00:10.0,-30.00.00.0,0.5,[-0.7,0.0],false,1400000000.0,,,\n",
    ])
    model = import_from_wsclean(filename)
    np.testing.assert_array_equal(model.spi, [[-0.7, -0.1], [-0.7, 0.0]])
