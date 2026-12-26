# -*- coding: utf-8 -*-
"""Testing the functions in typhon.geographical.
"""
import numpy as np
import pytest

from typhon import geodesy, geographical
from typhon.constants import earth_radius


class TestGeographical:
    """Testing the geographical functions."""
    def test_area_weighted_mean(self):
        """Test calculation of area weighted mean."""
        lon = np.arange(0, 360, 10)
        lat = np.arange(-90, 90, 10)
        f = np.ones(lon.shape) + np.cos(np.deg2rad(lat))[:, np.newaxis]
        mean = geographical.area_weighted_mean(lon, lat, f)

        assert np.allclose(mean, 1.7852763105888174)

    @pytest.mark.parametrize("distance", [
        "1 km", "1000 m", "100000 cm", 1, "1"
    ])
    def test_to_kilometers(self, distance):
        """Test the conversion of distances to kilometers."""
        assert np.isclose(geographical.to_kilometers(distance), 1)


class TestGeoIndex:
    """Testing the GeoIndex functions."""

    def test_query(self):
        """Test the function collocate with dicts, xarray and GroupedArrays.
        Checks on temporal, spatial and temporal-spatial conditions.

        """
        # Update this test
        return

        # Test with dictionaries:
        lat1 = 30. * np.sin(np.linspace(-3.14, 3.14, 24)) + 20
        lon1 = np.linspace(0, 90, 24)
        lat2 = 30. * np.sin(np.linspace(-3.14, 3.14, 24) + 1.) + 20
        lon2 = np.linspace(0, 90, 24)

        index = geographical.GeoIndex(lat1, lon1)
        pairs, distances = index.query(lat2, lon2, r="500 km")

        check_pairs = [
            [4, 15, 15, 16],
            [4, 15, 16, 15]
        ]

        assert pairs.tolist() == check_pairs

    @pytest.mark.parametrize("shuffle", [True, False])
    @pytest.mark.parametrize("metric", ["minkowski", "haversine"])
    def test_query_all_pairs(self, metric, shuffle):
        """Compare the result with the distances of all points."""
        rng = np.random.default_rng(1)
        lat1, lat2 = rng.uniform(-5, 5, (2, 50))
        lon1, lon2 = rng.uniform(-5, 5, (2, 50))
        expected = geodesy.great_circle_distance(
            lat1[:, np.newaxis], lon1[:, np.newaxis], lat2, lon2,
            r=earth_radius) / 1000

        index = geographical.GeoIndex(
            lat1, lon1, metric=metric, shuffle=shuffle)
        pairs, distances = index.query(lat2, lon2, r="200 km")

        assert set(zip(*pairs)) == set(zip(*np.nonzero(expected < 200)))
        assert np.allclose(distances, expected[tuple(pairs)], rtol=1e-3)

        pairs_only = index.query(lat2, lon2, r="200 km",
                                 return_distance=False)
        assert set(zip(*pairs_only)) == set(zip(*pairs))

    def test_query_first_points(self):
        """Test a match between the first points only."""
        index = geographical.GeoIndex(np.array([10.]), np.array([20.]))
        pairs, distances = index.query(
            np.array([10.]), np.array([20.1]), r=100)

        assert pairs.tolist() == [[0], [0]]
        assert np.allclose(distances, 10.96, atol=0.01)

    def test_query_no_match(self):
        """Test points without neighbours."""
        index = geographical.GeoIndex(np.array([10.]), np.array([20.]))
        pairs, distances = index.query(np.array([50.]), np.array([20.]), r=100)

        assert pairs.size == 0
        assert distances.size == 0
