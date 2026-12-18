"""Tests for SpatialResolver proximity queries."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import duckdb
import pytest

from esdc.dbmanager import load_duckdb_extension
from esdc.search.spatial_resolver import MAX_PAIR_DETAILS, SpatialResolver

pytestmark = pytest.mark.integration


@pytest.fixture
def mock_spatial_db(tmp_path: Path) -> Path:
    """Create a mock DuckDB with spatial data for testing."""
    db_path = tmp_path / "test_spatial.db"
    conn = duckdb.connect(str(db_path))

    # Load spatial extension
    load_duckdb_extension(conn, "spatial")

    # Create table with test data
    # Using real Indonesian oil field coordinates
    conn.execute("""
        CREATE TABLE project_resources (
            field_id TEXT PRIMARY KEY,
            field_name TEXT,
            field_lat DOUBLE,
            field_long DOUBLE,
            wk_id TEXT,
            wk_name TEXT,
            wk_lat DOUBLE,
            wk_long DOUBLE
        )
    """)

    # Insert test data with known coordinates
    # Duri field (Riau, Indonesia) and nearby fields
    test_data = [
        # field_id, field_name, field_lat, field_long, wk_id, wk_name, wk_lat, wk_long
        ("DURI", "Duri", 1.7167, 101.4500, "WK_ROKAN", "Rokan", 1.7500, 101.4700),
        ("ROKAN", "Rokan", 1.8000, 101.5000, "WK_ROKAN", "Rokan", 1.7500, 101.4700),
        ("BELANAK", "Belanak", 1.6500, 101.4000, "WK_ROKAN", "Rokan", 1.7500, 101.4700),
        (
            "PELANGKEN",
            "Pelangken",
            1.7200,
            101.4600,
            "WK_ROKAN",
            "Rokan",
            1.7500,
            101.4700,
        ),
        ("DUMAI", "Dumai", 1.6667, 101.4500, "WK_ROKAN", "Rokan", 1.7500, 101.4700),
        # Another working area nearby
        ("MINAS", "Minas", 1.6000, 101.3500, "WK_MINAS", "Minas WK", 1.5800, 101.3300),
        ("LIrik", "Lirik", 1.5500, 101.3000, "WK_MINAS", "Minas WK", 1.5800, 101.3300),
        # Jakarta area (far from Duri - ~900km)
        (
            "JAKARTA",
            "Jakarta Field",
            -6.2000,
            106.8167,
            "WK_JAKARTA",
            "Jakarta WK",
            -6.1800,
            106.8000,
        ),
    ]

    conn.executemany(
        "INSERT INTO project_resources VALUES (?, ?, ?, ?, ?, ?, ?, ?)", test_data
    )
    conn.close()
    return db_path


class TestSpatialResolverProximity:
    """Tests for proximity query functionality."""

    def test_find_fields_near_field_returns_nonzero_distance(
        self, mock_spatial_db: Path
    ) -> None:
        """Test that proximity query returns non-zero distances."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_fields_near_field(
            field_name="Duri", radius_km=50.0, limit=10
        )

        assert result["status"] == "success"
        assert len(result["nearby_fields"]) > 0

        # All distances should be non-zero and positive
        for field in result["nearby_fields"]:
            assert field["distance_km"] > 0, (
                f"Field {field['field_name']} has distance {field['distance_km']}, "
                "expected non-zero value"
            )

    def test_find_fields_near_field_distance_accuracy(
        self, mock_spatial_db: Path
    ) -> None:
        """Test that distance calculation is reasonably accurate."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_fields_near_field(
            field_name="Duri", radius_km=100.0, limit=10
        )

        assert result["status"] == "success"

        # Find Rokan field (should be ~11km from Duri based on coordinates)
        rokan_field = next(
            (f for f in result["nearby_fields"] if f["field_name"] == "Rokan"), None
        )

        if rokan_field:
            # Distance should be reasonable (within 5-20km range)
            distance = rokan_field["distance_km"]
            assert 5.0 <= distance <= 20.0, (
                f"Distance from Duri to Rokan is {distance}km, expected roughly 11km"
            )

    def test_find_fields_near_field_respects_radius(
        self, mock_spatial_db: Path
    ) -> None:
        """Test that query respects the radius parameter."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        # Small radius - only very close fields
        result_small = resolver.find_fields_near_field(
            field_name="Duri", radius_km=5.0, limit=10
        )

        # Large radius - more fields
        result_large = resolver.find_fields_near_field(
            field_name="Duri", radius_km=100.0, limit=10
        )

        # Both should succeed
        assert result_small["status"] == "success"
        assert result_large["status"] == "success"

        # Small radius should return fewer or equal results
        assert len(result_small["nearby_fields"]) <= len(result_large["nearby_fields"])

        # All distances in small radius should be <= 5km
        for field in result_small["nearby_fields"]:
            assert field["distance_km"] <= 5.0, (
                f"Field {field['field_name']} at {field['distance_km']}km "
                "exceeds radius of 5km"
            )

    def test_find_fields_near_field_excludes_reference(
        self, mock_spatial_db: Path
    ) -> None:
        """Test that reference field is not in results."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_fields_near_field(
            field_name="Duri", radius_km=100.0, limit=10
        )

        assert result["status"] == "success"

        # Duri should not appear in its own nearby fields
        field_names = [f["field_name"] for f in result["nearby_fields"]]
        assert "Duri" not in field_names, "Reference field should not be in results"

    def test_find_fields_near_field_no_results(self, mock_spatial_db: Path) -> None:
        """Test query with very small radius returns no results."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_fields_near_field(
            field_name="Duri", radius_km=0.1, limit=10
        )

        assert result["status"] == "no_results"
        assert len(result["nearby_fields"]) == 0

    def test_find_fields_near_field_invalid_field(self, mock_spatial_db: Path) -> None:
        """Test query with non-existent field."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_fields_near_field(
            field_name="NonExistentField", radius_km=50.0, limit=10
        )

        assert result["status"] == "no_results"
        assert len(result["nearby_fields"]) == 0


class TestFindNearestFromCoordinates:
    """Tests for find_nearest_from_coordinates method."""

    def test_find_nearest_from_coordinates_field(self, mock_spatial_db: Path) -> None:
        """Test finding nearest fields from arbitrary coordinates."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        # Coordinates near Duri
        result = resolver.find_nearest_from_coordinates(
            lat=1.72, long=101.45, entity_type="field", radius_km=20.0, limit=10
        )

        assert result["status"] == "success"
        assert len(result["nearby_entities"]) > 0

        # Duri should be the closest
        first_field = result["nearby_entities"][0]
        assert first_field["field_name"] == "Duri"
        assert first_field["distance_km"] < 1.0  # Should be very close

    def test_find_nearest_from_coordinates_working_area(
        self, mock_spatial_db: Path
    ) -> None:
        """Test finding nearest working areas from arbitrary coordinates."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_nearest_from_coordinates(
            lat=1.75, long=101.47, entity_type="working_area", radius_km=50.0, limit=10
        )

        assert result["status"] == "success"
        assert len(result["nearby_entities"]) > 0

        # Should find Rokan WK
        wk_names = [e["wk_name"] for e in result["nearby_entities"]]
        assert "Rokan" in wk_names

    def test_find_nearest_from_coordinates_invalid_entity_type(
        self, mock_spatial_db: Path
    ) -> None:
        """Test invalid entity type returns error."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_nearest_from_coordinates(
            lat=1.0,
            long=101.0,
            entity_type="invalid_type",
            radius_km=20.0,
        )

        assert result["status"] == "error"
        assert "entity_type" in result["message"].lower()

    def test_find_nearest_from_coordinates_no_results(
        self, mock_spatial_db: Path
    ) -> None:
        """Test coordinates with no nearby entities."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_nearest_from_coordinates(
            lat=0.0,
            long=0.0,  # Ocean, far from test data
            entity_type="field",
            radius_km=1.0,
        )

        assert result["status"] == "no_results"
        assert len(result["nearby_entities"]) == 0


class TestFindFieldClusters:
    """Tests for find_field_clusters method."""

    def test_find_field_clusters_basic(self, mock_spatial_db: Path) -> None:
        """Test basic clustering functionality."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_field_clusters(max_distance_km=25.0, min_cluster_size=2)

        assert result["status"] == "success"
        # Should find at least one cluster with Rokan fields
        assert result["cluster_count"] >= 1

    def test_find_field_clusters_respects_min_size(self, mock_spatial_db: Path) -> None:
        """Test that min_cluster_size is respected."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_field_clusters(max_distance_km=100.0, min_cluster_size=3)

        assert result["status"] == "success"
        # All clusters should have at least min_cluster_size fields
        for cluster in result["clusters"]:
            assert cluster["field_count"] >= 3

    def test_find_field_clusters_unclustered(self, mock_spatial_db: Path) -> None:
        """Test that distant fields are marked as unclustered."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_field_clusters(
            max_distance_km=10.0,  # Small distance
            min_cluster_size=2,
        )

        assert result["status"] == "success"
        # Jakarta Field should be unclustered (far from others)
        assert "Jakarta Field" in result["unclustered"]


class TestFindAdjacentWorkingAreas:
    """Tests for find_adjacent_working_areas method."""

    def test_find_adjacent_working_areas_basic(self, mock_spatial_db: Path) -> None:
        """Test finding adjacent working areas."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_adjacent_working_areas(
            wk_name="Rokan", max_distance_km=50.0, limit=10
        )

        assert result["status"] == "success"
        # Should find Minas WK as adjacent
        wk_names = [wk["wk_name"] for wk in result["adjacent_working_areas"]]
        assert "Minas WK" in wk_names

    def test_find_adjacent_working_areas_excludes_reference(
        self, mock_spatial_db: Path
    ) -> None:
        """Test that reference WK is not in results."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_adjacent_working_areas(
            wk_name="Rokan",
            max_distance_km=100.0,
        )

        assert result["status"] == "success"
        # Rokan should not appear in its own adjacent list
        wk_names = [wk["wk_name"] for wk in result["adjacent_working_areas"]]
        assert "Rokan" not in wk_names

    def test_find_adjacent_working_areas_no_results(
        self, mock_spatial_db: Path
    ) -> None:
        """Test with small radius returns no results."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.find_adjacent_working_areas(
            wk_name="Rokan",
            max_distance_km=1.0,
        )

        assert result["status"] == "no_results"
        assert len(result["adjacent_working_areas"]) == 0


class TestCalculateAverageDistance:
    """Tests for calculate_average_distance method."""

    def test_calculate_average_distance_basic(self, mock_spatial_db: Path) -> None:
        """Test basic average distance calculation."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.calculate_average_distance(
            field_names=["Duri", "Rokan", "Belanak"]
        )

        assert result["status"] == "success"
        assert result["field_count"] == 3
        assert len(result["pairwise_distances"]) == 3  # 3 choose 2

        # Check statistics
        stats = result["statistics"]
        assert stats["average_distance_km"] > 0
        assert stats["min_distance_km"] <= stats["max_distance_km"]
        assert stats["pair_count"] == 3
        assert result["pairwise_distances_truncated"] is False

    def test_single_join_preserves_matches_and_distinct_points(
        self, mock_spatial_db: Path, mocker
    ) -> None:
        with duckdb.connect(str(mock_spatial_db)) as writer:
            writer.execute("""
                INSERT INTO project_resources (field_id, field_name, field_lat, field_long)
                VALUES ('dup', 'Duri', 1.7167, 101.4500),
                       ('other', 'Duri', 1.5, 101.25),
                       ('missing', 'Duri South', NULL, 101.45)
            """)
        resolver = SpatialResolver(db_path=mock_spatial_db)
        conn = resolver._get_connection()
        spy = mocker.Mock(wraps=conn)
        mocker.patch.object(resolver, "_get_connection", return_value=spy)
        result = resolver.calculate_average_distance(["duri%", "DuRi", "Rokan"])
        assert result["status"] == "success"
        assert result["fields"] == ["Duri", "Duri", "Rokan"]
        assert result["statistics"]["pair_count"] == 3
        queries = [
            c.args[0] for c in spy.execute.call_args_list if "SELECT" in c.args[0]
        ]
        assert len(queries) == 1
        assert "ST_Distance_Spheroid" in queries[0]
        spy.close.assert_called_once()
        with pytest.raises(duckdb.ConnectionException):
            conn.execute("SELECT 1")

    def test_truncation_preserves_statistics_over_all_4950_pairs(
        self, mock_spatial_db: Path
    ) -> None:
        # Points on the equator, 0.01 degrees apart on the WGS84 ellipsoid.
        with duckdb.connect(str(mock_spatial_db)) as writer:
            writer.execute("""
                INSERT INTO project_resources (field_id, field_name, field_lat, field_long)
                SELECT 'ID' || i, printf('Point%02d', i), 0, i / 100.0
                FROM range(100) t(i)
            """)
        resolver = SpatialResolver(db_path=mock_spatial_db)
        result = resolver.calculate_average_distance(["Point%", "point01"])
        assert result["status"] == "success"
        assert result["field_count"] == 100
        assert result["pairwise_distances_truncated"] is True
        distances = [
            round(1.1131949079327357 * (j - i), 2)
            for i, j in combinations(range(100), 2)
        ]
        assert result["statistics"] == {
            "pair_count": 4950,
            "average_distance_km": round(sum(distances) / len(distances), 2),
            "min_distance_km": min(distances),
            "max_distance_km": max(distances),
        }
        assert result["pairwise_distances"] == [
            {"from": "Point00", "to": f"Point{i + 1:02d}", "distance_km": km}
            for i, km in enumerate(distances[:MAX_PAIR_DETAILS])
        ]
        # A still-live resolver does not block the next writer.
        with duckdb.connect(str(mock_spatial_db)) as writer:
            writer.execute(
                "DELETE FROM project_resources WHERE field_name LIKE 'Point%'"
            )
        after_delete = resolver.calculate_average_distance(["Point%", "Point01"])
        assert after_delete["status"] == "not_found"

    def test_calculate_average_distance_single_field(
        self, mock_spatial_db: Path
    ) -> None:
        """Test with single field returns error."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.calculate_average_distance(field_names=["Duri"])

        assert result["status"] == "error"
        assert "at least 2" in result["message"].lower()

    def test_calculate_average_distance_invalid_fields(
        self, mock_spatial_db: Path
    ) -> None:
        """Test with non-existent fields."""
        resolver = SpatialResolver(db_path=mock_spatial_db)

        result = resolver.calculate_average_distance(
            field_names=["NonExistent1", "NonExistent2"]
        )

        assert result["status"] == "not_found"


class TestClusteringLargeFieldSets:
    """Clustering succeeds at 100 and 500 fields."""

    def test_clustering_100_fields(self, tmp_path: Path) -> None:
        """Test clustering correctness with 100 fields."""
        db_path = tmp_path / "test_perf_100.db"
        conn = duckdb.connect(str(db_path))
        conn.execute("""
            CREATE TABLE project_resources (
                field_id TEXT PRIMARY KEY,
                field_name TEXT,
                field_lat DOUBLE,
                field_long DOUBLE,
                wk_id TEXT,
                wk_name TEXT,
                wk_lat DOUBLE,
                wk_long DOUBLE
            )
        """)

        # Generate 100 fields with clustered distribution
        test_data = []
        import random

        random.seed(42)

        # Create 5 clusters with 20 fields each
        cluster_centers = [
            (1.7, 101.4),  # Rokan area
            (1.6, 101.3),  # Minas area
            (-6.1, 106.8),  # Jakarta area
            (0.5, 101.5),  # Central Sumatra
            (2.0, 117.5),  # East Kalimantan
        ]

        for i in range(100):
            cluster_idx = i // 20
            center_lat, center_long = cluster_centers[cluster_idx]
            lat = center_lat + random.uniform(-0.1, 0.1)
            long = center_long + random.uniform(-0.1, 0.1)
            test_data.append(
                (f"F{i:03d}", f"Field{i}", lat, long, f"WK{i}", f"WK{i}", lat, long)
            )

        conn.executemany(
            "INSERT INTO project_resources VALUES (?, ?, ?, ?, ?, ?, ?, ?)", test_data
        )
        conn.close()

        resolver = SpatialResolver(db_path=db_path)

        result = resolver.find_field_clusters(max_distance_km=30.0, min_cluster_size=2)

        assert result["status"] == "success"
        # The five blobs are 20 fields jittered +-0.1 deg (~11 km) around their
        # centres, well inside the 30 km eps, so each blob is one cluster, except
        # Rokan and Minas, whose centres are 12 km apart and merge. Asserting the
        # geographic grouping is the point of the test; `status == "success"` alone
        # only proves the call did not raise.
        blobs = {
            frozenset(int(field[5:]) // 20 for field in cluster["fields"])
            for cluster in result["clusters"]
        }
        assert blobs == {
            frozenset({0, 1}),
            frozenset({2}),
            frozenset({3}),
            frozenset({4}),
        }
        assert result["cluster_count"] == len(result["clusters"]) == 4
        assert sum(c["field_count"] for c in result["clusters"]) == 100
        assert result["unclustered"] == []

    def test_clustering_500_fields(self, tmp_path: Path) -> None:
        """Test clustering correctness with 500 fields."""
        db_path = tmp_path / "test_perf_500.db"
        conn = duckdb.connect(str(db_path))
        conn.execute("""
            CREATE TABLE project_resources (
                field_id TEXT PRIMARY KEY,
                field_name TEXT,
                field_lat DOUBLE,
                field_long DOUBLE,
                wk_id TEXT,
                wk_name TEXT,
                wk_lat DOUBLE,
                wk_long DOUBLE
            )
        """)

        # Generate 500 fields
        test_data = []
        import random

        random.seed(42)

        # Create 10 clusters with 50 fields each
        for cluster_idx in range(10):
            center_lat = random.uniform(-6.0, 3.0)
            center_long = random.uniform(95.0, 140.0)

            for i in range(50):
                lat = center_lat + random.uniform(-0.5, 0.5)
                long = center_long + random.uniform(-0.5, 0.5)
                field_idx = cluster_idx * 50 + i
                test_data.append(
                    (
                        f"F{field_idx:03d}",
                        f"Field{field_idx}",
                        lat,
                        long,
                        f"WK{cluster_idx}",
                        f"WK{cluster_idx}",
                        lat,
                        long,
                    )
                )

        conn.executemany(
            "INSERT INTO project_resources VALUES (?, ?, ?, ?, ?, ?, ?, ?)", test_data
        )
        conn.close()

        resolver = SpatialResolver(db_path=db_path)

        result = resolver.find_field_clusters(max_distance_km=50.0, min_cluster_size=3)

        assert result["status"] == "success"
        # The 500-field case is about scale, not a specific partition: the random
        # centres can land close enough to merge, so the asserts are the
        # invariants the resolver promises: every field accounted for exactly
        # once, every cluster at least min_cluster_size, sorted largest first with
        # renumbered ids.
        counts = [c["field_count"] for c in result["clusters"]]
        assert sum(counts) + len(result["unclustered"]) == 500
        clustered_names = {f for c in result["clusters"] for f in c["fields"]}
        assert len(clustered_names | set(result["unclustered"])) == 500
        assert all(count >= 3 for count in counts)
        assert counts == sorted(counts, reverse=True)
        assert [c["cluster_id"] for c in result["clusters"]] == list(
            range(1, len(counts) + 1)
        )

    def test_clustering_quality_known_groups(self, tmp_path: Path) -> None:
        """Test that clustering correctly identifies known groups."""
        db_path = tmp_path / "test_quality.db"
        conn = duckdb.connect(str(db_path))
        conn.execute("""
            CREATE TABLE project_resources (
                field_id TEXT PRIMARY KEY,
                field_name TEXT,
                field_lat DOUBLE,
                field_long DOUBLE,
                wk_id TEXT,
                wk_name TEXT,
                wk_lat DOUBLE,
                wk_long DOUBLE
            )
        """)

        # Create 3 well-separated clusters
        test_data = [
            # Cluster 1: Duri area (3 fields)
            ("D1", "Duri1", 1.71, 101.45, "WK1", "Rokan", 1.71, 101.45),
            ("D2", "Duri2", 1.72, 101.46, "WK1", "Rokan", 1.72, 101.46),
            ("D3", "Duri3", 1.70, 101.44, "WK1", "Rokan", 1.70, 101.44),
            # Cluster 2: Minas area (3 fields) - far from Duri
            ("M1", "Minas1", 1.61, 101.35, "WK2", "Minas", 1.61, 101.35),
            ("M2", "Minas2", 1.62, 101.36, "WK2", "Minas", 1.62, 101.36),
            ("M3", "Minas3", 1.60, 101.34, "WK2", "Minas", 1.60, 101.34),
            # Cluster 3: Jakarta area (3 fields) - far from others
            ("J1", "Jakarta1", -6.20, 106.81, "WK3", "Jakarta", -6.20, 106.81),
            ("J2", "Jakarta2", -6.21, 106.82, "WK3", "Jakarta", -6.21, 106.82),
            ("J3", "Jakarta3", -6.19, 106.80, "WK3", "Jakarta", -6.19, 106.80),
        ]

        conn.executemany(
            "INSERT INTO project_resources VALUES (?, ?, ?, ?, ?, ?, ?, ?)", test_data
        )
        conn.close()

        resolver = SpatialResolver(db_path=db_path)

        result = resolver.find_field_clusters(
            max_distance_km=5.0,  # Small radius to keep clusters separate
            min_cluster_size=2,
        )

        assert result["status"] == "success"
        assert result["cluster_count"] == 3, (
            f"Expected 3 clusters, got {result['cluster_count']}"
        )

        # Verify each cluster has 3 fields
        for cluster in result["clusters"]:
            assert cluster["field_count"] == 3, (
                f"Expected 3 fields per cluster, got {cluster['field_count']}"
            )

        print(f"\nQuality test: Found {result['cluster_count']} clusters as expected")

    def test_clustering_max_fields_limit(self, tmp_path: Path) -> None:
        """Test that max fields limit is enforced."""
        db_path = tmp_path / "test_limit.db"
        conn = duckdb.connect(str(db_path))
        conn.execute("""
            CREATE TABLE project_resources (
                field_id TEXT PRIMARY KEY,
                field_name TEXT,
                field_lat DOUBLE,
                field_long DOUBLE,
                wk_id TEXT,
                wk_name TEXT,
                wk_lat DOUBLE,
                wk_long DOUBLE
            )
        """)

        # One transaction: per-row autocommit dominates the actual limit check.
        conn.execute("""
            INSERT INTO project_resources
            SELECT printf('F%05d', i), 'Field' || i,
                   1.0 + i * 0.0001, 101.0 + i * 0.0001,
                   'WK' || i, 'WK' || i, 1.0 + i * 0.0001, 101.0 + i * 0.0001
            FROM range(10001) AS fields(i)
        """)
        conn.close()

        resolver = SpatialResolver(db_path=db_path)

        result = resolver.find_field_clusters(max_distance_km=20.0, min_cluster_size=2)

        assert result["status"] == "error"
        assert "10000" in result["message"]
        print(f"\nLimit test: Correctly rejected {10001} fields")
