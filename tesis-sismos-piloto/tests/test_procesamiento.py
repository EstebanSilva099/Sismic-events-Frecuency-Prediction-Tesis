"""Pruebas exclusivamente SINTÉTICAS; estos datos no entran en el piloto."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from obspy import Trace, UTCDateTime
from obspy.core.event import Event, Origin, Magnitude, ResourceIdentifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sismos.procesamiento import Segment, extract_window, future_labels, interval_covered, ns, normalize_catalog

START = UTCDateTime("2020-01-01T23:59:30Z")


def segment(start, values, channel="BHZ", fs=1):
    trace = Trace(np.array(values, dtype=np.int32), header={"network": "XX", "station": "TEST",
                  "location": "", "channel": channel, "sampling_rate": fs, "starttime": start})
    return Segment(trace, "SINTETICO_prueba.ms")


def coverage(start, end):
    return {"start_utc": str(start), "end_exclusive_utc": str(end), "complete": True}


class WindowTests(unittest.TestCase):
    def extract(self, pieces, start=START, duration=60, fs=1):
        return extract_window(pieces, ["XX.TEST..BHZ"], start, duration, fs)

    def test_exclusive_end_and_future_invariance(self):
        a, status, _ = self.extract([segment(START, range(61))])
        b, _, _ = self.extract([segment(START, list(range(60)) + [999999])])
        self.assertEqual(status, "completa_alineada")
        self.assertEqual(a.shape, (1, 60))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[0, -1], 59)

    def test_missing_sample_discarded(self):
        data, reason, _ = self.extract([segment(START, range(30)), segment(START + 31, range(29))])
        self.assertIsNone(data)
        self.assertIn("interrupcion", reason)

    def test_overlap_discarded(self):
        data, reason, _ = self.extract([segment(START, range(31)), segment(START + 30, range(30))])
        self.assertIsNone(data)
        self.assertEqual(reason, "solapamiento")

    def test_midnight_contiguous_files(self):
        data, _, _ = self.extract([segment(START, range(30)), segment(START + 30, range(30, 60))])
        np.testing.assert_array_equal(data[0], np.arange(60))

    def test_missing_second_day(self):
        data, reason, _ = self.extract([segment(START, range(30))])
        self.assertIsNone(data)
        self.assertIn("interrupcion", reason)

    def test_unaligned_component(self):
        pieces = [segment(START, range(60)), segment(START + .25, range(60), channel="BHN")]
        data, reason, _ = extract_window(pieces, ["XX.TEST..BHZ", "XX.TEST..BHN"], START, 60, 1)
        self.assertIsNone(data)
        self.assertEqual(reason, "componentes_desalineadas")

    def test_non_integer_sample_count(self):
        data, reason, _ = self.extract([segment(START, range(60))], duration=.5)
        self.assertIsNone(data)
        self.assertEqual(reason, "duracion_por_fs_no_entero")

    def test_realistic_rate(self):
        data, _, _ = self.extract([segment(START, range(2401), fs=40)], fs=40)
        self.assertEqual(data.shape, (1, 2400))
        self.assertEqual(data[0, -1], 2399)

    def test_aligned_subsample_offset_from_utc_boundary(self):
        pieces = [segment(START + .0195, range(2401), fs=40),
                  segment(START + .0195, range(2401), channel="BHN", fs=40)]
        data, reason, _ = extract_window(pieces, ["XX.TEST..BHZ", "XX.TEST..BHN"], START, 60, 40)
        self.assertEqual(reason, "completa_alineada")
        self.assertEqual(data.shape, (2, 2400))
        self.assertEqual(data[0, -1], 2399)

    def test_missing_channel(self):
        data, reason, _ = extract_window([segment(START, range(60))], ["XX.TEST..BHN"], START, 60, 1)
        self.assertIsNone(data)
        self.assertIn("interrupcion", reason)

    def test_masked_sample(self):
        item = segment(START, range(60))
        item.trace.data = np.ma.array(item.trace.data, mask=[True] + [False] * 59)
        data, reason, _ = self.extract([item])
        self.assertIsNone(data)
        self.assertEqual(reason, "muestras_enmascaradas")


class LabelTests(unittest.TestCase):
    def test_temporal_boundaries(self):
        t = START + 60
        # Orígenes justo antes de t, en t y exactamente en cada límite derecho.
        times = [ns(t) - 1, ns(t), ns(t + 3600) - 1, ns(t + 3600), ns(t + 21600), ns(t + 86400)]
        labels = future_labels(times, t, [1, 6, 24], [coverage(t, t + 86400)])
        self.assertEqual([labels[f"n_{h}h"] for h in [1, 6, 24]], [2, 3, 4])

    def test_incomplete_future_is_not_zero(self):
        labels = future_labels([], START, [1, 6, 24], [coverage(START, START + 3600)])
        self.assertEqual(labels["n_1h"], 0)
        self.assertIsNone(labels["n_6h"])
        self.assertFalse(labels["valid_24h"])

    def test_gap_in_catalog_queries(self):
        queries = [coverage(START, START + 100), coverage(START + 101, START + 86400)]
        self.assertFalse(interval_covered(ns(START), ns(START + 3600), queries))

    def test_adjacent_catalog_days(self):
        queries = [coverage(START, START + 30), coverage(START + 30, START + 86400)]
        self.assertTrue(interval_covered(ns(START), ns(START + 86400), queries))

    def test_failed_query_not_coverage(self):
        query = coverage(START, START + 86400)
        query["complete"] = False
        self.assertFalse(future_labels([], START, [1], [query])["valid_1h"])


class CatalogTests(unittest.TestCase):
    def test_event_deduplication_and_filters(self):
        def event(number, magnitude=1.5, kind="earthquake", latitude=35):
            return Event(resource_id=ResourceIdentifier(f"smi:local/sintetico/{number}"), event_type=kind,
                         origins=[Origin(time=START, latitude=latitude, longitude=-117)],
                         magnitudes=[Magnitude(mag=magnitude, magnitude_type="ML")])
        query = {**coverage(START, START + 86400), "file": "tests/SINTETICO.xml", "status": 200}
        config = {"event_type": "earthquake", "minimum_magnitude": 1.0,
                  "region": {"min_latitude": 32, "max_latitude": 37, "min_longitude": -121, "max_longitude": -114}}
        fake = [event(1), event(1), event(2, magnitude=.9), event(3, kind="quarry blast"), event(4, latitude=0)]
        with patch("sismos.procesamiento.read_events", return_value=fake):
            _, filtered, audit = normalize_catalog([query], config)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(len(audit["duplicate_ids_removed"]), 1)
        self.assertEqual(sum(audit["exclusions"].values()), 3)


if __name__ == "__main__":
    unittest.main()
