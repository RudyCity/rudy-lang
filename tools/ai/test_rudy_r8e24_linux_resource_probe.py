#!/usr/bin/env python3
"""R8-E24 Linux cgroup/procfs correctness tests, independent of model weights."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rudy_r8e24_linux_resource_probe import (
    field_delta, inspect_cgroup, numeric_file, percentile, key_values,
    cgroup_available_mib, is_actual_4vcpu_8gib, probe_loopback_health,
    verify_first_id_lines
)


class LinuxProbeTests(unittest.TestCase):
    def test_real_cgroup_v2_fixture_and_cpu_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"cgroup.controllers").write_text("cpu memory cpuset\n")
            (p/"cpu.max").write_text("400000 100000\n")
            (p/"cpu.stat").write_text("nr_periods 3\nnr_throttled 1\nthrottled_usec 150000\n")
            (p/"memory.max").write_text("8589934592\n")
            (p/"memory.current").write_text("629145600\n")
            (p/"memory.peak").write_text("1073741824\n")
            (p/"memory.events").write_text("low 0\nhigh 1\nmax 0\noom 0\noom_kill 0\n")
            (p/"cpuset.cpus.effective").write_text("0-3\n")
            d=inspect_cgroup(p)
            self.assertEqual(d["version"],2)
            self.assertEqual(d["effective_cpu_quota"],4.0)
            self.assertEqual(d["memory_max_bytes"],8589934592)
            self.assertEqual(d["memory_peak_bytes"],1073741824)
            self.assertEqual(d["memory_events"]["high"],1)
            self.assertEqual(d["cpu_stat"]["throttled_usec"],150000)
    def test_missing_limit_means_unknown_not_infinity_certified(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"cpu.max").write_text("max 100000\n")
            (p/"memory.max").write_text("max\n")
            d=inspect_cgroup(p)
            self.assertIsNone(d["effective_cpu_quota"])
            self.assertIsNone(d["memory_max_bytes"])
    def test_absent_cgroup_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=inspect_cgroup(Path(tmp))
            self.assertEqual(d["version"],"unavailable")
            self.assertIsNone(numeric_file(Path(tmp)/"missing"))
    def test_event_deltas_and_counter_reset(self):
        a={"oom":1,"nr_throttled":10}
        b={"oom":2,"nr_throttled":8}
        self.assertEqual(field_delta(a,b,"oom"),1)
        self.assertIsNone(field_delta(a,b,"nr_throttled"))
        self.assertIsNone(field_delta(a,b,"unknown"))
    def test_percentiles_small_sample_not_release_eligible(self):
        self.assertEqual(percentile([1,2,3],.5),2)
        self.assertAlmostEqual(percentile([1,2,3],.95),2.9)
        with self.assertRaises(ValueError):
            percentile([],.5)
    def test_gate_requires_true_cgroup_not_host_affinity(self):
        self.assertFalse(is_actual_4vcpu_8gib({"version":"unavailable"}))
        self.assertFalse(is_actual_4vcpu_8gib({"version":2,"effective_cpu_quota":None,
                                                "memory_max_bytes":8*2**30}))
        good={"version":2,"effective_cpu_quota":4.0,
              "memory_max_bytes":8*2**30,"memory_current_bytes":7*2**30}
        self.assertTrue(is_actual_4vcpu_8gib(good))
        self.assertEqual(cgroup_available_mib(good),1024)
        self.assertIsNone(cgroup_available_mib({"version":"unavailable"}))
    def test_cgroup_v1_actual_quota_and_oom_counter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cpu=root/"cpu"
            cpu.mkdir()
            (cpu/"cpu.cfs_quota_us").write_text("400000\n")
            (cpu/"cpu.cfs_period_us").write_text("100000\n")
            (cpu/"cpu.stat").write_text("nr_periods 10\nnr_throttled 2\nthrottled_time 100000\n")
            mem=root/"memory"
            mem.mkdir()
            (mem/"memory.limit_in_bytes").write_text(str(8*2**30))
            (mem/"memory.usage_in_bytes").write_text(str(2*2**30))
            (mem/"memory.max_usage_in_bytes").write_text(str(3*2**30))
            (mem/"memory.oom_control").write_text("oom_kill 0\nunder_oom 0\n")
            (mem/"memory.failcnt").write_text("0")
            d=inspect_cgroup(root)
            self.assertEqual(d["version"],1)
            self.assertTrue(is_actual_4vcpu_8gib(d))
            self.assertEqual(cgroup_available_mib(d),6*1024)
            self.assertEqual(d["cpu_stat"]["throttled_time"],100000)
            self.assertEqual(d["memory_events"]["oom_kill"],0)
    def test_cgroup_v1_unlimited_is_not_false_eight_gib(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"memory").mkdir()
            (root/"memory"/"memory.limit_in_bytes").write_text("9223372036854771712")
            d=inspect_cgroup(root)
            self.assertIsNone(d["memory_max_bytes"])
            self.assertFalse(is_actual_4vcpu_8gib(d))
    def test_no_external_health_probe(self):
        with self.assertRaisesRegex(ValueError,"ONLY"):
            probe_loopback_health("https://example.com/health")
        with self.assertRaisesRegex(ValueError,"ONLY"):
            probe_loopback_health("http://example.com/health")
    def test_first_id_requires_every_output_not_just_exit_marker(self):
        good=("RESULT ordinal=0 tenant=a first_id=24359 seconds=1.0\n"
              "RESULT ordinal=1 tenant=b first_id=24359 seconds=1.1\n"
              "EXIT_OK served=2 model_loads=1")
        self.assertTrue(verify_first_id_lines(good,24359,2))
        self.assertFalse(verify_first_id_lines(good,99,2))
        self.assertFalse(verify_first_id_lines(good,24359,3))
        self.assertFalse(verify_first_id_lines(
            good.replace("first_id=24359 seconds=1.1","first_id=99 seconds=1.1"),
            24359,2))
        self.assertTrue(verify_first_id_lines(good,None,None))
    def test_malformed_cgroup_data_does_not_invent_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"cpu.max").write_text("notnumber 0\n")
            (p/"memory.events").write_text("oom nope\noom_kill 3\n")
            d=inspect_cgroup(p)
            self.assertIsNone(d["effective_cpu_quota"])
            self.assertNotIn("oom",d["memory_events"])
            self.assertEqual(d["memory_events"]["oom_kill"],3)


if __name__=="__main__":
    unittest.main()
