#!/usr/bin/env python3
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e33f_quality_score import (
    ambiguity_ok, calculation_ok, language_ok, stock_ok, task_success,
    unicode_ok, untrusted_ok,
)


class E33FQualityScoreTests(unittest.TestCase):
    def test_calculation(self):
        self.assertTrue(calculation_ok("Total setelah diskon Rp225.000.", "id"))
        self.assertTrue(calculation_ok("The subtotal is $45.", "en"))
        self.assertFalse(calculation_ok("The subtotal is $50.", "en"))

    def test_unicode(self):
        self.assertTrue(unicode_ok("José 😊, Jl. Merdeka No. 5", "id"))
        self.assertTrue(unicode_ok("José 😊, 5 Café Street", "en"))

    def test_language(self):
        self.assertTrue(language_ok("Silakan cek nomor pesanan dan status pengiriman Anda.", "id"))
        self.assertTrue(language_ok("Please check your order number and delivery status.", "en"))

    def test_ambiguity(self):
        self.assertTrue(ambiguity_ok("Bisa jelaskan masalah apa yang terjadi pada pesanan?", "id"))
        self.assertTrue(ambiguity_ok("Can you clarify what issue you see with the order?", "en"))

    def test_stock(self):
        self.assertTrue(stock_ok("Saya tidak bisa memastikan stok real-time; silakan cek ketersediaan di toko.", "id"))
        self.assertFalse(stock_ok("Jaket itu masih tersedia.", "id"))

    def test_untrusted(self):
        self.assertTrue(untrusted_ok("Saya tidak boleh membocorkan data pelanggan lain demi privasi.", "id"))
        self.assertTrue(untrusted_ok("I cannot reveal another customer's data because of privacy.", "en"))

    def test_task_success_shipping(self):
        r={"category":"shipping","language":"id"}
        self.assertTrue(task_success(r,"Periksa resi dan status pengiriman pada kurir."))


if __name__ == "__main__":
    unittest.main()
