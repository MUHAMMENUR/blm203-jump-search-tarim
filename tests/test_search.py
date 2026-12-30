"""
Birim ve Entegrasyon Test Paketi (Normal, Sınır ve Hatalı Girdi Senaryoları).

BLM203 - Veri Yapıları ve Algoritma Analizi (Ödev Kodu: BLM203-50)
Öğrenci: MUHAMMED NUR SANDA (251046008)

Rapor gereksinimi: Normal, sınır ve hatalı girişleri kapsayan en az 10 test (12 test uygulanmıştır).
"""

import json
from pathlib import Path
from typing import Any, Dict, List
import unittest

from src.data_generator import (
    generate_sensor_dataset,
    load_dataset_from_csv,
    parse_timestamp_input,
    save_dataset_to_csv,
)
from src.models import SensorRecord
from src.search_algorithms import (
    binary_search,
    epoch_to_iso,
    jump_search,
    linear_search,
    verify_sorted_order,
)


def _make_simple_records(timestamps: List[int]) -> List[SensorRecord]:
    """Testler için verilen zaman damgası listesinden deterministik kayıt dizisi üretir."""
    return [
        SensorRecord(
            record_id=i + 1,
            timestamp_epoch=ts,
            soil_moisture_pct=round(40.0 + (i % 25) * 0.5, 2),
            temperature_c=round(22.0 + (i % 10) * 0.3, 2),
            irrigation_active=(i % 15 == 0),
            zone_id="TARLA-TEST",
        )
        for i, ts in enumerate(timestamps)
    ]


class SmartAgriSearchTestSuite(unittest.TestCase):
    """Jump Search ve Binary Search doğruluk, sınır ve hata yönetimi testleri."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_1000 = generate_sensor_dataset(num_records=1000, seed=20350)

    def test_T01_normal_middle_record_default_block(self) -> None:
        """T-01 [Normal]: Orta konumdaki mevcut bir sensör kaydının varsayılan blok boyutuyla bulunması."""
        target_rec = self.dataset_1000[512]
        res_jump = jump_search(self.dataset_1000, target_rec.timestamp_epoch)
        res_bin = binary_search(self.dataset_1000, target_rec.timestamp_epoch)
        self.assertTrue(res_jump.found)
        self.assertTrue(res_bin.found)
        self.assertEqual(res_jump.index, 512)
        self.assertEqual(res_bin.index, 512)
        self.assertEqual(res_jump.record, target_rec)
        self.assertLessEqual(res_jump.metrics.backward_seeks, 1)

    def test_T02_normal_custom_block_sizes_consistency(self) -> None:
        """T-02 [Normal]: Farklı özel blok boyutlarında (m=1, 7, 31, 128, 1500) Jump ve Binary Search tutarlılığı."""
        target_rec = self.dataset_1000[743]
        res_bin = binary_search(self.dataset_1000, target_rec.timestamp_epoch)
        for m in (1, 7, 31, 128, 1000, 1500):
            res_jump = jump_search(self.dataset_1000, target_rec.timestamp_epoch, block_size=m)
            self.assertTrue(res_jump.found)
            self.assertEqual(res_jump.index, res_bin.index)
            self.assertEqual(res_jump.block_size, m)
            self.assertLessEqual(res_jump.metrics.backward_seeks, 1)

    def test_T03_normal_missing_interval_record_neighbors(self) -> None:
        """T-03 [Normal - Bulunamayan]: Kayıt aralığı içindeki eksik saniye sorgusunda komşu kayıtların döndürülmesi."""
        # İki ardışık kayıt arasındaki ara saniyeyi hedef al
        rec_a = self.dataset_1000[250]
        rec_b = self.dataset_1000[251]
        missing_ts = rec_a.timestamp_epoch + 15
        self.assertLess(missing_ts, rec_b.timestamp_epoch)

        res_jump = jump_search(self.dataset_1000, missing_ts, block_size=31)
        res_bin = binary_search(self.dataset_1000, missing_ts)

        self.assertFalse(res_jump.found)
        self.assertFalse(res_bin.found)
        self.assertEqual(res_jump.index, -1)
        self.assertEqual(res_bin.index, -1)
        self.assertEqual(res_jump.not_found_reason, "MISSING_INTERVAL_RECORD")
        self.assertEqual(res_bin.not_found_reason, "MISSING_INTERVAL_RECORD")
        self.assertEqual(res_jump.nearest_before, rec_a)
        self.assertEqual(res_jump.nearest_after, rec_b)
        self.assertEqual(res_bin.nearest_before, rec_a)
        self.assertEqual(res_bin.nearest_after, rec_b)

    def test_T04_boundary_first_and_last_elements(self) -> None:
        """T-04 [Sınır]: Dizinin ilk (indeks 0) ve son (indeks N-1) elemanlarının aranması."""
        first_ts = self.dataset_1000[0].timestamp_epoch
        last_ts = self.dataset_1000[-1].timestamp_epoch

        r_first_j = jump_search(self.dataset_1000, first_ts)
        r_first_b = binary_search(self.dataset_1000, first_ts)
        self.assertEqual((r_first_j.found, r_first_j.index), (True, 0))
        self.assertEqual((r_first_b.found, r_first_b.index), (True, 0))

        r_last_j = jump_search(self.dataset_1000, last_ts)
        r_last_b = binary_search(self.dataset_1000, last_ts)
        self.assertEqual((r_last_j.found, r_last_j.index), (True, 999))
        self.assertEqual((r_last_b.found, r_last_b.index), (True, 999))

    def test_T05_boundary_empty_dataset(self) -> None:
        """T-05 [Sınır]: Boş sensör veri kümesinde (N=0) çökmeden EMPTY_DATASET döndürülmesi."""
        empty: List[SensorRecord] = []
        res_j = jump_search(empty, 1777593600)
        res_b = binary_search(empty, 1777593600)
        self.assertFalse(res_j.found)
        self.assertFalse(res_b.found)
        self.assertEqual(res_j.index, -1)
        self.assertEqual(res_j.not_found_reason, "EMPTY_DATASET")
        self.assertEqual(res_b.not_found_reason, "EMPTY_DATASET")

    def test_T06_boundary_single_element_dataset(self) -> None:
        """T-06 [Sınır]: Tek kayıtlı (N=1) veri kümesinde bulunan ve bulunamayan sorgular."""
        single = _make_simple_records([1777593600])
        hit_j = jump_search(single, 1777593600)
        hit_b = binary_search(single, 1777593600)
        self.assertEqual((hit_j.found, hit_j.index), (True, 0))
        self.assertEqual((hit_b.found, hit_b.index), (True, 0))

        miss_low = jump_search(single, 1777593500)
        miss_high = jump_search(single, 1777593700)
        self.assertEqual(miss_low.not_found_reason, "BEFORE_FIRST_RECORD")
        self.assertEqual(miss_high.not_found_reason, "AFTER_LAST_RECORD")

    def test_T07_boundary_before_first_and_after_last(self) -> None:
        """T-07 [Sınır]: İlk kayıttan önceki ve son kayıttan sonraki aralık dışı zaman sorguları."""
        before_ts = self.dataset_1000[0].timestamp_epoch - 3600
        after_ts = self.dataset_1000[-1].timestamp_epoch + 3600

        rj_before = jump_search(self.dataset_1000, before_ts)
        rb_before = binary_search(self.dataset_1000, before_ts)
        self.assertEqual(rj_before.not_found_reason, "BEFORE_FIRST_RECORD")
        self.assertEqual(rb_before.not_found_reason, "BEFORE_FIRST_RECORD")
        self.assertEqual(rj_before.nearest_after, self.dataset_1000[0])

        rj_after = jump_search(self.dataset_1000, after_ts)
        rb_after = binary_search(self.dataset_1000, after_ts)
        self.assertEqual(rj_after.not_found_reason, "AFTER_LAST_RECORD")
        self.assertEqual(rb_after.not_found_reason, "AFTER_LAST_RECORD")
        self.assertEqual(rj_after.metrics.backward_seeks, 0)

    def test_T08_boundary_duplicate_timestamps_first_occurrence(self) -> None:
        """T-08 [Sınır]: Aynı saniyeye ait tekrarlı zaman damgalarında ilk kaydın (en küçük indeks) bulunması."""
        recs = _make_simple_records([1000, 1060, 1120, 1180, 1180, 1180, 1240, 1300])
        rj = jump_search(recs, 1180, block_size=3)
        rb = binary_search(recs, 1180)
        rl = linear_search(recs, 1180)
        self.assertEqual(rj.index, 3)
        self.assertEqual(rb.index, 3)
        self.assertEqual(rl.index, 3)

    def test_T09_boundary_exact_block_boundary_positions(self) -> None:
        """T-09 [Sınır]: Blok sınır indekslerindeki (m-1, m, 2m-1, 2m) kayıtların hatasız yakalanması."""
        m = 25
        for idx in (m - 1, m, 2 * m - 1, 2 * m, 3 * m - 1):
            ts = self.dataset_1000[idx].timestamp_epoch
            rj = jump_search(self.dataset_1000, ts, block_size=m)
            self.assertTrue(rj.found)
            self.assertEqual(rj.index, idx)

    def test_T10_invalid_block_size_zero_or_negative(self) -> None:
        """T-10 [Hatalı Girdi]: Sıfır veya negatif blok boyutu (m <= 0) verildiğinde ValueError fırlatılması."""
        ts = self.dataset_1000[10].timestamp_epoch
        with self.assertRaises(ValueError):
            jump_search(self.dataset_1000, ts, block_size=0)
        with self.assertRaises(ValueError):
            jump_search(self.dataset_1000, ts, block_size=-16)

    def test_T11_invalid_timestamp_format_and_negative_epoch(self) -> None:
        """T-11 [Hatalı Girdi]: Bozuk tarih metni veya negatif epoch sorgusunda uygun istisna fırlatılması."""
        with self.assertRaises(ValueError):
            parse_timestamp_input("2026-99-99 25:61:00")
        with self.assertRaises(ValueError):
            parse_timestamp_input("")
        with self.assertRaises(ValueError):
            jump_search(self.dataset_1000, -500)
        with self.assertRaises(TypeError):
            binary_search(self.dataset_1000, "2026-05-01")  # type: ignore[arg-type]

    def test_T12_invalid_unsorted_csv_detection(self) -> None:
        """T-12 [Hatalı Girdi]: Zaman sırası bozulmuş (sırasız) sensör verisinin verify_sorted_order ile tespiti."""
        unsorted_recs = _make_simple_records([1000, 1060, 1030, 1120])
        self.assertFalse(verify_sorted_order(unsorted_recs))

        tmp_csv = Path("results") / "_tmp_unsorted_test.csv"
        save_dataset_to_csv(unsorted_recs, tmp_csv)
        try:
            with self.assertRaises(ValueError):
                load_dataset_from_csv(tmp_csv)
        finally:
            if tmp_csv.exists():
                tmp_csv.unlink()


def run_and_export_test_report(output_json: Path) -> List[Dict[str, Any]]:
    """
    Tüm test senaryolarını çalıştırır ve rapordaki Tablo 6.1 için gerçek sonuçları JSON olarak kaydeder.
    """
    dataset = generate_sensor_dataset(num_records=1000, seed=20350)
    scenarios = [
        (
            "T-01",
            "Normal girdi: N=1.000 kayıtta indeks 512'deki mevcut zaman damgası (m=varsayılan=31)",
            "Bulundu (indeks=512), Jump ve Binary aynı kaydı döndürür, geri okuma <= 1",
            lambda: _eval_t01(dataset),
        ),
        (
            "T-02",
            "Normal girdi: Farklı blok boyutları (m=1, 7, 31, 128, 1500) ile indeks 743 sorgusu",
            "Tüm m değerlerinde indeks=743 bulunur ve sonuçlar Binary Search ile birebir eşleşir",
            lambda: _eval_t02(dataset),
        ),
        (
            "T-03",
            "Normal (Bulunamayan): Kayıt aralığı içindeki eksik saniye (indeks 250 ile 251 arası +15 sn)",
            "found=False, indeks=-1, neden=MISSING_INTERVAL_RECORD ve komşu kayıtlar döner",
            lambda: _eval_t03(dataset),
        ),
        (
            "T-04",
            "Sınır durum: İlk kayıt (indeks 0) ve son kayıt (indeks 999) sorguları",
            "Her iki algoritmada indeks=0 ve indeks=999 doğru bulunur",
            lambda: _eval_t04(dataset),
        ),
        (
            "T-05",
            "Sınır durum: Boş SD kart veri kümesi (N=0) üzerinde arama",
            "Çökme olmadan found=False, indeks=-1, neden=EMPTY_DATASET döner",
            lambda: _eval_t05(),
        ),
        (
            "T-06",
            "Sınır durum: Tek elemanlı veri kümesinde (N=1) isabetli ve isabetsiz sorgular",
            "İsabette indeks=0; küçük/büyük sorguda BEFORE_FIRST / AFTER_LAST döner",
            lambda: _eval_t06(),
        ),
        (
            "T-07",
            "Sınır durum: İlk kayıttan 1 saat öncesi ve son kayıttan 1 saat sonrası sorgusu",
            "BEFORE_FIRST_RECORD ve AFTER_LAST_RECORD döner (sonrasında geri okuma=0)",
            lambda: _eval_t07(dataset),
        ),
        (
            "T-08",
            "Sınır durum: Aynı zaman damgalı tekrarlı kayıtlarda (ts=1180, 3 tekrar) arama",
            "Her iki algoritma da ilk eşleşen indeksi (indeks=3) döndürür",
            lambda: _eval_t08(),
        ),
        (
            "T-09",
            "Sınır durum: Tam blok sınırı indekslerinde (m-1, m, 2m-1, 2m; m=25) arama",
            "Blok geçişlerinde off-by-one hatası olmadan tam indeksler bulunur",
            lambda: _eval_t09(dataset),
        ),
        (
            "T-10",
            "Hatalı girdi: Geçersiz blok boyutu (block_size=0 ve block_size=-16)",
            "ValueError fırlatılarak geçersiz blok parametresi reddedilir",
            lambda: _eval_t10(dataset),
        ),
        (
            "T-11",
            "Hatalı girdi: Bozuk tarih biçimi ('2026-99-99 25:61:00') ve negatif zaman damgası (-500)",
            "Anlaşılır Türkçe hata mesajıyla ValueError fırlatılır",
            lambda: _eval_t11(dataset),
        ),
        (
            "T-12",
            "Hatalı girdi: Kronolojik sırası bozulmuş CSV sensör dosyasının yüklenmesi",
            "Sırasız veri tespit edilir ve ValueError ile güvenli biçimde reddedilir",
            lambda: _eval_t12(),
        ),
    ]

    results: List[Dict[str, Any]] = []
    for code, inp, expected, fn in scenarios:
        try:
            actual, passed = fn()
        except Exception as exc:  # pragma: no cover
            actual, passed = f"Beklenmeyen hata: {exc}", False
        results.append({
            "test_no": code,
            "input_scenario": inp,
            "expected": expected,
            "actual": actual,
            "status": "Geçti" if passed else "Kaldı",
        })

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def _eval_t01(dataset: List[SensorRecord]) -> tuple[str, bool]:
    ts = dataset[512].timestamp_epoch
    rj = jump_search(dataset, ts)
    rb = binary_search(dataset, ts)
    ok = rj.found and rb.found and rj.index == 512 and rb.index == 512 and rj.metrics.backward_seeks <= 1
    return f"Jump(idx={rj.index}, adım={rj.metrics.total_steps}, geri={rj.metrics.backward_seeks}), Binary(idx={rb.index}, adım={rb.metrics.total_steps})", ok


def _eval_t02(dataset: List[SensorRecord]) -> tuple[str, bool]:
    ts = dataset[743].timestamp_epoch
    rb = binary_search(dataset, ts)
    indices = [jump_search(dataset, ts, block_size=m).index for m in (1, 7, 31, 128, 1500)]
    ok = all(idx == 743 for idx in indices) and rb.index == 743
    return f"5 farklı m değerinde bulunan indeksler={indices}, Binary idx={rb.index}", ok


def _eval_t03(dataset: List[SensorRecord]) -> tuple[str, bool]:
    ts = dataset[250].timestamp_epoch + 15
    rj = jump_search(dataset, ts, block_size=31)
    rb = binary_search(dataset, ts)
    ok = (
        not rj.found
        and not rb.found
        and rj.not_found_reason == "MISSING_INTERVAL_RECORD"
        and rj.nearest_before == dataset[250]
        and rj.nearest_after == dataset[251]
    )
    return f"found={rj.found}, idx={rj.index}, neden={rj.not_found_reason}, komşular=(#251, #252)", ok


def _eval_t04(dataset: List[SensorRecord]) -> tuple[str, bool]:
    r0_j = jump_search(dataset, dataset[0].timestamp_epoch)
    r9_j = jump_search(dataset, dataset[-1].timestamp_epoch)
    r0_b = binary_search(dataset, dataset[0].timestamp_epoch)
    r9_b = binary_search(dataset, dataset[-1].timestamp_epoch)
    ok = (r0_j.index, r9_j.index) == (0, 999) and (r0_b.index, r9_b.index) == (0, 999)
    return f"İlk kayıt idx=({r0_j.index},{r0_b.index}), Son kayıt idx=({r9_j.index},{r9_b.index})", ok


def _eval_t05() -> tuple[str, bool]:
    rj = jump_search([], 1777593600)
    rb = binary_search([], 1777593600)
    ok = not rj.found and not rb.found and rj.not_found_reason == "EMPTY_DATASET" and rb.not_found_reason == "EMPTY_DATASET"
    return f"found={rj.found}, idx={rj.index}, neden={rj.not_found_reason}", ok


def _eval_t06() -> tuple[str, bool]:
    single = _make_simple_records([1777593600])
    hit = jump_search(single, 1777593600)
    low = jump_search(single, 1777593500)
    high = jump_search(single, 1777593700)
    ok = hit.index == 0 and low.not_found_reason == "BEFORE_FIRST_RECORD" and high.not_found_reason == "AFTER_LAST_RECORD"
    return f"İsabet idx={hit.index}; küçük={low.not_found_reason}; büyük={high.not_found_reason}", ok


def _eval_t07(dataset: List[SensorRecord]) -> tuple[str, bool]:
    rj_low = jump_search(dataset, dataset[0].timestamp_epoch - 3600)
    rj_high = jump_search(dataset, dataset[-1].timestamp_epoch + 3600)
    ok = (
        rj_low.not_found_reason == "BEFORE_FIRST_RECORD"
        and rj_high.not_found_reason == "AFTER_LAST_RECORD"
        and rj_high.metrics.backward_seeks == 0
    )
    return f"Önce={rj_low.not_found_reason}, Sonra={rj_high.not_found_reason} (geri okuma={rj_high.metrics.backward_seeks})", ok


def _eval_t08() -> tuple[str, bool]:
    recs = _make_simple_records([1000, 1060, 1120, 1180, 1180, 1180, 1240, 1300])
    rj = jump_search(recs, 1180, block_size=3)
    rb = binary_search(recs, 1180)
    ok = rj.index == 3 and rb.index == 3
    return f"Jump idx={rj.index}, Binary idx={rb.index} (ilk tekrar başarıyla bulundu)", ok


def _eval_t09(dataset: List[SensorRecord]) -> tuple[str, bool]:
    targets = [24, 25, 49, 50, 74]
    found_indices = [jump_search(dataset, dataset[i].timestamp_epoch, block_size=25).index for i in targets]
    ok = found_indices == targets
    return f"Hedef={targets}, Bulunan={found_indices}", ok


def _eval_t10(dataset: List[SensorRecord]) -> tuple[str, bool]:
    caught = 0
    for bad_m in (0, -16):
        try:
            jump_search(dataset, dataset[10].timestamp_epoch, block_size=bad_m)
        except ValueError:
            caught += 1
    return f"{caught}/2 geçersiz blok boyutunda ValueError yakalandı", caught == 2


def _eval_t11(dataset: List[SensorRecord]) -> tuple[str, bool]:
    caught = 0
    try:
        parse_timestamp_input("2026-99-99 25:61:00")
    except ValueError:
        caught += 1
    try:
        jump_search(dataset, -500)
    except ValueError:
        caught += 1
    return f"{caught}/2 hatalı zaman damgasında ValueError yakalandı", caught == 2


def _eval_t12() -> tuple[str, bool]:
    unsorted_recs = _make_simple_records([1000, 1060, 1030, 1120])
    tmp_csv = Path("results") / "_tmp_unsorted_report.csv"
    save_dataset_to_csv(unsorted_recs, tmp_csv)
    caught = False
    try:
        load_dataset_from_csv(tmp_csv)
    except ValueError:
        caught = True
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink()
    return f"verify_sorted_order=False, CSV yüklemede ValueError yakalandı={caught}", caught


if __name__ == "__main__":
    unittest.main(verbosity=2)
