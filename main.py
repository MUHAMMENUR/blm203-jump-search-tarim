"""
SmartAgri-JumpSearch: Akıllı Tarım SD Kart Sensör Kayıtlarında Arama Sistemi.

BLM203 - Veri Yapıları ve Algoritma Analizi (Ödev Kodu: BLM203-50)
Öğrenci: MUHAMMED NUR SANDA (251046008)
Program: Yazılım Mühendisliği (1. Şube)

Kullanım örnekleri:
  python main.py                  -> Etkileşimli Türkçe komut satırı menüsü (CLI)
  python main.py --demo           -> Gerçekçi çiftçi sorgu senaryolarını çalıştırır ve örnek veriyi üretir
  python main.py --query "2026-05-12 14:30:00" --size 100000 --block-size 316
  python main.py --test           -> 12 senaryolu birim testlerini çalıştırır ve raporlar
  python main.py --benchmark      -> Deneyleri çalıştırır ve yüksek çözünürlüklü grafikleri üretir
"""

import argparse
import math
from pathlib import Path
import sys
from typing import List, Optional

from src.data_generator import (
    generate_sensor_dataset,
    load_dataset_from_csv,
    parse_timestamp_input,
    save_dataset_to_csv,
)
from src.models import SearchResult, SensorRecord
from src.search_algorithms import binary_search, jump_search, linear_search

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "sample_sensor_logs_10000.csv"
RESULTS_DIR = PROJECT_ROOT / "results"


def print_banner() -> None:
    """Uygulama başlık bilgisini ekrana yazdırır."""
    print("=" * 78)
    print("  SMARTAGRI-JUMPSEARCH | AKILLI TARIM SD KART SENSÖR KAYIT ARAMA MOTORU")
    print("  BLM203 - Veri Yapıları ve Algoritma Analizi | Ödev Kodu: BLM203-50")
    print("  Geliştiren: MUHAMMED NUR SANDA (251046008) - Yazılım Mühendisliği")
    print("=" * 78)


def print_comparison_table(res_jump: SearchResult, res_bin: SearchResult, res_lin: Optional[SearchResult] = None) -> None:
    """Jump Search ve Binary Search (varsa Linear Search) sonuçlarını yan yana tablo olarak gösterir."""
    print("\n" + "-" * 78)
    print(res_jump.summary_message())
    print(res_bin.summary_message())
    print("-" * 78)
    header = (
        f"{'Algoritma':<22} | {'Durum':<10} | {'İndeks':>8} | {'Toplam Adım':>11} | "
        f"{'İleri':>6} | {'Geri':>5} | {'SD Maliyet(α=15)':>16} | {'Süre (µs)':>10}"
    )
    print(header)
    print("-" * 78)

    rows = [res_jump, res_bin] + ([res_lin] if res_lin is not None else [])
    for r in rows:
        algo_label = f"{r.algorithm} (m={r.block_size})" if r.block_size is not None else r.algorithm
        status_str = "BULUNDU" if r.found else (r.not_found_reason or "YOK")[:10]
        print(
            f"{algo_label:<22} | {status_str:<10} | {r.index:>8} | "
            f"{r.metrics.total_steps:>11} | {r.metrics.forward_reads:>6} | "
            f"{r.metrics.backward_seeks:>5} | {r.metrics.weighted_sd_cost(15.0):>16.1f} | "
            f"{r.metrics.elapsed_us:>10.2f}"
        )
    print("-" * 78)


def run_demo_scenarios() -> str:
    """
    Rapor Bölüm 5 için gerçekçi çiftçi sorgu senaryolarını çalıştırır,
    örnek CSV verisini diske kaydeder ve ekran çıktısını metin olarak da döndürür.
    """
    lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("=" * 78)
    log("  SMARTAGRI-JUMPSEARCH | AKILLI TARIM SD KART SENSÖR ARAMA DEMO ÇIKTISI")
    log("  Öğrenci: MUHAMMED NUR SANDA (251046008) | Ödev Kodu: BLM203-50")
    log("=" * 78)

    dataset = generate_sensor_dataset(num_records=10_000, start_iso="2026-05-01 00:00:00", seed=20350)
    save_dataset_to_csv(dataset, DEFAULT_CSV_PATH)
    opt_m = math.isqrt(len(dataset))

    log(f"[VERİ SETİ] SD Kart Kayıt Sayısı : {len(dataset):,} adet sıralı sensör ölçümü")
    log(f"[ARALIK]    İlk Kayıt            : {dataset[0].timestamp_iso} (Nem: %{dataset[0].soil_moisture_pct:.1f})")
    log(f"[ARALIK]    Son Kayıt            : {dataset[-1].timestamp_iso} (Nem: %{dataset[-1].soil_moisture_pct:.1f})")
    log(f"[AYAR]      Optimal Blok Boyutu  : m = floor(sqrt(10000)) = {opt_m}")
    log("")

    # Senaryo 1: Çiftçinin belirli bir saatteki nem değerini sorgulaması (Bulunan Kayıt - Orta Konum)
    target_1 = dataset[4250]
    log(f">>> SENARYO 1 (Mevcut Kayıt Sorgusu): Çiftçi '{target_1.timestamp_iso}' saatindeki nemi soruyor")
    rj1 = jump_search(dataset, target_1.timestamp_epoch, block_size=opt_m)
    rb1 = binary_search(dataset, target_1.timestamp_epoch)
    rl1 = linear_search(dataset, target_1.timestamp_epoch)
    log(f"    {rj1.summary_message()}")
    log(f"    Jump Search  (m={opt_m}) -> Toplam Adım: {rj1.metrics.total_steps:>4} "
        f"(Blok Sıçrama: {rj1.metrics.block_jumps}, Doğrusal: {rj1.metrics.linear_scans}) | "
        f"İleri: {rj1.metrics.forward_reads}, Geri: {rj1.metrics.backward_seeks} | Süre: {rj1.metrics.elapsed_us:.2f} µs")
    log(f"    Binary Search         -> Toplam Adım: {rb1.metrics.total_steps:>4} | "
        f"İleri: {rb1.metrics.forward_reads}, Geri: {rb1.metrics.backward_seeks} | Süre: {rb1.metrics.elapsed_us:.2f} µs")
    log(f"    Linear Search (Ref.)  -> Toplam Adım: {rl1.metrics.total_steps:>4} | "
        f"İleri: {rl1.metrics.forward_reads}, Geri: {rl1.metrics.backward_seeks} | Süre: {rl1.metrics.elapsed_us:.2f} µs")
    log("")

    # Senaryo 2: Erken saat kaydı + Özel blok boyutu m = 32 karşılaştırması
    target_2 = dataset[85]
    log(f">>> SENARYO 2 (Erken Kayıt & Ayarlanabilir Blok m=32): Sorgu = '{target_2.timestamp_iso}'")
    rj2_opt = jump_search(dataset, target_2.timestamp_epoch, block_size=100)
    rj2_custom = jump_search(dataset, target_2.timestamp_epoch, block_size=32)
    rb2 = binary_search(dataset, target_2.timestamp_epoch)
    log(f"    {rj2_custom.summary_message()}")
    log(f"    Jump Search (m=32)    -> Adım: {rj2_custom.metrics.total_steps:>3} | Geri Okuma: {rj2_custom.metrics.backward_seeks}")
    log(f"    Jump Search (m=100)   -> Adım: {rj2_opt.metrics.total_steps:>3} | Geri Okuma: {rj2_opt.metrics.backward_seeks}")
    log(f"    Binary Search         -> Adım: {rb2.metrics.total_steps:>3} | Geri Okuma: {rb2.metrics.backward_seeks}")
    log("")

    # Senaryo 3: Kaydın olmadığı durum (Aralık İçi Eksik Saniye + Komşu Önerisi)
    missing_epoch = dataset[1820].timestamp_epoch + 23
    rj3 = jump_search(dataset, missing_epoch, block_size=opt_m)
    rb3 = binary_search(dataset, missing_epoch)
    log(f">>> SENARYO 3 (Bulunamayan Sorgu Davranışı): Çiftçi '{rj3.query_timestamp_iso}' saatini soruyor")
    log(f"    {rj3.summary_message()}")
    log(f"    Jump Search  -> found={rj3.found}, indeks={rj3.index}, neden={rj3.not_found_reason}, adım={rj3.metrics.total_steps}, geri={rj3.metrics.backward_seeks}")
    log(f"    Binary Search-> found={rb3.found}, indeks={rb3.index}, neden={rb3.not_found_reason}, adım={rb3.metrics.total_steps}, geri={rb3.metrics.backward_seeks}")
    log("=" * 78)

    return "\n".join(lines)


def interactive_cli() -> None:
    """Kullanıcı etkileşimli Türkçe komut satırı arayüzü."""
    print_banner()
    if DEFAULT_CSV_PATH.exists():
        dataset = load_dataset_from_csv(DEFAULT_CSV_PATH)
        print(f"[BİLGİ] '{DEFAULT_CSV_PATH.name}' dosyasından {len(dataset):,} sensör kaydı yüklendi.")
    else:
        dataset = generate_sensor_dataset(num_records=10_000, seed=20350)
        save_dataset_to_csv(dataset, DEFAULT_CSV_PATH)
        print(f"[BİLGİ] 10.000 kayıtlık sentetik SD kart verisi üretildi ve '{DEFAULT_CSV_PATH.name}' olarak kaydedildi.")

    while True:
        opt_m = math.isqrt(len(dataset)) if dataset else 1
        print("\n--- ANA MENÜ ---")
        print(f"Aktif Veri Kümesi: {len(dataset):,} kayıt "
              f"({dataset[0].timestamp_iso} .. {dataset[-1].timestamp_iso}) | Önerilen m = {opt_m}")
        print("1) Tarih/Saat ile Toprak Nemi Sorgula (Jump Search vs Binary Search)")
        print("2) Aynı Sorguda Farklı Blok Boyutlarını (m) Karşılaştır")
        print("3) Yeni Sentetik SD Kart Sensör Veri Kümesi Üret (Boyut Seçimli)")
        print("4) Otomatik Test Paketini (12 Senaryo) Çalıştır")
        print("5) Tüm Performans Deneylerini ve Grafikleri Üret")
        print("0) Çıkış")

        choice = input("\nSeçiminiz (0-5): ").strip()
        if choice == "0":
            print("Program sonlandırıldı. İyi çalışmalar!")
            break
        elif choice == "1":
            print(f"Örnek mevcut zaman: {dataset[len(dataset) // 2].timestamp_iso}")
            raw_ts = input("Sorgulanacak tarih-saat (YYYY-MM-DD HH:MM:SS) veya Unix saniye: ").strip()
            raw_m = input(f"Jump Search blok boyutu m [Boş bırak = otomatik {opt_m}]: ").strip()
            try:
                target_epoch = parse_timestamp_input(raw_ts)
                block_val = int(raw_m) if raw_m else None
                res_j = jump_search(dataset, target_epoch, block_size=block_val)
                res_b = binary_search(dataset, target_epoch)
                res_l = linear_search(dataset, target_epoch) if len(dataset) <= 100_000 else None
                print_comparison_table(res_j, res_b, res_l)
            except (ValueError, TypeError) as err:
                print(f"[HATA] Geçersiz giriş: {err}")
        elif choice == "2":
            raw_ts = input("Test edilecek tarih-saat [Boş = orta kayıt]: ").strip()
            try:
                target_epoch = (
                    parse_timestamp_input(raw_ts)
                    if raw_ts
                    else dataset[int(len(dataset) * 0.63)].timestamp_epoch
                )
                print(f"\nSorgu Zamanı: {dataset[0].zone_id} | Epoch={target_epoch}")
                print(f"{'Blok Boyutu (m)':>16} | {'Blok Sıçrama':>13} | {'Doğrusal Adım':>14} | {'Toplam Adım':>12} | {'Geri Okuma':>10} | {'Süre (µs)':>10}")
                print("-" * 88)
                for m_test in sorted({8, 16, 32, 64, opt_m, 256, 512, 1024, 4096}):
                    rj = jump_search(dataset, target_epoch, block_size=m_test)
                    marker = " (*)" if m_test == opt_m else ""
                    print(
                        f"{str(m_test) + marker:>16} | {rj.metrics.block_jumps:>13} | "
                        f"{rj.metrics.linear_scans:>14} | {rj.metrics.total_steps:>12} | "
                        f"{rj.metrics.backward_seeks:>10} | {rj.metrics.elapsed_us:>10.2f}"
                    )
            except (ValueError, TypeError) as err:
                print(f"[HATA] {err}")
        elif choice == "3":
            raw_n = input("Üretilecek kayıt sayısı (ör. 1000, 10000, 100000, 500000): ").strip()
            try:
                new_n = int(raw_n)
                if new_n <= 0:
                    raise ValueError("Kayıt sayısı pozitif olmalıdır.")
                dataset = generate_sensor_dataset(num_records=new_n, seed=20350)
                print(f"[TAMAM] {len(dataset):,} adet sıralı sensör kaydı bellekte oluşturuldu.")
            except ValueError as err:
                print(f"[HATA] Geçersiz kayıt sayısı: {err}")
        elif choice == "4":
            from tests.test_search import run_and_export_test_report
            results = run_and_export_test_report(RESULTS_DIR / "test_results.json")
            for item in results:
                print(f"[{item['status'].upper()}] {item['test_no']} - {item['input_scenario']} -> {item['actual']}")
        elif choice == "5":
            from src.experiment_runner import run_all_experiments
            print("[ÇALIŞIYOR] Deneyler yürütülüyor ve grafikler çiziliyor, lütfen bekleyiniz...")
            run_all_experiments(RESULTS_DIR)
            print(f"[TAMAM] Deney sonuçları ve grafikler '{RESULTS_DIR}' dizinine kaydedildi.")
        else:
            print("[UYARI] Lütfen 0 ile 5 arasında geçerli bir seçenek giriniz.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="SmartAgri-JumpSearch: Akıllı Tarım SD Kart Sensör Kayıtlarında Jump & Binary Search"
    )
    parser.add_argument("--demo", action="store_true", help="Örnek çiftçi sorgu senaryolarını çalıştırır")
    parser.add_argument("--test", action="store_true", help="12 senaryolu birim test paketini çalıştırır")
    parser.add_argument("--benchmark", action="store_true", help="Performans deneylerini ve grafikleri üretir")
    parser.add_argument("--query", type=str, default=None, help="Sorgulanacak tarih-saat (YYYY-MM-DD HH:MM:SS)")
    parser.add_argument("--size", type=int, default=10_000, help="Sentetik veri kümesi kayıt sayısı (varsayılan: 10000)")
    parser.add_argument("--block-size", type=int, default=None, help="Jump Search blok boyutu m (varsayılan: sqrt(N))")

    args = parser.parse_args()

    if args.demo:
        run_demo_scenarios()
        return 0

    if args.test:
        from tests.test_search import run_and_export_test_report
        results = run_and_export_test_report(RESULTS_DIR / "test_results.json")
        print_banner()
        passed = sum(1 for r in results if r["status"] == "Geçti")
        for r in results:
            print(f"  {r['test_no']} [{r['status']}] : {r['input_scenario']}")
            print(f"       Elde Edilen -> {r['actual']}")
        print("-" * 78)
        print(f"TOPLAM TEST SONUCU: {passed}/{len(results)} senaryo başarıyla GEÇTİ.")
        return 0 if passed == len(results) else 1

    if args.benchmark:
        from src.experiment_runner import run_all_experiments
        print_banner()
        print("Deneyler (N=1.000 .. 1.000.000, 7 tekrar, blok boyutu ve konum analizi) başlatılıyor...")
        run_all_experiments(RESULTS_DIR)
        print(f"Tüm deney verileri ve 300 DPI grafikler '{RESULTS_DIR}' klasörüne kaydedildi.")
        return 0

    if args.query is not None:
        print_banner()
        dataset = generate_sensor_dataset(num_records=args.size, seed=20350)
        target_epoch = parse_timestamp_input(args.query)
        rj = jump_search(dataset, target_epoch, block_size=args.block_size)
        rb = binary_search(dataset, target_epoch)
        rl = linear_search(dataset, target_epoch) if args.size <= 100_000 else None
        print_comparison_table(rj, rb, rl)
        return 0

    interactive_cli()
    return 0


if __name__ == "__main__":
    sys.exit(main())
