"""
Sentetik Akıllı Tarım SD Kart Sensör Veri Üreticisi ve CSV Yükleyici.

BLM203 - Veri Yapıları ve Algoritma Analizi (Ödev Kodu: BLM203-50)
Öğrenci: MUHAMMED NUR SANDA (251046008)
"""

import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import random
from typing import List, Union

from src.models import SensorRecord
from src.search_algorithms import epoch_to_iso, verify_sorted_order

SUPPORTED_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%d.%m.%Y %H:%M:%S",
)


def parse_timestamp_input(raw_value: Union[str, int]) -> int:
    """
    Kullanıcının girdiği tarih-saat metnini veya Unix saniye değerini epoch tam sayısına çevirir.

    Desteklenen biçimler:
      - "2026-06-01 08:30:00"
      - "2026-06-01 08:30"
      - "01.06.2026 08:30:00"
      - "1780302600" veya int(1780302600)
    """
    if isinstance(raw_value, bool):
        raise TypeError("Zaman damgası mantıksal (bool) değer olamaz.")
    if isinstance(raw_value, int):
        if raw_value < 0:
            raise ValueError("Unix zaman damgası negatif olamaz.")
        return raw_value
    if not isinstance(raw_value, str):
        raise TypeError("Zaman damgası metin (str) veya tam sayı (int) olmalıdır.")

    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError("Sorgu zaman damgası boş bırakılamaz.")

    if cleaned.lstrip("-").isdigit():
        val = int(cleaned)
        if val < 0:
            raise ValueError("Unix zaman damgası negatif olamaz.")
        return val

    for fmt in SUPPORTED_DATETIME_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            continue

    raise ValueError(
        f"Geçersiz tarih/saat biçimi: '{raw_value}'. "
        "Örnek geçerli biçim: '2026-06-01 08:30:00' veya Unix saniye."
    )


def generate_sensor_dataset(
    num_records: int,
    start_iso: str = "2026-05-01 00:00:00",
    base_interval_sec: int = 60,
    irregular_gap_prob: float = 0.12,
    zone_id: str = "TARLA-A1",
    seed: int = 20350,
) -> List[SensorRecord]:
    """
    Zaman sırasıyla SD karta yazılmış gerçekçi sentetik toprak nemi ve sıcaklık serisi üretir.

    Fiziksel benzetim modeli:
      - Sıcaklık gün içi sinüzoidal eğriyle (gece serin ~15 °C, öğleden sonra sıcak ~33 °C) değişir.
      - Buharlaşma nedeniyle toprak nemi kademeli olarak azalır.
      - Toprak nemi %27'nin altına düştüğünde otomatik damla sulama devreye girer ve nem %68'e yükselir.
      - Sensör uyku döngüsü veya geçici iletim gecikmesi nedeniyle bazı örnekler 60 sn yerine
        90 sn veya 120 sn aralıkla yazılır; böylece gerçekçi 'aralık içi bulunamayan kayıt' oluşur.
    """
    if num_records < 0:
        raise ValueError("Kayıt sayısı (num_records) negatif olamaz.")
    if base_interval_sec <= 0:
        raise ValueError("Ölçüm periyodu (base_interval_sec) pozitif olmalıdır.")

    rng = random.Random(seed)
    current_epoch = parse_timestamp_input(start_iso)
    moisture = 54.0
    irrigating = False
    records: List[SensorRecord] = []

    for rec_id in range(1, num_records + 1):
        # Gün içindeki saat (0..24) üzerinden sıcaklık hesabı
        hour_of_day = ((current_epoch % 86400) / 3600.0)
        diurnal_wave = math.sin((hour_of_day - 8.5) * math.pi / 12.0)
        temperature = round(23.5 + 8.5 * diurnal_wave + rng.uniform(-0.6, 0.6), 2)

        # Nem değişimi: sulama açıkken yükselir, kapalıyken sıcaklığa bağlı buharlaşmayla düşer
        if irrigating:
            moisture += rng.uniform(1.8, 3.2)
            if moisture >= 67.5:
                moisture = min(72.0, moisture)
                irrigating = False
        else:
            evaporation = 0.04 + max(0.0, (temperature - 18.0) * 0.008) + rng.uniform(0.0, 0.03)
            moisture -= evaporation
            if moisture <= 27.0:
                irrigating = True

        moisture_clamped = round(max(12.0, min(85.0, moisture)), 2)

        records.append(
            SensorRecord(
                record_id=rec_id,
                timestamp_epoch=current_epoch,
                soil_moisture_pct=moisture_clamped,
                temperature_c=temperature,
                irrigation_active=irrigating,
                zone_id=zone_id,
            )
        )

        # Bir sonraki kaydın zaman damgası (kesinlikle artan / sıralı)
        if rng.random() < irregular_gap_prob:
            step_sec = base_interval_sec + rng.choice((30, 60, 120))
        else:
            step_sec = base_interval_sec
        current_epoch += step_sec

    return records


def save_dataset_to_csv(records: List[SensorRecord], csv_path: Union[str, Path]) -> Path:
    """Üretilen sensör kayıtlarını CSV dosyası olarak diske kaydeder."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "record_id",
            "timestamp_epoch",
            "timestamp_iso",
            "soil_moisture_pct",
            "temperature_c",
            "irrigation_active",
            "zone_id",
        ])
        for rec in records:
            writer.writerow([
                rec.record_id,
                rec.timestamp_epoch,
                rec.timestamp_iso,
                f"{rec.soil_moisture_pct:.2f}",
                f"{rec.temperature_c:.2f}",
                int(rec.irrigation_active),
                rec.zone_id,
            ])
    return target


def load_dataset_from_csv(csv_path: Union[str, Path]) -> List[SensorRecord]:
    """CSV dosyasından sensör kayıtlarını okur ve kronolojik sıralılığı doğrular."""
    source = Path(csv_path)
    if not source.exists():
        raise FileNotFoundError(f"Sensör veri dosyası bulunamadı: {source}")

    records: List[SensorRecord] = []
    with source.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(
                SensorRecord(
                    record_id=int(row["record_id"]),
                    timestamp_epoch=int(row["timestamp_epoch"]),
                    soil_moisture_pct=float(row["soil_moisture_pct"]),
                    temperature_c=float(row["temperature_c"]),
                    irrigation_active=bool(int(row["irrigation_active"])),
                    zone_id=row.get("zone_id", "TARLA-A1"),
                )
            )

    if not verify_sorted_order(records):
        raise ValueError("Yüklenen CSV dosyasındaki sensör kayıtları zaman sırasına göre sıralı değil!")

    return records
