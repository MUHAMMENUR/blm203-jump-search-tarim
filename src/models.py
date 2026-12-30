"""
Akıllı Tarım SD Kart Sensör Kayıtları ve Arama Sonuç Veri Modelleri.

BLM203 - Veri Yapıları ve Algoritma Analizi (Ödev Kodu: BLM203-50)
Öğrenci: MUHAMMED NUR SANDA (251046008)
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


def format_epoch_iso(epoch_sec: int) -> str:
    """Unix zaman damgasını (UTC) okunabilir YYYY-MM-DD HH:MM:SS biçimine dönüştürür."""
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass(frozen=True, slots=True)
class SensorRecord:
    """SD karta zaman sırasıyla yazılan tek bir tarla nem/sıcaklık sensör ölçümü."""

    record_id: int
    timestamp_epoch: int
    soil_moisture_pct: float
    temperature_c: float
    irrigation_active: bool
    zone_id: str = "TARLA-A1"

    @property
    def timestamp_iso(self) -> str:
        """Okunabilir ISO tarih-saat gösterimi (ihtiyaç anında hesaplanır)."""
        return format_epoch_iso(self.timestamp_epoch)


@dataclass(slots=True)
class SearchMetrics:
    """
    Arama algoritmasının çalışma ve SD kart erişim istatistikleri.

    SD kart / flash depolama ortamında ileriye doğru sıralı okuma (forward_reads)
    düşük maliyetli iken, geriye doğru konumlanma (backward_seeks) yüksek maliyetlidir.
    """

    total_steps: int = 0
    forward_reads: int = 0
    backward_seeks: int = 0
    block_jumps: int = 0
    linear_scans: int = 0
    elapsed_ns: int = 0

    @property
    def elapsed_ms(self) -> float:
        """Milisaniye cinsinden çalışma süresi."""
        return self.elapsed_ns / 1_000_000.0

    @property
    def elapsed_us(self) -> float:
        """Mikrosaniye cinsinden çalışma süresi."""
        return self.elapsed_ns / 1_000.0

    def weighted_sd_cost(self, backward_penalty: float = 10.0) -> float:
        """
        Asimetrik SD kart G/Ç maliyet modeli:
        İleri okuma = 1.0 birim, Geriye konumlanma (backward seek) = backward_penalty birim.
        """
        return float(self.forward_reads) * 1.0 + float(self.backward_seeks) * backward_penalty


@dataclass(slots=True)
class SearchResult:
    """
    Arama işleminin tam çıktısı ve bulunamayan kayıt sözleşmesi (contract).

    not_found_reason değerleri (found == False iken):
      - "EMPTY_DATASET": Veri kümesi boş (0 kayıt).
      - "BEFORE_FIRST_RECORD": Aranan zaman damgası ilk sensör kaydından daha eski.
      - "AFTER_LAST_RECORD": Aranan zaman damgası son sensör kaydından daha yeni.
      - "MISSING_INTERVAL_RECORD": Aranan zaman damgası kayıt aralığı içinde ancak
        tam o saniyede sensör ölçümü bulunmuyor (en yakın komşu kayıtlar raporlanır).
    """

    algorithm: str
    found: bool
    index: int
    record: Optional[SensorRecord]
    query_timestamp_epoch: int
    block_size: Optional[int] = None
    not_found_reason: Optional[str] = None
    nearest_before: Optional[SensorRecord] = None
    nearest_after: Optional[SensorRecord] = None
    metrics: SearchMetrics = field(default_factory=SearchMetrics)

    @property
    def query_timestamp_iso(self) -> str:
        """Sorgulanan zaman damgasının YYYY-MM-DD HH:MM:SS gösterimi."""
        return format_epoch_iso(self.query_timestamp_epoch)

    def summary_message(self) -> str:
        """Kullanıcı arayüzü (CLI) için okunabilir Türkçe özet mesajı üretir."""
        if self.found and self.record is not None:
            sulama = "Açık" if self.record.irrigation_active else "Kapalı"
            return (
                f"[BULUNDU] Algoritma: {self.algorithm} | İndeks: {self.index} | "
                f"Zaman: {self.record.timestamp_iso} | Toprak Nemi: %{self.record.soil_moisture_pct:.1f} | "
                f"Sıcaklık: {self.record.temperature_c:.1f} °C | Sulama: {sulama}"
            )

        reason_map = {
            "EMPTY_DATASET": "SD kartta hiç sensör kaydı bulunmuyor (boş veri kümesi).",
            "BEFORE_FIRST_RECORD": "Sorgulanan zaman, SD karttaki ilk sensör ölçümünden daha eski.",
            "AFTER_LAST_RECORD": "Sorgulanan zaman, SD karttaki son sensör ölçümünden daha yeni.",
            "MISSING_INTERVAL_RECORD": "Sorgulanan saniyede tam ölçüm kaydı yok (örnekleme aralığı boşluğu).",
        }
        aciklama = reason_map.get(self.not_found_reason or "", "Kayıt bulunamadı.")
        komsu_bilgi = ""
        if self.nearest_before is not None and self.nearest_after is not None:
            komsu_bilgi = (
                f" [Önceki kayıt: {self.nearest_before.timestamp_iso} (%{self.nearest_before.soil_moisture_pct:.1f}) | "
                f"Sonraki kayıt: {self.nearest_after.timestamp_iso} (%{self.nearest_after.soil_moisture_pct:.1f})]"
            )
        elif self.nearest_after is not None:
            komsu_bilgi = (
                f" [İlk mevcut kayıt: {self.nearest_after.timestamp_iso} "
                f"(%{self.nearest_after.soil_moisture_pct:.1f})]"
            )
        elif self.nearest_before is not None:
            komsu_bilgi = (
                f" [Son mevcut kayıt: {self.nearest_before.timestamp_iso} "
                f"(%{self.nearest_before.soil_moisture_pct:.1f})]"
            )
        return (
            f"[BULUNAMADI] Algoritma: {self.algorithm} | Sorgu: {self.query_timestamp_iso} | "
            f"Neden: {aciklama}{komsu_bilgi}"
        )
