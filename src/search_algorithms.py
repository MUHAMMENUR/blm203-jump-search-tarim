"""
Sıralı Sensör Verisinde Jump Search, Binary Search ve Doğrusal Referans Algoritmaları.

BLM203 - Veri Yapıları ve Algoritma Analizi (Ödev Kodu: BLM203-50)
Öğrenci: MUHAMMED NUR SANDA (251046008)

Bu modül harici hazır arama fonksiyonları (bisect vb.) KULLANILMADAN tamamen sıfırdan geliştirilmiştir.
"""

import math
import time
from typing import Optional, Sequence

from src.models import SearchMetrics, SearchResult, SensorRecord, format_epoch_iso


def epoch_to_iso(epoch_sec: int) -> str:
    """Unix zaman damgasını (UTC) okunabilir YYYY-MM-DD HH:MM:SS biçimine dönüştürür."""
    return format_epoch_iso(epoch_sec)


def validate_query_epoch(target_epoch: int) -> None:
    """Aranan zaman damgasının geçerli bir negatif olmayan tam sayı olduğunu doğrular."""
    if isinstance(target_epoch, bool) or not isinstance(target_epoch, int):
        raise TypeError("Aranan zaman damgası (target_epoch) tam sayı (int) olmalıdır.")
    if target_epoch < 0:
        raise ValueError("Aranan zaman damgası (target_epoch) negatif olamaz.")


def validate_block_size(block_size: Optional[int], n: int) -> int:
    """
    Jump Search blok boyutu (m) parametresini doğrular veya varsayılan sqrt(n) değerini üretir.

    Kurallar:
      - block_size None ise: m = max(1, floor(sqrt(n))) seçilir.
      - block_size verilmişse: pozitif tam sayı (>= 1) olmalıdır, aksi hâlde ValueError/TypeError üretilir.
    """
    if block_size is None:
        return max(1, math.isqrt(n)) if n > 0 else 1
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("Blok boyutu (block_size) pozitif bir tam sayı olmalıdır.")
    if block_size <= 0:
        raise ValueError(f"Blok boyutu (block_size) 1 veya daha büyük olmalıdır; verilen: {block_size}")
    return block_size


def verify_sorted_order(records: Sequence[SensorRecord]) -> bool:
    """
    Veri kümesinin zaman damgasına göre azalmayan (kronolojik sıralı) olduğunu doğrular.
    Sıralı değilse False döndürür.
    """
    for i in range(1, len(records)):
        if records[i].timestamp_epoch < records[i - 1].timestamp_epoch:
            return False
    return True


def jump_search(
    records: Sequence[SensorRecord],
    target_epoch: int,
    block_size: Optional[int] = None,
) -> SearchResult:
    """
    Sıralı sensör kayıtları üzerinde ayarlanabilir blok boyutlu Jump Search algoritması.

    Zaman Karmaşıklığı : O(n / m + m) -> m = floor(sqrt(n)) seçildiğinde O(sqrt(n))
    Ek Bellek          : O(1)
    Geriye Konumlanma  : En fazla 1 kez (O(1) backward seek) — SD kart sıralı okumaya uygun!
    """
    validate_query_epoch(target_epoch)
    n = len(records)
    m = validate_block_size(block_size, n)

    start_ns = time.perf_counter_ns()

    if n == 0:
        elapsed = time.perf_counter_ns() - start_ns
        return SearchResult(
            algorithm="Jump Search",
            found=False,
            index=-1,
            record=None,
            query_timestamp_epoch=target_epoch,
            block_size=m,
            not_found_reason="EMPTY_DATASET",
            metrics=SearchMetrics(elapsed_ns=elapsed),
        )

    total_steps = 0
    forward_reads = 0
    backward_seeks = 0
    block_jumps = 0
    linear_scans = 0

    prev = 0
    block_end = (m if m < n else n) - 1

    # 1. AŞAMA: İleriye doğru m büyüklüğünde blok sıçramaları
    total_steps += 1
    forward_reads += 1
    block_jumps += 1
    last_idx = block_end
    block_end_ts = records[block_end].timestamp_epoch

    while block_end_ts < target_epoch:
        prev = block_end + 1
        if prev >= n:
            elapsed = time.perf_counter_ns() - start_ns
            return SearchResult(
                algorithm="Jump Search",
                found=False,
                index=-1,
                record=None,
                query_timestamp_epoch=target_epoch,
                block_size=m,
                not_found_reason="AFTER_LAST_RECORD",
                nearest_before=records[n - 1],
                nearest_after=None,
                metrics=SearchMetrics(
                    total_steps=total_steps,
                    forward_reads=forward_reads,
                    backward_seeks=backward_seeks,
                    block_jumps=block_jumps,
                    linear_scans=linear_scans,
                    elapsed_ns=elapsed,
                ),
            )
        nxt = prev + m
        block_end = (nxt if nxt < n else n) - 1
        total_steps += 1
        forward_reads += 1
        block_jumps += 1
        last_idx = block_end
        block_end_ts = records[block_end].timestamp_epoch

    # Tek elemanlı blokta tam eşleşme varsa doğrudan döndür (geri okuma = 0)
    if block_end == prev and block_end_ts == target_epoch:
        elapsed = time.perf_counter_ns() - start_ns
        return SearchResult(
            algorithm="Jump Search",
            found=True,
            index=block_end,
            record=records[block_end],
            query_timestamp_epoch=target_epoch,
            block_size=m,
            metrics=SearchMetrics(
                total_steps=total_steps,
                forward_reads=forward_reads,
                backward_seeks=backward_seeks,
                block_jumps=block_jumps,
                linear_scans=linear_scans,
                elapsed_ns=elapsed,
            ),
        )

    # 2. AŞAMA: Aday bloğun başlangıcına (prev) TEK BİR KEZ konumlan ve ileriye doğru doğrusal tara
    for idx in range(prev, block_end):
        total_steps += 1
        linear_scans += 1
        if idx >= last_idx:
            forward_reads += 1
        else:
            backward_seeks += 1
        last_idx = idx

        curr_ts = records[idx].timestamp_epoch
        if curr_ts == target_epoch:
            elapsed = time.perf_counter_ns() - start_ns
            return SearchResult(
                algorithm="Jump Search",
                found=True,
                index=idx,
                record=records[idx],
                query_timestamp_epoch=target_epoch,
                block_size=m,
                metrics=SearchMetrics(
                    total_steps=total_steps,
                    forward_reads=forward_reads,
                    backward_seeks=backward_seeks,
                    block_jumps=block_jumps,
                    linear_scans=linear_scans,
                    elapsed_ns=elapsed,
                ),
            )

        if curr_ts > target_epoch:
            elapsed = time.perf_counter_ns() - start_ns
            metrics = SearchMetrics(
                total_steps=total_steps,
                forward_reads=forward_reads,
                backward_seeks=backward_seeks,
                block_jumps=block_jumps,
                linear_scans=linear_scans,
                elapsed_ns=elapsed,
            )
            if idx == 0:
                return SearchResult(
                    algorithm="Jump Search",
                    found=False,
                    index=-1,
                    record=None,
                    query_timestamp_epoch=target_epoch,
                    block_size=m,
                    not_found_reason="BEFORE_FIRST_RECORD",
                    nearest_before=None,
                    nearest_after=records[0],
                    metrics=metrics,
                )
            return SearchResult(
                algorithm="Jump Search",
                found=False,
                index=-1,
                record=None,
                query_timestamp_epoch=target_epoch,
                block_size=m,
                not_found_reason="MISSING_INTERVAL_RECORD",
                nearest_before=records[idx - 1],
                nearest_after=records[idx],
                metrics=metrics,
            )

    elapsed = time.perf_counter_ns() - start_ns
    metrics = SearchMetrics(
        total_steps=total_steps,
        forward_reads=forward_reads,
        backward_seeks=backward_seeks,
        block_jumps=block_jumps,
        linear_scans=linear_scans,
        elapsed_ns=elapsed,
    )
    if block_end_ts == target_epoch:
        return SearchResult(
            algorithm="Jump Search",
            found=True,
            index=block_end,
            record=records[block_end],
            query_timestamp_epoch=target_epoch,
            block_size=m,
            metrics=metrics,
        )

    if block_end == 0:
        return SearchResult(
            algorithm="Jump Search",
            found=False,
            index=-1,
            record=None,
            query_timestamp_epoch=target_epoch,
            block_size=m,
            not_found_reason="BEFORE_FIRST_RECORD",
            nearest_before=None,
            nearest_after=records[0],
            metrics=metrics,
        )
    return SearchResult(
        algorithm="Jump Search",
        found=False,
        index=-1,
        record=None,
        query_timestamp_epoch=target_epoch,
        block_size=m,
        not_found_reason="MISSING_INTERVAL_RECORD",
        nearest_before=records[block_end - 1],
        nearest_after=records[block_end],
        metrics=metrics,
    )


def binary_search(
    records: Sequence[SensorRecord],
    target_epoch: int,
) -> SearchResult:
    """
    Sıralı sensör kayıtları üzerinde iteratif Binary Search (İkili Arama) algoritması.

    Zaman Karmaşıklığı : O(log n)
    Ek Bellek          : O(1)
    Geriye Konumlanma  : Ortalama ~0.5 * log2(n), en kötü ~log2(n) kez geriye sıçrama yapar.
    """
    validate_query_epoch(target_epoch)
    n = len(records)

    start_ns = time.perf_counter_ns()

    if n == 0:
        elapsed = time.perf_counter_ns() - start_ns
        return SearchResult(
            algorithm="Binary Search",
            found=False,
            index=-1,
            record=None,
            query_timestamp_epoch=target_epoch,
            block_size=None,
            not_found_reason="EMPTY_DATASET",
            metrics=SearchMetrics(elapsed_ns=elapsed),
        )

    low = 0
    high = n - 1
    last_idx = -1
    found_idx = -1
    total_steps = 0
    forward_reads = 0
    backward_seeks = 0

    while low <= high:
        mid = low + ((high - low) >> 1)
        total_steps += 1
        if last_idx < 0 or mid >= last_idx:
            forward_reads += 1
        else:
            backward_seeks += 1
        last_idx = mid

        mid_ts = records[mid].timestamp_epoch
        if mid_ts == target_epoch:
            found_idx = mid
            high = mid - 1
        elif mid_ts < target_epoch:
            low = mid + 1
        else:
            high = mid - 1

    elapsed = time.perf_counter_ns() - start_ns
    metrics = SearchMetrics(
        total_steps=total_steps,
        forward_reads=forward_reads,
        backward_seeks=backward_seeks,
        elapsed_ns=elapsed,
    )

    if found_idx != -1:
        return SearchResult(
            algorithm="Binary Search",
            found=True,
            index=found_idx,
            record=records[found_idx],
            query_timestamp_epoch=target_epoch,
            block_size=None,
            metrics=metrics,
        )

    if low == 0:
        return SearchResult(
            algorithm="Binary Search",
            found=False,
            index=-1,
            record=None,
            query_timestamp_epoch=target_epoch,
            block_size=None,
            not_found_reason="BEFORE_FIRST_RECORD",
            nearest_before=None,
            nearest_after=records[0],
            metrics=metrics,
        )
    if low >= n:
        return SearchResult(
            algorithm="Binary Search",
            found=False,
            index=-1,
            record=None,
            query_timestamp_epoch=target_epoch,
            block_size=None,
            not_found_reason="AFTER_LAST_RECORD",
            nearest_before=records[n - 1],
            nearest_after=None,
            metrics=metrics,
        )
    return SearchResult(
        algorithm="Binary Search",
        found=False,
        index=-1,
        record=None,
        query_timestamp_epoch=target_epoch,
        block_size=None,
        not_found_reason="MISSING_INTERVAL_RECORD",
        nearest_before=records[low - 1],
        nearest_after=records[low],
        metrics=metrics,
    )


def linear_search(
    records: Sequence[SensorRecord],
    target_epoch: int,
) -> SearchResult:
    """
    Doğruluk referansı ve temel kıyaslama (baseline) için sıralı erken durmalı Linear Search.

    Zaman Karmaşıklığı : O(n)
    Ek Bellek          : O(1)
    Geriye Konumlanma  : 0 (yalnızca ileriye doğru okur, ancak büyük veride çok yavaştır).
    """
    validate_query_epoch(target_epoch)
    n = len(records)

    start_ns = time.perf_counter_ns()

    if n == 0:
        elapsed = time.perf_counter_ns() - start_ns
        return SearchResult(
            algorithm="Linear Search",
            found=False,
            index=-1,
            record=None,
            query_timestamp_epoch=target_epoch,
            not_found_reason="EMPTY_DATASET",
            metrics=SearchMetrics(elapsed_ns=elapsed),
        )

    steps = 0
    for idx in range(n):
        steps += 1
        curr_ts = records[idx].timestamp_epoch
        if curr_ts == target_epoch:
            elapsed = time.perf_counter_ns() - start_ns
            return SearchResult(
                algorithm="Linear Search",
                found=True,
                index=idx,
                record=records[idx],
                query_timestamp_epoch=target_epoch,
                metrics=SearchMetrics(
                    total_steps=steps,
                    forward_reads=steps,
                    backward_seeks=0,
                    linear_scans=steps,
                    elapsed_ns=elapsed,
                ),
            )
        if curr_ts > target_epoch:
            elapsed = time.perf_counter_ns() - start_ns
            metrics = SearchMetrics(
                total_steps=steps,
                forward_reads=steps,
                backward_seeks=0,
                linear_scans=steps,
                elapsed_ns=elapsed,
            )
            if idx == 0:
                return SearchResult(
                    algorithm="Linear Search",
                    found=False,
                    index=-1,
                    record=None,
                    query_timestamp_epoch=target_epoch,
                    not_found_reason="BEFORE_FIRST_RECORD",
                    nearest_before=None,
                    nearest_after=records[0],
                    metrics=metrics,
                )
            return SearchResult(
                algorithm="Linear Search",
                found=False,
                index=-1,
                record=None,
                query_timestamp_epoch=target_epoch,
                not_found_reason="MISSING_INTERVAL_RECORD",
                nearest_before=records[idx - 1],
                nearest_after=records[idx],
                metrics=metrics,
            )

    elapsed = time.perf_counter_ns() - start_ns
    return SearchResult(
        algorithm="Linear Search",
        found=False,
        index=-1,
        record=None,
        query_timestamp_epoch=target_epoch,
        not_found_reason="AFTER_LAST_RECORD",
        nearest_before=records[n - 1],
        nearest_after=None,
        metrics=SearchMetrics(
            total_steps=steps,
            forward_reads=steps,
            backward_seeks=0,
            linear_scans=steps,
            elapsed_ns=elapsed,
        ),
    )
