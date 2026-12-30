"""
Deneysel Analiz, Performans Ölçümü ve Grafik Üretim Modülü.

BLM203 - Veri Yapıları ve Algoritma Analizi (Ödev Kodu: BLM203-50)
Öğrenci: MUHAMMED NUR SANDA (251046008)

Bu modül:
  1. Farklı veri boyutlarında (N = 1.000, 10.000, 100.000, 1.000.000) Jump Search,
     Binary Search ve Linear Search algoritmalarını aynı sorgu kümeleriyle karşılaştırır.
  2. Her koşulu en az 7 kez tekrarlayarak medyan süreyi, çeyrekler açıklığını (IQR),
     standart sapmayı, adım sayılarını, ileri/geri okuma sayılarını ve ek belleği ölçer.
  3. Farklı blok boyutlarında (m) deneysel optimumu belirler ve teorik sqrt(N) ile kıyaslar.
  4. Farklı sorgu konumlarında (baş, orta, son, bulunamayan) davranışları analiz eder.
  5. Rapor ve README için yüksek çözünürlüklü (300 DPI) Türkçe grafikler üretir.
"""

import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from src.data_generator import generate_sensor_dataset
from src.models import SensorRecord
from src.search_algorithms import binary_search, jump_search, linear_search

# Türkçe karakter uyumlu akademik grafik stili
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _build_mixed_queries(
    records: Sequence[SensorRecord],
    num_queries: int = 500,
    hit_ratio: float = 0.80,
    seed: int = 20350,
) -> List[int]:
    """
    Aynı veri kümesi üzerinde tüm algoritmaların adil karşılaştırılması için
    %80 bulunan (rastgele konum) ve %20 bulunamayan (aralık öncesi, içi, sonrası) sorgu listesi üretir.
    """
    rng = random.Random(seed)
    n = len(records)
    queries: List[int] = []
    num_hits = int(num_queries * hit_ratio)
    num_misses = num_queries - num_hits

    for _ in range(num_hits):
        idx = rng.randrange(0, n)
        queries.append(records[idx].timestamp_epoch)

    for i in range(num_misses):
        mode = i % 4
        if mode == 0:
            # Kayıt aralığından önce
            queries.append(max(1, records[0].timestamp_epoch - rng.randint(10, 7200)))
        elif mode == 3:
            # Kayıt aralığından sonra
            queries.append(records[-1].timestamp_epoch + rng.randint(10, 7200))
        else:
            # Kayıt aralığı içinde iki ölçüm arasındaki eksik saniye
            idx = rng.randrange(0, max(1, n - 1))
            queries.append(records[idx].timestamp_epoch + 17)

    rng.shuffle(queries)
    return queries


def _measure_algorithm_batch(
    algo_name: str,
    records: Sequence[SensorRecord],
    queries: Sequence[int],
    block_size: int | None = None,
    repeats: int = 7,
) -> Dict[str, Any]:
    """
    Verilen algoritmayı aynı sorgu paketi üzerinde `repeats` (en az 7) kez çalıştırır;
    medyan süre, standart sapma, IQR, adım istatistikleri ve tepe ek belleği döndürür.
    """
    batch_times_ms: List[float] = []
    total_steps_acc = 0
    forward_acc = 0
    backward_acc = 0
    jumps_acc = 0
    scans_acc = 0
    hits_count = 0

    # Adım ve doğruluk sayaçlarını tam sorgu kümesi üzerinde topla
    for q in queries:
        if algo_name == "Jump Search":
            res = jump_search(records, q, block_size=block_size)
        elif algo_name == "Binary Search":
            res = binary_search(records, q)
        else:
            res = linear_search(records, q)

        total_steps_acc += res.metrics.total_steps
        forward_acc += res.metrics.forward_reads
        backward_acc += res.metrics.backward_seeks
        jumps_acc += res.metrics.block_jumps
        scans_acc += res.metrics.linear_scans
        if res.found:
            hits_count += 1

    # Tepe ek bellek ölçümü (tracemalloc kancası süre ölçümünü yavaşlatmasın diye örneklemde ölçülür)
    sample_queries = queries[:25]
    tracemalloc.start()
    snap_before = tracemalloc.get_traced_memory()[0]
    for q in sample_queries:
        if algo_name == "Jump Search":
            jump_search(records, q, block_size=block_size)
        elif algo_name == "Binary Search":
            binary_search(records, q)
        else:
            linear_search(records, q)
    peak_after = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    aux_memory_bytes = max(64, peak_after - snap_before)

    # Süre ölçümü: her koşul en az `repeats` kez tekrarlanır
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        if algo_name == "Jump Search":
            for q in queries:
                jump_search(records, q, block_size=block_size)
        elif algo_name == "Binary Search":
            for q in queries:
                binary_search(records, q)
        else:
            for q in queries:
                linear_search(records, q)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        batch_times_ms.append(elapsed_ms)

    sorted_t = sorted(batch_times_ms)
    median_batch_ms = statistics.median(sorted_t)
    mean_batch_ms = statistics.mean(sorted_t)
    stdev_batch_ms = statistics.stdev(sorted_t) if len(sorted_t) > 1 else 0.0
    q1 = sorted_t[len(sorted_t) // 4]
    q3 = sorted_t[(3 * len(sorted_t)) // 4]
    iqr_batch_ms = q3 - q1

    q_len = len(queries)
    avg_steps = total_steps_acc / q_len
    avg_forward = forward_acc / q_len
    avg_backward = backward_acc / q_len
    avg_jumps = jumps_acc / q_len
    avg_scans = scans_acc / q_len

    return {
        "algorithm": algo_name,
        "dataset_size": len(records),
        "block_size": block_size,
        "num_queries": q_len,
        "repeats": repeats,
        "hits_count": hits_count,
        "median_batch_ms": round(median_batch_ms, 4),
        "mean_batch_ms": round(mean_batch_ms, 4),
        "stdev_batch_ms": round(stdev_batch_ms, 4),
        "iqr_batch_ms": round(iqr_batch_ms, 4),
        "min_batch_ms": round(sorted_t[0], 4),
        "max_batch_ms": round(sorted_t[-1], 4),
        "median_per_query_us": round((median_batch_ms * 1000.0) / q_len, 4),
        "avg_total_steps": round(avg_steps, 2),
        "avg_forward_reads": round(avg_forward, 2),
        "avg_backward_seeks": round(avg_backward, 2),
        "avg_block_jumps": round(avg_jumps, 2),
        "avg_linear_scans": round(avg_scans, 2),
        "weighted_sd_cost_a15": round(avg_forward + 15.0 * avg_backward, 2),
        "aux_memory_kb": round(aux_memory_bytes / 1024.0, 2),
    }


def run_all_experiments(output_dir: Path) -> Dict[str, Any]:
    """Tüm deney senaryolarını çalıştırır, JSON olarak kaydeder ve grafikleri üretir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    datasets: Dict[int, List[SensorRecord]] = {}
    for n in (1_000, 10_000, 100_000, 1_000_000):
        datasets[n] = generate_sensor_dataset(num_records=n, seed=20350)

    # -------------------------------------------------------------------------
    # DENEY 1: Veri Boyutu (N) Karşılaştırması (500 sorgu x 7 tekrar)
    # -------------------------------------------------------------------------
    exp1_size_results: List[Dict[str, Any]] = []
    for n in (1_000, 10_000, 100_000, 1_000_000):
        recs = datasets[n]
        queries = _build_mixed_queries(recs, num_queries=500, seed=20350 + n)
        opt_m = math.isqrt(n)

        res_jump = _measure_algorithm_batch("Jump Search", recs, queries, block_size=opt_m, repeats=7)
        res_bin = _measure_algorithm_batch("Binary Search", recs, queries, block_size=None, repeats=7)
        exp1_size_results.append(res_jump)
        exp1_size_results.append(res_bin)

        # Linear Search referansını 1.000, 10.000 ve 100.000 boyutlarında ölç
        if n <= 100_000:
            lin_repeats = 7 if n <= 10_000 else 5
            res_lin = _measure_algorithm_batch("Linear Search", recs, queries, block_size=None, repeats=lin_repeats)
            exp1_size_results.append(res_lin)

    # -------------------------------------------------------------------------
    # DENEY 2: Blok Boyutu (m) Optimizasyonu (N = 100.000 ve N = 1.000.000)
    # -------------------------------------------------------------------------
    exp2_block_100k: List[Dict[str, Any]] = []
    queries_100k = _build_mixed_queries(datasets[100_000], num_queries=500, hit_ratio=1.0, seed=99100)
    block_candidates_100k = [16, 32, 64, 128, 200, 316, 500, 1000, 2000, 4000, 8000, 16000]
    for m in block_candidates_100k:
        stats = _measure_algorithm_batch("Jump Search", datasets[100_000], queries_100k, block_size=m, repeats=7)
        stats["theoretical_avg_steps"] = round((100_000 / (2.0 * m)) + (m / 2.0), 2)
        exp2_block_100k.append(stats)

    exp2_block_1m: List[Dict[str, Any]] = []
    queries_1m = _build_mixed_queries(datasets[1_000_000], num_queries=400, hit_ratio=1.0, seed=99999)
    block_candidates_1m = [32, 64, 128, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000]
    for m in block_candidates_1m:
        stats = _measure_algorithm_batch("Jump Search", datasets[1_000_000], queries_1m, block_size=m, repeats=7)
        stats["theoretical_avg_steps"] = round((1_000_000 / (2.0 * m)) + (m / 2.0), 2)
        exp2_block_1m.append(stats)

    # -------------------------------------------------------------------------
    # DENEY 3: Sorgu Konumu ve Bulunamayan Sorgu Davranışı (N = 100.000, m = 316)
    # -------------------------------------------------------------------------
    recs_100k = datasets[100_000]
    rng = random.Random(20350)
    position_groups = {
        "Baş Bölge (%0-%5)": [recs_100k[rng.randrange(0, 5_000)].timestamp_epoch for _ in range(300)],
        "İlk Çeyrek (%20-%30)": [recs_100k[rng.randrange(20_000, 30_000)].timestamp_epoch for _ in range(300)],
        "Orta Bölge (%45-%55)": [recs_100k[rng.randrange(45_000, 55_000)].timestamp_epoch for _ in range(300)],
        "Son Bölge (%95-%100)": [recs_100k[rng.randrange(95_000, 100_000)].timestamp_epoch for _ in range(300)],
        "Yok (İlk Kayıt Öncesi)": [recs_100k[0].timestamp_epoch - rng.randint(10, 5000) for _ in range(300)],
        "Yok (Aralık İçi Eksik)": [recs_100k[rng.randrange(0, 99_999)].timestamp_epoch + 19 for _ in range(300)],
        "Yok (Son Kayıt Sonrası)": [recs_100k[-1].timestamp_epoch + rng.randint(10, 5000) for _ in range(300)],
    }

    exp3_position_results: List[Dict[str, Any]] = []
    for label, q_list in position_groups.items():
        j_stat = _measure_algorithm_batch("Jump Search", recs_100k, q_list, block_size=316, repeats=7)
        b_stat = _measure_algorithm_batch("Binary Search", recs_100k, q_list, block_size=None, repeats=7)
        j_stat["position_label"] = label
        b_stat["position_label"] = label
        exp3_position_results.append(j_stat)
        exp3_position_results.append(b_stat)

    # -------------------------------------------------------------------------
    # DENEY 4: SD Kart Geri Okuma Ceza Katsayısı (alpha) Analizi (N = 10.000)
    # -------------------------------------------------------------------------
    recs_10k = datasets[10_000]
    q_10k = _build_mixed_queries(recs_10k, num_queries=500, hit_ratio=0.85, seed=10010)
    j10k = _measure_algorithm_batch("Jump Search", recs_10k, q_10k, block_size=100, repeats=7)
    b10k = _measure_algorithm_batch("Binary Search", recs_10k, q_10k, block_size=None, repeats=7)

    exp4_sd_penalty: List[Dict[str, Any]] = []
    for alpha in (1, 5, 10, 15, 25, 40, 60):
        j_cost = round(j10k["avg_forward_reads"] + alpha * j10k["avg_backward_seeks"], 2)
        b_cost = round(b10k["avg_forward_reads"] + alpha * b10k["avg_backward_seeks"], 2)
        exp4_sd_penalty.append({
            "alpha_backward_penalty": alpha,
            "jump_sd_cost_n10k": j_cost,
            "binary_sd_cost_n10k": b_cost,
        })

    summary = {
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "machine": platform.machine(),
        },
        "exp1_dataset_sizes": exp1_size_results,
        "exp2_block_sizes_100k": exp2_block_100k,
        "exp2_block_sizes_1m": exp2_block_1m,
        "exp3_query_positions_100k": exp3_position_results,
        "exp4_sd_penalty_10k": exp4_sd_penalty,
    }

    json_path = output_dir / "experiment_results.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Grafikleri üret
    generate_architecture_diagram(figures_dir / "fig1_architecture_flow.png")
    generate_size_comparison_chart(exp1_size_results, figures_dir / "fig4_dataset_size_comparison.png")
    generate_block_optimization_chart(
        exp2_block_100k, exp2_block_1m, figures_dir / "fig5_block_size_optimization.png"
    )
    generate_position_and_sdcost_chart(
        exp3_position_results, exp4_sd_penalty, figures_dir / "fig6_query_position_and_sd_cost.png"
    )

    return summary


def generate_architecture_diagram(save_path: Path) -> None:
    """Rapor Bölüm 4 için sistem mimarisi ve Jump Search SD kart çalışma akışı diyagramı üretir."""
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    ax.text(
        6.0,
        5.62,
        "SmartAgri-JumpSearch Sistem Mimarisi ve SD Kart Arama Akışı",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#1B4332",
    )

    boxes = [
        (0.4, 3.6, 2.4, 1.45, "#D8F3DC", "#2D6A4F", "1. Sensör Katmanı\n(SD Kart Kayıtları)",
         "• Nem & Sıcaklık Serisi\n• Kronolojik Sıralı CSV/RAM\n• Sıralılık Denetimi"),
        (3.4, 3.6, 2.4, 1.45, "#E0FBFC", "#005F73", "2. Sorgu & Doğrulama\nKatmanı (CLI)",
         "• Tarih/Saat Ayrıştırıcı\n• Blok Boyutu (m) Kontrolü\n• Sınır Durum Filtresi"),
        (6.4, 3.6, 2.5, 1.45, "#FFF3B0", "#9E2A2B", "3. Arama Motoru\n(Sıfırdan Kodlanan)",
         "• Jump Search (Ayarlı m)\n• Binary Search (Referans)\n• İleri/Geri Adım Sayacı"),
        (9.45, 3.6, 2.2, 1.45, "#EDE7F6", "#4A148C", "4. Çıktı & Analiz\nRaporlayıcı",
         "• Nem/Sulama Sonucu\n• Bulunamadı Sözleşmesi\n• Süre & Adım Grafikleri"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="center", fontsize=9.6, fontweight="bold", color=ec)
        ax.text(x + 0.12, y + 0.44, body, ha="left", va="center", fontsize=8.1, color="#1F2937")

    for x_start, x_end in ((2.92, 3.28), (5.92, 6.28), (9.02, 9.33)):
        ax.annotate(
            "", xy=(x_end, 4.32), xytext=(x_start, 4.32),
            arrowprops=dict(arrowstyle="->", lw=2.0, color="#374151")
        )

    # Alt kutu: Jump Search SD Kart blok sıçrama gösterimi
    panel = patches.FancyBboxPatch(
        (0.5, 0.32), 11.0, 2.75, boxstyle="round,pad=0.12,rounding_size=0.15",
        facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.3
    )
    ax.add_patch(panel)
    ax.text(
        6.0, 2.86,
        "SD Kart Sıralı Bellek Üzerinde Jump Search İki Aşamalı Erişim Modeli (En Fazla 1 Geri Konumlanma)",
        ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F172A"
    )

    cell_labels = [
        ("08:00", "#E2E8F0"), ("08:01", "#E2E8F0"), ("08:02", "#BBF7D0"),
        ("08:03", "#E2E8F0"), ("08:04", "#E2E8F0"), ("08:05", "#BBF7D0"),
        ("08:06\n(prev)", "#FEF08A"), ("08:07\nHEDEF", "#FCA5A5"), ("08:08\n(>hedef)", "#93C5FD"),
        ("08:09", "#F1F5F9"),
    ]
    start_x = 0.85
    cell_w = 0.98
    for i, (lbl, col) in enumerate(cell_labels):
        cx = start_x + i * 1.03
        cbox = patches.Rectangle((cx, 1.32), cell_w, 0.72, facecolor=col, edgecolor="#334155", linewidth=1.1)
        ax.add_patch(cbox)
        ax.text(cx + cell_w / 2, 1.68, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")
        ax.text(cx + cell_w / 2, 1.15, f"idx={i}", ha="center", va="center", fontsize=7.2, color="#475569")

    # Blok sıçrama okları (m=3): idx 2 -> idx 5 -> idx 8
    for i1, i2, txt in ((2, 5, "1. Blok Sıçrama (+m)"), (5, 8, "2. Blok Sıçrama (+m)")):
        x1 = start_x + i1 * 1.03 + cell_w / 2
        x2 = start_x + i2 * 1.03 + cell_w / 2
        ax.annotate(
            "", xy=(x2, 2.08), xytext=(x1, 2.08),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.20", lw=1.8, color="#15803D")
        )
        ax.text((x1 + x2) / 2, 2.55, txt, ha="center", va="center", fontsize=7.8, color="#15803D", fontweight="bold")

    # Tek geri konumlanma: idx 8 -> idx 6 ve ileri tarama idx 6 -> idx 7
    x8 = start_x + 8 * 1.03 + cell_w / 2
    x6 = start_x + 6 * 1.03 + cell_w / 2
    x7 = start_x + 7 * 1.03 + cell_w / 2
    ax.annotate(
        "", xy=(x6, 0.96), xytext=(x8, 0.96),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.22", lw=1.7, color="#DC2626", ls="--")
    )
    ax.text((x6 + x8) / 2, 0.48, "Tek Geri Konumlanma (idx 8 → prev=6)", ha="center", va="center",
            fontsize=7.7, color="#DC2626", fontweight="bold")
    ax.annotate(
        "", xy=(x7, 1.30), xytext=(x6 + 0.15, 1.30),
        arrowprops=dict(arrowstyle="->", lw=1.8, color="#1D4ED8")
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_size_comparison_chart(exp1_results: List[Dict[str, Any]], save_path: Path) -> None:
    """Veri boyutu (N) değiştikçe adım sayısı, medyan süre ve geri okuma sayısını karşılaştırır."""
    sizes = [1_000, 10_000, 100_000, 1_000_000]
    size_labels = ["1.000", "10.000", "100.000", "1.000.000"]

    jump_rows = [r for r in exp1_results if r["algorithm"] == "Jump Search"]
    bin_rows = [r for r in exp1_results if r["algorithm"] == "Binary Search"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=300)

    # Panel 1: Ortalama Toplam Adım Sayısı (Log ölçek)
    axes[0].plot(size_labels, [r["avg_total_steps"] for r in jump_rows], "o-", lw=2.2, color="#2D6A4F", label="Jump Search (m=√N)")
    axes[0].plot(size_labels, [r["avg_total_steps"] for r in bin_rows], "s--", lw=2.2, color="#1D4ED8", label="Binary Search")
    axes[0].set_yscale("log")
    axes[0].set_title("a) Ortalama Adım Sayısı (Log Ölçek)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Kayıt Sayısı (N)")
    axes[0].set_ylabel("Sorgu Başına Ortalama Adım")
    axes[0].grid(True, alpha=0.35, linestyle="--")
    axes[0].legend(fontsize=8.5)

    # Panel 2: 500 Sorgu Medyan Çalışma Süresi (ms) + IQR hata çubuğu
    axes[1].errorbar(
        size_labels,
        [r["median_batch_ms"] for r in jump_rows],
        yerr=[r["iqr_batch_ms"] for r in jump_rows],
        fmt="o-", lw=2.2, capsize=4, color="#2D6A4F", label="Jump Search (Medyan ± IQR)"
    )
    axes[1].errorbar(
        size_labels,
        [r["median_batch_ms"] for r in bin_rows],
        yerr=[r["iqr_batch_ms"] for r in bin_rows],
        fmt="s--", lw=2.2, capsize=4, color="#1D4ED8", label="Binary Search (Medyan ± IQR)"
    )
    axes[1].set_yscale("log")
    axes[1].set_title("b) 500 Sorgu Medyan Süresi (7 Tekrar)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Kayıt Sayısı (N)")
    axes[1].set_ylabel("Medyan Toplam Süre (ms, Log)")
    axes[1].grid(True, alpha=0.35, linestyle="--")
    axes[1].legend(fontsize=8.5)

    # Panel 3: Ortalama Geriye Doğru Konumlanma (Backward Seeks)
    x_pos = range(len(sizes))
    w = 0.35
    axes[2].bar([p - w / 2 for p in x_pos], [r["avg_backward_seeks"] for r in jump_rows], width=w, color="#40916C", label="Jump Search (≤ 1)")
    axes[2].bar([p + w / 2 for p in x_pos], [r["avg_backward_seeks"] for r in bin_rows], width=w, color="#E63946", label="Binary Search (~0.5 log₂N)")
    axes[2].set_xticks(list(x_pos))
    axes[2].set_xticklabels(size_labels)
    axes[2].set_title("c) SD Kart Geriye Konumlanma Sayısı", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Kayıt Sayısı (N)")
    axes[2].set_ylabel("Sorgu Başına Geri Okuma Adedi")
    axes[2].grid(True, axis="y", alpha=0.35, linestyle="--")
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Veri Boyutuna (N) Göre Jump Search ve Binary Search Performans Analizi", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_block_optimization_chart(
    block_100k: List[Dict[str, Any]],
    block_1m: List[Dict[str, Any]],
    save_path: Path,
) -> None:
    """Blok boyutu (m) değişiminin adım bileşenlerine ve çalışma süresine etkisini çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=300)

    m_100k = [r["block_size"] for r in block_100k]
    axes[0].plot(m_100k, [r["avg_total_steps"] for r in block_100k], "o-", lw=2.3, color="#1B4332", label="Deneysel Toplam Adım")
    axes[0].plot(m_100k, [r["theoretical_avg_steps"] for r in block_100k], "k:", lw=1.8, label="Teorik: N/(2m) + m/2")
    axes[0].plot(m_100k, [r["avg_block_jumps"] for r in block_100k], "^--", lw=1.5, color="#0077B6", label="Blok Sıçrama Adımı")
    axes[0].plot(m_100k, [r["avg_linear_scans"] for r in block_100k], "v--", lw=1.5, color="#D62828", label="Blok İçi Doğrusal Adım")
    axes[0].axvline(316, color="#E76F51", linestyle="-.", lw=1.6, label="Teorik Optimum m*=√N=316")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_title("a) N = 100.000 İçin Blok Boyutu – Adım Analizi", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Blok Boyutu m (Log₂ Ölçek)")
    axes[0].set_ylabel("Sorgu Başına Ortalama Adım (Log)")
    axes[0].grid(True, alpha=0.35, linestyle="--")
    axes[0].legend(fontsize=8.0)

    m_1m = [r["block_size"] for r in block_1m]
    axes[1].plot(m_1m, [r["median_per_query_us"] for r in block_1m], "s-", lw=2.2, color="#6A040F", label="N=1.000.000 Sorgu Süresi (µs)")
    axes[1].axvline(1000, color="#2A9D8F", linestyle="-.", lw=1.7, label="N=1M Teorik m*=√N=1.000")
    ax2 = axes[1].twinx()
    ax2.plot(m_100k, [r["median_per_query_us"] for r in block_100k], "o--", lw=2.0, color="#1D4ED8", label="N=100.000 Sorgu Süresi (µs)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_title("b) Blok Boyutuna Göre Medyan Sorgu Süresi (µs)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Blok Boyutu m (Log₂ Ölçek)")
    axes[1].set_ylabel("N = 1.000.000 Medyan Süre (µs)", color="#6A040F")
    ax2.set_ylabel("N = 100.000 Medyan Süre (µs)", color="#1D4ED8")
    axes[1].grid(True, alpha=0.35, linestyle="--")

    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, fontsize=8.0, loc="upper center")

    fig.suptitle("Jump Search Blok Boyutu (m) Optimizasyonu ve Teorik Model Doğrulaması", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_position_and_sdcost_chart(
    pos_results: List[Dict[str, Any]],
    sd_penalty_results: List[Dict[str, Any]],
    save_path: Path,
) -> None:
    """Sorgu konumu etkisini ve SD kart asimetrik geri okuma ceza analizini görselleştirir."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=300)

    labels = []
    j_steps = []
    b_steps = []
    for r in pos_results:
        if r["algorithm"] == "Jump Search":
            labels.append(r["position_label"])
            j_steps.append(r["avg_total_steps"])
        else:
            b_steps.append(r["avg_total_steps"])

    x = list(range(len(labels)))
    w = 0.36
    axes[0].bar([i - w / 2 for i in x], j_steps, width=w, color="#2D6A4F", label="Jump Search (m=316)")
    axes[0].bar([i + w / 2 for i in x], b_steps, width=w, color="#1D4ED8", label="Binary Search")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=24, ha="right", fontsize=8.2)
    axes[0].set_yscale("log")
    axes[0].set_title("a) Sorgu Konumuna Göre Adım Sayısı (N = 100.000)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Ortalama Adım Sayısı (Log Ölçek)")
    axes[0].grid(True, axis="y", alpha=0.35, linestyle="--")
    axes[0].legend(fontsize=8.5)

    alphas = [r["alpha_backward_penalty"] for r in sd_penalty_results]
    axes[1].plot(alphas, [r["jump_sd_cost_n10k"] for r in sd_penalty_results], "o-", lw=2.3, color="#2D6A4F", label="Jump Search (N=10.000, m=100)")
    axes[1].plot(alphas, [r["binary_sd_cost_n10k"] for r in sd_penalty_results], "s--", lw=2.3, color="#E63946", label="Binary Search (N=10.000)")
    axes[1].set_title("b) SD Kart Geri Okuma Cezasına (α) Göre Ağırlıklı G/Ç Maliyeti", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Geri Okuma / İleri Okuma Maliyet Oranı (α)")
    axes[1].set_ylabel("Ağırlıklı SD Kart Maliyeti (İleri + α·Geri)")
    axes[1].grid(True, alpha=0.35, linestyle="--")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Sorgu Konumu Analizi ve SD Kart Asimetrik Okuma Maliyeti Karşılaştırması", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
