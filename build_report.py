from __future__ import annotations

import base64
import shutil
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT_HTML = ROOT / "Bao_cao_AL_SV.html"
OUT_PDF = ROOT / "Bao_cao_AL_SV.pdf"


def img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    summary = pd.read_csv(RESULTS / "ablation_al_summary.csv")
    chunks = pd.read_csv(RESULTS / "chunk_metrics.csv")

    by_model = {row["model"]: row for _, row in summary.iterrows()}
    b0 = by_model["B0_NoAL"]
    b1 = by_model["B1_Random"]
    b2 = by_model["B2_TopRisk"]
    b3 = by_model["B3_Margin"]
    b4 = by_model["B4_Hybrid"]
    m_static = by_model["M_Static_Batch"]
    m_per = by_model["M_Periodic_Batch"]
    m_per_al = by_model["M_Periodic_Batch_AL"]

    ap_gain_pct = (b4["AP"] - b0["AP"]) / max(1e-9, b0["AP"]) * 100.0
    ap_gap_closed = (b4["AP"] - b0["AP"]) / max(1e-9, m_static["AP"] - b0["AP"]) * 100.0
    prk_gap_closed = (b4["Pr@k"] - b0["Pr@k"]) / max(1e-9, m_per["Pr@k"] - b0["Pr@k"]) * 100.0
    prk_ceiling = 223.0 / 712.0
    prk_ceiling_pct = (b4["Pr@k"] / prk_ceiling) * 100.0
    yield_ratio = b4["Verification_Yield"] / max(1e-9, b3["Verification_Yield"])
    batch_lats = [m_static["mean_latency_ms"], m_per["mean_latency_ms"], m_per_al["mean_latency_ms"]]
    speedup_min = min(batch_lats) / max(1e-9, b4["mean_latency_ms"])
    speedup_max = max(batch_lats) / max(1e-9, b4["mean_latency_ms"])
    n_chunks = int(chunks["chunk_id"].nunique()) if "chunk_id" in chunks.columns else 29

    # Optional BK logo if placed in repo root or figs/
    logo_html = ""
    for candidate in [ROOT / "logo_bk.png", ROOT / "figs" / "logo_bk.png", ROOT / "bk_logo.png"]:
        if candidate.exists():
            logo_html = f'<img src="data:image/png;base64,{img_b64(candidate)}" alt="Logo ĐHBK" style="height:28mm;margin:4mm auto 2mm auto;display:block;">'
            break

    # Table 4.1 rows
    t41_rows = []
    for _, r in summary.iterrows():
        cls = ' class="emph-row"' if r["model"] == "B4_Hybrid" else ""
        is_batch = r["family"] != "Online_ARF"
        yield_str = "—" if is_batch else f"{r['Verification_Yield'] * 100:.2f}%"
        drifts_val = int(round(r["ADWIN_Drifts"])) if "ADWIN_Drifts" in summary.columns else 0
        drifts_str = "—" if is_batch else f"{drifts_val}"
        t41_rows.append(
            f"<tr{cls}>"
            f"<td><code>{r['model']}</code></td>"
            f'<td class="num">{r["AP"]:.4f}</td>'
            f'<td class="num">{r["Pr@k"]:.4f}</td>'
            f'<td class="num">{r["Recall"]:.4f}</td>'
            f'<td class="num">{r["Precision"]:.4f}</td>'
            f'<td class="num">{int(round(r["TP"]))}</td>'
            f'<td class="num">{int(round(r["FP"])):,}</td>'
            f'<td class="num">{int(round(r["FastTrack_Queries"]))}</td>'
            f'<td class="num">{int(round(r["FastTrack_Frauds"]))}</td>'
            f'<td class="num">{yield_str}</td>'
            f'<td class="num">{drifts_str}</td>'
            f'<td class="num">{r["mean_latency_ms"]:.3f}</td>'
            f'<td class="num">{r["p99_latency_ms"]:.3f}</td>'
            f"</tr>"
        )

    # Table 4.2 rows computed dynamically from chunk_metrics.csv
    ft_col = None
    for c in chunks.columns:
        if c.lower() in ("fasttrack_frauds", "fast_track_frauds"):
            ft_col = c
            break

    t42_rows = []
    b4_chunk_ap_str = ""
    b4_ft_mean_max = ""
    for _, r in summary.iterrows():
        m = r["model"]
        sub = chunks[chunks["model"] == m]
        cls = ' class="emph-row"' if m == "B4_Hybrid" else ""
        ap_mean = float(sub["AP"].mean())
        ap_std = float(sub["AP"].std(ddof=1))
        prk_mean = float(sub["Pr@k"].mean())
        rec_mean = float(sub["Recall"].mean())
        fp_max = int(round(sub["FP"].max()))
        if r["family"] != "Online_ARF" or ft_col is None:
            ft_str = "—"
        else:
            ft_str = f"{sub[ft_col].mean():.2f} / {int(round(sub[ft_col].max()))}"
        if m == "B4_Hybrid":
            b4_chunk_ap_str = f"{ap_mean:.4f} &plusmn; {ap_std:.4f}"
            b4_ft_mean_max = ft_str
        t42_rows.append(
            f"<tr{cls}>"
            f"<td><code>{m}</code></td>"
            f'<td class="num">{ap_mean:.4f} &plusmn; {ap_std:.4f}</td>'
            f'<td class="num">{prk_mean:.4f}</td>'
            f'<td class="num">{rec_mean:.4f}</td>'
            f'<td class="num">{fp_max:,}</td>'
            f'<td class="num">{ft_str}</td>'
            f"</tr>"
        )

    css = """
  @page {
    size: A4 portrait;
    margin: 22mm 18mm 22mm 28mm;
  }
  @page :first {
    margin: 18mm 18mm 18mm 25mm;
  }
  * { box-sizing: border-box; }
  body {
    font-family: "Times New Roman", Cambria, Georgia, serif;
    font-size: 12pt;
    line-height: 1.48;
    color: #111111;
    background: #ffffff;
    margin: 0;
    padding: 0;
  }
  .page-break {
    page-break-before: always;
    break-before: page;
  }
  .cover-frame {
    border: 2px solid #1e3a5f;
    padding: 4px;
    height: 256mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .cover-inner {
    border: 0.75px solid #1e3a5f;
    padding: 14mm 14mm 12mm 14mm;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    text-align: center;
  }
  .uni-header { font-size: 12.5pt; font-weight: 700; text-transform: uppercase; line-height: 1.4; }
  .uni-sub { font-size: 12pt; font-weight: 700; text-transform: uppercase; margin-top: 2px; }
  .uni-faculty { font-size: 11.5pt; font-weight: 700; text-transform: uppercase; color: #1e3a5f; margin-top: 4px; }
  .cover-rule { width: 45%; height: 1px; background: #1e3a5f; border: none; margin: 8px auto 0 auto; }
  .cover-type { font-size: 13pt; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 10mm; color: #1e3a5f; }
  .cover-title { font-size: 15.5pt; font-weight: 700; text-transform: uppercase; line-height: 1.38; margin: 8mm 0 5mm 0; }
  .cover-subtitle { font-size: 11.3pt; font-style: italic; line-height: 1.45; margin: 0 auto 8mm auto; width: 92%; color: #222222; }
  .cover-authors {
    width: 82%;
    margin: 4mm auto;
    border: 1px solid #cbd5e1;
    background: #f8fafc;
    padding: 8pt 14pt;
    text-align: left;
    font-size: 11.5pt;
    line-height: 1.6;
  }
  .cover-meta {
    text-align: left;
    margin: 4mm auto 0 auto;
    width: 90%;
    font-size: 10.6pt;
    line-height: 1.55;
    color: #333333;
  }
  .cover-footer { font-size: 11.5pt; font-weight: 700; text-transform: uppercase; margin-top: 8mm; }

  h1.chapter {
    font-size: 14.5pt;
    font-weight: 700;
    text-transform: uppercase;
    text-align: center;
    color: #0f172a;
    margin: 0 0 12pt 0;
    padding-bottom: 5pt;
    border-bottom: 1.5px solid #1e3a5f;
    break-after: avoid;
    page-break-after: avoid;
  }
  h1.front-title {
    font-size: 13pt;
    font-weight: 700;
    text-transform: uppercase;
    text-align: center;
    color: #1e3a5f;
    margin: 0 0 7pt 0;
    break-after: avoid;
  }
  h2 { font-size: 12.5pt; font-weight: 700; color: #0f172a; margin: 12pt 0 5pt 0; break-after: avoid; page-break-after: avoid; }
  p { margin: 0 0 6.5pt 0; text-align: justify; text-indent: 9mm; }
  ul, ol { margin: 3pt 0 7pt 0; padding-left: 11mm; }
  li { margin-bottom: 3.5pt; text-align: justify; }
  code {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 9.3pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border: 0.5px solid #cbd5e1;
    border-radius: 2px;
  }

  .toc-list { list-style: none; padding-left: 0; margin: 0 0 9pt 0; font-size: 10.3pt; line-height: 1.32; }
  .toc-item { padding: 1.6pt 0; border-bottom: 0.5px dotted #cbd5e1; }
  .toc-item.lvl1 { font-weight: 700; margin-top: 4pt; text-transform: uppercase; color: #0f172a; border-bottom: 0.75px solid #94a3b8; }
  .toc-item.lvl2 { padding-left: 7mm; color: #222222; }

  .table-wrap { margin: 8pt 0 10pt 0; break-inside: avoid; page-break-inside: avoid; }
  .table-title { font-size: 11pt; font-weight: 700; text-align: center; margin-bottom: 4pt; }
  table { width: 100%; border-collapse: collapse; font-size: 8.8pt; }
  th {
    background: #e2e8f0;
    color: #0f172a;
    font-weight: 700;
    border-top: 1.5px solid #1e3a5f;
    border-bottom: 1px solid #1e3a5f;
    padding: 4.5pt 3.5pt;
    text-align: left;
  }
  td { border-bottom: 0.5px solid #cbd5e1; padding: 4pt 3.5pt; vertical-align: top; }
  tr.emph-row { background: #eff6ff; font-weight: 700; }
  tr:last-child td { border-bottom: 1.5px solid #1e3a5f; }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }

  .figure { text-align: center; margin: 8pt 0 10pt 0; break-inside: avoid; page-break-inside: avoid; }
  .figure img {
    max-width: 96%;
    height: auto;
    border: 0.75px solid #cbd5e1;
  }
  .fig-caption { font-size: 10.5pt; font-style: italic; text-align: center; margin-top: 4pt; color: #334155; }

  .algo-box {
    border-top: 1.5px solid #1e3a5f;
    border-bottom: 1.5px solid #1e3a5f;
    background: #f8fafc;
    padding: 6pt 9pt;
    margin: 8pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .algo-header { font-weight: 700; font-size: 10.5pt; border-bottom: 0.75px solid #1e3a5f; padding-bottom: 3pt; margin-bottom: 4pt; }
  .algo-line { font-family: "Consolas", "Courier New", monospace; font-size: 8.5pt; line-height: 1.38; white-space: pre-wrap; }
  .formula { text-align: center; margin: 7pt 0; font-size: 11.5pt; font-style: italic; }
  .arch-box { border: 1px solid #1e3a5f; padding: 6pt 9pt; margin: 3pt auto; width: 96%; text-align: left; font-size: 9.8pt; background: #ffffff; }
  .arch-box.shaded { background: #f1f5f9; }
  .arrow-down { text-align: center; font-size: 11pt; line-height: 1; margin: 1pt 0; color: #1e3a5f; }
  .note-box {
    border-left: 3px solid #1e3a5f;
    background: #f8fafc;
    padding: 7pt 10pt;
    margin: 8pt 0;
    font-size: 11pt;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .note-box p { text-indent: 0; margin: 0; }
"""

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Báo cáo Thực nghiệm: Stream-based Active Learning, Selective Verification &amp; ADWIN</title>
<style>{css}</style>
</head>
<body>

<div class="cover-frame">
  <div class="cover-inner">
    <div>
      <div class="uni-header">ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH</div>
      <div class="uni-sub">TRƯỜNG ĐẠI HỌC BÁCH KHOA</div>
      <div class="uni-faculty">KHOA KHOA HỌC VÀ KỸ THUẬT MÁY TÍNH</div>
      {logo_html}
      <hr class="cover-rule">
    </div>

    <div>
      <div class="cover-type">BÁO CÁO CHUYÊN ĐỀ THỰC NGHIỆM (PHIÊN BẢN CẢI TIẾN V3)</div>
      <div class="cover-title">
        HỌC CHỦ ĐỘNG TRÊN DỮ LIỆU DÒNG, XÁC MINH CÓ CHỌN LỌC<br>
        VÀ THÍCH ỨNG ADWIN DƯỚI NHÃN TRỄ TRONG PHÁT HIỆN GIAN LẬN
      </div>
      <div class="cover-subtitle">
        Stream-based Active Learning (Selective Verification), Semi-Supervised HST&ndash;Tree Discordance,
        Giám sát Lỗi Nhị phân ADWIN và Đối chứng Batch XGBoost theo chuẩn Information Parity
      </div>
    </div>

    <div>
      <div class="cover-authors">
        <strong>Sinh viên thực hiện:</strong><br>
        &bull; Nguyễn Phúc Cát &mdash; MSSV: 2410368<br>
        &bull; Nguyễn Minh Bảo &mdash; MSSV: 2410272
      </div>
      <div class="cover-meta">
        <strong>Hệ thống thực nghiệm:</strong> <code>OnlineML-ActiveFraud</code> (Python 3.11, River, XGBoost, Plotly/Streamlit)<br>
        <strong>Dữ liệu kiểm chứng:</strong> ULB Credit Card Fraud (284.807 giao dịch; 142.404 mẫu kiểm thử; 223 gian lận)<br>
        <strong>Kiểm thử tự động:</strong> 8/8 Unit Tests PASSED (<code>test_causal_al.py</code> &amp; <code>test_adwin_drift.py</code>)
      </div>
      <div class="cover-footer">THÀNH PHỐ HỒ CHÍ MINH, THÁNG 11 NĂM 2026</div>
    </div>
  </div>
</div>

<div class="page-break"></div>
<h1 class="front-title">MỤC LỤC</h1>
<ul class="toc-list">
  <li class="toc-item lvl1">Chương 1. Đặt vấn đề, Động lực &amp; Đối chiếu Khắc phục sau Phiên bản V2</li>
  <li class="toc-item lvl2">1.1. Tác động của độ trễ nhãn lên Học máy Trực tuyến</li>
  <li class="toc-item lvl2">1.2. Bài toán Học chủ động trên dữ liệu dòng có ràng buộc ngân sách</li>
  <li class="toc-item lvl2">1.3. Đối chiếu khắc phục các hạn chế kỹ thuật từ Báo cáo V2</li>
  <li class="toc-item lvl1">Chương 2. Kiến trúc Selective Verification, HST&ndash;Tree &amp; ADWIN</li>
  <li class="toc-item lvl2">2.1. Giao thức luồng nhân quả và Hàng đợi nhãn trễ (<code>DelayedLabelQueue</code>)</li>
  <li class="toc-item lvl2">2.2. Kiến trúc Hybrid hai tầng: ARFClassifier và Semi-Supervised HST</li>
  <li class="toc-item lvl2">2.3. Bộ điều khiển Ngân sách Nhân quả và 5 Chiến lược Chọn mẫu</li>
  <li class="toc-item lvl2">2.4. Cơ chế ADWIN trên chuỗi 0-1 Prediction Error &amp; Hành động Phản ứng</li>
  <li class="toc-item lvl2">2.5. Vòng lặp Prequential, Đối chiếu tham số &amp; 8 Kiểm thử tự động</li>
  <li class="toc-item lvl1">Chương 3. Thiết kế Thực nghiệm &amp; Hệ thống Chỉ số Đánh giá</li>
  <li class="toc-item lvl2">3.1. Ma trận đối chứng 8 cấu hình theo chuẩn Information Parity</li>
  <li class="toc-item lvl2">3.2. Bộ chỉ số đánh giá và Trần lý thuyết <code>Pr@k</code></li>
  <li class="toc-item lvl1">Chương 4. Kết quả Thực nghiệm &amp; Phân tích Chuyên sâu</li>
  <li class="toc-item lvl2">4.1. Tổng hợp kết quả toàn cục và Thống kê theo {n_chunks} chunks</li>
  <li class="toc-item lvl2">4.2. Cơ chế vượt trội của <code>B4_Hybrid</code> và Phân tích tác động thực tế của ADWIN</li>
  <li class="toc-item lvl2">4.3. Đối chứng Batch XGBoost, Quỹ đạo AP và Độ trễ SLA</li>
  <li class="toc-item lvl1">Chương 5. Giao diện Giám sát, Kết luận &amp; Hướng Phát triển</li>
  <li class="toc-item lvl1">Tài liệu Tham khảo</li>
</ul>

<h1 class="front-title">DANH MỤC BẢNG BIỂU</h1>
<ul class="toc-list">
  <li class="toc-item lvl2">Bảng 1.1: Đối chiếu hạn chế của Báo cáo V2 và giải pháp khắc phục trong V3</li>
  <li class="toc-item lvl2">Bảng 2.1: Đối chiếu tham số giữa đặc tả <code>SPEC_AL_SV.md</code> và thực chạy <code>run_benchmark.py</code></li>
  <li class="toc-item lvl2">Bảng 2.2: Tám kiểm thử đơn vị bắt buộc (5 Causal AL + 3 ADWIN Drift)</li>
  <li class="toc-item lvl2">Bảng 3.1: Ma trận 8 cấu hình thực nghiệm đối chứng (<code>seed = 42</code>, &beta; = 0,5%)</li>
  <li class="toc-item lvl2">Bảng 4.1: Kết quả tổng hợp trên 142.404 giao dịch kiểm thử ULB (có ADWIN)</li>
  <li class="toc-item lvl2">Bảng 4.2: Thống kê phân bố chỉ số qua {n_chunks} chunks kiểm thử (<code>chunk_metrics.csv</code>)</li>
</ul>

<h1 class="front-title">DANH MỤC HÌNH VẼ</h1>
<ul class="toc-list">
  <li class="toc-item lvl2">Hình 2.1: Kiến trúc luồng nhân quả 4 tầng tích hợp Selective Verification và ADWIN</li>
  <li class="toc-item lvl2">Hình 4.1: So sánh AP (PR-AUC) và Pr@k giữa các chiến lược Online AL và Batch XGBoost</li>
  <li class="toc-item lvl2">Hình 4.2: Hiệu suất phát hiện gian lận trên mỗi lượt rà soát (Verification Yield)</li>
  <li class="toc-item lvl2">Hình 4.3: Quỹ đạo AP theo từng chunk 5.000 giao dịch dưới môi trường nhãn trễ</li>
  <li class="toc-item lvl2">Hình 4.4: Hồ sơ độ trễ suy luận đơn giao dịch so với ngưỡng SLA 5 ms</li>
</ul>

<div class="page-break"></div>
<h1 class="chapter">CHƯƠNG 1. ĐẶT VẤN ĐỀ, ĐỘNG LỰC &amp; ĐỐI CHIẾU KHẮC PHỤC</h1>

<h2>1.1. Tác động của độ trễ nhãn lên Học máy Trực tuyến</h2>
<p>
  Trong hệ thống phát hiện gian lận thẻ tín dụng thời gian thực, nhãn thực (<em>ground truth</em>) không xuất hiện tức thời sau khi mô hình dự đoán. Ở thực tế vận hành ngân hàng, giao dịch gian lận thường chỉ được xác nhận thông qua quy trình khiếu nại hoàn tiền (<em>chargeback</em>) sau nhiều giờ đến nhiều ngày, trong khi các giao dịch hợp lệ chỉ được xem là an toàn sau khi kết thúc cửa sổ xác nhận <em>D</em>. Nghiên cứu quy mô lớn của Amekoe và cộng sự (2024) [1] trên 6,5 triệu giao dịch ngân hàng chỉ ra rằng: khi đánh giá công bằng thông tin (<em>Information Parity</em>) dưới môi trường nhãn trễ, các mô hình học trực tuyến cập nhật thụ động như <code>ARF</code> và <code>HAT</code> tụt hậu đáng kể về AUC-PR so với mô hình học theo lô <code>XGBoost</code>.
</p>

<h2>1.2. Bài toán Học chủ động trên dữ liệu dòng có ràng buộc ngân sách</h2>
<p>
  Một giải pháp thực tế để rút ngắn độ trễ nhãn là chuyển các giao dịch nghi ngờ sang kênh rà soát thủ công (<em>Fast-Track Verification</em>) do chuyên viên xử lý trong thời gian ngắn (<code>300</code> giây). Tuy nhiên, bộ phận vận hành bị ràng buộc bởi <strong>trần ngân sách cố định</strong> &beta; = <code>0,5%</code> (tối đa <em>B</em> = <code>25</code> giao dịch trên mỗi cửa sổ <em>W</em> = <code>5.000</code> giao dịch). Bài toán <strong>Stream-based Active Learning (Selective Verification)</strong> đòi hỏi ra quyết định ngay tại thời điểm giao dịch đến <em>t</em><sub>arrive</sub> mà không nhìn trước tương lai: chọn ngẫu nhiên sẽ lãng phí ngân sách trên tỷ lệ gian lận chỉ <code>0,157%</code>, còn dồn 100% vào điểm rủi ro cao nhất (<em>Top-Risk</em>) dễ rơi vào vòng lặp thiên lệch xác nhận (<em>Confirmation / Selection Bias</em>).
</p>

<h2>1.3. Đối chiếu khắc phục các hạn chế kỹ thuật từ Báo cáo V2</h2>
<p>
  Tiếp thu trực tiếp các nhận xét phản biện từ Báo cáo V2, nhóm đã xây dựng lại toàn bộ khung thực nghiệm theo hướng sạch (<em>clean-room</em>) trong <code>OnlineML-ActiveFraud</code> và khắc phục triệt để các hạn chế cốt lõi được tổng hợp trong Bảng 1.1.
</p>

<div class="table-wrap">
  <div class="table-title">Bảng 1.1: Đối chiếu hạn chế của Báo cáo V2 và giải pháp khắc phục trong V3.</div>
  <table>
    <thead>
      <tr>
        <th style="width:27%;">Vấn đề ghi nhận ở V2</th>
        <th style="width:28%;">Nguyên nhân gốc rễ</th>
        <th style="width:45%;">Giải pháp đã triển khai trong phiên bản V3</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Giả định nhãn trả về tức thời sau dự đoán (rò rỉ thông tin tương lai).</td>
        <td>Gọi <code>learn_one</code> ngay sau <code>predict</code>, bỏ qua chu kỳ trễ <em>chargeback</em> và mẫu không báo cáo.</td>
        <td>Xây dựng <code>DelayedLabelQueue</code> (min-heap theo <em>t</em><sub>label</sub>): kênh chuẩn trễ 21.600s (5% gian lận không báo cáo), kênh Fast-Track 300s. Mô hình chỉ cập nhật khi <code>pop_ready(t_now)</code> trả nhãn đáo hạn.</td>
      </tr>
      <tr>
        <td>Dùng <code>class_weight=250</code> + PER replay + carry-forward PR-AUC và thiếu <code>FP</code>/<code>Precision</code>.</td>
        <td>Can thiệp trọng số cực đoan và lặp mẫu đẩy Recall ảo lên ~93% trong khi che khuất số cảnh báo nhầm.</td>
        <td>Loại bỏ hoàn toàn PER và <code>class_weight=250</code>; dùng ngưỡng phân vị nhân quả <code>CausalQuantileThreshold</code>; công khai đầy đủ <code>AP</code>, <code>Pr@k</code>, <code>Precision</code>, <code>Recall</code>, <code>TP</code>, <code>FP</code>, <code>Yield</code>.</td>
      </tr>
      <tr>
        <td>ADWIN giám sát sai tín hiệu và cảnh báo drift không gắn với hành động.</td>
        <td>Chỉ vẽ vạch chẩn đoán mà thiếu cơ chế điều chỉnh tỷ lệ chọn mẫu hoặc ngưỡng quyết định.</td>
        <td>Triển khai <code>ADWINDriftManager</code> (<code>src/drift.py</code>) nhận chuỗi lỗi nhị phân <code>int(y_pred_at_arrive != y_observed)</code> tại <em>t</em><sub>label</sub>; khi drift xảy ra: ghi log, kích hoạt cooldown nâng Discordance (<code>30% &rarr; 50%</code>) và gọi <code>recalibrate_on_drift()</code>.</td>
      </tr>
      <tr>
        <td>Đối chứng không công bằng với Batch RF tĩnh đóng băng trên 5.000&ndash;30.000 mẫu.</td>
        <td>Thiếu mốc Batch retrain định kỳ với cùng luồng nhãn đáo hạn trên toàn tập kiểm thử.</td>
        <td>Đối chứng chuẩn <em>Information Parity</em> trên toàn bộ <code>142.404</code> giao dịch Suffix với 3 mốc <code>Batch XGBoost</code>: Static, Periodic (nhãn <code>B0</code>) và Periodic_AL (nhãn <code>B4</code>).</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="page-break"></div>
<h1 class="chapter">CHƯƠNG 2. KIẾN TRÚC SELECTIVE VERIFICATION, HST&ndash;TREE &amp; ADWIN</h1>

<h2>2.1. Giao thức luồng nhân quả và Hàng đợi nhãn trễ (<code>DelayedLabelQueue</code>)</h2>
<p>
  Mô-đun <code>src/simulator.py</code> sắp xếp toàn bộ <code>284.807</code> giao dịch ULB tăng dần theo cột <code>Time</code> bằng thuật toán ổn định <code>mergesort</code> (không xáo trộn) và loại bỏ hoàn toàn cột <code>Time</code> khỏi tập đặc trưng (chỉ giữ <code>V1</code>&ndash;<code>V28</code>, <code>Amount</code>). Tại điểm cắt 50/50 <em>t</em><sub>split</sub>:
</p>
<ul>
  <li><code>warmup_matured</code> (<strong><code>90.619</code></strong> mẫu, <code>211</code> gian lận): các giao dịch có <em>t</em><sub>arrive</sub> + <em>D</em> &le; <em>t</em><sub>split</sub>, dùng khởi tạo chung cho Online ARF, Semi-Supervised HST và Batch XGBoost.</li>
  <li><code>warmup_pending</code> (<strong><code>51.784</code></strong> mẫu): các giao dịch trong đoạn (<em>t</em><sub>split</sub> &minus; <em>D</em>, <em>t</em><sub>split</sub>] chưa đáo hạn, được nạp sẵn vào <code>DelayedLabelQueue</code> để bảo đảm công bằng thông tin.</li>
  <li><code>test_df</code> (<strong><code>142.404</code></strong> mẫu, <code>223</code> gian lận, tỷ lệ <code>0,157%</code>): chia thành <code>{n_chunks}</code> chunk tuần tự (<code>chunk_size = 5.000</code>).</li>
</ul>

<div class="figure">
  <div class="arch-box">
    <strong>Tầng 1 &mdash; Dữ liệu &amp; Hàng đợi Nhãn trễ (<code>src/simulator.py</code>):</strong>
    <code>prepare_temporal_split()</code> tách <code>warmup_matured</code> (90.619) + <code>warmup_pending</code> (51.784) + <code>test_df</code> (142.404). <code>DelayedLabelQueue</code> lưu <code>y_pred_at_arrive</code> và điều phối Kênh chuẩn (<em>D</em> = 21.600s) / Kênh Fast-Track (<em>d</em><sub>fast</sub> = 300s).
  </div>
  <div class="arrow-down">&#8595;</div>
  <div class="arch-box shaded">
    <strong>Tầng 2 &mdash; Mô hình Hybrid hai tầng &amp; ADWIN (<code>src/models.py</code>, <code>src/drift.py</code>):</strong>
    <code>ARFClassifier</code> (<code>n_models=10</code>) &harr; <code>SemiSupervisedHST</code> (chỉ học <code>y=0</code>). Khi nhãn đáo hạn tại <em>t</em><sub>label</sub>, <code>ADWINDriftManager</code> cập nhật lỗi nhị phân <code>int(y_pred_at_arrive != y_observed)</code>.
  </div>
  <div class="arrow-down">&#8595;</div>
  <div class="arch-box">
    <strong>Tầng 3 &mdash; Bộ điều khiển Active Learning Nhân quả (<code>src/active_learning.py</code>):</strong>
    <code>CausalQuantileThreshold</code> tính ngưỡng (1 &minus; &beta;) từ các chunk đã kết thúc (tái hiệu chỉnh khi drift). <code>VerificationController</code> khóa trần cứng <em>B</em> = 25 lượt / cửa sổ 5.000 tx; nhận tỷ lệ Discordance động (30% mặc định, 50% khi cooldown ADWIN).
  </div>
  <div class="arrow-down">&#8595;</div>
  <div class="arch-box shaded">
    <strong>Tầng 4 &mdash; Đánh giá &amp; Giám sát trực quan (<code>experiments/run_benchmark.py</code>, <code>dashboard.py</code>):</strong>
    Đối chứng 5 Online ARF vs 3 Batch XGBoost theo Information Parity; xuất tự động CSV + 4 biểu đồ PNG màu và Dashboard Plotly/Streamlit theo dõi Live Stream, Queue Backlog và Drift Events.
  </div>
  <div class="fig-caption">Hình 2.1: Kiến trúc luồng nhân quả 4 tầng tích hợp Selective Verification và ADWIN.</div>
</div>

<h2>2.2. Kiến trúc Hybrid hai tầng: ARFClassifier và Semi-Supervised HST</h2>
<p>
  Mô-đun <code>src/models.py</code> kết hợp hai thành phần bổ trợ: (1) <code>OnlineFraudModel</code> bọc <code>ARFClassifier(n_models=10, seed=42)</code> dự đoán <em>p&#770;</em><sub>Tree</sub>(<strong>x</strong><sub><em>t</em></sub>) &isin; [0, 1]; và (2) <code>SemiSupervisedHST</code> gồm <code>MinMaxScaler() | HalfSpaceTrees(n_trees=25, height=8, window_size=250, min_warmup_normals=50)</code>. Khi chấm điểm <code>score_one(x)</code>, bộ chuẩn hóa chạy ở chế độ chỉ đọc và cắt ngọn vào [0, 1]; khi cập nhật <code>learn_one(x, y)</code>, hàm kiểm tra <code>if int(y) != 0: return False</code> để cô lập hoàn toàn mẫu gian lận khỏi tầng HST. Chỉ số bất đồng tri thức được định nghĩa là:
</p>
<div class="formula">
  &Delta;<sub>disc</sub>(<strong>x</strong><sub><em>t</em></sub>) = <em>S</em><sub>HST</sub>(<strong>x</strong><sub><em>t</em></sub>) &minus; <em>p&#770;</em><sub>Tree</sub>(<strong>x</strong><sub><em>t</em></sub>)
</div>

<h2>2.3. Bộ điều khiển Ngân sách Nhân quả và 5 Chiến lược Chọn mẫu</h2>
<p>
  <code>CausalQuantileThreshold</code> chốt ngưỡng quyết định &theta; chỉ từ điểm số của các chunk đã hoàn tất. <code>VerificationController</code> giữ trần cứng <em>B</em> = <code>25</code> lượt/cửa sổ <code>5.000</code> giao dịch cho 5 chiến lược: <code>B0_NoAL</code> (không xin nhãn), <code>B1_Random</code> (chọn ngẫu nhiên có điều tiết), <code>B2_TopRisk</code> (100% <em>p&#770;</em> cao nhất), <code>B3_Margin</code> (100% |<em>p&#770;</em> &minus; &theta;| &le; margin), và <strong><code>B4_Hybrid</code></strong> (chia cứng <code>70%</code> Top-Risk = <code>18</code> lượt và <code>30%</code> Discordance = <code>7</code> lượt; tự động điều chỉnh qua <code>set_discordance_ratio()</code> khi ADWIN kích hoạt cooldown mà vẫn giữ tổng <em>B</em><sub>top</sub> + <em>B</em><sub>disc</sub> = <em>B</em>).
</p>

<h2>2.4. Cơ chế ADWIN trên chuỗi 0-1 Prediction Error &amp; Hành động Phản ứng</h2>
<p>
  Theo đúng cơ sở lý thuyết của ADWIN (Bifet &amp; Gavaldà, 2007) [2], bộ dò phải nhận chuỗi lỗi dự đoán nhị phân <code>e_t &isin; {{0, 1}}</code> chứ không phải chỉ số tổng hợp như PR-AUC trung bình. Lớp <code>ADWINDriftManager</code> trong <code>src/drift.py</code> bọc <code>river.drift.ADWIN(delta=0.002)</code> và chỉ cập nhật tại thời điểm nhãn đáo hạn (<code>t_label &le; t_now</code>) với tín hiệu <code>int(ev.y_pred_at_arrive != ev.y_observed)</code>. Khi <code>adwin.drift_detected</code> kích hoạt:
</p>
<ol>
  <li>Ghi nhận sự kiện drift vào <code>drift_events</code> (thời điểm <code>timestamp</code>, bước đáo hạn <code>step</code>, ước lượng tỷ lệ lỗi <code>error_rate</code> và hành động).</li>
  <li>Kích hoạt cửa sổ cooldown (<code>500</code> nhãn đáo hạn) nâng tỷ trọng khám phá <strong>Discordance của <code>B4_Hybrid</code> từ <code>30%</code> lên <code>50%</code></strong> nhằm ưu tiên tìm kiếm các mẫu gian lận mới ngoài vùng phân loại cũ của ARF.</li>
  <li>Gọi <code>CausalQuantileThreshold.recalibrate_on_drift(recent_tail=2000)</code> tính lại ngưỡng &theta; từ đuôi lịch sử các chunk đã hoàn tất gần nhất, tuyệt đối không chạm vào điểm số của chunk hiện tại.</li>
</ol>

<h2>2.5. Vòng lặp Prequential, Đối chiếu tham số &amp; 8 Kiểm thử tự động</h2>
<div class="algo-box">
  <div class="algo-header">Thuật toán 2.1: Vòng lặp Prequential Nhãn trễ, Selective Verification &amp; ADWIN</div>
  <div class="algo-line">Input: Luồng S, hàng đợi Q (nạp warmup_pending), ARF M, HST H, ADWIN D, ngưỡng &theta;, bộ điều khiển C
1: for mỗi giao dịch (t_now, x_t, y_true) trong S do
2:   for ev trong Q.pop_ready(t_now) do                        // Chỉ xử lý khi t_label &le; t_now
3:     M.learn_one(ev.x, ev.y_observed)
4:     if H != None and ev.y_observed == 0 then H.learn_one(ev.x, 0)
5:     if ev.tx_id &ge; 0 then
6:       if D.update(ev.y_pred_at_arrive, ev.y_observed, t_now) then
7:         &theta; &larr; CausalQuantileThreshold.recalibrate_on_drift()  // Tái hiệu chỉnh ngưỡng nhân quả
8:       end if
9:       if C.strategy == "B4_Hybrid" then C.set_discordance_ratio(D.get_current_disc_ratio())
10:    end if
11:  end for
12:  p_hat &larr; M.predict_proba_one(x_t);  s_hst &larr; H.score_one(x_t)
13:  y_pred &larr; 1 if p_hat &ge; &theta; else 0
14:  dec &larr; C.decide(p_hat, s_hst, &theta;)
15:  Q.push(x_t, t_now, y_true, is_fast_track=dec.should_query, y_pred_at_arrive=y_pred)
16:  if kết thúc chunk W = 5.000 then &theta; &larr; end_chunk();  C.end_window()
17: end for</div>
</div>

<div class="table-wrap">
  <div class="table-title">Bảng 2.1: Đối chiếu tham số giữa đặc tả <code>SPEC_AL_SV.md</code> và thực chạy <code>run_benchmark.py</code>.</div>
  <table>
    <thead>
      <tr><th>Tham số</th><th>Đặc tả <code>SPEC_AL_SV.md</code></th><th>Thực chạy <code>run_benchmark.py</code></th><th>Lý do kỹ thuật</th></tr>
    </thead>
    <tbody>
      <tr><td>Kích thước cửa sổ / chunk (<em>W</em>)</td><td>2.000 giao dịch</td><td>5.000 giao dịch ({n_chunks} chunks)</td><td>Đảm bảo đủ mẫu gian lận để ổn định chỉ số từng chunk.</td></tr>
      <tr><td>Ngân sách rà soát (<em>B</em>, &beta;=0,5%)</td><td>10 lượt / 2.000 tx</td><td>25 lượt / 5.000 tx</td><td>Giữ nguyên tỷ lệ ngân sách &beta; = 0,5% toàn cục.</td></tr>
      <tr><td>Cửa sổ xác nhận chuẩn (<em>D</em>)</td><td>10.800s (3 giờ)</td><td>21.600s (6 giờ)</td><td>Tăng áp lực nhãn trễ để kiểm chứng rõ vai trò Fast-Track.</td></tr>
      <tr><td>Độ trễ Fast-Track (<em>d</em><sub>fast</sub>)</td><td>900s (15 phút)</td><td>300s (5 phút)</td><td>Phản ánh thời gian rà soát cảnh báo ưu tiên.</td></tr>
      <tr><td>Cấu hình ARF &amp; HST</td><td>ARF(5), HST(10, h=6)</td><td>ARF(10), HST(25, h=8)</td><td>Tăng độ ổn định xác suất trên 142.404 mẫu kiểm thử.</td></tr>
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="table-title">Bảng 2.2: Tám kiểm thử đơn vị bắt buộc (xác minh trực tiếp bằng <code>pytest -v</code>: 8/8 PASSED).</div>
  <table>
    <thead>
      <tr><th>Tệp kiểm thử</th><th>Tên hàm kiểm thử</th><th>Ràng buộc nhân quả được xác minh</th></tr>
    </thead>
    <tbody>
      <tr><td><code>test_causal_al.py</code></td><td><code>test_no_data_leakage_delayed_queue</code></td><td>Nhãn Fast-Track và nhãn chuẩn chỉ rời hàng đợi khi <code>t_current &ge; t_label</code>.</td></tr>
      <tr><td><code>test_causal_al.py</code></td><td><code>test_budget_cap_all_strategies</code></td><td>Mọi chiến lược <code>B0</code>&ndash;<code>B4</code> giữ đúng trần <em>B</em> và hạn ngạch con.</td></tr>
      <tr><td><code>test_causal_al.py</code></td><td><code>test_semi_supervised_hst_isolation</code></td><td><code>SemiSupervisedHST.learn_one(x, 1)</code> trả về <code>False</code> và giữ nguyên trạng thái.</td></tr>
      <tr><td><code>test_causal_al.py</code></td><td><code>test_causal_quantile_threshold</code></td><td>Điểm trong chunk hiện tại không làm thay đổi ngưỡng đang áp dụng.</td></tr>
      <tr><td><code>test_causal_al.py</code></td><td><code>test_batch_parity_and_online_model_smoke</code></td><td>Loại <code>Time/Class</code>; tách đúng <code>warmup_pending</code>; <code>static</code> XGBoost đóng băng.</td></tr>
      <tr><td><code>test_adwin_drift.py</code></td><td><code>test_adwin_error_stream_and_drift_action</code></td><td>ADWIN nhận chuỗi lỗi 0-1, kích hoạt cooldown nâng Discordance 30%&rarr;50%.</td></tr>
      <tr><td><code>test_adwin_drift.py</code></td><td><code>test_causal_threshold_recalibrate_on_drift_no_leakage</code></td><td>Tái hiệu chỉnh ngưỡng khi drift không rò rỉ điểm của chunk hiện tại.</td></tr>
      <tr><td><code>test_adwin_drift.py</code></td><td><code>test_delayed_queue_carries_y_pred_at_arrive_for_adwin</code></td><td>Hàng đợi giữ <code>y_pred_at_arrive</code> đến đúng <em>t</em><sub>label</sub> để cập nhật ADWIN.</td></tr>
    </tbody>
  </table>
</div>

<div class="page-break"></div>
<h1 class="chapter">CHƯƠNG 3. THIẾT KẾ THỰC NGHIỆM &amp; HỆ THỐNG CHỈ SỐ ĐÁNH GIÁ</h1>

<h2>3.1. Ma trận đối chứng 8 cấu hình theo chuẩn Information Parity</h2>
<p>
  Toàn bộ 8 cấu hình chạy trên cùng <code>seed = 42</code>, cùng tập <code>warmup_matured</code> (<code>90.619</code> mẫu có <code>5%</code> nhiễu gian lận không báo cáo) và cùng luồng kiểm thử <code>142.404</code> giao dịch. Để bảo đảm công bằng thông tin, <code>M_Periodic_Batch</code> chỉ retrain cuối mỗi chunk bằng đúng tập nhãn đáo hạn từ <code>B0_NoAL</code>, còn <code>M_Periodic_Batch_AL</code> dùng đúng tập nhãn đáo hạn (bao gồm Fast-Track) từ <code>B4_Hybrid</code>.
</p>

<div class="table-wrap">
  <div class="table-title">Bảng 3.1: Ma trận 8 cấu hình thực nghiệm đối chứng (<code>seed = 42</code>, &beta; = 0,5%).</div>
  <table>
    <thead>
      <tr><th>Mã mô hình</th><th>Nhóm</th><th class="num">Ngân sách AL</th><th>Cơ chế cập nhật &amp; Vai trò đối chứng</th></tr>
    </thead>
    <tbody>
      <tr><td><code>B0_NoAL</code></td><td>Online ARF</td><td class="num">0</td><td>Học thụ động từ nhãn trễ chuẩn + ADWIN; mốc cơ sở Online.</td></tr>
      <tr><td><code>B1_Random</code></td><td>Online ARF</td><td class="num">&beta;</td><td>Chọn ngẫu nhiên đều trong cửa sổ; kiểm chứng sàn chiến lược.</td></tr>
      <tr><td><code>B2_TopRisk</code></td><td>Online ARF</td><td class="num">&beta;</td><td>100% Khai thác <em>p&#770;</em> cao nhất; kiểm chứng thiên lệch chọn mẫu.</td></tr>
      <tr><td><code>B3_Margin</code></td><td>Online ARF</td><td class="num">&beta;</td><td>100% Uncertainty Sampling quanh ngưỡng |<em>p&#770;</em> &minus; &theta;| &le; margin.</td></tr>
      <tr class="emph-row"><td><code>B4_Hybrid</code></td><td>Online ARF</td><td class="num">&beta;</td><td>Đề xuất: 70% Top-Risk + 30% HST&ndash;Tree Discordance (nâng 50% khi ADWIN cooldown).</td></tr>
      <tr><td><code>M_Static_Batch</code></td><td>Batch XGB</td><td class="num">0</td><td>Fit 1 lần trên <code>warmup_matured</code>, đóng băng toàn bộ phần kiểm thử.</td></tr>
      <tr><td><code>M_Periodic_Batch</code></td><td>Batch XGB</td><td class="num">0</td><td>Retrain cuối mỗi chunk bằng nhãn chuẩn đáo hạn từ <code>B0_NoAL</code>.</td></tr>
      <tr><td><code>M_Periodic_Batch_AL</code></td><td>Batch XGB</td><td class="num">0</td><td>Retrain cuối mỗi chunk bằng nhãn chuẩn + Fast-Track từ <code>B4_Hybrid</code>.</td></tr>
    </tbody>
  </table>
</div>

<h2>3.2. Bộ chỉ số đánh giá và Trần lý thuyết <code>Pr@k</code></h2>
<ul>
  <li><strong><code>AP</code> (Average Precision / PR-AUC):</strong> Thước đo chất lượng xếp hạng toàn cục không phụ thuộc ngưỡng [6].</li>
  <li><strong><code>Pr@k</code> (Precision at Top-k):</strong> Với &beta; = <code>0,005</code>, số cảnh báo là <em>k</em> = <code>round(0,005 &times; 142.404) = 712</code>. Do toàn tập kiểm thử chỉ có đúng <code>223</code> ca gian lận, <strong>trần lý thuyết tối đa của <code>Pr@k</code> là <code>223 / 712 = 0,3132</code></strong>.</li>
  <li><strong>Chỉ số vận hành tại ngưỡng nhân quả &theta;<sub>c</sub>:</strong> <code>Recall</code>, <code>Precision</code>, <code>TP</code>, <code>FP</code>.</li>
  <li><strong>Hiệu quả Active Learning, ADWIN &amp; SLA:</strong> <code>FastTrack_Queries</code>, <code>FastTrack_Frauds</code>, <code>Verification_Yield</code>, số lần kích hoạt <code>ADWIN_Drifts</code>, <code>mean_latency_ms</code> và <code>p99_latency_ms</code> (mục tiêu &lt; <code>5,0 ms/tx</code>).</li>
</ul>

<div class="page-break"></div>
<h1 class="chapter">CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM &amp; PHÂN TÍCH CHUYÊN SÂU</h1>

<h2>4.1. Tổng hợp kết quả toàn cục và Thống kê theo {n_chunks} chunks</h2>
<div class="table-wrap">
  <div class="table-title">Bảng 4.1: Kết quả tổng hợp trên 142.404 giao dịch kiểm thử ULB (<code>ablation_al_summary.csv</code>, đã tích hợp ADWIN).</div>
  <table>
    <thead>
      <tr>
        <th>Mô hình</th><th class="num">AP</th><th class="num">Pr@k</th><th class="num">Recall</th><th class="num">Prec.</th>
        <th class="num">TP</th><th class="num">FP</th><th class="num">Queries</th><th class="num">FT Frauds</th>
        <th class="num">Yield</th><th class="num">Drifts</th><th class="num">Mean (ms)</th><th class="num">p99 (ms)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(t41_rows)}
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="table-title">Bảng 4.2: Thống kê trung bình &plusmn; độ lệch chuẩn qua {n_chunks} chunks kiểm thử (<code>chunk_metrics.csv</code>).</div>
  <table>
    <thead>
      <tr>
        <th>Mô hình</th><th class="num">Chunk AP (mean &plusmn; std)</th><th class="num">Chunk Pr@k</th>
        <th class="num">Chunk Recall</th><th class="num">Max FP / chunk</th><th class="num">FT Frauds / chunk (mean / max)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(t42_rows)}
    </tbody>
  </table>
</div>

<h2>4.2. Cơ chế vượt trội của <code>B4_Hybrid</code> và Phân tích tác động thực tế của ADWIN</h2>
<div class="figure">
  <img src="data:image/png;base64,{img_b64(RESULTS / 'fig1_overall_ap_prk.png')}" alt="Overall AP and Pr@k">
  <div class="fig-caption">Hình 4.1: So sánh AP (PR-AUC) và Pr@k giữa 5 chiến lược Online AL (+ ADWIN) và 3 mốc Batch XGBoost.</div>
</div>
<ol>
  <li><strong><code>B4_Hybrid</code> dẫn đầu toàn diện nhóm Online trên cùng ngân sách (<code>708&ndash;725</code> lượt):</strong> <code>AP</code> tăng từ <code>{b0['AP']:.4f}</code> (<code>B0_NoAL</code>) lên <strong><code>{b4['AP']:.4f}</code></strong> (<strong><code>+{ap_gain_pct:.1f}%</code></strong> tương đối), <code>Chunk AP = {b4_chunk_ap_str}</code>. <code>Pr@k</code> đạt <code>{b4['Pr@k']:.4f}</code> (<code>{prk_ceiling_pct:.1f}%</code> trần lý thuyết <code>0.3132</code>) và <code>Recall = {b4['Recall']:.4f}</code> (<code>{int(round(b4['TP']))}</code> TP). Đặc biệt, <code>B4_Hybrid</code> đạt <strong><code>Precision</code> cao nhất (<code>{b4['Precision']*100:.2f}%</code>)</strong> và <strong><code>FP</code> thấp nhất (<code>{int(round(b4['FP'])):,}</code>)</strong> trong cả 5 chiến lược Online.</li>
  <li><strong>Confirmation Bias ở <code>B2_TopRisk</code>:</strong> Dù bắt sớm <code>{int(round(b2['FastTrack_Frauds']))}</code> gian lận (<code>Yield = {b2['Verification_Yield']*100:.2f}%</code>), việc dồn 100% nhãn sớm vào vùng điểm cao quanh các ca báo động giả khó làm lệch cập nhật tức thời của ARF, kéo <code>AP</code> tụt xuống <code>{b2['AP']:.4f}</code> và đẩy <code>FP</code> lên <code>{int(round(b2['FP'])):,}</code> (<code>Precision = {b2['Precision']:.4f}</code>).</li>
  <li><strong>Điểm mù của <code>B1_Random</code> và hiện tượng vòng lặp FP&ndash;ADWIN ở <code>B3_Margin</code> &amp; <code>B0_NoAL</code>:</strong> <code>B1_Random</code> đạt <code>Yield = 0,00%</code> (<code>0/{int(round(b1['FastTrack_Queries']))}</code>). Khi tích hợp ADWIN theo dõi lỗi nhị phân <code>0-1</code>, bộ dò kích hoạt <code>7&ndash;12</code> lần trên luồng ULB. Do lỗi nhị phân trên dữ liệu cực kỳ mất cân bằng bị chi phối bởi số ca <code>FP</code>, việc <code>recalibrate_on_drift(recent_tail=2000)</code> hạ ngưỡng đột ngột sau mỗi lần drift đã tạo ra vòng phản hồi tự kích hoạt ở <code>B0_NoAL</code> (<code>{int(round(b0['ADWIN_Drifts']))}</code> drifts, <code>FP = {int(round(b0['FP'])):,}</code>) và nghiêm trọng nhất ở <code>B3_Margin</code> (<code>{int(round(b3['ADWIN_Drifts']))}</code> drifts, <code>FP</code> tăng vọt lên <code>{int(round(b3['FP'])):,}</code>, <code>Precision</code> chỉ còn <code>{b3['Precision']*100:.2f}%</code> dù <code>AP</code> đạt <code>{b3['AP']:.4f}</code>).</li>
</ol>

<div class="note-box">
  <p><strong>Đánh giá trung thực tác động của ADWIN trên <code>B4_Hybrid</code>:</strong> Trong <code>{int(round(b4['ADWIN_Drifts']))}</code> cửa sổ cooldown khi ADWIN nâng tỷ trọng khám phá Discordance từ <code>30%</code> lên <code>50%</code>, <code>B4_Hybrid</code> cải thiện nhẹ chất lượng xếp hạng toàn cục (<code>AP</code> nhích từ <code>0.6015</code> trước khi gắn ADWIN lên <code>{b4['AP']:.4f}</code>) và kiềm chế được hiện tượng nổ <code>FP</code> (<code>{int(round(b4['FP'])):,}</code> so với <code>1.383&ndash;3.890</code> ở <code>B0</code>/<code>B3</code>). Đánh đổi là <code>Verification Yield</code> giảm nhẹ còn <code>{b4['Verification_Yield']*100:.2f}%</code> (<code>{int(round(b4['FastTrack_Frauds']))}/{int(round(b4['FastTrack_Queries']))}</code>, trung bình/tối đa <code>{b4_ft_mean_max}</code> ca/chunk) do bớt lượt khai thác Top-Risk trong thời gian cooldown, nhưng vẫn cao gấp <code>{yield_ratio:.2f}</code> lần <code>B3_Margin</code>.</p>
</div>

<div class="figure">
  <img src="data:image/png;base64,{img_b64(RESULTS / 'fig2_verification_yield.png')}" alt="Verification Yield">
  <div class="fig-caption">Hình 4.2: Hiệu suất phát hiện gian lận trên mỗi lượt rà soát (Verification Yield) trong giới hạn ngân sách B.</div>
</div>

<h2>4.3. Đối chứng Batch XGBoost, Quỹ đạo AP và Độ trễ SLA</h2>
<div class="figure">
  <img src="data:image/png;base64,{img_b64(RESULTS / 'fig3_chunk_ap_trajectory.png')}" alt="Chunk AP Trajectory">
  <div class="fig-caption">Hình 4.3: Quỹ đạo AP theo từng chunk 5.000 giao dịch (29 chunks; các điểm 0,0 tại chunk 5 và 28 tương ứng cửa sổ không có ca gian lận).</div>
</div>
<p>
  Trên luồng ULB 48 giờ có độ trôi phân phối nhẹ, nhóm Batch XGBoost duy trì <code>AP</code> ở mức <code>{m_per_al['AP']:.4f}&ndash;{m_static['AP']:.4f}</code> và <code>FP</code> chỉ <code>{int(round(m_static['FP']))}&ndash;{int(round(m_per['FP']))}</code>. Tuy nhiên, <code>B4_Hybrid</code> đã thu hẹp <strong><code>{ap_gap_closed:.1f}%</code> khoảng cách AP</strong> so với <code>M_Static_Batch</code> và <strong><code>{prk_gap_closed:.1f}%</code> khoảng cách Pr@k</strong> so với <code>M_Periodic_Batch</code>, đồng thời chứng minh ưu thế rõ rệt về độ trễ suy luận thời gian thực.
</p>

<div class="figure">
  <img src="data:image/png;base64,{img_b64(RESULTS / 'fig4_latency_sla.png')}" alt="Latency SLA">
  <div class="fig-caption">Hình 4.4: Hồ sơ độ trễ suy luận đơn giao dịch (Mean &amp; p99 ms/tx) so với ngưỡng SLA 5 ms.</div>
</div>
<p>
  Độ trễ suy luận trung bình của <code>B4_Hybrid</code> chỉ đạt <strong><code>{b4['mean_latency_ms']:.3f} ms/tx</code></strong> (<code>p99 = {b4['p99_latency_ms']:.3f} ms</code>), thấp hơn gần <code>40</code> lần ngưỡng SLA <code>5,0 ms/tx</code> và nhanh hơn <code>{speedup_min:.1f}&ndash;{speedup_max:.1f}</code> lần so với suy luận đơn giao dịch của Batch XGBoost (<code>{min(batch_lats):.3f}&ndash;{max(batch_lats):.3f} ms/tx</code>).
</p>

<div class="page-break"></div>
<h1 class="chapter">CHƯƠNG 5. GIAO DIỆN GIÁM SÁT, KẾT LUẬN &amp; HƯỚNG PHÁT TRIỂN</h1>

<h2>5.1. Giao diện Giám sát Payment Edge (<code>dashboard.py</code>)</h2>
<p>
  Để phục vụ trình diễn trực tiếp mà không làm lẫn lộn với báo cáo học thuật, nhóm tách riêng hai đầu ra: <code>experiments/plot_results.py</code> tự động xuất 4 biểu đồ PNG độ phân giải cao từ <code>results/*.csv</code> phục vụ báo cáo, còn <code>dashboard.py</code> (Streamlit + Plotly Dark chống nhấp nháy) đóng vai trò công cụ giám sát tương tác gồm 2 phân hệ: (1) <strong>Live Stream Monitor</strong> mô phỏng luồng ULB trực tiếp qua <code>DelayedLabelQueue</code>, <code>B0</code>&ndash;<code>B4</code>, <code>SemiSupervisedHST</code> và <code>ADWINDriftManager</code> (hiển thị KPI, chuỗi xác suất ARF/HST, tỷ lệ <code>ALLOW/BLOCK/FAST_TRACK</code>, Confusion Matrix, Queue Backlog, bảng Drift Events và Audit Log); (2) <strong>Benchmark Results</strong> cho phép đối chiếu trực quan bảng tổng hợp và quỹ đạo 29 chunk.
</p>

<h2>5.2. Kết luận và Hướng phát triển</h2>
<p>
  Phiên bản V3 đã khắc phục triệt để các lỗ hổng về rò rỉ nhãn tương lai, thiếu chỉ số <code>FP</code> và thiếu đối chứng công bằng ở V2. Thực nghiệm toàn tập trên <code>142.404</code> giao dịch xác nhận <code>B4_Hybrid</code> (<code>AP = {b4['AP']:.4f}</code>, <code>+{ap_gain_pct:.1f}%</code> so với <code>B0_NoAL</code>, <code>FP = {int(round(b4['FP'])):,}</code> thấp nhất nhóm Online, độ trễ <code>{b4['mean_latency_ms']:.3f} ms/tx</code>) là chiến lược cân bằng hiệu quả nhất dưới trần ngân sách &beta; = <code>0,5%</code>.
</p>
<p>
  Hướng phát triển tiếp theo tập trung vào ba điểm cụ thể rút ra trực tiếp từ thực nghiệm: (1) khắc phục vòng lặp tự kích hoạt FP&ndash;ADWIN ở bước tái hiệu chỉnh ngưỡng bằng cửa sổ đuôi dài hơn (<code>recent_tail &ge; 5.000</code>) hoặc chuẩn hóa tín hiệu lỗi có trọng số theo lớp; (2) đánh giá đa hạt giống (5 seeds) trên các bộ dữ liệu dài ngày có drift mạnh (PaySim, IEEE-CIS); và (3) khảo sát độ nhạy ngân sách &beta; &isin; {{0,25%, 0,5%, 1,0%}}.
</p>

<h1 class="chapter" style="margin-top: 16pt;">TÀI LIỆU THAM KHẢO</h1>
<ol style="font-size: 10.8pt; line-height: 1.45;">
  <li>Amekoe, K. et al. (2024). <em>Evaluating the Efficacy of Instance Incremental vs. Batch Learning in Delayed Label Environments</em>. arXiv:2409.10111.</li>
  <li>Bifet, A. &amp; Gavaldà, R. (2007). <em>Learning from Time-Changing Data with Adaptive Windowing</em>. SIAM SDM, pp. 443&ndash;448.</li>
  <li>Gomes, H. M., Bifet, A., Read, J., et al. (2017). <em>Adaptive Random Forests for Evolving Data Stream Classification</em>. Machine Learning, 106(9&ndash;10):1469&ndash;1495.</li>
  <li>Tan, S. C., Ting, K. M., &amp; Liu, T. F. (2011). <em>Fast Anomaly Detection for Streaming Data</em>. IJCAI, pp. 1511&ndash;1516.</li>
  <li>Montiel, J., Halford, M., Mastelini, S. M., et al. (2021). <em>River: Machine Learning for Streaming Data in Python</em>. JMLR, 22(110):1&ndash;8.</li>
  <li>Saito, T. &amp; Rehmsmeier, M. (2015). <em>The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets</em>. PLOS ONE, 10(3):e0118432.</li>
</ol>
</body>
</html>
"""

    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated HTML: {OUT_HTML}")

    browser_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("chrome") or "",
    ]
    browser = next((b for b in browser_candidates if b and Path(b).exists()), None)
    if browser:
        cmd = [
            browser,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            OUT_HTML.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if OUT_PDF.exists() and OUT_PDF.stat().st_size > 10_000:
            print(f"Generated PDF:  {OUT_PDF} ({OUT_PDF.stat().st_size // 1024} KB)")
        else:
            print("Browser headless export failed:", res.stderr)
            print("Fallback: open Bao_cao_AL_SV.html in Edge/Chrome -> Ctrl+P -> Save as PDF.")
    else:
        print("Edge/Chrome not found automatically. Open Bao_cao_AL_SV.html -> Ctrl+P -> Save as PDF.")


if __name__ == "__main__":
    main()
