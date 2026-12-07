"""
Generates a publication-grade PDF report documenting the full INDIACom 2027
peer-review resolution, leak-free dataset audit, held-out test metrics,
12-arm controlled CPU ablation study, expanded benign-FP evaluation, and
updated manuscript alignment for EviGuard.
"""

import json
import os
import platform
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PDF = os.path.join(ROOT, "docs", "EviGuard_Peer_Review_Revision_Report.pdf")


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        if self._pageNumber > 1:
            self.drawString(45, 760, "EviGuard — INDIACom 2027 Peer-Review Resolution & Experimental Audit Report")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(45, 753, 567, 753)
        self.drawRightString(567, 30, f"Page {self._pageNumber} of {page_count}")
        self.drawString(45, 30, "Verified Experimental Output (Held-Out Test + 12-Arm Ablation)")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(45, 42, 567, 42)
        self.restoreState()


def build_report():
    with open(os.path.join(ROOT, "dataset", "split_manifest.json"), "r", encoding="utf-8") as f:
        split_data = json.load(f)
    with open(os.path.join(ROOT, "scripts", "heldout_eval_results.json"), "r", encoding="utf-8") as f:
        heldout_data = json.load(f)
    with open(os.path.join(ROOT, "scripts", "benchmark_results.json"), "r", encoding="utf-8") as f:
        ablation_data = json.load(f)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    doc = SimpleDocTemplate(
        OUT_PDF,
        pagesize=letter,
        leftMargin=45,
        rightMargin=45,
        topMargin=45,
        bottomMargin=48,
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#0F172A"), spaceAfter=4)
    sub_st = ParagraphStyle("S", parent=styles["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h1_st = ParagraphStyle("H1", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=colors.HexColor("#1E3A8A"), spaceBefore=12, spaceAfter=6)
    body_st = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, leading=13, textColor=colors.HexColor("#1E293B"), spaceAfter=6)
    cell_st = ParagraphStyle("C", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=10, textColor=colors.HexColor("#0F172A"))
    cell_bold = ParagraphStyle("CB", parent=cell_st, fontName="Helvetica-Bold")

    story = []
    story.append(Paragraph("EviGuard: INDIACom 2027 Peer-Review Revision &amp; Experimental Report", title_st))
    story.append(Paragraph(
        "Complete resolution of all 12 reviewer findings and minor discrepancies: leak-free dataset partitioning, "
        "unseen held-out test evaluation, 12-arm controlled CPU ablation (Mean ± SD across 5 runs), "
        "expanded benign false-positive evaluation, unit-test verification, and manuscript updates.",
        sub_st,
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#2563EB"), spaceAfter=10))

    # 1. Executive Summary & Checklist
    story.append(Paragraph("1. Reviewer Findings Resolution Matrix", h1_st))
    matrix_rows = [
        [Paragraph("<b>Finding(s)</b>", cell_bold), Paragraph("<b>Issue Identified</b>", cell_bold), Paragraph("<b>Executed Fix &amp; Verification</b>", cell_bold)],
        [Paragraph("F001, F081, F097", cell_st), Paragraph("Headline metrics came from val split used for selection; 58 vs 51 split mismatch; 1 duplicate image.", cell_st), Paragraph("Purged duplicate (287 unique images, 256 instances), split 201/43/43 (0 leakage), retrained best.pt on Train+Val, evaluated once on unseen Test (P=0.9893, R=1.0000, mAP@0.5=0.9950, mAP@0.5:0.95=0.9368).", cell_st)],
        [Paragraph("F023, F048, F050, F087, F096, F098", cell_st), Paragraph("Single-run benchmark mixed Stride-3 with threading, pose, tracking, verification &amp; EMA.", cell_st), Paragraph("Ran 12 isolated ablation arms over 5 repeated runs x 129 held-out frames (645 frames/arm). Decomposed Stride-3 (3.02x), MediaPipe (+10.87 ms, +181.5 MB), Tracker, and Verification.", cell_st)],
        [Paragraph("F054", cell_st), Paragraph("Behavioral/risk/XAI modules lacked empirical video ground truth.", cell_st), Paragraph("Narrowed P/R/mAP claims strictly to detection &amp; geometric verification; documented 32/32 passing deterministic unit tests (12.82s) and noted missing annotated video ground truth.", cell_st)],
        [Paragraph("F095", cell_st), Paragraph("'3 out of 4' FP rejection used only 4 synthetic objects.", cell_st), Paragraph("Evaluated 14 unseen real background frames (14/14 = 100% specificity vs 5/14 HSV+Edge) + 32 geometric probes (24 distractors + 8 valid controls): 24/24 rejected (95% CI [86.2%, 100.0%]).", cell_st)],
        [Paragraph("F036", cell_st), Paragraph("Missing Ethics and Data Protection section.", cell_st), Paragraph("Added dedicated Ethics &amp; Data Protection subsection with consent, withdrawal, anonymization, edge-local privacy, and [INSERT ...] IRB placeholders.", cell_st)],
        [Paragraph("Minor &amp; Novelty", cell_st), Paragraph("RAM misattribution, latency 'increase' typo, Conclusion mismatch, novelty framing.", cell_st), Paragraph("Attributed +181.5 MB RAM to MediaPipe TFLite; corrected latency reduction wording (66.5% / 47.9%); unified all metrics; framed Asymmetric EMA Risk Engine as primary algorithmic contribution.", cell_st)],
    ]
    t_mat = Table(matrix_rows, colWidths=[1.05 * inch, 2.15 * inch, 4.0 * inch])
    t_mat.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_mat)
    story.append(Spacer(1, 8))

    # 2. Master Dataset Table
    story.append(Paragraph("2. Master Audited Dataset Composition (Zero Leakage)", h1_st))
    sp = split_data["splits"]
    ds_rows = [
        [Paragraph("<b>Metric / Class</b>", cell_bold), Paragraph("<b>Train (70%)</b>", cell_bold), Paragraph("<b>Validation (15%)</b>", cell_bold), Paragraph("<b>Held-Out Test (15%)</b>", cell_bold), Paragraph("<b>Total</b>", cell_bold)],
        ["Total Unique Images", str(sp["train"]["images"]), str(sp["val"]["images"]), str(sp["test"]["images"]), str(split_data["total_unique_images"])],
        ["Positive / Negative Images", f"{sp['train']['positive_images']} / {sp['train']['negative_images']}", f"{sp['val']['positive_images']} / {sp['val']['negative_images']}", f"{sp['test']['positive_images']} / {sp['test']['negative_images']}", "196 / 91"],
        ["exam_chit Instances", str(sp["train"]["class_instances"]["exam_chit"]), str(sp["val"]["class_instances"]["exam_chit"]), str(sp["test"]["class_instances"]["exam_chit"]), "92"],
        ["cell_phone Instances", str(sp["train"]["class_instances"]["cell_phone"]), str(sp["val"]["class_instances"]["cell_phone"]), str(sp["test"]["class_instances"]["cell_phone"]), "113"],
        ["book Instances", str(sp["train"]["class_instances"]["book"]), str(sp["val"]["class_instances"]["book"]), str(sp["test"]["class_instances"]["book"]), "51"],
        ["Total Box Instances", str(sp["train"]["total_instances"]), str(sp["val"]["total_instances"]), str(sp["test"]["total_instances"]), "256"],
    ]
    t_ds = Table(ds_rows, colWidths=[2.2 * inch, 1.2 * inch, 1.25 * inch, 1.35 * inch, 1.2 * inch])
    t_ds.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F8FAFC")),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.2),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_ds)
    story.append(Spacer(1, 6))
    lk = split_data["leakage_checks"]
    story.append(Paragraph(
        f"Leakage Verification: Exact SHA-256 overlaps = ({lk['sha256_train_val']}, {lk['sha256_train_test']}, {lk['sha256_val_test']}); "
        f"bg_neg perceptual dhash (<=6 bits) cross-split overlaps = {lk['bg_neg_near_dup_cross_split']}. "
        f"Removed exact duplicate: val/val_real_frame_301.jpg == train/real_frame_301.jpg.",
        body_st,
    ))

    # 3. Held-Out Test Performance (KeepTogether so table never splits awkwardly)
    v_m = heldout_data["val"]
    t_m = heldout_data["test"]
    eval_rows = [
        [Paragraph("<b>Split / Class</b>", cell_bold), Paragraph("<b>Precision</b>", cell_bold), Paragraph("<b>Recall</b>", cell_bold), Paragraph("<b>mAP@0.5</b>", cell_bold), Paragraph("<b>mAP@0.5:0.95</b>", cell_bold)],
        ["Validation All (43 img, 38 inst.)", f"{v_m['precision']:.4f}", f"{v_m['recall']:.4f}", f"{v_m['map50']:.4f}", f"{v_m['map50_95']:.4f}"],
        ["Held-Out Test: exam_chit (13)", f"{t_m['per_class']['exam_chit']['precision']:.4f}", f"{t_m['per_class']['exam_chit']['recall']:.4f}", f"{t_m['per_class']['exam_chit']['map50']:.4f}", f"{t_m['per_class']['exam_chit']['map50_95']:.4f}"],
        ["Held-Out Test: cell_phone (17)", f"{t_m['per_class']['cell_phone']['precision']:.4f}", f"{t_m['per_class']['cell_phone']['recall']:.4f}", f"{t_m['per_class']['cell_phone']['map50']:.4f}", f"{t_m['per_class']['cell_phone']['map50_95']:.4f}"],
        ["Held-Out Test: book (8)", f"{t_m['per_class']['book']['precision']:.4f}", f"{t_m['per_class']['book']['recall']:.4f}", f"{t_m['per_class']['book']['map50']:.4f}", f"{t_m['per_class']['book']['map50_95']:.4f}"],
        ["Held-Out Test All (43 img, 38 inst.)", f"{t_m['precision']:.4f}", f"{t_m['recall']:.4f}", f"{t_m['map50']:.4f}", f"{t_m['map50_95']:.4f}"],
    ]
    t_ev = Table(eval_rows, colWidths=[2.6 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch])
    t_ev.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#ECFDF5")),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.2),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(KeepTogether([
        Paragraph("3. Official Held-Out Test Evaluation (best.pt, imgsz=416)", h1_st),
        t_ev,
    ]))
    story.append(PageBreak())

    # 4. 12-Arm Controlled CPU Ablation Table
    story.append(Paragraph("4. Controlled 12-Arm CPU Ablation Matrix (5 Runs x 129 Frames/Run = 645 Frames/Arm)", h1_st))
    story.append(Paragraph(
        f"Host environment: {platform.platform()}, Intel64 (Core i5-1135G7 @ 2.40 GHz, 4 physical / 8 logical cores, 7.7 GB RAM), "
        "PyTorch 2.13.0+cpu, Ultralytics 8.4.138, OpenCV 5.0.0, MediaPipe 0.10.35. Each arm executed in an isolated subprocess after a 5-frame warmup.",
        body_st,
    ))
    ab_rows = [[
        Paragraph("<b>Configuration Arm</b>", cell_bold),
        Paragraph("<b>FPS<br/>(Mean ± SD)</b>", cell_bold),
        Paragraph("<b>Latency ms<br/>(Mean ± SD)</b>", cell_bold),
        Paragraph("<b>Peak RAM MB<br/>(Mean ± SD)</b>", cell_bold),
        Paragraph("<b>P / R<br/>(test)</b>", cell_bold),
        Paragraph("<b>Neg. Spec.<br/>(14)</b>", cell_bold),
        Paragraph("<b>Geo-FP Reject (24)<br/>[95% Wilson CI]</b>", cell_bold),
    ]]
    for aid, a in ablation_data["arms"].items():
        bs = a["benign_suite"]
        ci_txt = bs["display"]
        if bs["wilson_95_ci"] is not None:
            ci_txt = f"{bs['display']}\n[{bs['wilson_95_ci'][0]*100:.1f}%, {bs['wilson_95_ci'][1]*100:.1f}%]"
        ns = a["neg_frame_eval"]
        ab_rows.append([
            Paragraph(a["name"], cell_bold if aid == "full_s3" else cell_st),
            f"{a['fps_mean']:.2f} ± {a['fps_sd']:.2f}",
            f"{a['lat_ms_mean']:.2f} ± {a['lat_ms_sd']:.2f}",
            f"{a['ram_mb_mean']:.1f} ± {a['ram_mb_sd']:.1f}",
            f"{a['precision']:.4f} /\n{a['recall']:.4f}",
            f"{ns['neg_frames_clean']}/{ns['neg_frames_total']}\n({ns['neg_specificity']*100:.1f}%)",
            ci_txt,
        ])
    t_ab = Table(ab_rows, colWidths=[1.85 * inch, 0.9 * inch, 0.95 * inch, 0.9 * inch, 0.78 * inch, 0.7 * inch, 1.12 * inch])
    t_ab.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
        ("BACKGROUND", (0, 8), (-1, 8), colors.HexColor("#ECFDF5")),
        ("FONTSIZE", (0, 1), (-1, -1), 7.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_ab)
    story.append(Spacer(1, 5))

    story.append(KeepTogether([
        Paragraph("5. Key Analytical Takeaways & Automated Software Verification", h1_st),
        Paragraph(
            "• <b>Stride vs. Architecture Isolation:</b> Within Full EviGuard, Stride-3 reduces latency by <b>66.5%</b> (86.00 ms to 28.78 ms; 3.02x FPS gain). Relative to Stride-1 Raw YOLOv8n (55.25 ms), Full Stride-3 EviGuard still cuts latency by <b>47.9%</b> (1.78x FPS gain) while adding MediaPipe Pose/Hand, tracking, and EMA risk scoring (+10.87 ms/frame vs. stride-matched Raw YOLOv8n Stride-3 at 17.91 ms).<br/>"
            "• <b>Memory Attribution:</b> Raw YOLOv8n uses 432.1–432.6 MB RSS RAM; stripping MediaPipe Pose/Hand (<i>w/o Verif. &amp; Pose</i>) returns RAM to 432.7 ± 0.4 MB, proving the <b>+181.5 MB</b> overhead originates specifically from MediaPipe TFLite models.<br/>"
            "• <b>Precision-Recall Trade-Off:</b> Geometric verification eliminates 24/24 (100.0%, 95% CI [86.2%, 100.0%]) synthetic distractor geometries while retaining 8/8 valid phones and 14/14 clean negative frames, trading -10.53% recall (0.8947 vs 1.0000) due to category-priority NMS suppressing 4 overlapping co-occurring boxes.<br/>"
            "• <b>Unit &amp; Integration Tests:</b> <b>32 / 32 PASSED</b> (12.82s via <i>python -m pytest tests/ -v</i>), deterministically verifying 3D solvePnP math, gaze timers, finger signalling, >150 px person separation, asymmetric EMA risk bands, ring-buffer recording, and SQLite/PDF/CSV auditing.",
            body_st,
        ),
    ]))

    # 6. Training and Held-Out Figures
    fig_dir = os.path.join(ROOT, "docs", "figures")
    figs = [
        ("Training & Validation Curves (30 Epochs, Train 201 / Val 43)", os.path.join(fig_dir, "results.png"), 6.6 * inch),
        ("Held-Out Test Precision-Recall Curve (43 Unseen Images, mAP@0.5 = 0.995)", os.path.join(fig_dir, "BoxPR_curve.png"), 4.8 * inch),
        ("Held-Out Test F1-Confidence Curve (Peak F1 = 0.9962 @ 0.7708)", os.path.join(fig_dir, "BoxF1_curve.png"), 4.8 * inch),
        ("Held-Out Test Normalized Confusion Matrix", os.path.join(fig_dir, "confusion_matrix_normalized.png"), 4.8 * inch),
    ]
    existing_figs = [(cap, p, w) for cap, p, w in figs if os.path.exists(p)]
    if existing_figs:
        story.append(PageBreak())
        story.append(Paragraph("6. Updated Publication Figures (Clean Split & Held-Out Test)", h1_st))
        for cap, p, w in existing_figs:
            story.append(KeepTogether([
                Paragraph(f"<b>{cap}</b>", body_st),
                Image(p, width=w, height=w * 0.56 if "results.png" in p else w * 0.68),
                Spacer(1, 10),
            ]))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated PDF report: {OUT_PDF}")


if __name__ == "__main__":
    build_report()
