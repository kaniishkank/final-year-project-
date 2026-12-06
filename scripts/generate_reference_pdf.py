"""
Script to generate a professional academic reference PDF for:
YOLO Model Accuracy Comparison, Extensibility Guide (YOLOv26 / Future Models), and Training Dataset Breakdown.
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "EviGuard AI Proctoring — Computer Vision Model Reference Guide")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)

        # Footer
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_text)
        self.drawString(54, 36, "Confidential & Academic Reference — EviGuard AI System")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        self.restoreState()


def create_pdf(output_filename: str):
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    doc = SimpleDocTemplate(
        output_filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor('#475569'),
        spaceAfter=14
    )

    h1_style = ParagraphStyle(
        'Heading1Custom',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=colors.HexColor('#1E3A8A'),
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2Custom',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor('#0369A1'),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'BodyCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13.5,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        'BulletCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#1E293B'),
        leftIndent=14,
        spaceAfter=4
    )

    callout_style = ParagraphStyle(
        'CalloutText',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=12.5,
        textColor=colors.HexColor('#0F172A')
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
        alignment=1
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#1E293B')
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#0F172A')
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("YOLO Model Architecture, Accuracy Benchmarks & Extensibility Guide", title_style))
    story.append(Paragraph("Academic Reference Document for EviGuard AI Proctoring System", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#1E3A8A'), spaceAfter=12))

    # Section 1: Accuracy Comparison Table
    story.append(Paragraph("1. Comparative Architecture & Deployment Profile (YOLOv8n vs. Alternatives)", h1_style))
    story.append(Paragraph(
        "In real-time edge applications such as online exam proctoring, a vision model must achieve high mean Average Precision (mAP) while maintaining real-time responsiveness on commodity CPU laptops without dedicated GPUs. Below is a comparative architectural evaluation:",
        body_style
    ))

    # Benchmark Table
    table_data = [
        [
            Paragraph("Model Architecture", table_header_style),
            Paragraph("Type / Paradigm", table_header_style),
            Paragraph("Parameters / Footprint", table_header_style),
            Paragraph("Target Hardware Profile", table_header_style),
            Paragraph("AI Proctoring Viability", table_header_style)
        ],
        [
            Paragraph("<b>YOLOv8 Nano (Active Model)</b>", table_cell_style),
            Paragraph("Single-Stage (Anchor-Free C2f)", table_cell_style),
            Paragraph("3.01M params<br/>6.2 MB (<code>best.pt</code>)", table_cell_style),
            Paragraph("CPU-Friendly (416x416)<br/>High-FPS GPU Capable", table_cell_style),
            Paragraph("<font color='#059669'><b>Ideal (Deployed)</b></font> — Custom 30-epoch <code>best.pt</code> reaches 0.982 mAP@0.5.", table_cell_style)
        ],
        [
            Paragraph("<b>YOLOv8 Small / Medium</b>", table_cell_style),
            Paragraph("Single-Stage (Anchor-Free C2f)", table_cell_style),
            Paragraph("11.2M / 25.9M params", table_cell_style),
            Paragraph("Heavy on CPU<br/>Recommended for GPU", table_cell_style),
            Paragraph("<font color='#D97706'><b>GPU Preferred</b></font> — Higher capacity, but ~3.7x-8.6x heavier for CPU-only laptops.", table_cell_style)
        ],
        [
            Paragraph("<b>Faster R-CNN (ResNet-50)</b>", table_cell_style),
            Paragraph("Two-Stage (RPN + RoI)", table_cell_style),
            Paragraph("~41.8M params", table_cell_style),
            Paragraph("Severe Lag on CPU<br/>GPU Required", table_cell_style),
            Paragraph("<font color='#DC2626'><b>Unsuitable</b></font> — Two-stage proposal overhead causes live frame drops.", table_cell_style)
        ],
        [
            Paragraph("<b>SSD MobileNet v2</b>", table_cell_style),
            Paragraph("Single-Stage (Anchor-Based)", table_cell_style),
            Paragraph("~4.3M params", table_cell_style),
            Paragraph("Lightweight CPU", table_cell_style),
            Paragraph("<font color='#D97706'><b>Suboptimal</b></font> — Anchor-based head struggles with rotated/occluded small chits.", table_cell_style)
        ],
        [
            Paragraph("<b>RT-DETR (Vision Transformer)</b>", table_cell_style),
            Paragraph("Transformer (DETR)", table_cell_style),
            Paragraph("~32M+ params", table_cell_style),
            Paragraph("VRAM / GPU Intensive", table_cell_style),
            Paragraph("<font color='#D97706'><b>GPU Only</b></font> — High precision, but impractical on commodity CPU exam machines.", table_cell_style)
        ]
    ]

    col_widths = [105, 95, 75, 95, 134]
    t = Table(table_data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E3A8A')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

    # Section 2: Core Advantages
    story.append(Paragraph("2. Technical Advantages of YOLOv8 Nano in AI Proctoring", h1_style))
    story.append(Paragraph("<b>1. Single-Stage Regression (Low CPU Latency):</b> Unlike two-stage detectors that generate regional proposals before classification, YOLOv8n formulates object detection as a unified spatial regression problem with lightweight C2f blocks.", bullet_style))
    story.append(Paragraph("<b>2. Anchor-Free Head Architecture:</b> YOLOv8n uses an anchor-free task-aligned assigner that predicts center offsets and box dimensions directly, enhancing detection of rotated smartphones, books, and exam chits.", bullet_style))
    story.append(Paragraph("<b>3. CPU Edge Deployment:</b> With 3.01M parameters and a 6.2 MB checkpoint (<code>best.pt</code>), YOLOv8n runs reliably on commodity CPU-only hardware (416x416 input) without requiring a CUDA GPU.", bullet_style))
    story.append(Paragraph("<b>4. Factory-Pattern Extensibility:</b> <code>DetectorFactory</code> wraps Ultralytics models behind <code>BaseDetector</code>, supporting seamless upgrades to YOLOv8s, YOLO11n, or future Ultralytics checkpoints.", bullet_style))

    story.append(Spacer(1, 10))

    # Section 3: Implementing YOLOv8n in EviGuard
    story.append(Paragraph("3. Implementing YOLOv8n & Custom Weights in EviGuard", h1_style))
    story.append(Paragraph(
        "<b>Model Lineage & Architecture:</b> The <b>EviGuard</b> proctoring engine integrates <b>YOLOv8 Nano</b> via Ultralytics (<code>ultralytics 8.4.138</code>) and PyTorch. A dual-model runtime pairs COCO-pretrained <code>yolov8n.pt</code> (person/intruder and gadget tracking) with custom 30-epoch <code>best.pt</code> (<code>exam_chit</code>, <code>cell_phone</code>, <code>book</code>).",
        body_style
    ))

    # Step-by-step Callout Box
    callout_data = [[
        Paragraph(
            "<b>How YOLOv8n is Integrated in EviGuard:</b><br/>"
            "<b>Step 1:</b> Custom 30-epoch weights (<code>best.pt</code>) and base COCO weights (<code>yolov8n.pt</code>) reside in the workspace.<br/>"
            "<b>Step 2:</b> <code>config.yaml</code> configures the detection engine:<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;<code>detection:</code><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<code>model_type: 'yolov8'</code>&nbsp;&nbsp;# Active Ultralytics YOLOv8 engine<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<code>model_path: 'best.pt'</code>&nbsp;&nbsp;# Custom 3-class malpractice weights<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<code>person_model_path: 'yolov8n.pt'</code>&nbsp;&nbsp;# Person &amp; secondary gadget detector<br/>"
            "<b>Step 3:</b> <code>DetectorFactory</code>, <code>EviGuardRobustEngine</code>, and <code>EviGuardPipeline</code> fuse YOLO detections with MediaPipe 3D Pose/Hands, CustomTracker, and the 4-Tier EMA Risk Engine.",
            callout_style
        )
    ]]
    callout_table = Table(callout_data, colWidths=[504])
    callout_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F0F9FF')),
        ('BOX', (0, 0), (-1, -1), 1.0, colors.HexColor('#0284C7')),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(callout_table)
    story.append(Spacer(1, 10))

    # Section 4: Training Datasets Analysis
    story.append(Paragraph("4. Dataset & Fine-Tuning Analysis for EviGuard YOLOv8n", h1_style))
    story.append(Paragraph(
        "EviGuard combines large-scale COCO/ImageNet pretraining in <code>yolov8n.pt</code> with a curated 288-image proctoring fine-tuning dataset (<code>dataset/data.yaml</code>):",
        body_style
    ))

    # Dataset Summary Table
    ds_table_data = [
        [
            Paragraph("Dataset Benchmark", table_header_style),
            Paragraph("Image Count", table_header_style),
            Paragraph("Annotations / Classes", table_header_style),
            Paragraph("Role in Model Pipeline", table_header_style)
        ],
        [
            Paragraph("<b>MS COCO 2017</b><br/>(Pretraining Base)", table_cell_style),
            Paragraph("<b>330,000+ total images</b><br/>&bull; 118,287 Train<br/>&bull; 5,000 Validation", table_cell_style),
            Paragraph("<b>1.5M+</b> bounding boxes across <b>80 classes</b> (Person, Phone, Book, Laptop).", table_cell_style),
            Paragraph("<b>Base Pretraining &amp; Person Tracking:</b> Powers <code>yolov8n.pt</code> candidate and secondary-person detection.", table_cell_style)
        ],
        [
            Paragraph("<b>EviGuard Custom Dataset</b><br/>(<code>dataset/data.yaml</code>)", table_cell_style),
            Paragraph("<b>288 images total</b><br/>&bull; 230 Train (158 pos, 72 neg)<br/>&bull; 58 Val (39 pos, 19 neg)", table_cell_style),
            Paragraph("<b>257 instances</b> across <b>3 classes</b>: <code>exam_chit</code>, <code>cell_phone</code>, <code>book</code>.", table_cell_style),
            Paragraph("<b>30-Epoch Domain Fine-Tuning:</b> Produces <code>best.pt</code> (0.982 mAP@0.5, 0.965 mAP@0.5:0.95) with hard-negative FP suppression.", table_cell_style)
        ]
    ]

    t_ds = Table(ds_table_data, colWidths=[130, 110, 130, 134])
    t_ds.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0369A1')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(t_ds)
    story.append(Spacer(1, 12))

    # Section 5: Summary for Final Year Project
    story.append(Paragraph("5. Summary & Academic Justification for EviGuard", h1_style))
    story.append(Paragraph("<b>1. Proven Balance:</b> YOLOv8 Nano provides the best accuracy-to-compute ratio for CPU-only proctoring clients, achieving 0.982 mAP@0.5 with only 3.01M parameters.", bullet_style))
    story.append(Paragraph("<b>2. Extensibility:</b> Because the system employs an abstract <code>BaseDetector</code> interface, newer Ultralytics architectures can be swapped in via configuration with zero modification to business logic.", bullet_style))
    story.append(Paragraph("<b>3. Multi-Modal Integration:</b> YOLOv8n detections seamlessly fuse with MediaPipe 3D Head Pose (solvePnP), Hand Landmarks, CustomTracker, and the 4-Tier EMA Risk Engine for explainable audit reporting.", bullet_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Reference PDF successfully created at: {output_filename}")


if __name__ == "__main__":
    out_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "YOLO_Accuracy_and_Integration_Reference.pdf"))
    create_pdf(out_path)
