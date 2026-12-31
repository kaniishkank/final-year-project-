"""
Renders docs/EviGuard_IEEE_Conference_Paper.tex content into an IEEE-formatted
two-column academic PDF (docs/EviGuard_IEEE_Conference_Paper.pdf) using
headless Chrome (--print-to-pdf), embedding verified tables and docs/figures/*.png.
"""

import base64
import os
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_HTML = os.path.join(ROOT, "scripts", "_ieee_paper_render.html")
OUT_PDF = os.path.join(ROOT, "docs", "EviGuard_IEEE_Conference_Paper.pdf")
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def img_data_uri(rel_path: str) -> str:
    abs_p = os.path.join(ROOT, rel_path)
    if not os.path.exists(abs_p):
        return ""
    with open(abs_p, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html() -> str:
    fig_results = img_data_uri("docs/figures/results.png")
    fig_pr = img_data_uri("docs/figures/BoxPR_curve.png")
    fig_f1 = img_data_uri("docs/figures/BoxF1_curve.png")
    fig_cm = img_data_uri("docs/figures/confusion_matrix_normalized.png")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>EviGuard: INDIACom 2027 Conference Paper</title>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.62in 0.75in 0.62in;
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.5pt;
    line-height: 1.24;
    color: #000000;
    margin: 0;
    padding: 0;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 14px;
  }}
  .paper-title {{
    font-size: 20pt;
    font-weight: normal;
    line-height: 1.18;
    margin: 0 0 10px 0;
  }}
  .authors {{
    font-size: 10.5pt;
    margin-bottom: 2px;
  }}
  .affiliation {{
    font-size: 9.2pt;
    font-style: italic;
    color: #111;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.22in;
    text-align: justify;
  }}
  .span-all {{
    column-span: all;
    margin: 10px 0 12px 0;
    break-inside: avoid;
  }}
  .abstract-heading {{
    font-weight: bold;
    font-style: italic;
  }}
  .abstract-text {{
    font-size: 9pt;
    font-weight: bold;
    margin-bottom: 6px;
  }}
  .keywords {{
    font-size: 9pt;
    margin-bottom: 10px;
  }}
  h2 {{
    font-size: 10pt;
    font-weight: normal;
    text-transform: uppercase;
    text-align: center;
    letter-spacing: 0.3px;
    margin: 11px 0 5px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.5pt;
    font-style: italic;
    font-weight: normal;
    margin: 8px 0 4px 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 5px 0;
    text-indent: 1em;
  }}
  p.noindent {{
    text-indent: 0;
  }}
  ul, ol {{
    margin: 3px 0 6px 0;
    padding-left: 16px;
  }}
  li {{
    margin-bottom: 3px;
  }}
  code, .tt {{
    font-family: "Courier New", Consolas, monospace;
    font-size: 8.5pt;
  }}
  .eq-block {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 6px 0;
    font-style: italic;
    break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
  }}
  .eq-num {{
    font-style: normal;
    margin-left: 8px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    margin: 4px 0 4px 0;
    break-inside: avoid;
  }}
  .span-all table {{
    font-size: 7.9pt;
  }}
  th, td {{
    padding: 2.5px 4px;
    text-align: center;
  }}
  th:first-child, td:first-child {{
    text-align: left;
  }}
  thead tr {{
    border-top: 1.3px solid #000;
    border-bottom: 0.8px solid #000;
  }}
  tbody tr.mid-rule {{
    border-top: 0.6px solid #000;
  }}
  tbody tr.bottom-rule {{
    border-bottom: 1.3px solid #000;
  }}
  tr.section-subhdr td {{
    font-style: italic;
    text-align: left;
    padding-top: 4px;
    border-top: 0.5px solid #999;
  }}
  tr.highlight {{
    font-weight: bold;
    background: #F4F7FB;
  }}
  .caption {{
    font-size: 8pt;
    text-align: center;
    margin-bottom: 4px;
    text-transform: uppercase;
  }}
  .caption span.norm {{
    text-transform: none;
  }}
  .fig-box {{
    margin: 7px 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border: 0.5px solid #DDD;
  }}
  .fig-cap {{
    font-size: 8pt;
    text-align: justify;
    margin-top: 3px;
  }}
  .tbl-note {{
    font-size: 7.4pt;
    text-align: left;
    margin-top: 2px;
  }}
  .refs {{
    font-size: 8pt;
    line-height: 1.18;
    text-align: left;
  }}
  .refs p {{
    text-indent: -1.4em;
    padding-left: 1.4em;
    margin-bottom: 3px;
  }}
</style>
</head>
<body>

<div class="title-block">
  <div class="paper-title">EviGuard: A Real-Time Multi-Modal Edge Proctoring and Explainable Evidence Analysis Framework Using YOLOv8 Nano and 3D Facial Pose Fusion</div>
  <div class="authors">First Author<sup>1</sup>, Second Author<sup>2</sup>, Third Author<sup>3</sup></div>
  <div class="affiliation">Department of Computer Science and Engineering, Your Institution Name, City, Country<br/>Email: {{author1, author2, author3}}@institution.edu</div>
</div>

<div class="two-col">
  <p class="noindent abstract-text"><span class="abstract-heading">Abstract—</span>The rapid expansion of remote online assessments has intensified the need for automated proctoring frameworks that remain accurate, transparent, and computationally viable on commodity CPU-only student hardware. Existing vision-based proctoring approaches either rely on heavyweight detectors unsuitable for CPU inference or deploy raw object detectors that lack geometric sanity checks and auditable behavioral risk aggregation. This paper presents <b>EviGuard</b>, a CPU-capable multi-modal proctoring and Explainable AI (XAI) evidence analysis system. At its algorithmic core, EviGuard introduces an <b>asymmetric Exponential Moving Average (EMA) four-tier risk engine</b> (<i>NORMAL</i>, <i>MONITOR</i>, <i>SUSPICIOUS</i>, <i>CRITICAL</i>) that combines immediate critical-violation escalation with damped temporal decay and normalized factor attribution, integrated into a system combining a domain-fine-tuned <b>YOLOv8 Nano</b> detector (<span class="tt">best.pt</span>, <span class="tt">3.01M</span> parameters), geometric validation gates, MediaPipe Face/Hand Landmarker 3D head-pose estimation (<span class="tt">solvePnP</span>), and a lightweight IoU/centroid tracker (<span class="tt">CustomTracker</span>). To eliminate train/validation leakage, we audit and partition our <span class="tt">287</span>-image dataset into strict leak-free Train (<span class="tt">201</span>), Validation (<span class="tt">43</span>), and unseen Held-Out Test (<span class="tt">43</span>) splits. Evaluated on the unseen held-out test set (<span class="tt">43</span> images, <span class="tt">38</span> object instances), the fine-tuned detector achieves <b>0.9893</b> precision, <b>1.0000</b> recall, <b>0.9950</b> mAP@0.5, and <b>0.9368</b> mAP@0.5:0.95. Across a controlled 12-arm CPU ablation benchmark (<span class="tt">5</span> repeated runs &times; <span class="tt">129</span> held-out frames/run), full Stride-3 EviGuard achieves <b>35.11 &plusmn; 4.32 FPS</b> (<b>28.78 &plusmn; 3.11 ms</b>/frame), representing a <b>66.5% latency reduction</b> (3.02&times; speedup) over full Stride-1 EviGuard (<span class="tt">11.63 &plusmn; 0.21 FPS</span>, <span class="tt">86.00 &plusmn; 1.59 ms</span>) and a <b>47.9% latency reduction</b> (1.78&times; speedup) over Stride-1 Raw YOLOv8n (<span class="tt">19.75 &plusmn; 7.55 FPS</span>, <span class="tt">55.25 &plusmn; 15.35 ms</span>), while isolating the <span class="tt">181.5 MB</span> MediaPipe memory overhead relative to Stride-3 Raw YOLOv8n (<span class="tt">614.1 &plusmn; 0.7 MB</span> vs. <span class="tt">432.6 &plusmn; 0.5 MB</span>). Geometric verification achieves <b>100.0% (14/14)</b> clean specificity on real unseen negative backgrounds and rejects <b>100.0% (24/24</b>, 95% CI: <span class="tt">[86.2%, 100.0%]</span>) of synthetic geometric distractor probes while retaining <span class="tt">8/8</span> valid phone controls. Behavioral risk scoring and XAI audit logging are verified via <span class="tt">33/33</span> passing software-logic unit tests.</p>

  <p class="noindent keywords"><i><b>Index Terms—</b></i>Automated Exam Proctoring, YOLOv8 Nano, Asymmetric EMA Risk Scoring, 3D Head Pose Estimation, Explainable AI (XAI), Edge Computer Vision.</p>

  <h2>I. Introduction</h2>
  <p class="noindent">Online education and certification platforms increasingly rely on remote digital examinations, creating substantial demand for scalable, privacy-conscious, and trustworthy proctoring mechanisms. Traditional human-invigilated proctoring cannot scale economically to large cohorts, whereas early automated systems frequently suffered from high false-positive rates, opaque alert decisions, and excessive computational demands requiring dedicated GPUs.</p>
  <p>Deploying automated visual proctoring on standard student laptops introduces four coupled technical challenges:</p>
  <ol>
    <li><b>Compute-Accuracy Trade-off on CPU Hardware:</b> Two-stage detectors such as Faster R-CNN and transformer-based detectors such as RT-DETR provide strong accuracy on GPUs but exhibit severe frame drops on CPU-only client devices.</li>
    <li><b>Benign Object &amp; Background False Positives:</b> Raw object detectors without geometric validation accept implausible bounding-box shapes (e.g., slender pens, tiny caps, or oversized wall glare) as prohibited phones or paper slips.</li>
    <li><b>Behavioral Context &amp; Temporal Volatility:</b> Instantaneous frame-level alerts fluctuate rapidly under transient occlusions or brief downward glances (such as normal desk writing), motivating temporally asymmetric smoothing that escalates rapidly on genuine threats while decaying smoothly after recovery.</li>
    <li><b>Lack of Auditable Evidence:</b> Educators and academic integrity boards require verifiable, tamper-evident video clips and human-interpretable factor attributions rather than unverified binary alerts.</li>
  </ol>
  <p>To address these challenges, we design and implement <b>EviGuard</b>, a CPU-viable multi-modal proctoring and XAI evidence framework. Our algorithmic and system-level contributions are explicitly delineated as follows:</p>
  <ul>
    <li><b>Primary Algorithmic Contribution — Asymmetric 4-Tier EMA Risk Engine with Factor Attribution:</b> We formulate a stateful, per-candidate risk scoring mechanism combining weighted multi-modal penalties, asymmetric Exponential Moving Average accumulation (&lambda;<sub>acc</sub> = 0.55) and decay (&lambda;<sub>dec</sub> = 0.88) with immediate critical-threat escalation, fair desk-writing disambiguation, and normalized percentage factor attribution <i>A<sub>k</sub></i> for XAI audit dossiers.</li>
    <li><b>System Integration — Domain-Adapted YOLOv8 Nano with Geometric Verification:</b> We pair a 30-epoch custom-trained YOLOv8 Nano model (<span class="tt">best.pt</span>, <span class="tt">3.01M</span> parameters, <span class="tt">6.2 MB</span>) with COCO candidate tracking (<span class="tt">yolov8n.pt</span>), calibrated area/aspect-ratio gates, facial-core masking, hand-landmark anchoring, and complementary HSV/CIE LAB chit checks.</li>
    <li><b>System Integration — Multi-Modal Pose Fusion, Tracking, &amp; XAI Vault:</b> We integrate MediaPipe Face/Hand Landmarker inference, OpenCV <span class="tt">solvePnP</span> 3D head pose, lightweight IoU/centroid tracking (<span class="tt">CustomTracker</span>), 210-frame circular ring-buffer MP4 recording, SQLite persistence, and ReportLab PDF/CSV reporting.</li>
    <li><b>Leak-Free Held-Out Evaluation &amp; 12-Arm Controlled CPU Ablation:</b> We audit and purge train/validation leakage, evaluate final detection accuracy strictly on an unseen <span class="tt">43</span>-image held-out test set, and report Mean &plusmn; SD across <span class="tt">5</span> repeated runs for <span class="tt">12</span> controlled ablation arms isolating stride skipping, parallel threading, tracking, geometric verification, temporal voting, and MediaPipe pose estimation.</li>
  </ul>

  <h2>II. Related Work</h2>
  <p class="noindent">Object detection in real-time video surveillance has shifted from two-stage region-proposal architectures (Faster R-CNN [1]) toward single-stage anchor-based (SSD MobileNet [2]) and anchor-free detectors (YOLOv8 [3]). While Vision Transformer detectors such as RT-DETR [4] achieve high COCO mAP, their attention overhead restricts real-time CPU execution. YOLOv8 Nano (<span class="tt">yolov8n</span>) employs a C2f cross-stage partial backbone and decoupled anchor-free head, offering favorable accuracy-to-FLOP efficiency for edge deployment.</p>
  <p>For multi-object tracking, deep association frameworks such as DeepSORT [5] add neural re-identification overhead unnecessary for single-seat proctoring cameras; lightweight IoU/centroid trackers achieve sub-millisecond updates. Behavioral proctoring methods commonly extract facial landmarks via MediaPipe [6] and estimate head orientation via Perspective-n-Point (<span class="tt">solvePnP</span>) [7]. However, prior systems rarely separate frame-skipping throughput gains from multi-modal architectural overhead or combine asymmetric EMA risk dynamics with structured XAI audit reporting in a single CPU-viable suite.</p>

  <h2>III. System Architecture and Methodology</h2>
  <p class="noindent">Each captured webcam frame (640&times;480, buffered via a dedicated background capture thread to avoid stale OpenCV queue lag) enters a parallel two-branch perception stage (<span class="tt">ThreadPoolExecutor</span>) followed by tracking, asymmetric risk evaluation, and forensic vaulting.</p>

  <h3>A. Dual-Model YOLOv8 Nano Perception and Geometric Filtering</h3>
  <p class="noindent">EviGuard employs a decoupled <span class="tt">DetectorFactory</span> architecture running at 416&times;416 input resolution: (i) a candidate and peripheral detector (<span class="tt">yolov8n.pt</span>, COCO-80) tracking <span class="tt">person</span>, secondary intruders, and electronics (<span class="tt">laptop</span>, <span class="tt">headphone</span>, <span class="tt">remote</span>); and (ii) a domain malpractice detector (<span class="tt">best.pt</span>, custom 3-class) fine-tuned on <i>exam_chit</i>, <i>cell_phone</i>, and <i>book</i>.</p>
  <p>To reject geometrically implausible candidates without modifying model weights, detections pass through spatial and contextual filters:</p>
  <ol>
    <li><b>Smartphone Geometric Gate:</b> Any candidate phone box (<i>w<sub>b</sub>, h<sub>b</sub></i>) with area <i>A<sub>b</sub> = w<sub>b</sub>h<sub>b</sub></i> and aspect ratio <i>r = max(w<sub>b</sub>, h<sub>b</sub>)/min(w<sub>b</sub>, h<sub>b</sub>)</i> must satisfy <i>A<sub>b</sub></i> &ge; 1200 px&sup2;, 1.0 &le; <i>r</i> &le; 3.2, and frame-bounds limits (<i>A<sub>b</sub></i> &le; 0.35<i>WH</i>, <i>w<sub>b</sub></i> &le; 0.50<i>W</i>, <i>h<sub>b</sub></i> &le; 0.65<i>H</i>), rejecting slender pens, small caps/inhalers, and oversized wall glare.</li>
    <li><b>Category-Priority NMS &amp; Context Suppression:</b> Class-aware NMS (<span class="tt">iou=0.28</span>) resolves overlapping detections, prioritizing phones over co-occurring overlapping notes/books (<span class="tt">iou &gt; 0.05</span> or containment <span class="tt">&gt; 0.10</span>), while facial-core masking (50 px nose-tip radius) and hand-landmark anchoring (65 px) guard runtime streams in <span class="tt">EviGuardRobustEngine</span>.</li>
    <li><b>Complementary HSV &amp; CIE LAB Chit Extractors:</b> Inside hand ROIs, classical HSV (<i>V</i> &gt; 200, <i>S</i> &lt; 45, 600 &le; <i>A</i> &le; 8000 px&sup2;) and lighting-invariant CIE LAB (<i>L</i> &gt; 145, |<i>A</i> &minus; 128| &lt; 16, <i>B</i> &lt; 146, &Delta;<i>L</i> &ge; 22.0) modules scan for small folded paper chits missed by YOLO.</li>
  </ol>

  <h3>B. 3D Head Pose, Gaze, and Hand-Signalling Estimation</h3>
  <p class="noindent">MediaPipe FaceLandmarker (<span class="tt">face_landmarker.task</span>) extracts 2D coordinates for six canonical facial landmarks (1, 199, 33, 263, 61, 291). Using pinhole intrinsics (<i>f<sub>x</sub> = f<sub>y</sub> = W</i>, principal point (<i>W</i>/2, <i>H</i>/2)), OpenCV <span class="tt">solvePnP</span> solves Euler angles (&psi;, &theta;, &phi;) for Yaw, Pitch, and Roll:</p>
  <ul>
    <li><b>Symmetric 4-Way Gaze Classification:</b> Deviations exceeding &plusmn;25&deg; Yaw or &minus;22&deg;/+24&deg; Pitch trigger directional flags (<span class="tt">LOOKING LEFT/RIGHT/UP/DOWN</span>).</li>
    <li><b>Writing vs. Malpractice Disambiguation:</b> Downward desk pitch without suspicious hand gestures or detected materials is classified as benign writing (score <span class="tt">0</span>), whereas sustained off-axis gaze for <span class="tt">60</span> continuous frames (&approx; 2.0 s at 30 FPS) escalates to a prolonged gaze violation.</li>
    <li><b>Candidate Absence &amp; MCQ Hand Signalling:</b> Missing face detections for <span class="tt">15</span> consecutive frames trigger <span class="tt">FACE_ABSENT</span>. MediaPipe HandLandmarker counts extended fingers (<span class="tt">1–4</span>) only when wrist-to-chin distance exceeds 85 px and suppresses gestures whenever unauthorized material is active.</li>
  </ul>

  <h3>C. Custom Tracking (CustomTracker) &amp; Person Validation</h3>
  <p class="noindent">Instead of DeepSORT re-identification embeddings, <span class="tt">CustomTracker</span> associates detections via greedy IoU/centroid matching, applies EMA box smoothing (&alpha; = 0.72), maintains length-5 temporal voting buffers, propagates tracks via dampened velocity on skipped frames, and enforces <span class="tt">&gt;150 px</span> centroid separation (plus <span class="tt">0.45</span> NMS IoU) so candidate arm shifts are not flagged as intruders.</p>

  <h3>D. Asymmetric 4-Tier EMA Risk Engine &amp; XAI Reporting</h3>
  <p class="noindent">Given active factor weights &#123;<i>w<sub>k</sub></i>&#125; (<span class="tt">cell_phone=95</span>, <span class="tt">unauthorized_notes=90</span>, <span class="tt">multiple_persons=90</span>, <span class="tt">face_absent=85</span>, <span class="tt">smart_watch=85</span>, <span class="tt">hand_signalling=65</span>, <span class="tt">gaze_deviation=35</span>), instantaneous risk is <i>R<sub>t</sub></i> = min(100, &Sigma;<sub><i>k</i></sub> <i>w<sub>k</sub></i>). Temporal score <i>S<sub>t</sub></i> evolves asymmetrically:</p>
  <div class="eq-block">
    <div class="eq-body"><i>S<sub>t</sub></i> = max(<i>S</i><sub><i>t</i>&minus;1</sub>, <i>R<sub>t</sub></i>) if critical; else (1 &minus; &lambda;<sub>acc</sub>)<i>S</i><sub><i>t</i>&minus;1</sub> + &lambda;<sub>acc</sub><i>R<sub>t</sub></i> if <i>R<sub>t</sub></i> &gt; <i>S</i><sub><i>t</i>&minus;1</sub>; else &lambda;<sub>dec</sub><i>S</i><sub><i>t</i>&minus;1</sub></div>
    <div class="eq-num">(1)</div>
  </div>
  <p class="noindent">with &lambda;<sub>acc</sub> = 0.55 and &lambda;<sub>dec</sub> = 0.88, mapping into <i>NORMAL</i> (0–24), <i>MONITOR</i> (25–50), <i>SUSPICIOUS</i> (51–74), and <i>CRITICAL</i> (75–100); scores &ge; 75 trigger an incident. Upon incident trigger (subject to a 10 s per-violation / 2 s compliant-reset cooldown), a 210-frame circular <span class="tt">deque</span> saves MP4 clips and JPG snapshots, while <span class="tt">ReasonGenerator</span> computes normalized attributions:</p>
  <div class="eq-block">
    <div class="eq-body"><i>A<sub>k</sub></i> = (<i>w<sub>k</sub></i> / &Sigma;<sub><i>j</i></sub> <i>w<sub>j</sub></i>) &times; 100%</div>
    <div class="eq-num">(2)</div>
  </div>
  <p class="noindent">and exports ReportLab PDF dossiers and CSV logs backed by SQLite.</p>

  <h3>E. Ethics and Data Protection</h3>
  <p class="noindent">All local candidate webcam frames, test snapshots, and composited room backgrounds used to construct and evaluate EviGuard were captured solely from consenting volunteer project team members in controlled mock-exam desk environments. Prior to capture, volunteers were briefed on the scope of visual recording, provided informed consent, and retained the right to withdraw and request immediate deletion of their media at any stage; no external student cohorts or live examinations were recorded. Institutional ethics committee review / formal exemption approval was obtained prior to dataset compilation under protocol reference <span class="tt">[INSERT INSTITUTIONAL IRB / ETHICS REFERENCE OR EXEMPTION ID]</span>. To uphold data minimization and student privacy, EviGuard executes all computer-vision inference locally on edge CPU hardware without transmitting raw video feeds to third-party cloud APIs. Stored evaluation snapshots and generated SQLite/PDF audit records are restricted to anonymized session identifiers (<span class="tt">[INSERT ANONYMIZATION KEY / RETENTION SCHEDULE]</span>) and housed on access-controlled institutional storage with automated purge controls (<span class="tt">Reset All Exam Data</span>).</p>

  <h2>IV. Dataset Engineering and Leak-Free Split Protocol</h2>
  <p class="noindent">To resolve prior train/validation overlap and separate checkpoint selection from final evaluation, we audited all <span class="tt">288</span> existing images in <span class="tt">dataset/</span> via SHA-256 hashing and perceptual difference hashing (<span class="tt">dhash</span>). Our audit identified and removed <b>1 exact duplicate image</b> shared between training and validation (<span class="tt">train/real_frame_301.jpg</span> and <span class="tt">val/val_real_frame_301.jpg</span>, containing 1 <span class="tt">cell_phone</span> box), leaving <b>287 unique images</b> and <b>256 ground-truth object instances</b>. We partitioned the <span class="tt">287</span> unique images into stratified <b>Train (70%)</b>, <b>Validation (15%)</b>, and unseen <b>Held-Out Test (15%)</b> splits, grouping hard-negative room backgrounds (<span class="tt">bg_neg_*</span>) by perceptual <span class="tt">dhash</span> (&le; 6 bits) clusters so near-duplicate background crops never cross split boundaries.</p>
  <p>Table I presents the unified master dataset inventory, resolving prior discrepancies between image counts (<span class="tt">58</span>) and box counts (<span class="tt">51</span>); after deduplication and splitting, <span class="tt">val</span> and <span class="tt">test</span> each contain <b>43 images</b> (<b>29</b> positive, <b>14</b> negative) and <b>38 instances</b>, with <b>zero</b> SHA-256 or <span class="tt">bg_neg</span> near-duplicate cross-split overlaps.</p>

  <div class="fig-box">
    <div class="caption">Table I<br/><span class="norm">Master Audited Dataset Split Breakdown (287 Unique Images, 256 Instances, 0 Cross-Split Leakage)</span></div>
    <table>
      <thead><tr><th>Attribute / Class</th><th>Train</th><th>Val</th><th>Test</th><th>Total</th></tr></thead>
      <tbody>
        <tr><td>Total Images (70/15/15)</td><td>201</td><td>43</td><td>43</td><td><b>287</b></td></tr>
        <tr><td>Positive Images</td><td>138</td><td>29</td><td>29</td><td>196</td></tr>
        <tr><td>Negative Backgrounds</td><td>63</td><td>14</td><td>14</td><td>91</td></tr>
        <tr class="mid-rule"><td><span class="tt">exam_chit</span> Instances</td><td>66</td><td>13</td><td>13</td><td>92</td></tr>
        <tr><td><span class="tt">cell_phone</span> Instances</td><td>79</td><td>17</td><td>17</td><td>113</td></tr>
        <tr><td><span class="tt">book</span> Instances</td><td>35</td><td>8</td><td>8</td><td>51</td></tr>
        <tr class="mid-rule"><td><b>Total Box Instances</b></td><td><b>180</b></td><td><b>38</b></td><td><b>38</b></td><td><b>256</b></td></tr>
        <tr class="mid-rule"><td>Domain Photos (<span class="tt">exam_*</span>)</td><td>34</td><td>8</td><td>8</td><td>50</td></tr>
        <tr><td>Composited (<span class="tt">sample_*</span>)</td><td>104</td><td>22</td><td>22</td><td>148</td></tr>
        <tr><td>Hard-Negatives (<span class="tt">bg_neg_*</span>)</td><td>62</td><td>13</td><td>13</td><td>88</td></tr>
        <tr class="bottom-rule"><td>Webcam Ref. Frame</td><td>1</td><td>0</td><td>0</td><td>1</td></tr>
      </tbody>
    </table>
  </div>

  <p>Training was executed from COCO-pretrained <span class="tt">yolov8n.pt</span> strictly on the <span class="tt">201</span>-image <span class="tt">train</span> split for <span class="tt">30</span> epochs on CPU (<span class="tt">PyTorch 2.13.0+cpu</span>, <span class="tt">Ultralytics 8.4.138</span>) at 416&times;416 resolution (<span class="tt">batch=8</span>, <span class="tt">seed=42</span>) using <span class="tt">AdamW</span> (lr<sub>0</sub> = 0.003, lr<sub><i>f</i></sub> = 0.01, weight decay 5&times;10<sup>&minus;4</sup>, 3 warmup epochs), Mosaic (1.0, disabled final 10 epochs), MixUp (0.15), Copy-Paste (0.1), RandAugment, and HSV jitter. Checkpoint selection (<span class="tt">best.pt</span>, <span class="tt">3,006,233</span> fused params, <span class="tt">8.1 GFLOPs</span>, <span class="tt">6.2 MB</span>) used <span class="tt">val</span> exclusively; <span class="tt">test</span> remained unseen until final evaluation.</p>

  <h2>V. Experimental Results and Ablation Study</h2>
  <h3>A. Validation Selection &amp; Unseen Held-Out Test Performance</h3>
  <p class="noindent">Fig. 1 shows smooth 30-epoch convergence (<span class="tt">val/box_loss = 0.310</span>, <span class="tt">val/cls_loss = 0.455</span>, <span class="tt">val/dfl_loss = 0.807</span> at Epoch 30; best validation fitness at Epoch 29). Table II reports both validation performance and the official single-pass evaluation on the unseen held-out <span class="tt">test</span> split (<span class="tt">43</span> images, <span class="tt">38</span> instances). Figs. 2–4 display the held-out test PR curve (<span class="tt">mAP@0.5 = 0.995</span>), F1-Confidence curve (peak <b>0.9962</b> at confidence <span class="tt">0.7708</span>), and normalized confusion matrix. On unseen held-out test data, <span class="tt">best.pt</span> achieves <b>0.9893</b> precision, <b>1.0000</b> recall, <b>0.9950</b> mAP@0.5, and <b>0.9368</b> mAP@0.5:0.95.</p>

  <div class="fig-box">
    <img src="{fig_results}" alt="Training curves"/>
    <div class="fig-cap">Fig. 1. 30-epoch training and validation loss and metric curves on the leak-free Train (<span class="tt">201</span>) and Validation (<span class="tt">43</span>) splits (<span class="tt">imgsz=416</span>).</div>
  </div>

  <div class="fig-box">
    <img src="{fig_pr}" alt="PR curve" style="width:92%;"/>
    <div class="fig-cap">Fig. 2. Held-out test set Precision-Recall curve across all 3 malpractice classes (<span class="tt">43</span> unseen images, <span class="tt">mAP@0.5 = 0.995</span>).</div>
  </div>

  <div class="fig-box">
    <img src="{fig_f1}" alt="F1 curve" style="width:92%;"/>
    <div class="fig-cap">Fig. 3. Held-out test set F1-Confidence curve achieving peak F1 = <span class="tt">0.9962</span> at confidence <span class="tt">0.7708</span>.</div>
  </div>

  <div class="fig-box">
    <img src="{fig_cm}" alt="Confusion matrix" style="width:88%;"/>
    <div class="fig-cap">Fig. 4. Normalized confusion matrix on the unseen 43-image held-out test split (<span class="tt">100%</span> recall across all classes).</div>
  </div>

  <div class="fig-box">
    <div class="caption">Table II<br/><span class="norm">YOLOv8 Nano (<span class="tt">best.pt</span>) Validation vs. Unseen Held-Out Test Performance (<span class="tt">imgsz=416</span>)</span></div>
    <table>
      <thead><tr><th>Split / Class</th><th>P</th><th>R</th><th>mAP@0.5</th><th>mAP@0.5:0.95</th></tr></thead>
      <tbody>
        <tr><td>Val All (43 img, 38)</td><td>0.9900</td><td>1.0000</td><td>0.9950</td><td>0.9508</td></tr>
        <tr class="mid-rule"><td>Test: <span class="tt">exam_chit</span> (13)</td><td>0.9815</td><td>1.0000</td><td>0.9950</td><td>0.9404</td></tr>
        <tr><td>Test: <span class="tt">cell_phone</span> (17)</td><td>0.9917</td><td>1.0000</td><td>0.9950</td><td>0.9644</td></tr>
        <tr><td>Test: <span class="tt">book</span> (8)</td><td>0.9948</td><td>1.0000</td><td>0.9950</td><td>0.9056</td></tr>
        <tr class="mid-rule bottom-rule"><td><b>Held-Out Test All</b></td><td><b>0.9893</b></td><td><b>1.0000</b></td><td><b>0.9950</b></td><td><b>0.9368</b></td></tr>
      </tbody>
    </table>
  </div>

  <h3>B. Controlled 12-Arm CPU Ablation &amp; Speed-Up Isolation Study</h3>
  <p class="noindent">To separate frame-skipping gains from multi-threading, verification, tracking, temporal voting, and MediaPipe pose estimation, we executed <span class="tt">scripts/benchmark_ieee.py</span> on an identical CPU host (<span class="tt">11th Gen Intel Core i5-1135G7 @ 2.40 GHz</span>, 4 physical / 8 logical cores, 7.7 GB RAM, Windows 11, <span class="tt">PyTorch 2.13.0+cpu</span>). Every arm ran in an isolated subprocess with a 5-frame warmup followed by <b>5 repeated timed runs</b> over a deterministic <b>129-frame stream</b> (<span class="tt">3</span> consecutive frames per each of the <span class="tt">43</span> held-out test scenes = <span class="tt">645</span> timed evaluations/arm). Per-image P, R, and Negative-Frame Specificity were evaluated at <span class="tt">conf=0.28, IoU=0.50</span> across the <span class="tt">43</span> held-out test images (<span class="tt">14</span> negative + <span class="tt">29</span> positive). Geometric FP rejection was measured on an expanded <b>32-probe suite</b>: <b>24 benign distractors</b> (8 slender pens/rulers, 8 small caps/inhalers/erasers &lt; 1200 px&sup2;, 8 oversized glare/wall strips) plus <b>8 valid phone controls</b>.</p>

  <div class="span-all">
    <div class="caption">Table III<br/><span class="norm">Controlled 12-Arm CPU Ablation Matrix on Held-Out Test Set (43 Images, 5 Runs &times; 129 Frames/Run = 645 Frames/Arm, Mean &plusmn; SD)</span></div>
    <table>
      <thead>
        <tr>
          <th>Configuration Arm</th><th>FPS &uarr;</th><th>Latency (ms) &darr;</th><th>Peak RAM (MB)</th><th>Precision</th><th>Recall</th><th>Neg. Spec. (14)</th><th>Geo-FP Reject (24) [95% CI]</th>
        </tr>
      </thead>
      <tbody>
        <tr class="section-subhdr"><td colspan="8">Baselines</td></tr>
        <tr><td>Baseline-1: Classical HSV+Edge (S1)</td><td>144.84 &plusmn; 11.91</td><td>6.94 &plusmn; 0.54</td><td>313.3 &plusmn; 0.0</td><td>0.2419</td><td>0.3947</td><td>35.7% (5/14)</td><td>N/A</td></tr>
        <tr><td>Baseline-2: Raw YOLOv8n (Stride 1)</td><td>19.75 &plusmn; 7.55</td><td>55.25 &plusmn; 15.35</td><td>432.1 &plusmn; 1.2</td><td>1.0000</td><td>1.0000</td><td>100.0% (14/14)</td><td>0.0% (0/24) [0.0, 13.8%]</td></tr>
        <tr><td>Baseline-3: Raw YOLOv8n (Stride 3)</td><td>56.77 &plusmn; 8.97</td><td>17.91 &plusmn; 2.36</td><td>432.6 &plusmn; 0.5</td><td>1.0000</td><td>1.0000</td><td>100.0% (14/14)</td><td>0.0% (0/24) [0.0, 13.8%]</td></tr>
        <tr class="section-subhdr"><td colspan="8">Component Isolation Arms</td></tr>
        <tr><td>Isolation: Stride-3 + Geo-Filter Only</td><td>56.87 &plusmn; 9.11</td><td>17.90 &plusmn; 2.47</td><td>432.4 &plusmn; 0.2</td><td>1.0000</td><td>0.8947</td><td>100.0% (14/14)</td><td><b>100.0% (24/24)</b> [86.2, 100.0%]</td></tr>
        <tr><td>Isolation: Parallel Threading Only (S1)</td><td>11.74 &plusmn; 0.49</td><td>85.27 &plusmn; 3.72</td><td>615.2 &plusmn; 1.0</td><td>1.0000</td><td>1.0000</td><td>100.0% (14/14)</td><td>0.0% (0/24) [0.0, 13.8%]</td></tr>
        <tr><td>Isolation: Tracker Only (S1)</td><td>17.14 &plusmn; 1.46</td><td>58.73 &plusmn; 5.54</td><td>432.5 &plusmn; 0.6</td><td>1.0000</td><td>1.0000</td><td>100.0% (14/14)</td><td>0.0% (0/24) [0.0, 13.8%]</td></tr>
        <tr class="section-subhdr"><td colspan="8">Full System &amp; Module Removal Ablations</td></tr>
        <tr><td>Full EviGuard (Stride 1, No Skip)</td><td>11.63 &plusmn; 0.21</td><td>86.00 &plusmn; 1.59</td><td>613.4 &plusmn; 0.8</td><td>1.0000</td><td>0.8947</td><td>100.0% (14/14)</td><td><b>100.0% (24/24)</b> [86.2, 100.0%]</td></tr>
        <tr class="highlight"><td>Full EviGuard (Stride 3 Default)</td><td>35.11 &plusmn; 4.32</td><td>28.78 &plusmn; 3.11</td><td>614.1 &plusmn; 0.7</td><td>1.0000</td><td>0.8947</td><td>100.0% (14/14)</td><td>100.0% (24/24) [86.2, 100.0%]</td></tr>
        <tr><td>EviGuard (S3) w/o Verification</td><td>34.80 &plusmn; 2.45</td><td>28.85 &plusmn; 2.04</td><td>614.4 &plusmn; 0.3</td><td>1.0000</td><td>1.0000</td><td>100.0% (14/14)</td><td>0.0% (0/24) [0.0, 13.8%]</td></tr>
        <tr><td>EviGuard (S3) w/o Temporal Voting</td><td>35.19 &plusmn; 2.97</td><td>28.57 &plusmn; 2.23</td><td>614.4 &plusmn; 0.5</td><td>1.0000</td><td>0.8947</td><td>100.0% (14/14)</td><td><b>100.0% (24/24)</b> [86.2, 100.0%]</td></tr>
        <tr><td>EviGuard (S3) w/o Tracker</td><td>34.63 &plusmn; 3.14</td><td>29.05 &plusmn; 2.37</td><td>614.2 &plusmn; 1.0</td><td>1.0000</td><td>0.8947</td><td>100.0% (14/14)</td><td><b>100.0% (24/24)</b> [86.2, 100.0%]</td></tr>
        <tr class="bottom-rule"><td>EviGuard (S3) w/o Verif. &amp; Pose</td><td>58.08 &plusmn; 11.30</td><td>17.65 &plusmn; 2.77</td><td>432.7 &plusmn; 0.4</td><td>1.0000</td><td>1.0000</td><td>100.0% (14/14)</td><td>0.0% (0/24) [0.0, 13.8%]</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">All verification-enabled arms retain 8/8 (100%) valid phone controls. Classical Haar XMLs were unavailable under OpenCV 5.0; Baseline-1 runs HSV+Canny contour heuristics.</div>
  </div>

  <p class="noindent">Table III establishes four clear empirical findings:</p>
  <ol>
    <li><b>Separating Stride Amortization from Architectural Costs:</b> Within Full EviGuard, Stride-3 vs. Stride-1 cuts latency by <b>66.5%</b> (<span class="tt">86.00 ms</span> to <span class="tt">28.78 ms</span>; 3.02&times; speedup). For Raw YOLOv8n, Stride-3 cuts latency by <b>67.6%</b> (<span class="tt">55.25 ms</span> to <span class="tt">17.91 ms</span>; 2.87&times; FPS gain). Relative to Stride-1 Raw YOLOv8n (<span class="tt">19.75 FPS</span>, <span class="tt">55.25 ms</span>), Full Stride-3 EviGuard achieves a <b>47.9% latency reduction</b> (1.78&times; FPS speedup) while running 3D pose, hand-landmarking, tracking, and EMA scoring (+10.87 ms/frame vs. stride-matched Raw YOLOv8n Stride 3).</li>
    <li><b>Exact Memory Attribution:</b> Raw YOLOv8n uses <span class="tt">432.1–432.6 MB</span> RSS RAM. Removing MediaPipe Pose/Hand (<i>w/o Verif. &amp; Pose</i>) returns RAM to <span class="tt">432.7 &plusmn; 0.4 MB</span>, proving the <b>+181.5 MB</b> overhead originates specifically from MediaPipe TFLite models.</li>
    <li><b>Geometric Verification Precision-Recall Trade-off:</b> Classical HSV+Edge achieves only <span class="tt">35.7%</span> negative specificity (<span class="tt">28</span> FP boxes across 14 negative frames). Raw YOLOv8n passes 100% of geometric distractor probes (<span class="tt">0/24</span>). EviGuard rejects <b>24/24 (100.0%</b>, 95% CI: <span class="tt">[86.2%, 100.0%]</span>) benign probes while retaining <span class="tt">8/8</span> valid phones, at a <span class="tt">-10.53%</span> recall trade-off (<span class="tt">0.8947</span> vs. <span class="tt">1.0000</span>) from category-priority NMS suppressing <span class="tt">4</span> co-occurring overlapping items.</li>
    <li><b>Tracker &amp; Temporal Voting Overhead:</b> <span class="tt">CustomTracker</span> adds <span class="tt">+3.48 ms</span> at Stride 1 and sub-millisecond overhead at Stride 3 (<span class="tt">28.78 ms</span> vs. <span class="tt">29.05 ms</span> w/o Tracker), while temporal voting adds <span class="tt">&lt;0.3 ms</span>.</li>
  </ol>

  <h3>C. Behavioral, Risk Scoring, &amp; Software-Logic Verification</h3>
  <p class="noindent">Because the workspace contains unlabeled runtime recordings rather than human-annotated multi-cue video ground truth, empirical P/R metrics are scoped strictly to object detection and geometric verification. Deterministic correctness of 3D Euler math, gaze timers, finger counting, &gt;150 px person separation, asymmetric EMA risk bands, ring-buffer recording, SQLite logging, and ReportLab PDF/CSV generation is verified via <b>33/33 passing automated unit tests</b> (<span class="tt">python -m pytest -v</span>, <span class="tt">13.17 s</span>).</p>

  <h2>VI. Limitations and Future Work</h2>
  <ol>
    <li><b>Dataset Scale &amp; Shared Composited Background:</b> Although exact and <span class="tt">bg_neg</span> cluster leakage is eliminated across the <span class="tt">287</span> images, <span class="tt">148</span> composited scenes share common desk backgrounds and <span class="tt">43</span>-image held-out splits remain modest; larger multi-subject cohorts are needed to measure cross-room generalization.</li>
    <li><b>Absence of Annotated Behavioral Video Ground Truth:</b> Gaze, hand-signalling, and EMA risk transitions are verified via deterministic unit tests (<span class="tt">33/33</span>) rather than empirical video labels; future work will curate frame-annotated multi-cue exam videos.</li>
    <li><b>Synthetic Geometric Distractor Probes:</b> The <span class="tt">24</span>-probe benign suite evaluates bounding-box geometries rather than photographed physical pens/inhalers; physical distractor cohorts will be added in future benchmarks.</li>
    <li><b>Hardware-Dependent CPU Timings:</b> Single-machine CPU timings (<span class="tt">Intel Core i5-1135G7 @ 2.40 GHz</span>, 7.7 GB RAM) depend on clock scaling and thermal headroom; multi-machine testing and ONNX/OpenVINO quantization remain next steps.</li>
  </ol>

  <h2>VII. Conclusion</h2>
  <p class="noindent">This work presented <b>EviGuard</b>, a CPU-viable multi-modal proctoring and XAI evidence framework centered on an asymmetric 4-tier EMA risk engine and factor-attributed reporting. Using a strict leak-free <span class="tt">201 / 43 / 43</span> partition of <span class="tt">287</span> unique images, our 30-epoch YOLOv8 Nano detector achieves <b>0.9893</b> precision, <b>1.0000</b> recall, <b>0.9950</b> mAP@0.5, and <b>0.9368</b> mAP@0.5:0.95 on the unseen held-out test set. Across a 12-arm CPU ablation (<span class="tt">5 runs &times; 129 frames</span>), Stride-3 EviGuard reaches <b>35.11 &plusmn; 4.32 FPS</b> (<b>28.78 &plusmn; 3.11 ms</b>/frame)—a <b>66.5% latency reduction</b> over Stride-1 EviGuard and a <b>47.9% latency reduction</b> over Stride-1 Raw YOLOv8n—while delivering <b>100.0% (14/14)</b> negative-frame specificity, <b>100.0% (24/24)</b> geometric distractor rejection (95% CI: <span class="tt">[86.2%, 100.0%]</span>), <span class="tt">1.0000</span> precision (<span class="tt">0.8947</span> recall under priority NMS), and <span class="tt">33/33</span> passing unit tests.</p>

  <h2>References</h2>
  <div class="refs">
    <p>[1] S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," in <i>Proc. NeurIPS</i>, 2015, pp. 91–99.</p>
    <p>[2] W. Liu et al., "SSD: Single shot multibox detector," in <i>Proc. ECCV</i>, 2016, pp. 21–37.</p>
    <p>[3] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023. [Online]. Available: https://github.com/ultralytics/ultralytics</p>
    <p>[4] Y. Zhao et al., "DETRs beat YOLOs on real-time object detection," in <i>Proc. IEEE/CVF CVPR</i>, 2024, pp. 16965–16974.</p>
    <p>[5] N. Wojke, A. Bewley, and D. Paulus, "Simple online and realtime tracking with a deep association metric," in <i>Proc. IEEE ICIP</i>, 2017, pp. 3645–3649.</p>
    <p>[6] C. Lugaresi et al., "MediaPipe: A framework for building perception pipelines," <i>arXiv:1906.08172</i>, 2019.</p>
    <p>[7] V. Lepetit, F. Moreno-Noguer, and P. Fua, "EPnP: An accurate O(n) solution to the PnP problem," <i>Int. J. Comput. Vis.</i>, vol. 81, no. 2, pp. 155–166, 2009.</p>
  </div>
</div>

</body>
</html>
"""


def main():
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    html = build_html()
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    cmd = [
        CHROME_PATH,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Chrome print-to-pdf failed: {res.stderr}")
    if os.path.exists(OUT_HTML):
        os.remove(OUT_HTML)
    print(f"Rendered IEEE Paper PDF: {OUT_PDF} ({os.path.getsize(OUT_PDF)} bytes)")


if __name__ == "__main__":
    main()
