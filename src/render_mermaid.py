"""
render_mermaid.py
Renders the user's exact four Mermaid diagram specifications (Figures 1, 2, 3, and 7)
to high-resolution PNG (~600 DPI equivalent, 4x scale) and vector SVG using Playwright Chromium.
"""

import os
from playwright.sync_api import sync_playwright

MERMAID_DIAGRAMS = {
    'fig1_capa_framework': """flowchart TD
    A["1. Windowed LMS data<br/>time-ordered logs, weekly windows"]
    B["Quality check<br/>missing logs, timing, leakage"]
    C["2. Sequence encoder f<sub>θ</sub><br/>contrastive + temporal pre-training"]
    D["3. Embeddings h<br/>latent state per student"]
    E["Expert-checked summaries B<sub>t</sub><br/>engagement, consistency, trend"]
    F["4. Causal layer<br/>expert DAG, pre-action set Z<sub>t</sub> = (C, B<sub>t</sub>)"]
    G{"Identification and<br/>overlap check passed?"}
    H["Safeguard<br/>risk and representation only,<br/>human review, no causal claim"]
    I["Outcome and propensity models<br/>3-fold cross-fitting"]
    J["Estimate ATE<sub>a</sub> and CATE τ<sub>a</sub>(z)<br/>AIPW, causal forest"]
    K["5. Scenario analysis<br/>potential outcomes, uncertainty ranges"]
    L["6. Action scoring<br/>score = τ̂<sub>a</sub>(z) − λ<sub>c</sub>·c<sub>a</sub>"]
    M{"Deficiency already<br/>present?"}
    N["Corrective action<br/>e.g. deadline support, tutor contact"]
    O["Preventive action<br/>e.g. supportive check-in or study plan"]
    P["7. CAPA review<br/>instructor sign-off"]
    Q[("Action and outcome log<br/>for re-evaluation")]
    A --> B --> C --> D --> E --> F --> G
    G -- "No" --> H
    G -- "Yes" --> I
    I --> J --> K --> L --> M
    M -- "Yes" --> N
    M -- "No" --> O
    N --> P
    O --> P
    H --> P
    P --> Q""",

    'fig2_causal_graph': """flowchart TD
    C["C<br/>Baseline covariates and prior attainment"]
    B["B<sub>t</sub><br/>Pre-action behaviour"]
    A["A<sub>t</sub><br/>Support action"]
    M["M<sub>t+1</sub><br/>Subsequent behaviour (mediator)"]
    Y["Y<br/>Final outcome"]
    U["U<br/>Unmeasured circumstances"]
    C --> B
    C --> A
    C --> Y
    B --> A
    B --> M
    B --> Y
    A --> M
    A --> Y
    M --> Y
    U -.-> A
    U -.-> Y
    linkStyle 9,10 stroke:#c0392b,stroke-width:2px,stroke-dasharray:4
    style U fill:#fdecec,stroke:#c0392b""",

    'fig3_evaluation_protocol': """flowchart TD
    A[("Data<br/>OULAD (real) and synthetic cohort")]
    B["Student-disjoint 70/30 split"]
    C["Decision weeks 2, 4, 6, 8<br/>label budgets 5%, 20%, 100%"]
    D["Track A baselines (run)<br/>logistic regression, random forest,<br/>supervised encoder from scratch"]
    E["Track A proxy encoder (run)<br/>frozen + logistic head, fine-tuned"]
    F["Sequence baselines (planned)<br/>LSTM/GRU, Transformer"]
    G["Track A metrics (run)<br/>AUPRC, recall at P ≥ 0.70<br/>(planned: Brier score, ECE, EPG)"]
    H["Track B synthetic generator (run)<br/>known effect, γ from 0 to 2.0"]
    I["Estimators (run)<br/>naive, outcome regression, IPW,<br/>cross-fitted AIPW, oracle PS"]
    J["Causal metrics (run)<br/>ATE error, CATE RMSE, CI coverage, E-value"]
    K["Policies, 30% budget (run)<br/>random, rule-based, risk-only,<br/>effect-based, oracle"]
    L["Track C teacher study (planned)<br/>at least 24 teachers, crossover rating"]
    M["Likert ratings and tests (planned)<br/>Wilcoxon + mixed-effects check"]
    N["Explanation checks (planned)<br/>seed stability, faithfulness"]
    O["Ablations and sensitivity (planned)"]
    P{"Repeated runs and<br/>paired comparisons done?"}
    Q["Evaluate H1 to H4<br/>report limitations"]
    A --> B --> C
    C --> D
    C --> E
    C --> F
    D --> G
    E --> G
    F --> G
    A --> H --> I
    I --> J
    I --> K
    A --> L --> M
    L --> N
    G --> O
    J --> O
    K --> O
    M --> O
    N --> O
    O --> P
    P -- "No" --> O
    P -- "Yes" --> Q""",

    'fig6_pipeline_architecture': """flowchart TD
    S1["1. Data preparation and loading"]
    G["generate_data.py<br/>synthetic cohort, N = 6,000, 8% logging gaps"]
    O["oulad_loader.py<br/>OULAD, 32,593 enrolments"]
    SP["Student-disjoint 70/30 splits"]
    S2["2. Proxy encoder layer<br/>PCA summary + next-step activity network, h<sub>i,t</sub>"]
    TA["track_a.py<br/>synthetic Track A"]
    TO["run_oulad_track_a.py<br/>OULAD Track A"]
    BM["Track A benchmarks<br/>10 seeds, label budgets 5%, 20%, 100%"]
    S3["3. Causal engine<br/>known data-generating process"]
    AI["3-fold cross-fitted AIPW"]
    PS["Oracle propensity-score check"]
    GM["Confounding sweep<br/>γ from 0 to 2.0"]
    TB["track_b.py<br/>causal and policy runs"]
    S4["4. Policy ranking, 30% budget<br/>net uplift τ̂<sub>a</sub>(z) − λ<sub>c</sub>·c<sub>a</sub>"]
    DV["Divergence scenario and cost penalties"]
    VZ["visualize.py: Figures 4 and 6<br/>visualize_oulad.py: Figure 5"]
    OUT["Result tables and figures<br/>for Section 4.8"]
    S1 --> G
    S1 --> O
    G --> SP
    O --> SP
    SP --> S2
    S2 --> TA
    S2 --> TO
    TA --> BM
    TO --> BM
    BM --> S3
    S3 --> AI
    S3 --> PS
    AI --> GM
    PS --> GM
    GM --> TB
    TB --> S4 --> DV --> VZ --> OUT"""
}


def render_all_mermaid(output_dir: str = 'figures/publication'):
    os.makedirs(output_dir, exist_ok=True)
    html_template = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    body { margin: 0; padding: 16px; background: white; font-family: Arial, Helvetica, sans-serif; }
    .mermaid svg { max-width: none !important; height: auto !important; }
  </style>
  <script type="module">
    import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      theme: 'base',
      flowchart: { htmlLabels: true, useMaxWidth: false, curve: 'basis', nodeSpacing: 32, rankSpacing: 36 },
      themeVariables: {
        fontFamily: 'Arial, Helvetica, sans-serif',
        fontSize: '14px',
        primaryColor: '#EBF4FF',
        primaryBorderColor: '#1E4E8C',
        primaryTextColor: '#1A202C',
        lineColor: '#2D3748'
      }
    });
    window.renderDiagram = async (code) => {
      const container = document.getElementById('graph');
      const { svg } = await mermaid.render('mermaid-svg', code);
      container.innerHTML = svg;
      return svg;
    };
  </script>
</head>
<body>
  <div id="graph"></div>
</body>
</html>"""

    tmp_html = os.path.abspath('scratch_mermaid.html')
    with open(tmp_html, 'w', encoding='utf-8') as f:
        f.write(html_template)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={'width': 2400, 'height': 3200}, device_scale_factor=4)
            page.goto('file:///' + tmp_html.replace('\\', '/'))
            page.wait_for_function("typeof window.renderDiagram === 'function'")

            for name, code in MERMAID_DIAGRAMS.items():
                svg_str = page.evaluate("async (code) => await window.renderDiagram(code)", code)
                svg_path = os.path.join(output_dir, f"{name}.svg")
                png_path = os.path.join(output_dir, f"{name}.png")
                with open(svg_path, 'w', encoding='utf-8') as sf:
                    sf.write(svg_str)
                loc = page.locator('#mermaid-svg')
                loc.screenshot(path=png_path)
                print(f"[+] Rendered high-res PNG (4x) + SVG: {png_path} & {svg_path}")

            browser.close()
    finally:
        if os.path.exists(tmp_html):
            os.remove(tmp_html)


if __name__ == '__main__':
    render_all_mermaid()
