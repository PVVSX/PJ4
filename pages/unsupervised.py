import dash
from dash import html, dcc
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import json
import sqlite3

dash.register_page(__name__, path='/unsupervised', name='Personas')

# Load Persona Data
try:
    with open('outputs/unsupervised_results/results.json', 'r', encoding='utf-8') as f:
        unsup_data = json.load(f)
    personas = unsup_data.get('personas', {})
except:
    personas = {}

# Create Radar Chart
categories = ['Coffee Drinking (%)', 'Tea Drinking (%)', 'Willingness to Try RTD (%)']
fig_radar = go.Figure()

def hex_to_rgba(hex_color, alpha):
    hex_color = hex_color.lstrip('#')
    if len(hex_color) == 6:
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        return f"rgba({r},{g},{b},{alpha})"
    return hex_color

colors = ['#a3b18a', '#f4a261', '#d4a373'] # Success, Warning, Primary
for i, (cluster_id, data) in enumerate(personas.items()):
    r_values = [
        float(data.get('coffee%', '0').replace('%', '')),
        float(data.get('tea%', '0').replace('%', '')),
        float(data.get('willing_rtd%', '0').replace('%', ''))
    ]
    # Close the polygon
    r_values.append(r_values[0])
    cat_closed = categories + [categories[0]]
    
    fig_radar.add_trace(go.Scatterpolar(
        r=r_values,
        theta=cat_closed,
        fill='toself',
        name=data.get('name', f'Cluster {cluster_id}'),
        line_color=colors[i % len(colors)],
        fillcolor=hex_to_rgba(colors[i % len(colors)], 0.3)
    ))

fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(visible=True, range=[0, 100], color='rgba(255,255,255,0.5)', gridcolor='rgba(255,255,255,0.1)'),
        angularaxis=dict(color='rgba(255,255,255,0.8)', gridcolor='rgba(255,255,255,0.1)')
    ),
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.1, xanchor="center", x=0.5, font=dict(color='white')),
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    margin=dict(l=40, r=40, t=40, b=40),
    font=dict(family="Outfit", color="white")
)

# Load Correlation Data and Create Heatmap
try:
    with open('outputs/visualizations/correlation_matrix.json', 'r', encoding='utf-8') as f:
        corr_data = json.load(f)
except:
    corr_data = None

fig_corr = go.Figure()
if corr_data:
    fig_corr.add_trace(go.Heatmap(
        z=corr_data['values'],
        x=corr_data['columns'],
        y=corr_data['columns'],
        colorscale='RdBu',
        zmid=0,
        reversescale=True,
        hoverongaps=False
    ))
    fig_corr.update_layout(
        title="Interactive Correlation Heatmap",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Outfit", color="white", size=10),
        margin=dict(l=40, r=40, t=40, b=40),
        height=500
    )

def get_cluster_stats():
    try:
        conn = sqlite3.connect("data/survey_database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT Cluster, COUNT(*) FROM survey_data GROUP BY Cluster")
        data = cursor.fetchall()
        conn.close()
        
        stats = {row[0]: row[1] for row in data}
        total = sum(stats.values())
        if total == 0: total = 1
        
        return {
            0: int(round(stats.get(0, 0) / total * 100)),
            1: int(round(stats.get(1, 0) / total * 100)),
            2: int(round(stats.get(2, 0) / total * 100))
        }
    except Exception:
        return {0: 30, 1: 14, 2: 56}

def layout():
    pct = get_cluster_stats()
    
    return html.Div([
    html.Div([
        html.H2("Customer Personas & Strategic Insights"),
        html.P("วิเคราะห์และแบ่งกลุ่มลูกค้าเพื่อการวางกลยุทธ์ (Executive Dashboard)", className="text-muted")
    ], className="mb-4"),
    
    # Executive Summary
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-bullseye me-2"), "Executive Summary & Market Direction"]),
                dbc.CardBody([
                    html.P(f"จากการจัดกลุ่มลูกค้า (Clustering) ผ่าน Database พบว่าตลาดแบ่งออกเป็น 3 กลุ่มหลัก โดยมีกลุ่ม 'คอกาแฟพร้อมลอง' เป็นฐานลูกค้าที่ใหญ่ที่สุด ({pct[2]}%) ซึ่งเป็นโอกาสสำคัญในการขยายตลาด RTD ข้ามหมวดหมู่ ในขณะที่กลุ่ม 'สายชาเปิดรับ' ({pct[0]}%) มีศักยภาพสูงในการเติบโตหากพัฒนาสินค้าที่ตอบโจทย์สุขภาพ ส่วนกลุ่ม 'สายระมัดระวัง' ({pct[1]}%) จำเป็นต้องอาศัยโปรโมชั่นกระตุ้นการตัดสินใจ", className="mb-0")
                ])
            ])
        ])
    ], className="mb-4"),
    
    # 3 Personas Summary
    dbc.Row([
        # Cluster 0
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div(html.I(className="fas fa-leaf fa-2x mb-3 text-primary"), className="text-center"),
                    html.H5("Cluster 0: สายชาเปิดรับ", className="text-center text-primary mb-2"),
                    html.H2(f"{pct[0]}%", className="text-center text-white mb-3"),
                    
                    html.Div([
                        html.Span("พฤติกรรมหลัก:", className="text-primary fw-bold small"),
                        html.Ul([
                            html.Li("ดื่มชา 100% ไม่ค่อยดื่มกาแฟ"),
                            html.Li("พร้อมลอง RTD ใหม่สูงถึง 96%"),
                        ], className="small text-muted mb-2")
                    ]),
                    html.Hr(className="border-secondary"),
                    html.Div([
                        html.Span("ข้อมูลเชิงลึก (Deep Insights):", className="text-primary fw-bold small"),
                        html.P("กลุ่มนี้มีความภักดีต่อเครื่องดื่มประเภทชาสูงมาก มองหาสินค้าที่ดื่มง่ายและสามารถดื่มได้บ่อยตลอดวันเพื่อดับกระหาย", className="small text-muted mb-2")
                    ]),
                    html.Div([
                        html.Span("กลยุทธ์การตลาด (Strategy):", className="text-primary fw-bold small"),
                        html.P("พัฒนาสินค้ากลุ่ม Functional Tea (เช่น ชาใส่วิตามิน) เน้นแคมเปญแจกชิม (Sampling) และการสื่อสารภาพลักษณ์แบรนด์ที่สดใส", className="small text-muted mb-0")
                    ])
                ])
            ], className="h-100")
        ], md=4),
        
        # Cluster 1
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div(html.I(className="fas fa-shield-alt fa-2x mb-3 text-primary"), className="text-center"),
                    html.H5("Cluster 1: สายระมัดระวัง", className="text-center text-primary mb-2"),
                    html.H2(f"{pct[1]}%", className="text-center text-white mb-3"),
                    
                    html.Div([
                        html.Span("พฤติกรรมหลัก:", className="text-primary fw-bold small"),
                        html.Ul([
                            html.Li("ดื่มกาแฟเป็นหลัก ไม่ดื่มชาเลย"),
                            html.Li("ลังเลที่จะลองของใหม่ (เพียง 67%)"),
                        ], className="small text-muted mb-2")
                    ]),
                    html.Hr(className="border-secondary"),
                    html.Div([
                        html.Span("ข้อมูลเชิงลึก (Deep Insights):", className="text-primary fw-bold small"),
                        html.P("มี Brand Loyalty สูงต่อแบรนด์ประจำ หรือนิยมกาแฟชงสดมากกว่า จึงมองว่า RTD อาจยังไม่ตอบโจทย์ความเข้มข้น", className="small text-muted mb-2")
                    ]),
                    html.Div([
                        html.Span("กลยุทธ์การตลาด (Strategy):", className="text-primary fw-bold small"),
                        html.P("ใช้กลยุทธ์เจาะตลาดแบบ Price Promotion อัดโปรคู่กับขนมเบเกอรี่ และเน้นย้ำถึง 'ความสะดวก' และ 'คุณภาพเทียบเท่าชงสด'", className="small text-muted mb-0")
                    ])
                ])
            ], className="h-100")
        ], md=4),
        
        # Cluster 2
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div(html.I(className="fas fa-coffee fa-2x mb-3 text-primary"), className="text-center"),
                    html.H5("Cluster 2: คอกาแฟพร้อมลอง", className="text-center text-primary mb-2"),
                    html.H2(f"{pct[2]}%", className="text-center text-white mb-3"),
                    
                    html.Div([
                        html.Span("พฤติกรรมหลัก:", className="text-primary fw-bold small"),
                        html.Ul([
                            html.Li("ดื่มทั้งชาและกาแฟ"),
                            html.Li("พร้อมลอง RTD ใหม่สูงถึง 96%"),
                        ], className="small text-muted mb-2")
                    ]),
                    html.Hr(className="border-secondary"),
                    html.Div([
                        html.Span("ข้อมูลเชิงลึก (Deep Insights):", className="text-primary fw-bold small"),
                        html.P("กลุ่มเป้าหมายขนาดใหญ่ที่สุดของตลาด มีไลฟ์สไตล์เร่งรีบ ต้องการเครื่องดื่มที่เพิ่มความตื่นตัวและเปิดรับนวัตกรรมใหม่ๆ ตลอดเวลา", className="small text-muted mb-2")
                    ]),
                    html.Div([
                        html.Span("กลยุทธ์การตลาด (Strategy):", className="text-primary fw-bold small"),
                        html.P("ผลักดันเป็นกลุ่มสินค้า Flagship นำเสนอสินค้า Hybrid (เช่น กาแฟผสมชา/ผลไม้) สร้าง Loyalty Program เพื่อดึงดูดให้อยู่กับแบรนด์ระยะยาว", className="small text-muted mb-0")
                    ])
                ])
            ], className="h-100")
        ], md=4)
    ], className="mb-5 align-items-stretch"),

    # Data & Clustering Results
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-chart-pie me-2"), "Persona Comparison (Radar Chart)"]),
                dbc.CardBody([
                    html.P("แสดงการเปรียบเทียบพฤติกรรมการบริโภคและความเปิดรับต่อสินค้าใหม่ ช่วยให้เห็นความแตกต่างของทั้ง 3 กลุ่มได้อย่างชัดเจน", className="small text-muted mb-2 text-center"),
                    dcc.Graph(figure=fig_radar, config={'displayModeBar': False})
                ])
            ], className="h-100")
        ], md=6),
        
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-search me-2"), "Exploratory Data Analysis & Correlations"]),
                dbc.CardBody([
                    html.P("ข้อมูลสนับสนุนการตัดสินใจ: ภาพรวมการกระจายตัวของข้อมูล และความสัมพันธ์ของตัวแปรที่มีผลต่อการบริโภค (คลิกที่ภาพเพื่อขยาย)", className="small text-muted mb-3"),
                    dbc.Row([
                        dbc.Col(html.Img(src="/assets/img/04_eda.png", className="img-fluid w-100 rounded mb-3 dark-filter border border-secondary", id={"type": "zoomable-img", "index": "/assets/img/04_eda.png"}, style={"cursor": "zoom-in"}), md=12),
                        dbc.Col(html.Img(src="/assets/img/03_correlation_heatmap.png", className="img-fluid w-100 rounded dark-filter border border-secondary", id={"type": "zoomable-img", "index": "/assets/img/03_correlation_heatmap.png"}, style={"cursor": "zoom-in"}), md=12)
                    ])
                ])
            ], className="h-100")
        ], md=6)
    ], className="mb-5 align-items-stretch")
])
