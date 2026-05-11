import dash
from dash import html
import dash_bootstrap_components as dbc
import sqlite3

dash.register_page(__name__, path='/', name='Overview')

def get_db_stats():
    try:
        conn = sqlite3.connect("data/survey_database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM survey_data")
        count = cursor.fetchone()[0]
        conn.close()
        return count
    except Exception as e:
        return 0

def layout():
    total_records = get_db_stats()
    
    return html.Div([
    # Hero Section
    dbc.Row([
        dbc.Col([
            html.Div([
                html.Img(src="/assets/img/hero.png", className="hero-image"),
                html.Div([
                    html.H1("RTD Beverage Analytics", className="text-white display-4 mb-2 shadow-text"),
                    html.P("Predictive Modeling & Customer Segmentation", className="text-white lead mb-0 shadow-text")
                ], style={
                    "position": "absolute", "bottom": "0", "left": "0", "right": "0",
                    "padding": "3rem 2rem", "background": "linear-gradient(transparent, rgba(15,10,8,0.9))"
                })
            ], className="hero-image-container")
        ])
    ]),
    
    # Live Database Connection Badge
    dbc.Row([
        dbc.Col([
            html.Div([
                html.I(className="fas fa-database text-primary me-2"),
                html.Span("Live Database Connection Active:", className="fw-bold me-2"),
                html.Span(f"{total_records} Records Synced", className="badge bg-primary text-dark border border-primary px-3 py-2 rounded-pill")
            ], className="d-flex align-items-center mb-4 p-3 border border-secondary border-opacity-25 rounded bg-dark bg-opacity-25")
        ], md=12)
    ]),
    
    # Business Problem & Solution
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-bullseye me-2"), "The Challenge"]),
                dbc.CardBody([
                    html.P("ตลาดเครื่องดื่มพร้อมดื่ม (RTD) แข่งขันสูง บริษัทต้องการเจาะตลาดด้วยสินค้าใหม่ แต่ขาดข้อมูลพฤติกรรมลูกค้า:"),
                    html.Ul([
                        html.Li([html.Span("ใคร?", className="text-primary fw-bold"), " คือกลุ่มเป้าหมายที่พร้อมลองสินค้าใหม่"]),
                        html.Li([html.Span("อะไร?", className="text-primary fw-bold"), " คือปัจจัยกระตุ้นความอยากซื้อ"]),
                        html.Li([html.Span("ที่ไหน?", className="text-primary fw-bold"), " คือสื่อที่เข้าถึงพวกเขาได้ดีที่สุด"])
                    ], className="mt-3")
                ])
            ])
        ], md=6),
        
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-magic me-2"), "Our Solution"]),
                dbc.CardBody([
                    html.Div([
                        html.H5([html.I(className="fas fa-project-diagram text-primary me-2"), "Classification (XGBoost)"]),
                        html.P("ทำนายแนวโน้มการทดลองดื่ม RTD ใหม่ ช่วยเจาะจงกลุ่มลูกค้า ลดค่าใช้จ่าย Marketing", className="text-muted small")
                    ], className="mb-4"),
                    html.Div([
                        html.H5([html.I(className="fas fa-users text-primary me-2"), "Clustering (K-Means)"]),
                        html.P("แบ่งกลุ่มลูกค้าเป็น 3 Personas เพื่อวิเคราะห์และปรับกลยุทธ์ตามพฤติกรรมจริง", className="text-muted small")
                    ])
                ])
            ])
        ], md=6)
    ]),

    # Architecture Pipeline
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span("Data Pipeline", className="badge bg-dark p-2 fs-6 border border-secondary"),
                        html.I(className="fas fa-arrow-right mx-3 text-muted"),
                        html.Span("Model Training", className="badge bg-dark p-2 fs-6 border border-secondary"),
                        html.I(className="fas fa-arrow-right mx-3 text-muted"),
                        html.Span("Web Dashboard", className="badge p-2 fs-6", style={"backgroundColor": "var(--accent-caramel)", "color": "var(--bg-dark)"})
                    ], className="d-flex align-items-center justify-content-center p-3")
                ])
            ], className="border-0 bg-transparent shadow-none")
        ])
    ], className="mb-5")
])
