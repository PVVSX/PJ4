import dash
from dash import html
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/business-insight', name='Insights')

layout = html.Div([
    html.Div([
        html.H2("Strategic Recommendations"),
        html.P("บทสรุปเชิงกลยุทธ์เพื่อการขับเคลื่อนธุรกิจ (Business Insights)", className="text-muted")
    ], className="mb-5"),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-key me-2"), "Key Success Factors for New RTD"]),
                dbc.CardBody([
                    html.P("จากผลการวิเคราะห์ปัจจัยที่มีอิทธิพล (SHAP Value) แนะนำให้โฟกัส 3 สิ่งนี้:", className="text-muted mb-4"),
                    
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-mug-hot fa-2x text-primary me-3"),
                            html.Div([
                                html.H5("รสชาติต้อง 'เข้มข้น'", className="mb-1 text-white"),
                                html.P("กลุ่มที่ชอบ 'รสชาเข้มข้น' มีโอกาสเปลี่ยนมาลองสินค้าใหม่สูงสุด แนะนำชูจุดขายด้านความเข้มข้นตื่นตัว", className="text-muted small mb-0")
                            ])
                        ], className="d-flex align-items-center mb-4 p-3 border border-secondary border-opacity-25 rounded bg-dark bg-opacity-25"),
                        
                        html.Div([
                            html.I(className="fas fa-bottle-water fa-2x text-primary me-3"),
                            html.Div([
                                html.H5("เจาะกลุ่มคนดื่ม 'ชาขวด' เดิม", className="mb-1 text-white"),
                                html.P("ผู้ที่ดื่มชาขวดอยู่แล้ว เป็นเป้าหมายที่เกิด Conversion ง่ายที่สุด ไม่ต้องให้ความรู้ตลาดใหม่", className="text-muted small mb-0")
                            ])
                        ], className="d-flex align-items-center mb-4 p-3 border border-secondary border-opacity-25 rounded bg-dark bg-opacity-25"),
                        
                        html.Div([
                            html.I(className="fas fa-comments fa-2x text-primary me-3"),
                            html.Div([
                                html.H5("ยิงโฆษณาผ่าน 'Chat Apps'", className="mb-1 text-white"),
                                html.P("การพบเห็นโฆษณาผ่าน LINE หรือ Messenger กระตุ้นความอยากลองได้ดีที่สุด", className="text-muted small mb-0")
                            ])
                        ], className="d-flex align-items-center p-3 border border-secondary border-opacity-25 rounded bg-dark bg-opacity-25")
                    ])
                ])
            ])
        ], md=12)
    ], className="mb-4"),

    html.H4("Segment-Specific Strategies", className="mt-5 mb-4 text-primary"),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-bullseye me-2"), "Core Target (Cluster 0 & 2)"]),
                dbc.CardBody([
                    html.P("กลุ่มพร้อมลอง (86% ของตลาด) เป็นฐานลูกค้าหลักที่บริษัทต้องคว้าไว้", className="text-muted small mb-4"),
                    html.Div([
                        html.P([html.Span("Product:", className="text-primary fw-bold"), " เน้นรสชาติชาเข้มข้น และกาแฟกลิ่นหอมชัดเจน"]),
                        html.P([html.Span("Promotion:", className="text-primary fw-bold"), " แคมเปญทดลองชิม (Sampling) หรือคูปองผ่าน Chat App"]),
                        html.P([html.Span("Place:", className="text-primary fw-bold"), " วางขายในร้านสะดวกซื้อ (ช่องทางอันดับ 1)"])
                    ], className="text-muted mb-0")
                ])
            ], className="h-100")
        ], md=6),
        
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-shield-alt me-2"), "Niche Target (Cluster 1)"]),
                dbc.CardBody([
                    html.P("กลุ่มระมัดระวัง (14% ของตลาด) เน้นกาแฟแต่ลังเลกับของใหม่", className="text-muted small mb-4"),
                    html.Div([
                        html.P([html.Span("Product:", className="text-primary fw-bold"), " นำเสนอกาแฟสายพันธุ์เฉพาะ หรือฟังก์ชันเสริม (Functional Drink)"]),
                        html.P([html.Span("Promotion:", className="text-primary fw-bold"), " โปร 1 แถม 1 เพื่อลดความเสี่ยงในการลองของใหม่"]),
                        html.P([html.Span("Communication:", className="text-primary fw-bold"), " เน้นความน่าเชื่อถือของแบรนด์"])
                    ], className="text-muted mb-0")
                ])
            ], className="h-100")
        ], md=6)
    ], className="mb-5 align-items-stretch")
])
