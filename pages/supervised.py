import dash
from dash import html, dcc
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import json

dash.register_page(__name__, path='/supervised', name='Predictions')

# Load Model Data
try:
    with open('outputs/model_results/results.json', 'r', encoding='utf-8') as f:
        models_data = json.load(f)
except:
    models_data = {}

# Create Bar Chart
fig_bar = go.Figure()
models = list(models_data.keys())

if models:
    metrics = ['f1', 'recall', 'precision', 'roc_auc', 'accuracy']
    metric_names = ['F1-Score', 'Recall', 'Precision', 'AUC-ROC', 'Accuracy']
    colors = ['#d4a373', '#f4a261', '#e9c46a', '#2a9d8f', '#264653']
    
    for i, metric in enumerate(metrics):
        values = [models_data[m].get(metric, 0) for m in models]
        fig_bar.add_trace(go.Bar(
            x=models,
            y=values,
            name=metric_names[i],
            marker_color=colors[i % len(colors)],
            text=[f"{v:.3f}" for v in values],
            textposition='auto',
            textfont=dict(color='white')
        ))

    fig_bar.update_layout(
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Outfit", color="white"),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', range=[0.5, 1.05]),
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=40, b=40)
    )

# Load SHAP Data
try:
    with open('outputs/model_results/shap_data.json', 'r', encoding='utf-8') as f:
        shap_data = json.load(f)
except:
    shap_data = None

# Feature Name Mapping for readability
feature_mapping = {
    "tea_imp_strong": "ความเข้มข้นของชา",
    "tea_type_ชาขวดพร้อมดื่ม_เช่น_": "ชอบดื่มชาขวดพร้อมดื่ม",
    "coffee_top_ไม่ดื่มกาแฟ_Ready_to": "ไม่ดื่มกาแฟกระป๋อง RTD",
    "ad_seen_แอปพลิเคชั่นแชท_ส่งเ": "เห็นโฆษณาในแอปแชท",
    "tea_imp_aroma": "ความหอมของชา",
    "social_use_Twitter": "ใช้งาน Twitter (X)",
    "coffee_imp_aroma": "ความหอมของกาแฟ",
    "time_wd_online_900-1759": "ออนไลน์วันธรรมดา (9-17น.)",
    "ad_influence_โซเชียลมีเดีย_เช่น_F": "อิทธิพลจากโฆษณาโซเชียล",
    "duration_online": "ระยะเวลาออนไลน์ต่อวัน",
    "time_we_tv_900-1759": "ดูทีวีวันหยุด (9-17น.)",
    "tea_type_ชาแก้วขายตามร้าน_เช่": "ดื่มชาแก้วตามร้าน",
    "income": "ระดับรายได้",
    "coffee_type_กาแฟผงสำเร็จรูป": "ดื่มกาแฟผงสำเร็จรูป",
    "freq_tv": "ความถี่การดูทีวี",
    "ad_influence_แพลตฟอร์มวิดีโอ_เช่น": "อิทธิพลจากวิดีโอโฆษณา",
    "tea_inf_food_blogger": "อิทธิพลจาก Food Blogger",
    "tv_platform_Live_TV_Program_(Onl": "ดูรายการทีวีแบบสด",
    "occ_พนักงานมหาวิทยาลัย": "อาชีพ: พนักงานมหา'ลัย",
    "ad_แพลตฟอร์มวิดีโอ เช่น YouTube, VIU": "โฆษณา YouTube/Viu",
    "tea_imp_brewing": "วิธีการชงชา",
    "tea_type_fav_ชาแก้วขายตามร้าน_เช่": "ชาแก้วขายตามร้าน (โปรด)",
    "celebrity_influence": "อิทธิพลจากดารา",
    "tea_brand_ITONO": "ยี่ห้อชา: ITONO",
    "ในการดื่มชาพร้อมดื่ม (Ready to drink) คุณให้ความสำคัญกับคุณสมบัติด้านล่างนี้มากน้อยเพียงใด (5 = สำคัญมากที่สุด) _มีฉลากเห็นข้อมูลโภชนาการ (Nutrition facts)_": "มีฉลากโภชนาการชัดเจน",
    "drinks_tea": "ดื่มชาเป็นประจำ",
    "tea_type_Fukurocha": "ยี่ห้อชา: Fukurocha",
    "tea_imp_brand_trust": "ความน่าเชื่อถือแบรนด์ชา",
    "tea_imp_packaging": "แพ็กเกจจิ้งของชา",
    "tea_type_Orishi": "ยี่ห้อชา: Orishi",
    "tea_imp_convenience": "ความสะดวกในการหาซื้อชา"
}

def clean_feature_name(name):
    if name in feature_mapping:
        return feature_mapping[name]
    clean_name = name.replace("_", " ").strip()
    return clean_name[:25] + "..." if len(clean_name) > 25 else clean_name

# Create SHAP Bar Chart
fig_shap_bar = go.Figure()
if shap_data and 'bar' in shap_data:
    bar_data = shap_data['bar']
    clean_names = [clean_feature_name(f) for f in bar_data['features']]
    fig_shap_bar.add_trace(go.Bar(
        x=bar_data['mean_impact'],
        y=clean_names,
        orientation='h',
        marker_color='#3498db'
    ))
    fig_shap_bar.update_layout(
        title="SHAP Mean |Impact| (Top 20 Factors)",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Outfit", color="white", size=11),
        margin=dict(l=20, r=20, t=40, b=40),
        xaxis_title="Average Impact on Prediction",
        yaxis=dict(autorange="reversed"),
        height=400
    )

# Create SHAP Box Plot
fig_shap_box = go.Figure()
if shap_data and 'box' in shap_data:
    box_data = shap_data['box']
    for i, feature in enumerate(box_data['features']):
        fig_shap_box.add_trace(go.Box(
            x=box_data['shap_values'][i],
            name=clean_feature_name(feature),
            marker_color='#e74c3c',
            boxpoints=False,
            line=dict(width=1)
        ))
    fig_shap_box.update_layout(
        title="SHAP Feature Distribution",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Outfit", color="white", size=11),
        margin=dict(l=20, r=20, t=40, b=40),
        showlegend=False,
        xaxis_title="SHAP Value (Impact Direction)",
        yaxis=dict(autorange="reversed"),
        height=500
    )

layout = html.Div([
    html.Div([
        html.H2("Predicting 'Willingness to Try'"),
        html.P("โมเดลทำนายความสนใจในการทดลอง RTD ใหม่ (Supervised Learning)", className="text-muted")
    ], className="mb-4"),
    
    # Executive Summary & Business Impact
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-chart-line me-2"), "Executive Summary & Business Impact"]),
                dbc.CardBody([
                    html.P("จากการประเมินโมเดล Machine Learning เพื่อทำนายความสนใจซื้อเครื่องดื่ม RTD ชนิดใหม่ พบว่าโมเดล XGBoost ให้ผลลัพธ์ดีที่สุด สามารถระบุตัวลูกค้าที่ 'พร้อมลอง' ได้แม่นยำสูงถึง 98% (Recall) ช่วยให้ธุรกิจลดต้นทุนการตลาดจากการเหวี่ยงแห และสามารถนำงบประมาณไปเจาะจงเฉพาะกลุ่มเป้าหมายที่มีโอกาสซื้อจริงได้อย่างมีประสิทธิภาพ", className="mb-0")
                ])
            ])
        ])
    ], className="mb-4"),
    
    # Hero/Highlight Section for XGBoost
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.Div(html.I(className="fas fa-trophy fa-3x text-primary mb-3"), className="text-center mt-3"),
                            html.H3("Winning Model:", className="text-center text-muted"),
                            html.H1("XGBoost", className="text-center text-white font-weight-bold tracking-wide", style={"color": "var(--accent-caramel) !important"}),
                        ], md=4, className="d-flex flex-column justify-content-center border-end border-secondary border-opacity-25"),
                        dbc.Col([
                            html.H5([html.I(className="fas fa-check-circle text-primary me-2"), "Why XGBoost?"], className="mb-3"),
                            html.Ul([
                                html.Li([html.Span("F1-Score 0.9493", className="text-primary fw-bold"), " - จัดการปัญหา Imbalance Data (153 vs 14) ได้ดีที่สุด"]),
                                html.Li([html.Span("Recall 0.9804", className="text-primary fw-bold"), " - จับกลุ่มลูกค้าที่ 'พร้อมลอง' ได้ถึง 98% ลดโอกาสพลาดเป้าหมาย"]),
                                html.Li("รองรับ SHAP Value อธิบายพฤติกรรมลูกค้าได้ชัดเจน")
                            ], className="text-muted mb-0")
                        ], md=8, className="ps-4 d-flex flex-column justify-content-center")
                    ])
                ])
            ])
        ])
    ], className="mb-5"),

    dbc.Row([
        # Model Comparison
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-balance-scale me-2"), "Model Performance Comparison"]),
                dbc.CardBody([
                    dcc.Graph(figure=fig_bar, config={'displayModeBar': False})
                ])
            ], className="h-100")
        ], md=6),
        
        # SHAP Importance & Actionable Insights
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([html.I(className="fas fa-brain me-2"), "Actionable Insights from SHAP Analysis"]),
                dbc.CardBody([
                    html.H5([html.I(className="fas fa-lightbulb text-primary me-2"), "Strategic Takeaways"], className="text-white mb-3"),
                    html.Div([
                        html.Span("Product Development: ", className="text-white fw-bold small"),
                        html.Span("เน้น 'ความเข้มข้น' และ 'ความหอม' ให้ได้คุณภาพระดับชาชงสด (ปัจจัยอันดับ 1 และ 3)", className="small text-muted")
                    ], className="mb-2"),
                    html.Div([
                        html.Span("Marketing Channel: ", className="text-white fw-bold small"),
                        html.Span("ทุ่มงบโฆษณาบน Twitter (X) เพราะเป็นแพลตฟอร์มหลักของกลุ่มเป้าหมาย (ปัจจัยอันดับ 4)", className="small text-muted")
                    ], className="mb-2"),
                    html.Div([
                        html.Span("Value Proposition: ", className="text-white fw-bold small"),
                        html.Span("ชูจุดเด่นเรื่อง 'ความสะดวก' ด้วยแพ็กเกจจิ้งที่พกพาง่าย ดื่มได้ทันที", className="small text-muted")
                    ], className="mb-3"),
                    
                    html.Hr(className="border-secondary"),
                    
                    html.P("Top Factors: กราฟปัจจัยที่มีผลต่อการตัดสินใจ (Interactive)", className="text-primary fw-bold mb-3 small"),
                    dbc.Row([
                        dbc.Col(dcc.Graph(figure=fig_shap_bar, config={'displayModeBar': False}), md=12, className="mb-4"),
                        dbc.Col(dcc.Graph(figure=fig_shap_box, config={'displayModeBar': False}), md=12)
                    ])
                ])
            ], className="h-100")
        ], md=6)
    ], className="mb-5 align-items-stretch")
])
