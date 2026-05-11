import dash
from dash import html
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/team', name='Team Members')

members = [
    {"name": "Supanat Punkiew", "role": "Team Member", "id": "1660903269", "icon": "fa-user-graduate"},
    {"name": "Veeranut Silakao", "role": "Team Member", "id": "1660903251", "icon": "fa-user-graduate"},
    {"name": "Konlawat Autetpornrattanakun", "role": "Team Member", "id": "1660904424", "icon": "fa-user-graduate"},
]

cards = []
for member in members:
    cards.append(
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div(html.I(className=f"fas {member['icon']} fa-3x text-primary"), className="text-center mb-4 mt-2"),
                    html.H4(member["name"], className="card-title text-center text-white"),
                    html.H6(f"ID: {member['id']}", className="card-subtitle mb-3 text-warning text-center"),
                    html.P(member["role"], className="card-text text-center text-muted small"),
                ])
            ])
        ], md=4)
    )

layout = html.Div([
    html.Div([
        html.H2("Our Team"),
        html.P("ผู้จัดทำโปรเจกต์ (AIE 322-325)", className="text-muted")
    ], className="mb-5"),
    
    dbc.Row(cards, className="justify-content-center mb-5")
])
