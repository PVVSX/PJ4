import dash
import dash_bootstrap_components as dbc
from dash import Dash, html, dcc

app = Dash(
    __name__, 
    use_pages=True, 
    external_stylesheets=[
        dbc.themes.BOOTSTRAP, 
        "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"
    ],
    suppress_callback_exceptions=True
)

from dash import Input, Output, State, ALL, ctx

sidebar = html.Div(
    [
        html.Div(
            [
                html.H2("RTD", className="sidebar-brand mb-0"),
                html.P("Analytics", className="text-muted small text-uppercase tracking-wide")
            ],
            className="sidebar-header"
        ),
        html.Hr(className="mb-4"),
        dbc.Nav(
            [
                dbc.NavLink([html.I(className="fas fa-home me-3"), "Overview"], href="/", active="exact"),
                dbc.NavLink([html.I(className="fas fa-chart-pie me-3"), "Personas"], href="/unsupervised", active="exact"),
                dbc.NavLink([html.I(className="fas fa-robot me-3"), "Predictions"], href="/supervised", active="exact"),
                dbc.NavLink([html.I(className="fas fa-lightbulb me-3"), "Insights"], href="/business-insight", active="exact"),
                dbc.NavLink([html.I(className="fas fa-users me-3"), "Team"], href="/team", active="exact"),
            ],
            vertical=True,
            pills=True,
        ),
    ],
    className="sidebar",
)

content = html.Div(dash.page_container, className="content")

# Image Modal for Lightbox effect
image_modal = dbc.Modal(
    [
        dbc.ModalBody(html.Img(id="modal-img", className="img-fluid w-100", style={"maxHeight": "85vh", "objectFit": "contain"})),
    ],
    id="image-modal",
    size="xl",
    is_open=False,
    centered=True,
    contentClassName="bg-transparent border-0",
)

app.layout = html.Div([sidebar, content, image_modal])

@app.callback(
    Output("image-modal", "is_open"),
    Output("modal-img", "src"),
    Input({"type": "zoomable-img", "index": ALL}, "n_clicks"),
    State("image-modal", "is_open"),
    prevent_initial_call=True
)
def toggle_image_modal(n_clicks_list, is_open):
    if not ctx.triggered:
        return dash.no_update, dash.no_update
    
    clicked = ctx.triggered[0]
    if clicked["value"] is None:
        return dash.no_update, dash.no_update
        
    # The image URL is stored in the 'index' of the ID dictionary
    img_src = ctx.triggered_id["index"]
    return True, img_src

if __name__ == '__main__':
    app.run(debug=True, port=8050)
