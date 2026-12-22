"""Streamlit custom component for the Wi-Fi floor-plan editor."""
from pathlib import Path
import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).parent / "frontend"
_floorplan_component = components.declare_component(
    "wifi_floorplan_editor",
    path=str(_COMPONENT_DIR),
)


def floorplan_editor(
    *,
    walls,
    routers,
    room_width,
    room_height,
    canvas_width,
    canvas_height,
    plot_left,
    plot_right,
    plot_top,
    plot_bottom,
    background_image,
    materials,
    selected_wall=None,
    key="wifi-floorplan-editor",
):
    """Render the editor and return the most recent frontend interaction."""
    return _floorplan_component(
        walls=walls,
        routers=routers,
        room_width=float(room_width),
        room_height=float(room_height),
        canvas_width=int(canvas_width),
        canvas_height=int(canvas_height),
        plot_left=float(plot_left),
        plot_right=float(plot_right),
        plot_top=float(plot_top),
        plot_bottom=float(plot_bottom),
        background_image=background_image,
        materials=materials,
        selected_wall=selected_wall,
        key=key,
        default=None,
        width=int(canvas_width),
        height=int(canvas_height) + 90,
    )
