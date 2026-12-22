import base64
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.patches import Rectangle

from floorplan_component import floorplan_editor

# ============================================================
# PAGE CONFIGURATION AND VISUAL POLISH
# ============================================================
st.set_page_config(
    page_title="Wi-Fi Network Planner",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)
if "walls" not in st.session_state:
    st.session_state.walls = []

if "selected_wall_index" not in st.session_state:
    st.session_state.selected_wall_index = None
st.markdown(
    """
    <style>
      .block-container { max-width: 1600px; padding-top: 1.6rem; padding-bottom: 2.5rem; }
      [data-testid="stSidebar"] { border-right: 1px solid rgba(120,135,155,.18); }
      [data-testid="stMetric"] {
        background: rgba(125,145,170,.07); border: 1px solid rgba(125,145,170,.18);
        padding: 14px 16px; border-radius: 12px;
      }
      [data-testid="stMetricLabel"] { font-weight: 600; }
      .app-subtitle { color: #64748b; font-size: .98rem; margin-top: -.5rem; margin-bottom: 1rem; }
      .section-note { color: #64748b; font-size: .88rem; }
      div[data-testid="stExpander"] { border-radius: 10px; }
      div.stButton > button { border-radius: 9px; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📶 Wi-Fi Network Planning Simulator")
st.markdown(
    '<div class="app-subtitle">Design a floor plan, configure wall construction, place routers, and explore estimated Wi-Fi coverage.</div>',
    unsafe_allow_html=True,
)

# ============================================================
# MODEL ASSUMPTIONS
# Simplified illustrative values, not measured material data.
# ============================================================
MATERIALS = {
    "Drywall": {
        "loss_db_per_reference_thickness": 3.0,
        "reference_thickness_m": 0.15,
        "color": "#E0A526",
    },
    "Wood": {
        "loss_db_per_reference_thickness": 4.0,
        "reference_thickness_m": 0.10,
        "color": "#8D5524",
    },
    "Glass": {
        "loss_db_per_reference_thickness": 2.0,
        "reference_thickness_m": 0.01,
        "color": "#20A6C7",
    },
    "Brick": {
        "loss_db_per_reference_thickness": 8.0,
        "reference_thickness_m": 0.20,
        "color": "#C64B36",
    },
    "Concrete": {
        "loss_db_per_reference_thickness": 12.0,
        "reference_thickness_m": 0.20,
        "color": "#555B66",
    },
}
DEFAULT_MATERIAL = "Drywall"


def make_wall(
    x1, y1, x2, y2, material=DEFAULT_MATERIAL, thickness=None,
    door_enabled=False, door_center=0.5, door_width=0.9,
):
    """Create a normalized wall record."""
    if material not in MATERIALS:
        material = DEFAULT_MATERIAL
    if thickness is None:
        thickness = MATERIALS[material]["reference_thickness_m"]
    return {
        "x1": float(x1),
        "y1": float(y1),
        "x2": float(x2),
        "y2": float(y2),
        "material": material,
        "thickness": float(thickness),
        "door_enabled": bool(door_enabled),
        "door_center": float(np.clip(door_center, 0.0, 1.0)),
        "door_width": float(max(0.0, door_width)),
    }


def normalize_wall(wall):
    """Support current dictionary walls and older four-value tuples."""
    if isinstance(wall, dict):
        material = wall.get("material", DEFAULT_MATERIAL)
        if material not in MATERIALS:
            material = DEFAULT_MATERIAL
        return make_wall(
            wall.get("x1", 0), wall.get("y1", 0),
            wall.get("x2", 0), wall.get("y2", 0),
            material=material,
            thickness=wall.get("thickness"),
            door_enabled=wall.get("door_enabled", False),
            door_center=wall.get("door_center", 0.5),
            door_width=wall.get("door_width", 0.9),
        )
    values = list(wall)
    return make_wall(*values[:4])


def walls_equal(first, second, tolerance=1e-5):
    if len(first) != len(second):
        return False
    numeric_fields = ("x1", "y1", "x2", "y2", "thickness", "door_center", "door_width")
    for a, b in zip(first, second):
        if any(abs(float(a[k]) - float(b[k])) > tolerance for k in numeric_fields):
            return False
        if a["material"] != b["material"] or a["door_enabled"] != b["door_enabled"]:
            return False
    return True


def sync_wall_selection():
    """Keep the sidebar selector and canvas selection in sync."""
    st.session_state.selected_wall_index = st.session_state.wall_selector


# ============================================================
# SIDEBAR: BUILDING AND RADIO SETTINGS
# ============================================================
with st.sidebar:
    st.header("Configuration")
    with st.expander("Building dimensions", expanded=True):
        room_width = st.slider("Building width (meters)", 5.0, 50.0, 20.0, 1.0)
        room_height = st.slider("Building height (meters)", 5.0, 40.0, 15.0, 1.0)

    with st.expander("Wi-Fi settings", expanded=True):
        frequency = st.selectbox(
            "Frequency band", [2400, 5000],
            format_func=lambda value: f"{value / 1000:.1f} GHz",
        )
        transmit_power = st.slider("Transmit power (dBm)", 5, 30, 20)
        path_loss_exponent = st.slider("Path-loss exponent", 2.0, 4.0, 3.5, 0.1)
        threshold = st.slider("Coverage threshold (dBm)", -90, -40, -70)
        router_count = st.slider("Number of routers", 1, 3, 2)

# ============================================================
# SESSION STATE AND GEOMETRY VALIDATION
# ============================================================
if "router_positions" not in st.session_state:
    st.session_state.router_positions = [
        (room_width / 3, room_height / 2),
        (2 * room_width / 3, room_height / 2),
        (room_width / 2, room_height / 2),
    ]
if "wall_segments" not in st.session_state:
    st.session_state.wall_segments = []
if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0
if "selected_wall_index" not in st.session_state:
    st.session_state.selected_wall_index = None
if "last_editor_event_seq" not in st.session_state:
    st.session_state.last_editor_event_seq = -1

st.session_state.wall_segments = [normalize_wall(w) for w in st.session_state.wall_segments]

positions = list(st.session_state.router_positions)
while len(positions) < router_count:
    positions.append((room_width / 2, room_height / 2))
positions = positions[:router_count]
positions = [
    (float(np.clip(x, 0, room_width)), float(np.clip(y, 0, room_height)))
    for x, y in positions
]
st.session_state.router_positions = positions

clamped_walls = []
for existing_wall in st.session_state.wall_segments:
    wall = normalize_wall(existing_wall)
    wall["x1"] = float(np.clip(wall["x1"], 0, room_width))
    wall["y1"] = float(np.clip(wall["y1"], 0, room_height))
    wall["x2"] = float(np.clip(wall["x2"], 0, room_width))
    wall["y2"] = float(np.clip(wall["y2"], 0, room_height))
    clamped_walls.append(wall)
st.session_state.wall_segments = clamped_walls

if not st.session_state.walls:
    st.session_state.selected_wall_index = None

else:
    try:
        selected_index = int(st.session_state.selected_wall_index)
        if 0 <= selected_index < len(st.session_state.walls):
            st.session_state.selected_wall_index = selected_index
        else:
            st.session_state.selected_wall_index = None
    except (TypeError, ValueError):
        st.session_state.selected_wall_index = None

# ============================================================
# SIDEBAR: MANUAL ROUTER POSITIONS
# ============================================================
with st.sidebar:
    st.divider()
    st.subheader("Router coordinates")
    st.caption("You can drag routers on the floor plan or enter exact coordinates here.")
    manual_positions = []
    for i in range(router_count):
        current_x, current_y = st.session_state.router_positions[i]
        with st.expander(f"Router {i + 1}", expanded=(i == 0)):
            coordinate_col1, coordinate_col2 = st.columns(2)
            with coordinate_col1:
                new_x = st.number_input(
                    "X (m)", min_value=0.0, max_value=float(room_width),
                    value=float(current_x), step=0.1,
                    key=f"router_x_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}",
                )
            with coordinate_col2:
                new_y = st.number_input(
                    "Y (m)", min_value=0.0, max_value=float(room_height),
                    value=float(current_y), step=0.1,
                    key=f"router_y_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}",
                )
        manual_positions.append((new_x, new_y))

    if manual_positions != st.session_state.router_positions:
        st.session_state.router_positions = manual_positions
        st.session_state.canvas_version += 1
        st.rerun()

# ============================================================
# SIDEBAR: WALL SELECTION AND PROPERTIES
# ============================================================
with st.sidebar:
    st.divider()
    st.subheader("Selected wall")
    st.caption("Click a wall in the floor plan to select it. You can also use this list.")

    if st.session_state.wall_segments:
        wall_labels = [
            f"Wall {i + 1} · {w['material']} · {np.hypot(w['x2']-w['x1'], w['y2']-w['y1']):.1f} m"
            for i, w in enumerate(st.session_state.wall_segments)
        ]
        current_selected = st.session_state.selected_wall_index
        if st.session_state.get("wall_selector") != current_selected:
            st.session_state.wall_selector = current_selected

        selector_options = [None] + list(range(len(wall_labels)))
        selected_wall = st.selectbox(
            "Wall", options=selector_options,
            format_func=lambda index: "Choose a wall…" if index is None else wall_labels[index],
            key="wall_selector",
            on_change=sync_wall_selection,
        )
        st.session_state.selected_wall_index = selected_wall

        if selected_wall is not None:
            wall = st.session_state.wall_segments[selected_wall]
            old_material = wall["material"]
            new_material = st.selectbox(
                "Material", list(MATERIALS.keys()),
                index=list(MATERIALS.keys()).index(old_material),
                key=f"wall_material_{selected_wall}_{st.session_state.canvas_version}",
            )

            thickness_default = wall["thickness"]
            if new_material != old_material:
                thickness_default = MATERIALS[new_material]["reference_thickness_m"]
            new_thickness = st.number_input(
                "Thickness (meters)", min_value=0.01, max_value=1.00,
                value=float(np.clip(thickness_default, 0.01, 1.00)), step=0.01,
                key=f"wall_thickness_{selected_wall}_{new_material}_{st.session_state.canvas_version}",
                help="Thickness scales the simplified material attenuation assumption.",
            )

            st.markdown("**Door / opening**")
            door_enabled = st.checkbox(
                "Add an opening to this wall", value=wall["door_enabled"],
                key=f"wall_door_enabled_{selected_wall}_{st.session_state.canvas_version}",
            )
            door_center = wall["door_center"]
            door_width = wall["door_width"]
            if door_enabled:
                door_center = st.slider(
                    "Opening center along wall", 0.0, 1.0,
                    float(np.clip(door_center, 0.0, 1.0)), 0.01,
                    key=f"wall_door_center_{selected_wall}_{st.session_state.canvas_version}",
                    help="0 is the first endpoint; 1 is the second endpoint.",
                )
                wall_length = float(np.hypot(wall["x2"]-wall["x1"], wall["y2"]-wall["y1"]))
                max_door_width = max(0.2, wall_length)
                door_width = st.slider(
                    "Opening width (meters)", 0.1, max_door_width,
                    float(np.clip(door_width, 0.1, max_door_width)), 0.1,
                    key=f"wall_door_width_{selected_wall}_{st.session_state.canvas_version}",
                )

            if (
                new_material != old_material
                or abs(new_thickness - wall["thickness"]) > 1e-9
                or door_enabled != wall["door_enabled"]
                or abs(door_center - wall["door_center"]) > 1e-9
                or abs(door_width - wall["door_width"]) > 1e-9
            ):
                st.session_state.wall_segments[selected_wall] = make_wall(
                    wall["x1"], wall["y1"], wall["x2"], wall["y2"],
                    material=new_material,
                    thickness=new_thickness,
                    door_enabled=door_enabled,
                    door_center=door_center,
                    door_width=door_width,
                )
                st.session_state.canvas_version += 1
                st.rerun()

            if st.button("Delete selected wall", use_container_width=True):
                st.session_state.wall_segments.pop(selected_wall)
                remaining = len(st.session_state.wall_segments)
                st.session_state.selected_wall_index = min(selected_wall, remaining - 1) if remaining else None
                st.session_state.canvas_version += 1
                st.rerun()
        else:
            st.info("No wall selected. Click a wall in the floor plan or choose one above.")

        if st.button("Clear all walls", use_container_width=True):
            st.session_state.wall_segments = []
            st.session_state.selected_wall_index = None
            st.session_state.canvas_version += 1
            st.rerun()
    else:
        st.info("No interior walls yet. Choose **Draw wall** above the floor plan to add one.")

    with st.expander("Material reference", expanded=False):
        for material, info in MATERIALS.items():
            st.markdown(
                f"<span style='color:{info['color']};font-size:20px'>━━</span> "
                f"**{material}** · {info['loss_db_per_reference_thickness']:.0f} dB at "
                f"{info['reference_thickness_m']:.2f} m",
                unsafe_allow_html=True,
            )

# ============================================================
# RADIO MODEL: WALL INTERSECTIONS AND SIGNAL STRENGTH
# ============================================================
grid_x, grid_y = 200, 150
x = np.linspace(0, room_width, grid_x)
y = np.linspace(0, room_height, grid_y)
X, Y = np.meshgrid(x, y)

reference_loss = 20 * np.log10(frequency) - 27.55
router_signals = []

for rx, ry in st.session_state.router_positions:
    distance = np.maximum(np.sqrt((X-rx)**2 + (Y-ry)**2), 1.0)
    path_loss = reference_loss + 10 * path_loss_exponent * np.log10(distance)
    received_power = transmit_power - path_loss
    total_wall_loss = np.zeros_like(X, dtype=float)

    for wall in st.session_state.wall_segments:
        x1, y1 = wall["x1"], wall["y1"]
        x2, y2 = wall["x2"], wall["y2"]
        sx, sy = x2-x1, y2-y1
        qpx, qpy = x1-rx, y1-ry
        ray_x, ray_y = X-rx, Y-ry
        denominator = ray_x*sy - ray_y*sx
        safe_denominator = np.where(np.abs(denominator) < 1e-10, np.nan, denominator)
        t = (qpx*sy - qpy*sx) / safe_denominator
        u = (qpx*ray_y - qpy*ray_x) / safe_denominator
        intersects = (
            np.isfinite(t) & np.isfinite(u)
            & (t > 1e-6) & (t < 1.0)
            & (u >= 0.0) & (u <= 1.0)
        )

        if wall["door_enabled"]:
            wall_length = float(np.hypot(sx, sy))
            half_opening_fraction = wall["door_width"] / max(wall_length, 1e-9) / 2
            opening_start = wall["door_center"] - half_opening_fraction
            opening_end = wall["door_center"] + half_opening_fraction
            intersects &= ~((u >= opening_start) & (u <= opening_end))

        material_info = MATERIALS[wall["material"]]
        wall_loss = (
            material_info["loss_db_per_reference_thickness"]
            * wall["thickness"] / material_info["reference_thickness_m"]
        )
        total_wall_loss += np.where(intersects, wall_loss, 0.0)

    router_signals.append(received_power - total_wall_loss)

combined_signal = np.maximum.reduce(router_signals)
coverage = float(np.mean(combined_signal >= threshold) * 100)
uncovered = 100.0 - coverage

# ============================================================
# CREATE FLOOR-PLAN BACKGROUND IMAGE
# ============================================================
max_width, max_height = 800, 600
scale = min(max_width / room_width, max_height / room_height)
canvas_width = int(room_width * scale)
canvas_height = int(room_height * scale)

plot_left, plot_right = 0.11, 0.93
plot_bottom, plot_top = 0.12, 0.88

fig = plt.figure(figsize=(canvas_width/100, canvas_height/100), dpi=100)
ax = fig.add_axes([
    plot_left, plot_bottom,
    plot_right-plot_left, plot_top-plot_bottom,
])
ax.imshow(
    combined_signal,
    extent=[0, room_width, 0, room_height],
    origin="lower",
    cmap="RdYlGn",
    vmin=-100,
    vmax=-30,
    aspect="auto",
)
ax.contour(
    X, Y, combined_signal,
    levels=[threshold], colors="black", linewidths=1.5,
)

for wall in st.session_state.wall_segments:
    x1, y1 = wall["x1"], wall["y1"]
    x2, y2 = wall["x2"], wall["y2"]
    color = MATERIALS[wall["material"]]["color"]
    line_width = max(2.0, min(8.0, wall["thickness"] * 20))
    if wall["door_enabled"]:
        length = float(np.hypot(x2-x1, y2-y1))
        half_fraction = wall["door_width"] / max(length, 1e-9) / 2
        start = max(0.0, wall["door_center"]-half_fraction)
        end = min(1.0, wall["door_center"]+half_fraction)
        if start > 0:
            ax.plot(
                [x1, x1+start*(x2-x1)],
                [y1, y1+start*(y2-y1)],
                color=color, linewidth=line_width, solid_capstyle="butt", zorder=5,
            )
        if end < 1:
            ax.plot(
                [x1+end*(x2-x1), x2],
                [y1+end*(y2-y1), y2],
                color=color, linewidth=line_width, solid_capstyle="butt", zorder=5,
            )
        mid = (start+end)/2
        ax.plot(
            [x1+mid*(x2-x1)], [y1+mid*(y2-y1)],
            marker="s", markersize=3, color="#FFFFFF",
            markeredgecolor="#222222", zorder=6,
        )
    else:
        ax.plot(
            [x1, x2], [y1, y2],
            color=color, linewidth=line_width, solid_capstyle="butt", zorder=5,
        )

ax.add_patch(Rectangle(
    (0, 0), room_width, room_height,
    fill=False, edgecolor="black", linewidth=2.5, zorder=7,
))
ax.set_xlim(0, room_width)
ax.set_ylim(0, room_height)
ax.set_xticks(np.arange(0, room_width+0.01, 2))
ax.set_yticks(np.arange(0, room_height+0.01, 2))
ax.tick_params(
    axis="both", which="both", direction="out",
    top=True, right=True, labeltop=True, labelright=True, labelsize=7,
)
ax.set_xlabel("X position (meters)", fontsize=8)
ax.set_ylabel("Y position (meters)", fontsize=8)
ax.grid(False)

image_buffer = BytesIO()
fig.savefig(image_buffer, format="png", dpi=100, pad_inches=0)
background_image_b64 = base64.b64encode(image_buffer.getvalue()).decode("ascii")
plt.close(fig)

# ============================================================
# INTERACTIVE FLOOR-PLAN EDITOR
# ============================================================
st.subheader("Floor plan editor")
st.markdown(
    '<div class="section-note">Select and move walls, draw new wall segments, or drag routers. '
    'Clicking a wall selects it and opens its settings in the sidebar.</div>',
    unsafe_allow_html=True,
)

editor_result = floorplan_editor(
    walls=st.session_state.wall_segments,
    routers=st.session_state.router_positions,
    room_width=room_width,
    room_height=room_height,
    canvas_width=canvas_width,
    canvas_height=canvas_height,
    plot_left=plot_left,
    plot_right=plot_right,
    plot_top=plot_top,
    plot_bottom=plot_bottom,
    background_image=background_image_b64,
    materials=MATERIALS,
    selected_wall=st.session_state.selected_wall_index,
    key="wifi-floorplan-editor",
)

# A component event is processed once. Wall metadata and coordinates travel
# together, avoiding the old list-order property transfer problem.
if isinstance(editor_result, dict):
    event_seq = editor_result.get("seq", -1)
    if event_seq != st.session_state.last_editor_event_seq:
        st.session_state.last_editor_event_seq = event_seq
        event_type = editor_result.get("type")
        incoming_walls = [normalize_wall(w) for w in editor_result.get("walls", [])]
        incoming_routers = editor_result.get("routers", [])
        selected_from_canvas = editor_result.get("selected_wall")
        selection_changed = selected_from_canvas != st.session_state.selected_wall_index

        if event_type == "select":
            st.session_state.selected_wall_index = selected_from_canvas
            if selection_changed:
                st.rerun()
        elif event_type == "change":
            safe_routers = []
            for point in incoming_routers[:router_count]:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    safe_routers.append((
                        float(np.clip(float(point[0]), 0, room_width)),
                        float(np.clip(float(point[1]), 0, room_height)),
                    ))
            while len(safe_routers) < router_count:
                safe_routers.append((room_width/2, room_height/2))

            walls_changed = not walls_equal(incoming_walls, st.session_state.wall_segments)
            routers_changed = any(
                np.linalg.norm(np.asarray(safe_routers[i])-np.asarray(st.session_state.router_positions[i])) > 0.005
                for i in range(router_count)
            )
            if walls_changed or routers_changed or selection_changed:
                st.session_state.wall_segments = incoming_walls
                st.session_state.router_positions = safe_routers
                st.session_state.selected_wall_index = selected_from_canvas
                st.session_state.canvas_version += 1
                st.rerun()

# ============================================================
# RESULTS AND SUMMARY
# ============================================================
st.divider()
st.subheader("Network performance")
metric_col1, metric_col2, metric_col3 = st.columns(3)
with metric_col1:
    st.metric("Estimated coverage", f"{coverage:.2f}%")
with metric_col2:
    st.metric("Area below threshold", f"{uncovered:.2f}%")
with metric_col3:
    st.metric("Active routers", router_count)

summary_col1, summary_col2 = st.columns([1, 1])
with summary_col1:
    st.markdown("**Router locations**")
    for i, (rx, ry) in enumerate(st.session_state.router_positions):
        st.write(f"Router {i+1}: X = {rx:.2f} m · Y = {ry:.2f} m")
with summary_col2:
    st.markdown("**Floor-plan summary**")
    st.write(f"Interior walls: {len(st.session_state.wall_segments)}")
    if st.session_state.wall_segments:
        for i, wall in enumerate(st.session_state.wall_segments):
            opening = f" · opening {wall['door_width']:.1f} m" if wall["door_enabled"] else " · no opening"
            st.write(
                f"Wall {i+1}: {wall['material']} · {wall['thickness']:.2f} m{opening}"
            )
    else:
        st.write("No interior walls added.")

st.caption(
    "Model assumptions: wall crossings add material- and thickness-dependent attenuation, and configured openings remove that wall loss for rays crossing the gap. "
    "Material losses are illustrative assumptions, not measured guarantees. This simplified model does not yet include diffraction, reflections, or measured frequency-dependent material properties."
)
