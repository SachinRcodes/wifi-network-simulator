import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from streamlit_drawable_canvas import st_canvas
from PIL import Image
from io import BytesIO

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Wi-Fi Network Planning Simulator",
    page_icon="📶",
    layout="wide"
)

st.title("Wi-Fi Network Planning and Optimization Simulator")
st.write(
    "An interactive tool for exploring Wi-Fi coverage, floor plans, "
    "wall construction, doors, and router placement."
)

# ============================================================
# MODEL ASSUMPTIONS
# These are simplified illustrative values, not measurements.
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


def make_wall(x1, y1, x2, y2, material=DEFAULT_MATERIAL,
              thickness=None, door_enabled=False,
              door_center=0.5, door_width=0.9):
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
    """Support both the current dictionary format and older 4-value tuples."""
    if isinstance(wall, dict):
        material = wall.get("material", DEFAULT_MATERIAL)
        if material not in MATERIALS:
            material = DEFAULT_MATERIAL
        return make_wall(
            wall.get("x1", 0), wall.get("y1", 0),
            wall.get("x2", 0), wall.get("y2", 0),
            material,
            wall.get("thickness"),
            wall.get("door_enabled", False),
            wall.get("door_center", 0.5),
            wall.get("door_width", 0.9),
        )
    values = list(wall)
    return make_wall(*values[:4])


# ============================================================
# SIDEBAR SETTINGS
# ============================================================

st.sidebar.header("Building Settings")

room_width = st.sidebar.slider(
    "Building width (meters)", 5.0, 50.0, 20.0, 1.0
)
room_height = st.sidebar.slider(
    "Building height (meters)", 5.0, 40.0, 15.0, 1.0
)

st.sidebar.header("Wi-Fi Settings")

frequency = st.sidebar.selectbox(
    "Frequency",
    [2400, 5000],
    format_func=lambda value: f"{value / 1000:.1f} GHz"
)
transmit_power = st.sidebar.slider("Transmit power (dBm)", 5, 30, 20)
path_loss_exponent = st.sidebar.slider("Path-loss exponent", 2.0, 4.0, 3.5, 0.1)
threshold = st.sidebar.slider("Coverage threshold (dBm)", -90, -40, -70)
router_count = st.sidebar.slider("Number of routers", 1, 3, 2)

# ============================================================
# SESSION STATE
# ============================================================

if "router_positions" not in st.session_state:
    st.session_state.router_positions = [
        (room_width / 3, room_height / 2),
        (2 * room_width / 3, room_height / 2),
        (room_width / 2, room_height / 2),
    ]

if "wall_segments" not in st.session_state:
    st.session_state.wall_segments = []

# Upgrade older tuple-based walls while preserving their positions.
st.session_state.wall_segments = [
    normalize_wall(w) for w in st.session_state.wall_segments
]

if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0

positions = list(st.session_state.router_positions)
while len(positions) < router_count:
    positions.append((room_width / 2, room_height / 2))
positions = positions[:router_count]
positions = [
    (
        float(np.clip(x, 0, room_width)),
        float(np.clip(y, 0, room_height)),
    )
    for x, y in positions
]
st.session_state.router_positions = positions

# Clamp saved wall endpoints after a building resize.
clamped_walls = []
for wall in st.session_state.wall_segments:
    w = normalize_wall(wall)
    w["x1"] = float(np.clip(w["x1"], 0, room_width))
    w["y1"] = float(np.clip(w["y1"], 0, room_height))
    w["x2"] = float(np.clip(w["x2"], 0, room_width))
    w["y2"] = float(np.clip(w["y2"], 0, room_height))
    clamped_walls.append(w)
st.session_state.wall_segments = clamped_walls

# ============================================================
# CANVAS DIMENSIONS AND COORDINATE TRANSFORM
# ============================================================

max_width = 800
max_height = 600
scale = min(max_width / room_width, max_height / room_height)
canvas_width = int(room_width * scale)
canvas_height = int(room_height * scale)

marker_size = 28
marker_radius = marker_size / 2

plot_left = 0.11
plot_right = 0.93
plot_bottom = 0.12
plot_top = 0.88

plot_pixel_left = plot_left * canvas_width
plot_pixel_right = plot_right * canvas_width
plot_pixel_top = (1 - plot_top) * canvas_height
plot_pixel_bottom = (1 - plot_bottom) * canvas_height

plot_pixel_width = plot_pixel_right - plot_pixel_left
plot_pixel_height = plot_pixel_bottom - plot_pixel_top
pixels_per_meter_x = plot_pixel_width / room_width
pixels_per_meter_y = plot_pixel_height / room_height

# ============================================================
# MANUAL ROUTER CONTROLS
# ============================================================

st.sidebar.header("Manual Router Positions")
manual_positions = []

for i in range(router_count):
    current_x, current_y = st.session_state.router_positions[i]
    st.sidebar.subheader(f"Router {i + 1}")
    col1, col2 = st.sidebar.columns(2)

    with col1:
        new_x = st.number_input(
            "X position (m)",
            min_value=0.0,
            max_value=float(room_width),
            value=float(current_x),
            step=0.1,
            key=f"x_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}",
        )
    with col2:
        new_y = st.number_input(
            "Y position (m)",
            min_value=0.0,
            max_value=float(room_height),
            value=float(current_y),
            step=0.1,
            key=f"y_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}",
        )
    manual_positions.append((new_x, new_y))

if manual_positions != st.session_state.router_positions:
    st.session_state.router_positions = manual_positions
    st.session_state.canvas_version += 1
    st.rerun()

# ============================================================
# FLOOR PLAN EDITOR AND WALL PROPERTIES
# ============================================================

st.sidebar.divider()
st.sidebar.header("Floor Plan Editor")
st.sidebar.write(
    "Choose the line tool on the canvas and drag between two points "
    "to draw a wall. Use the canvas editing toggle to move walls or routers."
)
st.sidebar.caption(
    "New walls start as drywall. Select a wall below to change its material, "
    "thickness, or door opening."
)

if st.session_state.wall_segments:
    wall_labels = [
        f"Wall {i + 1} ({w['x1']:.1f}, {w['y1']:.1f}) to "
        f"({w['x2']:.1f}, {w['y2']:.1f})"
        for i, w in enumerate(st.session_state.wall_segments)
    ]

    selected_wall = st.sidebar.selectbox(
        "Select wall",
        range(len(wall_labels)),
        format_func=lambda i: wall_labels[i],
        key=f"selected_wall_{st.session_state.canvas_version}",
    )

    wall = st.session_state.wall_segments[selected_wall]
    old_material = wall["material"]

    new_material = st.sidebar.selectbox(
        "Wall material",
        list(MATERIALS.keys()),
        index=list(MATERIALS.keys()).index(old_material),
        key=f"material_{selected_wall}_{st.session_state.canvas_version}",
    )

    default_thickness = MATERIALS[new_material]["reference_thickness_m"]
    current_thickness = wall["thickness"]
    if new_material != old_material:
        current_thickness = default_thickness

    new_thickness = st.sidebar.number_input(
        "Wall thickness (meters)",
        min_value=0.01,
        max_value=1.00,
        value=float(np.clip(current_thickness, 0.01, 1.00)),
        step=0.01,
        key=f"thickness_{selected_wall}_{st.session_state.canvas_version}",
        help="Thickness scales the simplified material attenuation model.",
    )

    st.sidebar.markdown("**Door / opening**")
    door_enabled = st.sidebar.checkbox(
        "Add an opening to this wall",
        value=wall["door_enabled"],
        key=f"door_enabled_{selected_wall}_{st.session_state.canvas_version}",
    )

    door_center = wall["door_center"]
    door_width = wall["door_width"]
    if door_enabled:
        door_center = st.sidebar.slider(
            "Opening center along wall",
            min_value=0.0,
            max_value=1.0,
            value=float(np.clip(door_center, 0.0, 1.0)),
            step=0.01,
            key=f"door_center_{selected_wall}_{st.session_state.canvas_version}",
            help="0 is the wall's first endpoint; 1 is its second endpoint.",
        )
        max_door_width = max(
            0.1,
            float(np.hypot(
                wall["x2"] - wall["x1"],
                wall["y2"] - wall["y1"],
            )),
        )
        door_width = st.sidebar.slider(
            "Opening width (meters)",
            min_value=0.1,
            max_value=max_door_width,
            value=float(np.clip(wall["door_width"], 0.1, max_door_width)),
            step=0.1,
            key=f"door_width_{selected_wall}_{st.session_state.canvas_version}",
        )

    if (
        new_material != old_material
        or abs(new_thickness - wall["thickness"]) > 1e-9
        or door_enabled != wall["door_enabled"]
        or abs(door_center - wall["door_center"]) > 1e-9
        or abs(door_width - wall["door_width"]) > 1e-9
    ):
        wall["material"] = new_material
        wall["thickness"] = float(new_thickness)
        wall["door_enabled"] = bool(door_enabled)
        wall["door_center"] = float(door_center)
        wall["door_width"] = float(door_width)
        st.session_state.wall_segments[selected_wall] = wall
        st.session_state.canvas_version += 1
        st.rerun()

    if st.sidebar.button("Delete selected wall"):
        st.session_state.wall_segments.pop(selected_wall)
        st.session_state.canvas_version += 1
        st.rerun()

    if st.sidebar.button("Clear all walls"):
        st.session_state.wall_segments = []
        st.session_state.canvas_version += 1
        st.rerun()

else:
    st.sidebar.caption("No interior walls have been drawn yet.")

st.sidebar.markdown("**Material display**")
for material, info in MATERIALS.items():
    st.sidebar.markdown(
        f"<span style='color:{info['color']};font-size:20px'>━━</span> "
        f"{material} ({info['loss_db_per_reference_thickness']:.0f} dB at "
        f"{info['reference_thickness_m']:.2f} m)",
        unsafe_allow_html=True,
    )

# ============================================================
# SIGNAL CALCULATION WITH WALL INTERSECTIONS
# ============================================================

grid_x = 200
grid_y = 150
x = np.linspace(0, room_width, grid_x)
y = np.linspace(0, room_height, grid_y)
X, Y = np.meshgrid(x, y)

reference_loss = 20 * np.log10(frequency) - 27.55
router_signals = []

for rx, ry in st.session_state.router_positions:
    distance = np.maximum(np.sqrt((X - rx) ** 2 + (Y - ry) ** 2), 1.0)
    path_loss = (
        reference_loss
        + 10 * path_loss_exponent * np.log10(distance)
    )
    received_power = transmit_power - path_loss

    total_wall_loss = np.zeros_like(X, dtype=float)

    # Test each router-to-grid-point ray against every wall segment.
    for wall in st.session_state.wall_segments:
        x1, y1 = wall["x1"], wall["y1"]
        x2, y2 = wall["x2"], wall["y2"]

        sx = x2 - x1
        sy = y2 - y1
        qpx = x1 - rx
        qpy = y1 - ry

        ray_x = X - rx
        ray_y = Y - ry

        denominator = ray_x * sy - ray_y * sx
        safe_denominator = np.where(
            np.abs(denominator) < 1e-10,
            np.nan,
            denominator,
        )

        t = (qpx * sy - qpy * sx) / safe_denominator
        u = (qpx * ray_y - qpy * ray_x) / safe_denominator

        intersects = (
            np.isfinite(t)
            & np.isfinite(u)
            & (t > 1e-6)
            & (t < 1.0)
            & (u >= 0.0)
            & (u <= 1.0)
        )

        # A door is an unattenuated gap along the wall.
        if wall["door_enabled"]:
            wall_length = float(np.hypot(sx, sy))
            half_opening_fraction = (
                wall["door_width"] / max(wall_length, 1e-9) / 2
            )
            opening_start = wall["door_center"] - half_opening_fraction
            opening_end = wall["door_center"] + half_opening_fraction
            in_opening = (u >= opening_start) & (u <= opening_end)
            intersects &= ~in_opening

        material_info = MATERIALS[wall["material"]]
        wall_loss = (
            material_info["loss_db_per_reference_thickness"]
            * wall["thickness"]
            / material_info["reference_thickness_m"]
        )
        total_wall_loss += np.where(intersects, wall_loss, 0.0)

    router_signals.append(received_power - total_wall_loss)

combined_signal = np.maximum.reduce(router_signals)
coverage = np.mean(combined_signal >= threshold) * 100
uncovered = 100 - coverage

# ============================================================
# CREATE FLOOR PLAN BACKGROUND
# ============================================================

fig = plt.figure(
    figsize=(canvas_width / 100, canvas_height / 100),
    dpi=100,
)
ax = fig.add_axes([
    plot_left,
    plot_bottom,
    plot_right - plot_left,
    plot_top - plot_bottom,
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
    levels=[threshold],
    colors="black",
    linewidths=1.5,
)

# Draw walls with material-specific colors and show door gaps.
for wall in st.session_state.wall_segments:
    x1, y1 = wall["x1"], wall["y1"]
    x2, y2 = wall["x2"], wall["y2"]
    color = MATERIALS[wall["material"]]["color"]
    line_width = max(2.0, min(8.0, wall["thickness"] * 20))

    if wall["door_enabled"]:
        length = float(np.hypot(x2 - x1, y2 - y1))
        half_fraction = wall["door_width"] / max(length, 1e-9) / 2
        start = max(0.0, wall["door_center"] - half_fraction)
        end = min(1.0, wall["door_center"] + half_fraction)

        # Draw the wall on either side of its opening.
        if start > 0:
            ax.plot(
                [x1, x1 + start * (x2 - x1)],
                [y1, y1 + start * (y2 - y1)],
                color=color, linewidth=line_width,
                solid_capstyle="butt", zorder=5,
            )
        if end < 1:
            ax.plot(
                [x1 + end * (x2 - x1), x2],
                [y1 + end * (y2 - y1), y2],
                color=color, linewidth=line_width,
                solid_capstyle="butt", zorder=5,
            )
        # Small door-leaf indicator across the opening.
        mid = (start + end) / 2
        mx = x1 + mid * (x2 - x1)
        my = y1 + mid * (y2 - y1)
        ax.plot(
            [mx], [my], marker="s", markersize=3,
            color="#FFFFFF", markeredgecolor="#222222",
            zorder=6,
        )
    else:
        ax.plot(
            [x1, x2], [y1, y2],
            color=color, linewidth=line_width,
            solid_capstyle="butt", zorder=5,
        )

# Exterior building outline.
ax.add_patch(
    Rectangle(
        (0, 0), room_width, room_height,
        fill=False, edgecolor="black",
        linewidth=2.5, zorder=7,
    )
)

ax.set_xlim(0, room_width)
ax.set_ylim(0, room_height)
ax.set_xticks(np.arange(0, room_width + 0.01, 2))
ax.set_yticks(np.arange(0, room_height + 0.01, 2))
ax.tick_params(
    axis="both",
    which="both",
    direction="out",
    top=True,
    right=True,
    labeltop=True,
    labelright=True,
    labelsize=7,
)
ax.set_xlabel("X position (meters)", fontsize=8)
ax.set_ylabel("Y position (meters)", fontsize=8)
ax.grid(False)

buffer = BytesIO()
fig.savefig(buffer, format="png", dpi=100, pad_inches=0)
buffer.seek(0)
background_image = Image.open(buffer).convert("RGBA")
plt.close(fig)

# ============================================================
# CREATE INITIAL CANVAS OBJECTS
# ============================================================

initial_drawing = {"version": "4.4.0", "objects": []}

# Existing walls are editable line objects. The floor-plan plot
# underneath shows their material colors and door openings.
for wall in st.session_state.wall_segments:
    x1, y1 = wall["x1"], wall["y1"]
    x2, y2 = wall["x2"], wall["y2"]

    px1 = plot_pixel_left + x1 * pixels_per_meter_x
    py1 = plot_pixel_bottom - y1 * pixels_per_meter_y
    px2 = plot_pixel_left + x2 * pixels_per_meter_x
    py2 = plot_pixel_bottom - y2 * pixels_per_meter_y

    center_x = (px1 + px2) / 2
    center_y = (py1 + py2) / 2

    initial_drawing["objects"].append({
        "type": "Line",
        "left": center_x,
        "top": center_y,
        "width": abs(px2 - px1),
        "height": abs(py2 - py1),
        "x1": px1 - center_x,
        "y1": py1 - center_y,
        "x2": px2 - center_x,
        "y2": py2 - center_y,
        "originX": "center",
        "originY": "center",
        # The matplotlib background already draws the wall with its
        # material color, thickness, and door gap. Keep this Fabric line
        # invisible so it remains an editing handle without covering them.
        "stroke": MATERIALS[wall["material"]]["color"],
        "strokeWidth": max(6, int(wall["thickness"] * 30)),
        "opacity": 0,
        "perPixelTargetFind": False,
        "selectable": True,
        "evented": True,
    })

# Router markers.
for rx, ry in st.session_state.router_positions:
    center_x = plot_pixel_left + rx * pixels_per_meter_x
    center_y = plot_pixel_bottom - ry * pixels_per_meter_y
    initial_drawing["objects"].append({
        "type": "Rect",
        "left": center_x - marker_radius,
        "top": center_y - marker_radius,
        "width": marker_size,
        "height": marker_size,
        "originX": "left",
        "originY": "top",
        "fill": "#1565C0",
        "stroke": "#FFFFFF",
        "strokeWidth": 3,
        "hasControls": False,
        "lockScalingX": True,
        "lockScalingY": True,
        "lockRotation": True,
        "selectable": True,
        "evented": True,
    })

# ============================================================
# DISPLAY INTERACTIVE CANVAS
# ============================================================

st.subheader("Interactive Floor Plan")
st.caption(
    "Draw walls with the line tool. Use the canvas editing toggle "
    "to select and move walls or routers. Wall material and opening "
    "properties are edited in the sidebar."
)

canvas_result = st_canvas(
    fill_color="rgba(21, 101, 192, 0.8)",
    stroke_width=4,
    stroke_color="#222222",
    background_image=background_image,
    background_image_fit="stretch",
    update_streamlit=True,
    height=canvas_height,
    width=canvas_width,
    drawing_mode="line",
    initial_drawing=initial_drawing,
    key=(
        f"floorplan_canvas_{room_width}_{room_height}_"
        f"{router_count}_{st.session_state.canvas_version}"
    ),
)

# ============================================================
# PROCESS CANVAS OBJECTS
# ============================================================

if canvas_result.json_data is not None:
    objects = canvas_result.json_data.get("objects", [])
    new_walls = []
    new_router_positions = []

    for obj in objects:
        obj_type = obj.get("type", "").lower()

        if obj_type == "line":
            left = float(obj.get("left", 0))
            top = float(obj.get("top", 0))
            scale_x = float(obj.get("scaleX", 1))
            scale_y = float(obj.get("scaleY", 1))

            if all(k in obj for k in ["x1", "y1", "x2", "y2"]):
                px1 = left + float(obj["x1"]) * scale_x
                py1 = top + float(obj["y1"]) * scale_y
                px2 = left + float(obj["x2"]) * scale_x
                py2 = top + float(obj["y2"]) * scale_y
            else:
                width = float(obj.get("width", 0)) * scale_x
                height = float(obj.get("height", 0)) * scale_y
                px1 = left - width / 2
                py1 = top - height / 2
                px2 = left + width / 2
                py2 = top + height / 2
                if obj.get("flipX", False):
                    px1, px2 = px2, px1
                if obj.get("flipY", False):
                    py1, py2 = py2, py1

            px1 = float(np.clip(px1, plot_pixel_left, plot_pixel_right))
            px2 = float(np.clip(px2, plot_pixel_left, plot_pixel_right))
            py1 = float(np.clip(py1, plot_pixel_top, plot_pixel_bottom))
            py2 = float(np.clip(py2, plot_pixel_top, plot_pixel_bottom))

            wall_x1 = (px1 - plot_pixel_left) / pixels_per_meter_x
            wall_y1 = (plot_pixel_bottom - py1) / pixels_per_meter_y
            wall_x2 = (px2 - plot_pixel_left) / pixels_per_meter_x
            wall_y2 = (plot_pixel_bottom - py2) / pixels_per_meter_y

            length = np.hypot(wall_x2 - wall_x1, wall_y2 - wall_y1)
            if length >= 0.2:
                new_walls.append((
                    float(wall_x1), float(wall_y1),
                    float(wall_x2), float(wall_y2),
                ))

        elif obj_type == "rect":
            obj_width = float(obj.get("width", marker_size))
            obj_height = float(obj.get("height", marker_size))
            obj_width *= float(obj.get("scaleX", 1))
            obj_height *= float(obj.get("scaleY", 1))
            left = float(obj.get("left", 0))
            top = float(obj.get("top", 0))
            origin_x = obj.get("originX", "left")
            origin_y = obj.get("originY", "top")

            if origin_x == "center":
                center_x = left
            elif origin_x == "right":
                center_x = left - obj_width / 2
            else:
                center_x = left + obj_width / 2

            if origin_y == "center":
                center_y = top
            elif origin_y == "bottom":
                center_y = top - obj_height / 2
            else:
                center_y = top + obj_height / 2

            center_x = np.clip(center_x, plot_pixel_left, plot_pixel_right)
            center_y = np.clip(center_y, plot_pixel_top, plot_pixel_bottom)

            rx = (center_x - plot_pixel_left) / pixels_per_meter_x
            ry = (plot_pixel_bottom - center_y) / pixels_per_meter_y
            new_router_positions.append((
                float(np.clip(rx, 0, room_width)),
                float(np.clip(ry, 0, room_height)),
            ))

    # Retain wall properties by list order. New lines receive defaults.
    if len(new_router_positions) == router_count:
        rebuilt_walls = []
        for i, coords in enumerate(new_walls):
            if i < len(st.session_state.wall_segments):
                old = st.session_state.wall_segments[i]
                rebuilt_walls.append(make_wall(
                    *coords,
                    material=old["material"],
                    thickness=old["thickness"],
                    door_enabled=old["door_enabled"],
                    door_center=old["door_center"],
                    door_width=old["door_width"],
                ))
            else:
                rebuilt_walls.append(make_wall(*coords))

        walls_changed = (
            len(rebuilt_walls) != len(st.session_state.wall_segments)
            or any(
                not np.allclose(
                    [a["x1"], a["y1"], a["x2"], a["y2"]],
                    [b["x1"], b["y1"], b["x2"], b["y2"]],
                    atol=0.02,
                )
                for a, b in zip(
                    rebuilt_walls,
                    st.session_state.wall_segments,
                )
            )
        )

        routers_changed = any(
            np.linalg.norm(
                np.array(new_router_positions[i])
                - np.array(st.session_state.router_positions[i])
            ) > 0.01
            for i in range(router_count)
        )

        if walls_changed or routers_changed:
            st.session_state.wall_segments = rebuilt_walls
            st.session_state.router_positions = new_router_positions
            st.session_state.canvas_version += 1
            st.rerun()

# ============================================================
# RESULTS
# ============================================================

st.divider()
st.subheader("Network Performance")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Coverage", f"{coverage:.2f}%")
with col2:
    st.metric("Uncovered Area", f"{uncovered:.2f}%")
with col3:
    st.metric("Number of Routers", router_count)

st.subheader("Router Locations")
for i, (rx, ry) in enumerate(st.session_state.router_positions):
    st.write(f"**Router {i + 1}:** X = {rx:.2f} m, Y = {ry:.2f} m")

st.subheader("Floor Plan Information")
st.write(f"Interior wall segments: {len(st.session_state.wall_segments)}")
if st.session_state.wall_segments:
    for i, wall in enumerate(st.session_state.wall_segments):
        material_info = MATERIALS[wall["material"]]
        door_text = (
            f", opening {wall['door_width']:.1f} m"
            if wall["door_enabled"] else ", no opening"
        )
        st.write(
            f"Wall {i + 1}: {wall['material']}, "
            f"{wall['thickness']:.2f} m thick, "
            f"reference attenuation "
            f"{material_info['loss_db_per_reference_thickness']:.1f} dB"
            f"{door_text}"
        )

st.caption(
    "Signal strength now includes modeled wall crossings. Each crossing "
    "adds a material- and thickness-dependent loss. A configured door "
    "opening removes that wall loss for rays crossing the opening. "
    "Material losses are simplified assumptions, not measured guarantees. "
    "This model does not yet account for diffraction, reflections, or "
    "frequency-dependent material measurements."
)
