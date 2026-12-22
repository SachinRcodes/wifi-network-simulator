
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
    "An interactive tool for exploring Wi-Fi coverage, "
    "floor plans, and router placement."
)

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

transmit_power = st.sidebar.slider(
    "Transmit power (dBm)", 5, 30, 20
)

path_loss_exponent = st.sidebar.slider(
    "Path-loss exponent", 2.0, 4.0, 3.5, 0.1
)

threshold = st.sidebar.slider(
    "Coverage threshold (dBm)", -90, -40, -70
)

router_count = st.sidebar.slider(
    "Number of routers", 1, 3, 2
)

# ============================================================
# SESSION STATE
# ============================================================

if "router_positions" not in st.session_state:
    st.session_state.router_positions = [
        (room_width / 3, room_height / 2),
        (2 * room_width / 3, room_height / 2),
        (room_width / 2, room_height / 2)
    ]

if "wall_segments" not in st.session_state:
    st.session_state.wall_segments = []

if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0

# Clamp router positions to the building.
positions = list(st.session_state.router_positions)

while len(positions) < router_count:
    positions.append((room_width / 2, room_height / 2))

positions = positions[:router_count]

positions = [
    (
        float(np.clip(x, 0, room_width)),
        float(np.clip(y, 0, room_height))
    )
    for x, y in positions
]

st.session_state.router_positions = positions

# Clamp saved walls if the building is resized.
clamped_walls = []

for x1, y1, x2, y2 in st.session_state.wall_segments:
    clamped_walls.append((
        float(np.clip(x1, 0, room_width)),
        float(np.clip(y1, 0, room_height)),
        float(np.clip(x2, 0, room_width)),
        float(np.clip(y2, 0, room_height))
    ))

st.session_state.wall_segments = clamped_walls

# ============================================================
# CANVAS DIMENSIONS
# ============================================================

max_width = 800
max_height = 600

scale = min(
    max_width / room_width,
    max_height / room_height
)

canvas_width = int(room_width * scale)
canvas_height = int(room_height * scale)

marker_size = 28
marker_radius = marker_size / 2

# Plot margins.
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
            key=(
                f"x_{i}_{room_width}_{room_height}_"
                f"{st.session_state.canvas_version}"
            )
        )

    with col2:
        new_y = st.number_input(
            "Y position (m)",
            min_value=0.0,
            max_value=float(room_height),
            value=float(current_y),
            step=0.1,
            key=(
                f"y_{i}_{room_width}_{room_height}_"
                f"{st.session_state.canvas_version}"
            )
        )

    manual_positions.append((new_x, new_y))

if manual_positions != st.session_state.router_positions:
    st.session_state.router_positions = manual_positions
    st.session_state.canvas_version += 1
    st.rerun()

# ============================================================
# FLOOR PLAN EDITOR CONTROLS
# ============================================================

st.sidebar.divider()
st.sidebar.header("Floor Plan Editor")

st.sidebar.write(
    "Select the line tool on the canvas and drag between "
    "two points to draw a wall."
)

st.sidebar.write(
    "To move a wall or router, use the canvas editing toggle."
)

if st.session_state.wall_segments:

    wall_labels = [
        f"Wall {i + 1}: "
        f"({wall[0]:.1f}, {wall[1]:.1f}) to "
        f"({wall[2]:.1f}, {wall[3]:.1f})"
        for i, wall in enumerate(st.session_state.wall_segments)
    ]

    selected_wall = st.sidebar.selectbox(
        "Select wall to delete",
        range(len(wall_labels)),
        format_func=lambda i: wall_labels[i],
        key=f"delete_wall_{st.session_state.canvas_version}"
    )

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

# ============================================================
# SIGNAL CALCULATION
# ============================================================

grid_x = 200
grid_y = 150

x = np.linspace(0, room_width, grid_x)
y = np.linspace(0, room_height, grid_y)

X, Y = np.meshgrid(x, y)

reference_loss = 20 * np.log10(frequency) - 27.55

router_signals = []

for rx, ry in st.session_state.router_positions:

    distance = np.maximum(
        np.sqrt((X - rx) ** 2 + (Y - ry) ** 2),
        1
    )

    path_loss = (
        reference_loss
        + 10 * path_loss_exponent * np.log10(distance)
    )

    received_power = transmit_power - path_loss
    router_signals.append(received_power)

combined_signal = np.maximum.reduce(router_signals)

coverage = np.mean(combined_signal >= threshold) * 100
uncovered = 100 - coverage

# ============================================================
# CREATE FLOOR PLAN BACKGROUND
# ============================================================

fig = plt.figure(
    figsize=(canvas_width / 100, canvas_height / 100),
    dpi=100
)

ax = fig.add_axes([
    plot_left,
    plot_bottom,
    plot_right - plot_left,
    plot_top - plot_bottom
])

ax.imshow(
    combined_signal,
    extent=[0, room_width, 0, room_height],
    origin="lower",
    cmap="RdYlGn",
    vmin=-100,
    vmax=-30,
    aspect="auto"
)

ax.contour(
    X,
    Y,
    combined_signal,
    levels=[threshold],
    colors="black",
    linewidths=1.5
)

# Draw saved walls.
for x1, y1, x2, y2 in st.session_state.wall_segments:
    ax.plot(
        [x1, x2],
        [y1, y2],
        color="#222222",
        linewidth=3,
        solid_capstyle="butt",
        zorder=5
    )

# Exterior building outline.
ax.add_patch(
    Rectangle(
        (0, 0),
        room_width,
        room_height,
        fill=False,
        edgecolor="black",
        linewidth=2.5,
        zorder=6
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
    labelsize=7
)

ax.set_xlabel("X position (meters)", fontsize=8)
ax.set_ylabel("Y position (meters)", fontsize=8)

ax.grid(False)

buffer = BytesIO()

fig.savefig(
    buffer,
    format="png",
    dpi=100,
    pad_inches=0
)

buffer.seek(0)

background_image = Image.open(buffer).convert("RGBA")

plt.close(fig)

# ============================================================
# CREATE INITIAL CANVAS OBJECTS
# ============================================================

initial_drawing = {
    "version": "4.4.0",
    "objects": []
}

# Add existing walls as editable line objects.
for x1, y1, x2, y2 in st.session_state.wall_segments:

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
        "stroke": "#222222",
        "strokeWidth": 4,
        "selectable": True,
        "evented": True
    })

# Add router markers.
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
        "evented": True
    })

# ============================================================
# DISPLAY INTERACTIVE CANVAS
# ============================================================

st.subheader("Interactive Floor Plan")

st.caption(
    "Draw walls by dragging with the line tool. "
    "Use the canvas editing toggle to select and move objects."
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
        f"floorplan_canvas_"
        f"{room_width}_"
        f"{room_height}_"
        f"{router_count}_"
        f"{st.session_state.canvas_version}"
    )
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

        # ----------------------------------------------------
        # PROCESS WALL LINES
        # ----------------------------------------------------

        if obj_type == "line":

            left = float(obj.get("left", 0))
            top = float(obj.get("top", 0))

            scale_x = float(obj.get("scaleX", 1))
            scale_y = float(obj.get("scaleY", 1))

            if all(key in obj for key in ["x1", "y1", "x2", "y2"]):

                px1 = left + float(obj["x1"]) * scale_x
                py1 = top + float(obj["y1"]) * scale_y

                px2 = left + float(obj["x2"]) * scale_x
                py2 = top + float(obj["y2"]) * scale_y

            else:
                width = float(obj.get("width", 0)) * scale_x
                height = float(obj.get("height", 0)) * scale_y

                flip_x = obj.get("flipX", False)
                flip_y = obj.get("flipY", False)

                px1 = left - width / 2
                py1 = top - height / 2

                px2 = left + width / 2
                py2 = top + height / 2

                if flip_x:
                    px1, px2 = px2, px1

                if flip_y:
                    py1, py2 = py2, py1

            px1 = float(np.clip(px1, plot_pixel_left, plot_pixel_right))
            px2 = float(np.clip(px2, plot_pixel_left, plot_pixel_right))

            py1 = float(np.clip(py1, plot_pixel_top, plot_pixel_bottom))
            py2 = float(np.clip(py2, plot_pixel_top, plot_pixel_bottom))

            wall_x1 = (px1 - plot_pixel_left) / pixels_per_meter_x
            wall_y1 = (plot_pixel_bottom - py1) / pixels_per_meter_y

            wall_x2 = (px2 - plot_pixel_left) / pixels_per_meter_x
            wall_y2 = (plot_pixel_bottom - py2) / pixels_per_meter_y

            # Ignore extremely short accidental lines.
            length = np.sqrt(
                (wall_x2 - wall_x1) ** 2
                + (wall_y2 - wall_y1) ** 2
            )

            if length >= 0.2:
                new_walls.append((
                    float(wall_x1),
                    float(wall_y1),
                    float(wall_x2),
                    float(wall_y2)
                ))

        # ----------------------------------------------------
        # PROCESS ROUTER MARKERS
        # ----------------------------------------------------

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

            center_x = np.clip(
                center_x,
                plot_pixel_left,
                plot_pixel_right
            )

            center_y = np.clip(
                center_y,
                plot_pixel_top,
                plot_pixel_bottom
            )

            rx = (center_x - plot_pixel_left) / pixels_per_meter_x

            ry = (
                plot_pixel_bottom - center_y
            ) / pixels_per_meter_y

            new_router_positions.append((
                float(np.clip(rx, 0, room_width)),
                float(np.clip(ry, 0, room_height))
            ))

    # Update wall positions only when the canvas has the expected
    # number of router markers. This avoids overwriting state from
    # incomplete canvas updates.
    if len(new_router_positions) == router_count:

        walls_changed = (
            len(new_walls) != len(st.session_state.wall_segments)
            or any(
                not np.allclose(a, b, atol=0.02)
                for a, b in zip(
                    new_walls,
                    st.session_state.wall_segments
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

            st.session_state.wall_segments = new_walls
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
    st.write(
        f"**Router {i + 1}:** "
        f"X = {rx:.2f} m, Y = {ry:.2f} m"
    )

st.subheader("Floor Plan Information")

st.write(f"Interior wall segments: {len(st.session_state.wall_segments)}")

st.caption(
    "The current signal model does not yet account for "
    "interior wall attenuation. Walls are currently visual "
    "floor-plan features."
)
