
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from streamlit_drawable_canvas import st_canvas
from PIL import Image
from io import BytesIO
import math

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Wi-Fi Network Simulator",
    page_icon="📡",
    layout="wide"
)

st.title("Wi-Fi Network Planning Simulator")
st.write("Drag routers or enter their coordinates manually.")

# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("Building Settings")

room_width = st.sidebar.slider(
    "Building width (meters)", 5, 50, 20
)

room_height = st.sidebar.slider(
    "Building height (meters)", 5, 40, 15
)

st.sidebar.header("Wireless Settings")

frequency = st.sidebar.selectbox(
    "Frequency",
    [2400, 5000],
    format_func=lambda x: f"{x / 1000:.1f} GHz"
)

transmit_power = st.sidebar.slider(
    "Router transmit power (dBm)", 5, 30, 20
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

# ==========================================
# CANVAS DIMENSIONS
# ==========================================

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

# ==========================================
# FLOOR PLAN WALL LAYOUT
# ==========================================

# Coordinates are fractions of building dimensions.
# Gaps between wall segments represent door openings.

walls = [
    # Upper horizontal walls
    (0.00, 0.65, 0.32, 0.65),
    (0.43, 0.65, 0.70, 0.65),
    (0.81, 0.65, 1.00, 0.65),

    # Lower horizontal walls
    (0.00, 0.35, 0.19, 0.35),
    (0.31, 0.35, 0.55, 0.35),
    (0.67, 0.35, 1.00, 0.35),

    # Vertical walls
    (0.32, 0.65, 0.32, 1.00),
    (0.70, 0.65, 0.70, 1.00),
    (0.19, 0.00, 0.19, 0.35),
    (0.55, 0.00, 0.55, 0.35),
    (0.70, 0.00, 0.70, 0.35),
]

wall_segments = [
    (
        x1 * room_width,
        y1 * room_height,
        x2 * room_width,
        y2 * room_height
    )
    for x1, y1, x2, y2 in walls
]

# ==========================================
# SESSION STATE
# ==========================================

if "router_positions" not in st.session_state:
    st.session_state.router_positions = [
        (room_width / 3, room_height / 2),
        (2 * room_width / 3, room_height / 2),
        (room_width / 2, room_height / 2)
    ]

if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0

positions = list(st.session_state.router_positions)

while len(positions) < router_count:
    positions.append(
        (room_width / 2, room_height / 2)
    )

positions = positions[:router_count]

# ==========================================
# FIGURE AND PLOT GEOMETRY
# ==========================================

plot_left = 0.11
plot_right = 0.93
plot_bottom = 0.12
plot_top = 0.88

plot_pixel_left = plot_left * canvas_width
plot_pixel_right = plot_right * canvas_width

plot_pixel_top = (1 - plot_top) * canvas_height
plot_pixel_bottom = (1 - plot_bottom) * canvas_height

plot_pixel_width = (
    plot_pixel_right - plot_pixel_left
)

plot_pixel_height = (
    plot_pixel_bottom - plot_pixel_top
)

pixels_per_meter_x = plot_pixel_width / room_width
pixels_per_meter_y = plot_pixel_height / room_height

# Convert the router marker radius into meters.
router_radius_x = marker_radius / pixels_per_meter_x
router_radius_y = marker_radius / pixels_per_meter_y

# Additional clearance from walls.
wall_clearance = 0.08

collision_clearance = (
    max(router_radius_x, router_radius_y)
    + wall_clearance
)

# ==========================================
# WALL COLLISION DETECTION
# ==========================================

def point_to_segment_distance(px, py, x1, y1, x2, y2):

    dx = x2 - x1
    dy = y2 - y1

    length_squared = dx * dx + dy * dy

    if length_squared == 0:
        return math.hypot(px - x1, py - y1)

    t = (
        (px - x1) * dx
        + (py - y1) * dy
    ) / length_squared

    t = np.clip(t, 0, 1)

    closest_x = x1 + t * dx
    closest_y = y1 + t * dy

    return math.hypot(
        px - closest_x,
        py - closest_y
    )


def point_is_clear(px, py):

    # Keep the entire router inside the building.
    if px < router_radius_x:
        return False

    if px > room_width - router_radius_x:
        return False

    if py < router_radius_y:
        return False

    if py > room_height - router_radius_y:
        return False

    # Check distance from every interior wall.
    for x1, y1, x2, y2 in wall_segments:

        distance = point_to_segment_distance(
            px, py, x1, y1, x2, y2
        )

        if distance < collision_clearance:
            return False

    return True


def movement_is_clear(start, end):

    start_x, start_y = start
    end_x, end_y = end

    distance = math.hypot(
        end_x - start_x,
        end_y - start_y
    )

    # Sample the entire movement path.
    # This prevents a router from jumping through walls.
    steps = max(
        2,
        int(math.ceil(distance / 0.05))
    )

    for i in range(steps + 1):

        t = i / steps

        px = start_x + t * (end_x - start_x)
        py = start_y + t * (end_y - start_y)

        if not point_is_clear(px, py):
            return False

    return True


# ==========================================
# VALIDATE INITIAL ROUTER POSITIONS
# ==========================================

validated_positions = []

for i, position in enumerate(positions):

    px, py = position

    px = float(np.clip(
        px,
        router_radius_x,
        room_width - router_radius_x
    ))

    py = float(np.clip(
        py,
        router_radius_y,
        room_height - router_radius_y
    ))

    if point_is_clear(px, py):
        validated_positions.append((px, py))

    else:
        # Find a nearby valid location.
        found = False

        for radius in np.arange(0.25, 5.01, 0.25):

            for angle in np.linspace(
                0, 2 * np.pi, 48, endpoint=False
            ):

                test_x = px + radius * np.cos(angle)
                test_y = py + radius * np.sin(angle)

                if point_is_clear(test_x, test_y):

                    validated_positions.append(
                        (float(test_x), float(test_y))
                    )

                    found = True
                    break

            if found:
                break

        if not found:
            st.error(
                f"Could not find a valid location for Router {i + 1}."
            )
            st.stop()

positions = validated_positions

st.session_state.router_positions = positions

# ==========================================
# MANUAL COORDINATE CONTROLS
# ==========================================

st.sidebar.header("Manual Router Positions")

manual_positions = []

for i, (rx, ry) in enumerate(positions):

    st.sidebar.subheader(f"Router {i + 1}")

    x_key = (
        f"manual_x_{i}_{room_width}_"
        f"{room_height}_{st.session_state.canvas_version}"
    )

    y_key = (
        f"manual_y_{i}_{room_width}_"
        f"{room_height}_{st.session_state.canvas_version}"
    )

    if x_key not in st.session_state:
        st.session_state[x_key] = rx

    if y_key not in st.session_state:
        st.session_state[y_key] = ry

    col1, col2 = st.sidebar.columns(2)

    with col1:
        new_x = st.number_input(
            "X (meters)",
            min_value=0.0,
            max_value=float(room_width),
            step=0.5,
            key=x_key
        )

    with col2:
        new_y = st.number_input(
            "Y (meters)",
            min_value=0.0,
            max_value=float(room_height),
            step=0.5,
            key=y_key
        )

    manual_positions.append((new_x, new_y))

# ==========================================
# APPLY MANUAL CHANGES
# ==========================================

manual_changed = any(
    np.linalg.norm(
        np.array(new) - np.array(old)
    ) > 0.001
    for new, old in zip(manual_positions, positions)
)

if manual_changed:

    valid_manual_positions = all(
        movement_is_clear(old, new)
        for old, new in zip(positions, manual_positions)
    )

    if valid_manual_positions:

        st.session_state.router_positions = [
            (float(x), float(y))
            for x, y in manual_positions
        ]

    else:
        st.warning(
            "Invalid router position. "
            "Routers cannot overlap or pass through walls."
        )

    # Refresh controls using the last valid positions.
    st.session_state.canvas_version += 1
    st.rerun()

positions = list(st.session_state.router_positions)

# ==========================================
# SIGNAL CALCULATION
# ==========================================

x = np.linspace(0, room_width, 200)
y = np.linspace(0, room_height, 150)

X, Y = np.meshgrid(x, y)

reference_loss = (
    20 * np.log10(frequency) - 27.55
)

router_signals = []

for rx, ry in positions:

    distance = np.sqrt(
        (X - rx) ** 2
        + (Y - ry) ** 2
    )

    distance = np.maximum(distance, 1)

    path_loss = (
        reference_loss
        + 10 * path_loss_exponent
        * np.log10(distance)
    )

    received_power = transmit_power - path_loss

    router_signals.append(received_power)

combined_signal = np.maximum.reduce(router_signals)

coverage = np.mean(
    combined_signal >= threshold
) * 100

# ==========================================
# GENERATE HEATMAP AND FLOOR PLAN
# ==========================================

fig = plt.figure(
    figsize=(
        canvas_width / 100,
        canvas_height / 100
    ),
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
    extent=[
        0, room_width,
        0, room_height
    ],
    origin="lower",
    cmap="RdYlGn",
    vmin=-90,
    vmax=-30,
    aspect="auto",
    zorder=1
)

# Coverage threshold contour
ax.contour(
    X,
    Y,
    combined_signal,
    levels=[threshold],
    colors="black",
    linewidths=1.2,
    zorder=3
)

# Interior walls
for x1, y1, x2, y2 in wall_segments:

    ax.plot(
        [x1, x2],
        [y1, y2],
        color="#202020",
        linewidth=4,
        solid_capstyle="butt",
        zorder=5
    )

# Exterior boundary
ax.add_patch(
    Rectangle(
        (0, 0),
        room_width,
        room_height,
        linewidth=2.5,
        edgecolor="black",
        facecolor="none",
        zorder=6
    )
)

# ==========================================
# COORDINATE AXES
# ==========================================

ax.set_xlim(0, room_width)
ax.set_ylim(0, room_height)

ax.xaxis.set_major_locator(
    MaxNLocator(nbins=6, integer=True)
)

ax.yaxis.set_major_locator(
    MaxNLocator(nbins=6, integer=True)
)

ax.tick_params(
    axis="both",
    which="major",
    labelsize=8,
    direction="out",
    length=4,
    width=1,
    colors="black",
    top=True,
    bottom=True,
    left=True,
    right=True,
    labeltop=True,
    labelbottom=True,
    labelleft=True,
    labelright=True,
    pad=3
)

ax.set_xlabel(
    "X position (meters)",
    fontsize=9,
    labelpad=5
)

ax.set_ylabel(
    "Y position (meters)",
    fontsize=9,
    labelpad=5
)

ax.set_facecolor("white")

# ==========================================
# SAVE BACKGROUND IMAGE
# ==========================================

buffer = BytesIO()

fig.savefig(
    buffer,
    format="png",
    dpi=100,
    pad_inches=0
)

plt.close(fig)

buffer.seek(0)

background_image = Image.open(
    buffer
).convert("RGB")

# ==========================================
# CREATE ROUTER OBJECTS
# ==========================================

router_objects = []

for rx, ry in positions:

    # Convert meter coordinates into actual
    # plotted pixel coordinates.

    center_x = (
        plot_pixel_left
        + rx * pixels_per_meter_x
    )

    center_y = (
        plot_pixel_bottom
        - ry * pixels_per_meter_y
    )

    router_objects.append({

        "type": "Rect",

        # Fabric uses left/top as the object origin.
        # Explicitly specify this so center calculations
        # remain consistent.

        "originX": "left",
        "originY": "top",

        "left": center_x - marker_radius,
        "top": center_y - marker_radius,

        "width": marker_size,
        "height": marker_size,

        "scaleX": 1,
        "scaleY": 1,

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

initial_drawing = {
    "objects": router_objects
}

# ==========================================
# INTERACTIVE FLOOR PLAN
# ==========================================

st.header("Interactive Floor Plan")

st.write(
    "Select the edit toggle, click a blue router, "
    "and drag it to a new position."
)

canvas_result = st_canvas(
    fill_color="rgba(21, 101, 192, 0.8)",
    stroke_width=2,
    stroke_color="#FFFFFF",

    background_image=background_image,
    background_image_fit="stretch",

    update_streamlit=True,

    height=canvas_height,
    width=canvas_width,

    drawing_mode="freedraw",

    initial_drawing=initial_drawing,

    key=(
        f"router_canvas_{room_width}_"
        f"{room_height}_{router_count}_"
        f"{st.session_state.canvas_version}"
    )
)

# ==========================================
# READ DRAGGED ROUTER POSITIONS
# ==========================================

if canvas_result.json_data is not None:

    objects = canvas_result.json_data.get(
        "objects", []
    )

    updated_positions = []

    for obj in objects:

        if obj.get("type", "").lower() != "rect":
            continue

        obj_width = (
            obj["width"]
            * obj.get("scaleX", 1)
        )

        obj_height = (
            obj["height"]
            * obj.get("scaleY", 1)
        )

        origin_x = obj.get("originX", "left")
        origin_y = obj.get("originY", "top")

        # Calculate the true center of the Fabric object.
        if origin_x == "center":
            center_x = obj["left"]
        elif origin_x == "right":
            center_x = obj["left"] - obj_width / 2
        else:
            center_x = obj["left"] + obj_width / 2

        if origin_y == "center":
            center_y = obj["top"]
        elif origin_y == "bottom":
            center_y = obj["top"] - obj_height / 2
        else:
            center_y = obj["top"] + obj_height / 2

        # Convert canvas pixels back into meters.
        rx = (
            center_x - plot_pixel_left
        ) / pixels_per_meter_x

        ry = (
            plot_pixel_bottom - center_y
        ) / pixels_per_meter_y

        updated_positions.append(
            (float(rx), float(ry))
        )

    if len(updated_positions) == router_count:

        changed = any(
            np.linalg.norm(
                np.array(new) - np.array(old)
            ) > 0.01
            for new, old in zip(
                updated_positions,
                positions
            )
        )

        if changed:

            valid_movement = all(
                movement_is_clear(old, new)
                for old, new in zip(
                    positions,
                    updated_positions
                )
            )

            if valid_movement:

                st.session_state.router_positions = (
                    updated_positions
                )

            else:

                st.warning(
                    "Router movement rejected. "
                    "Routers cannot overlap walls "
                    "or pass through them."
                )

            # Rebuild canvas from the accepted positions.
            st.session_state.canvas_version += 1
            st.rerun()

# ==========================================
# RESULTS
# ==========================================

st.header("Simulation Results")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Coverage",
    f"{coverage:.2f}%"
)

col2.metric(
    "Uncovered Area",
    f"{100 - coverage:.2f}%"
)

col3.metric(
    "Number of Routers",
    router_count
)

st.subheader("Router Positions")

for i, (rx, ry) in enumerate(positions):

    st.write(
        f"Router {i + 1}: "
        f"X = {rx:.2f} m, "
        f"Y = {ry:.2f} m"
    )

st.caption(
    "Current model: simplified indoor path-loss model. "
    "Interior walls currently affect router placement "
    "but do not yet attenuate the wireless signal. "
    "Material attenuation, shadowing, and interference "
    "will be integrated in later development stages."
)
