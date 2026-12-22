Wi-Fi Network Planning Simulator - updated editor files

Repository layout (keep these paths exactly):

app.py
requirements.txt
floorplan_component/
    __init__.py
    frontend/
        index.html

How to update GitHub:
1. Replace the repository's app.py with the included app.py.
2. Upload the entire floorplan_component folder, preserving both subfolders and filenames.
3. Replace requirements.txt with the included requirements.txt, or make sure it includes
   Streamlit, NumPy, and Matplotlib. streamlit-drawable-canvas is no longer required.
4. Commit the changes. Streamlit Community Cloud should rebuild from the repository.

Editor controls:
- Select / Move: click a wall to select it; drag a wall or router to move it.
- Draw wall: drag between two points inside the building to add a wall.
- Delete selected: removes the selected wall.
- The sidebar edits the selected wall's material, thickness, and opening.
- Router coordinates remain editable in the sidebar.

The model remains an approximation. Material attenuation values are illustrative, not
measured guarantees. The app has been checked for Python and JavaScript syntax, but the
custom component still needs an end-to-end test in the deployed Streamlit app.
