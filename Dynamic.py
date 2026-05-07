import open3d as o3d
import numpy as np
import copy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
import os
 
# ─── CONFIG ───────────────────────────────────────────────────────────────────
ROTATION_ANGLE_DEG      = 45
TRANSLATION             = [0.3, 0.1, 0.0]
MAX_ITERATIONS          = 50
CONVERGENCE_THRESHOLD   = 1e-6
MAX_CORRESPONDENCE_DIST = 5.0
MESH_PATH               = "cat1_un4.obj"
# ──────────────────────────────────────────────────────────────────────────────
 
 
# ═══════════════════════════════════════════════════════════════════════════════
#  ROBUST OBJ LOADER — reads vertices/faces directly, no ASSIMP dependency
# ═══════════════════════════════════════════════════════════════════════════════
def load_obj_manually(path):
    """Parse .obj file directly — works even when Open3D ASSIMP fails."""
    vertices, faces = [], []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line.startswith('v '):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('f '):
                parts = line.split()[1:]
                # Support  f v  /  f v/vt  /  f v/vt/vn  /  f v//vn
                idxs = [int(p.split('/')[0]) - 1 for p in parts]
                # triangulate if polygon
                for k in range(1, len(idxs) - 1):
                    faces.append([idxs[0], idxs[k], idxs[k+1]])
 
    vertices = np.array(vertices, dtype=np.float64)
    faces    = np.array(faces,    dtype=np.int32)
 
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices  = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.compute_vertex_normals()
    return mesh
 
 
def load_mesh_as_pointcloud(path, num_points=10000):
    """Load OBJ (with fallback to manual parser) and sample point cloud."""
    # Try Open3D native first
    mesh = o3d.io.read_triangle_mesh(path)
 
    if len(mesh.vertices) == 0:
        print(f"  [INFO] ASSIMP failed — using manual OBJ parser...")
        mesh = load_obj_manually(path)
 
    mesh.compute_vertex_normals()
    print(f"Vertices  : {len(mesh.vertices)}")
    print(f"Triangles : {len(mesh.triangles)}")
 
    if len(mesh.triangles) == 0:
        raise RuntimeError(f"Could not load any triangles from {path}. Check the file path.")
 
    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    return mesh, pcd
 
 
# ═══════════════════════════════════════════════════════════════════════════════
#  CORE ICP FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def make_ground_truth_transform(angle_deg, translation):
    angle_rad = np.deg2rad(angle_deg)
    R = np.array([
        [np.cos(angle_rad), -np.sin(angle_rad), 0],
        [np.sin(angle_rad),  np.cos(angle_rad), 0],
        [0, 0, 1]
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = translation
    return T
 
 
def best_fit_transform(A, B):
    """SVD-based optimal R and t: maps point set A → B."""
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - centroid_A
    BB = B - centroid_B
    H  = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    t = centroid_B - R @ centroid_A
    T = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = t
    return T
 
 
def compute_fitness_rmse(src_points, dst_points, max_dist):
    """
    Fitness = fraction of points matched within max_dist
    RMSE    = root mean square error of inlier distances
    """
    neigh = NearestNeighbors(n_neighbors=1)
    neigh.fit(dst_points)
    distances, _ = neigh.kneighbors(src_points, return_distance=True)
    distances = distances.ravel()
    inliers   = distances < max_dist
    fitness   = inliers.sum() / len(distances)
    rmse      = np.sqrt(np.mean(distances[inliers] ** 2)) if inliers.sum() > 0 else float('inf')
    return fitness, rmse
 
 
def run_icp_manual(source_pcd, target_pcd,
                   max_iter=None, max_dist=None, threshold=None, verbose=True):
    """Manual ICP — returns per-iteration metrics + final transform."""
    max_iter  = max_iter  if max_iter  is not None else MAX_ITERATIONS
    max_dist  = max_dist  if max_dist  is not None else MAX_CORRESPONDENCE_DIST
    threshold = threshold if threshold is not None else CONVERGENCE_THRESHOLD
 
    src         = np.asarray(source_pcd.points)
    dst         = np.asarray(target_pcd.points)
    src_current = np.copy(src)
    T_total     = np.eye(4)
 
    error_history        = []
    inlier_ratio_history = []
    fitness_history      = []
    rmse_history         = []
    prev_error           = float('inf')
    conv_at              = -1
 
    if verbose:
        print(f"\n  {'Iter':>4} | {'Mean Dist':>10} | {'Inliers':>8} | {'Fitness':>8} | {'RMSE':>10}")
        print("  " + "-"*55)
 
    for i in range(max_iter):
        neigh = NearestNeighbors(n_neighbors=1)
        neigh.fit(dst)
        distances, indices = neigh.kneighbors(src_current, return_distance=True)
        distances = distances.ravel()
        indices   = indices.ravel()
 
        mask         = distances < max_dist
        inlier_ratio = mask.sum() / len(mask)
 
        if mask.sum() < 10:
            if verbose:
                print(f"  Too few correspondences at iter {i+1}, stopping.")
            break
 
        T_step      = best_fit_transform(src_current[mask], dst[indices[mask]])
        src_h       = np.hstack([src_current, np.ones((len(src_current), 1))])
        src_current = (T_step @ src_h.T).T[:, :3]
        T_total     = T_step @ T_total
 
        mean_error    = np.mean(distances[mask])
        fitness, rmse = compute_fitness_rmse(src_current, dst, max_dist)
 
        error_history.append(mean_error)
        inlier_ratio_history.append(inlier_ratio)
        fitness_history.append(fitness)
        rmse_history.append(rmse)
 
        if verbose:
            print(f"  {i+1:>4} | {mean_error:>10.6f} | {inlier_ratio*100:>7.1f}% | {fitness:>8.6f} | {rmse:>10.6f}")
 
        if abs(prev_error - mean_error) < threshold:
            conv_at = i + 1
            if verbose:
                print(f"\n  ✅ Converged at iteration {i+1}")
            break
        prev_error = mean_error
 
    return T_total, error_history, inlier_ratio_history, fitness_history, rmse_history, conv_at
 
 
def run_icp_open3d(source_pcd, target_pcd, max_iter=None, max_dist=None):
    max_iter = max_iter if max_iter is not None else MAX_ITERATIONS
    max_dist = max_dist if max_dist is not None else MAX_CORRESPONDENCE_DIST
    result = o3d.pipelines.registration.registration_icp(
        source_pcd, target_pcd,
        max_correspondence_distance=max_dist,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=max_iter,
            relative_fitness=CONVERGENCE_THRESHOLD,
            relative_rmse=CONVERGENCE_THRESHOLD
        )
    )
    return result
 
 
def extract_rotation_translation(T):
    return T[:3, :3], T[:3, 3]
 
 
def rotation_matrix_to_angle_z(R):
    return np.degrees(np.arctan2(R[1, 0], R[0, 0]))
 
 
def compare_results(T_gt, T_est, label="ICP"):
    R_gt,  t_gt  = extract_rotation_translation(T_gt)
    R_est, t_est = extract_rotation_translation(T_est)
    angle_gt     = rotation_matrix_to_angle_z(R_gt)
    angle_est    = rotation_matrix_to_angle_z(R_est)
    rot_err      = abs(angle_gt - angle_est)
    trans_err    = np.linalg.norm(t_gt - t_est)
    print("\n" + "="*55)
    print(f"      GROUND TRUTH vs {label} ESTIMATE")
    print("="*55)
    print(f"  Rotation  (GT):  {angle_gt:.4f}°")
    print(f"  Rotation (EST):  {angle_est:.4f}°")
    print(f"  Rotation Error:  {rot_err:.4f}°")
    print("-"*55)
    print(f"  Translation  (GT):  {t_gt}")
    print(f"  Translation (EST):  {t_est}")
    print(f"  Translation Error:  {trans_err:.6f}")
    print("="*55 + "\n")
    return rot_err, trans_err
 
 
# ═══════════════════════════════════════════════════════════════════════════════
#  MATPLOTLIB PLOTS  (used by main())
# ═══════════════════════════════════════════════════════════════════════════════
def plot_convergence(error_history, inlier_history, fitness_history, rmse_history):
    iters = range(1, len(error_history) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0,0].plot(iters, error_history,           marker='o', color='crimson',   linewidth=2, markersize=3)
    axes[0,1].plot(iters, [r*100 for r in inlier_history], marker='s', color='steelblue', linewidth=2, markersize=3)
    axes[1,0].plot(iters, fitness_history,         marker='^', color='seagreen',  linewidth=2, markersize=3)
    axes[1,1].plot(iters, rmse_history,            marker='D', color='darkorange',linewidth=2, markersize=3)
    titles = ["Mean Distance","Inlier Ratio (%)","Fitness (0→1)","RMSE"]
    ylabels= ["Mean Distance","Inliers (%)","Fitness","RMSE"]
    for ax, t, y in zip(axes.flat, titles, ylabels):
        ax.set_title(t); ax.set_xlabel("Iteration"); ax.set_ylabel(y); ax.grid(True)
    axes[0,1].set_ylim(0, 105); axes[1,0].set_ylim(0, 1.05)
    plt.suptitle(f"Rotation={ROTATION_ANGLE_DEG}°  |  MaxIter={MAX_ITERATIONS}  |  MaxDist={MAX_CORRESPONDENCE_DIST}",
                 fontsize=11, color='gray')
    plt.tight_layout(); plt.show()
 
 
def plot_error_bar_comparison(rot_err_manual, trans_err_manual, rot_err_o3d, trans_err_o3d):
    labels = ['Rotation Error (°)', 'Translation Error']
    x = np.arange(len(labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x-w/2, [rot_err_manual, trans_err_manual], w, label='Manual ICP',  color='crimson',  alpha=0.8)
    ax.bar(x+w/2, [rot_err_o3d,    trans_err_o3d],    w, label='Open3D ICP', color='steelblue', alpha=0.8)
    ax.set_title('Manual ICP vs Open3D ICP — Error Comparison')
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('Error')
    ax.legend(); ax.grid(axis='y'); plt.tight_layout(); plt.show()
 
 
def visualize(mesh_orig, mesh_displaced, mesh_aligned):
    mesh_left   = o3d.geometry.TriangleMesh(mesh_orig)
    mesh_center = o3d.geometry.TriangleMesh(mesh_displaced)
    mesh_right  = o3d.geometry.TriangleMesh(mesh_aligned)
    mesh_left.paint_uniform_color([0.0, 0.6, 1.0])
    mesh_center.paint_uniform_color([1.0, 0.2, 0.2])
    mesh_right.paint_uniform_color([0.1, 0.9, 0.1])
    offset = mesh_left.get_axis_aligned_bounding_box().get_extent()[0] * 3.0
    mesh_left.translate((-offset, 0, 0)); mesh_right.translate((+offset, 0, 0))
    print("  BLUE=Original  RED=Displaced  GREEN=ICP result")
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="ICP Cat Demo", width=1400, height=800)
    for m in [mesh_left, mesh_center, mesh_right]: vis.add_geometry(m)
    opt = vis.get_render_option()
    opt.mesh_show_wireframe = True; opt.mesh_show_back_face = True; opt.line_width = 1.5
    vis.run(); vis.destroy_window()
 
 
# ═══════════════════════════════════════════════════════════════════════════════
#  ORIGINAL MAIN  — python dynamic.py --main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print(f"\nLoading cat mesh...")
    mesh, source_pcd = load_mesh_as_pointcloud(MESH_PATH)
 
    print(f"\nApplying ground truth transform: {ROTATION_ANGLE_DEG}°, t={TRANSLATION}")
    T_gt = make_ground_truth_transform(ROTATION_ANGLE_DEG, TRANSLATION)
 
    mesh_displaced = copy.deepcopy(mesh); mesh_displaced.transform(T_gt)
    target_pcd     = copy.deepcopy(source_pcd); target_pcd.transform(T_gt)
 
    print(f"\nRunning Manual ICP (max {MAX_ITERATIONS} iterations)...")
    T_manual, err_h, inl_h, fit_h, rms_h, _ = run_icp_manual(source_pcd, target_pcd)
    rot_err_m, trans_err_m = compare_results(T_gt, T_manual, label="MANUAL ICP")
 
    print(f"Running Open3D ICP...")
    result_o3d = run_icp_open3d(source_pcd, target_pcd)
    print(f"Open3D Fitness : {result_o3d.fitness:.6f}  RMSE : {result_o3d.inlier_rmse:.6f}")
    rot_err_o, trans_err_o = compare_results(T_gt, result_o3d.transformation, label="OPEN3D ICP")
 
    plot_convergence(err_h, inl_h, fit_h, rms_h)
    plot_error_bar_comparison(rot_err_m, trans_err_m, rot_err_o, trans_err_o)
 
    mesh_aligned = copy.deepcopy(mesh); mesh_aligned.transform(result_o3d.transformation)
    visualize(mesh, mesh_displaced, mesh_aligned)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
#  LIVE DASHBOARD  — python dynamic.py   → opens http://127.0.0.1:8050
# ═══════════════════════════════════════════════════════════════════════════════
def run_dashboard():
    import dash
    from dash import dcc, html, Input, Output, State
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
 
    # ── Load mesh ONCE at startup ──────────────────────────────────────────────
    print(f"\n[Dashboard] Loading {MESH_PATH}...")
    _, source_pcd_global = load_mesh_as_pointcloud(MESH_PATH, num_points=3000)
    SRC_PTS = np.asarray(source_pcd_global.points).copy()
    print(f"[Dashboard] {len(SRC_PTS)} points loaded.")
    print("[Dashboard] Ready!  →  http://127.0.0.1:8050\n")
 
    # ── Styling ────────────────────────────────────────────────────────────────
    BG    = '#11111b'
    CARD  = '#1e1e2e'
    BORD  = '#313244'
    TEXT  = '#cdd6f4'
    SUB   = '#a6adc8'
    GREEN = '#a6e3a1'
    RED   = '#f38ba8'
    BLUE  = '#89b4fa'
    ORANGE= '#fab387'
 
    card = lambda extra={}: {
        'background': CARD, 'border': f'1px solid {BORD}',
        'borderRadius': '10px', 'padding': '16px', 'marginBottom': '12px', **extra
    }
 
    app = dash.Dash(__name__)
    app.title = "ICP Live Dashboard"
 
    app.layout = html.Div(style={'backgroundColor': BG, 'minHeight': '100vh',
                                  'padding': '24px 28px',
                                  'fontFamily': "'Inter', 'Segoe UI', sans-serif",
                                  'color': TEXT}, children=[
 
        # Title
        html.H2("ICP Live Parameter Explorer",
                style={'fontSize': 22, 'fontWeight': 600, 'marginBottom': 4}),
        html.P("Adjust the sliders → click Run ICP → all plots and metrics update instantly",
               style={'color': SUB, 'fontSize': 13, 'marginBottom': 20}),
 
        # ── 4 sliders ─────────────────────────────────────────────────────────
        html.Div(style={'display': 'grid', 'gridTemplateColumns': 'repeat(4,1fr)',
                        'gap': '12px', 'marginBottom': '14px'}, children=[
 
            html.Div(style=card(), children=[
                html.Div("Rotation angle", style={'color': SUB, 'fontSize': 12, 'marginBottom': 4}),
                html.Div(id='lbl-rot', style={'fontSize': 24, 'fontWeight': 600, 'marginBottom': 8}),
                dcc.Slider(id='sl-rot', min=5, max=170, step=5, value=45,
                           marks={5:'5°', 45:'45°', 90:'90°', 135:'135°', 170:'170°'},
                           tooltip={"placement":"bottom","always_visible":False}),
                html.P("Large angles = harder to align", style={'color':SUB,'fontSize':11,'marginTop':6})
            ]),
 
            html.Div(style=card(), children=[
                html.Div("Max iterations", style={'color': SUB, 'fontSize': 12, 'marginBottom': 4}),
                html.Div(id='lbl-iter', style={'fontSize': 24, 'fontWeight': 600, 'marginBottom': 8}),
                dcc.Slider(id='sl-iter', min=3, max=150, step=1, value=50,
                           marks={3:'3', 50:'50', 100:'100', 150:'150'},
                           tooltip={"placement":"bottom","always_visible":False}),
                html.P("Too few = won't converge", style={'color':SUB,'fontSize':11,'marginTop':6})
            ]),
 
            html.Div(style=card(), children=[
                html.Div("Max correspondence dist", style={'color': SUB, 'fontSize': 12, 'marginBottom': 4}),
                html.Div(id='lbl-dist', style={'fontSize': 24, 'fontWeight': 600, 'marginBottom': 8}),
                dcc.Slider(id='sl-dist', min=0.5, max=15.0, step=0.5, value=5.0,
                           marks={0.5:'0.5', 5:'5', 10:'10', 15:'15'},
                           tooltip={"placement":"bottom","always_visible":False}),
                html.P("Too small = no matches found", style={'color':SUB,'fontSize':11,'marginTop':6})
            ]),
 
            html.Div(style=card(), children=[
                html.Div("Translation  (tx = ty)", style={'color': SUB, 'fontSize': 12, 'marginBottom': 4}),
                html.Div(id='lbl-trans', style={'fontSize': 24, 'fontWeight': 600, 'marginBottom': 8}),
                dcc.Slider(id='sl-trans', min=0.0, max=5.0, step=0.1, value=0.3,
                           marks={0:'0', 1:'1', 3:'3', 5:'5'},
                           tooltip={"placement":"bottom","always_visible":False}),
                html.P("Higher = clouds further apart", style={'color':SUB,'fontSize':11,'marginTop':6})
            ]),
        ]),
 
        # ── Run button + status ────────────────────────────────────────────────
        html.Div(style={'display':'flex','alignItems':'center','gap':14,'marginBottom':16}, children=[
            html.Button("▶  Run ICP", id='btn-run', n_clicks=0,
                        style={'background': BLUE, 'color': '#1e1e2e', 'border': 'none',
                               'borderRadius': 8, 'padding': '10px 26px',
                               'fontSize': 14, 'fontWeight': 700, 'cursor': 'pointer'}),
            html.Div(id='status', style={'color': SUB, 'fontSize': 13})
        ]),
 
        # ── 4 metric cards ─────────────────────────────────────────────────────
        html.Div(style={'display':'grid','gridTemplateColumns':'repeat(4,1fr)',
                        'gap':'12px','marginBottom':'14px'}, children=[
            html.Div(style=card(), children=[
                html.Div("Fitness  (→ 1.0)", style={'color':SUB,'fontSize':11}),
                html.Div(id='m-fit',    style={'fontSize':28,'fontWeight':600})]),
            html.Div(style=card(), children=[
                html.Div("RMSE  (→ 0)",     style={'color':SUB,'fontSize':11}),
                html.Div(id='m-rmse',   style={'fontSize':28,'fontWeight':600})]),
            html.Div(style=card(), children=[
                html.Div("Rotation error",  style={'color':SUB,'fontSize':11}),
                html.Div(id='m-roterr', style={'fontSize':28,'fontWeight':600})]),
            html.Div(style=card(), children=[
                html.Div("Iterations used", style={'color':SUB,'fontSize':11}),
                html.Div(id='m-iters',  style={'fontSize':28,'fontWeight':600})]),
        ]),
 
        # ── Convergence plots (2×2) ────────────────────────────────────────────
        html.Div(style=card(), children=[
            html.Div("Convergence metrics — per iteration (Manual ICP)",
                     style={'fontSize':13,'fontWeight':600,'marginBottom':10,'color':SUB}),
            dcc.Graph(id='g-conv', style={'height':420}, config={'displayModeBar':False})
        ]),
 
        # ── 3D cat point cloud ─────────────────────────────────────────────────
        html.Div(style=card(), children=[
            html.Div("3D point cloud — real cat mesh (cat1_un4.obj)",
                     style={'fontSize':13,'fontWeight':600,'marginBottom':4,'color':SUB}),
            html.P("🔵 Source (original)   🔴 Target (displaced)   🟢 ICP aligned result",
                   style={'color':SUB,'fontSize':12,'marginBottom':10}),
            dcc.Graph(id='g-3d', style={'height':540}, config={'displayModeBar':True})
        ]),
 
        # ── Bar comparison ─────────────────────────────────────────────────────
        html.Div(style=card(), children=[
            html.Div("Error comparison — Manual ICP vs Open3D ICP",
                     style={'fontSize':13,'fontWeight':600,'marginBottom':10,'color':SUB}),
            dcc.Graph(id='g-bar', style={'height':300}, config={'displayModeBar':False})
        ]),
    ])
 
    # ── Live label updates ─────────────────────────────────────────────────────
    @app.callback(Output('lbl-rot',  'children'), Input('sl-rot',  'value'))
    def u1(v): return f"{v}°"
    @app.callback(Output('lbl-iter', 'children'), Input('sl-iter', 'value'))
    def u2(v): return str(v)
    @app.callback(Output('lbl-dist', 'children'), Input('sl-dist', 'value'))
    def u3(v): return f"{float(v):.1f}"
    @app.callback(Output('lbl-trans','children'), Input('sl-trans','value'))
    def u4(v): return f"{float(v):.1f}"
 
    # ── Main compute callback ──────────────────────────────────────────────────
    @app.callback(
        Output('g-conv',   'figure'),
        Output('g-3d',     'figure'),
        Output('g-bar',    'figure'),
        Output('m-fit',    'children'), Output('m-fit',    'style'),
        Output('m-rmse',   'children'), Output('m-rmse',   'style'),
        Output('m-roterr', 'children'), Output('m-roterr', 'style'),
        Output('m-iters',  'children'), Output('m-iters',  'style'),
        Output('status',   'children'),
        Input('btn-run', 'n_clicks'),
        State('sl-rot',   'value'), State('sl-iter',  'value'),
        State('sl-dist',  'value'), State('sl-trans', 'value'),
        prevent_initial_call=True
    )
    def compute(n_clicks, rot_deg, max_iter, max_dist, trans_val):
        trans_val = float(trans_val)
        max_dist  = float(max_dist)
        max_iter  = int(max_iter)
 
        # ── Build source and target from real cat points ───────────────────────
        T_gt  = make_ground_truth_transform(rot_deg, [trans_val, trans_val, 0.0])
        src   = SRC_PTS.copy()
        src_h = np.hstack([src, np.ones((len(src), 1))])
        dst   = (T_gt @ src_h.T).T[:, :3]
 
        src_pcd = o3d.geometry.PointCloud()
        src_pcd.points = o3d.utility.Vector3dVector(src)
        tgt_pcd = o3d.geometry.PointCloud()
        tgt_pcd.points = o3d.utility.Vector3dVector(dst)
 
        # ── Manual ICP ────────────────────────────────────────────────────────
        T_manual, err_h, inl_h, fit_h, rms_h, conv_at = run_icp_manual(
            src_pcd, tgt_pcd, max_iter=max_iter, max_dist=max_dist, verbose=False)
 
        # aligned source points
        src_h2     = np.hstack([src, np.ones((len(src), 1))])
        src_aligned = (T_manual @ src_h2.T).T[:, :3]
 
        # ── Open3D ICP ────────────────────────────────────────────────────────
        result_o3d = run_icp_open3d(src_pcd, tgt_pcd, max_iter=max_iter, max_dist=max_dist)
 
        # ── Errors ────────────────────────────────────────────────────────────
        angle_gt    = rotation_matrix_to_angle_z(extract_rotation_translation(T_gt)[0])
        angle_m     = rotation_matrix_to_angle_z(extract_rotation_translation(T_manual)[0])
        angle_o     = rotation_matrix_to_angle_z(extract_rotation_translation(result_o3d.transformation)[0])
        t_gt        = extract_rotation_translation(T_gt)[1]
        t_m         = extract_rotation_translation(T_manual)[1]
        t_o         = extract_rotation_translation(result_o3d.transformation)[1]
        rot_err_m   = abs(angle_gt - angle_m)
        rot_err_o   = abs(angle_gt - angle_o)
        trans_err_m = np.linalg.norm(t_gt - t_m)
        trans_err_o = np.linalg.norm(t_gt - t_o)
 
        n = len(err_h)
        final_fit  = fit_h[-1]  if fit_h  else 0.0
        final_rmse = rms_h[-1]  if rms_h  else 999.0
 
        # ── Status text ───────────────────────────────────────────────────────
        if n == 0:
            status = "  No correspondences found — increase Max correspondence dist"
        elif conv_at > 0:
            status = f"✅  Converged at iteration {conv_at}  |  Rot={rot_deg}°  MaxDist={max_dist}  Trans={trans_val}"
        else:
            status = f" Reached {max_iter} iterations without convergence — try more iterations or larger MaxDist"
 
        # ── Color helper ──────────────────────────────────────────────────────
        def cstyle(val, good_t, bad_t, invert=False):
            base = {'fontSize': 28, 'fontWeight': 600}
            if not invert:
                c = GREEN if val >= good_t else (ORANGE if val >= bad_t else RED)
            else:
                c = GREEN if val <= good_t else (ORANGE if val <= bad_t else RED)
            return {**base, 'color': c}
 
        # ── Convergence figure ────────────────────────────────────────────────
        iters = list(range(1, n + 1))
        fig_c = make_subplots(rows=2, cols=2,
                               subplot_titles=("Mean Distance Error",
                                               "Inlier Ratio (%)",
                                               "Fitness  (→ 1.0)",
                                               "RMSE  (→ 0)"),
                               vertical_spacing=0.16, horizontal_spacing=0.10)
        mk = dict(mode='lines+markers', line_width=2, marker_size=5)
        fig_c.add_trace(go.Scatter(x=iters, y=err_h, name='Mean Dist', line_color=RED,    **mk), row=1, col=1)
        fig_c.add_trace(go.Scatter(x=iters, y=[v*100 for v in inl_h], name='Inliers %',
                                    line_color=BLUE,   **mk), row=1, col=2)
        fig_c.add_trace(go.Scatter(x=iters, y=fit_h, name='Fitness',   line_color=GREEN,  **mk), row=2, col=1)
        fig_c.add_trace(go.Scatter(x=iters, y=rms_h, name='RMSE',      line_color=ORANGE, **mk), row=2, col=2)
        fig_c.update_layout(paper_bgcolor=CARD, plot_bgcolor='#181825', font_color=TEXT,
                             showlegend=False, margin=dict(t=50,b=20,l=50,r=20),
                             title_text=f"Rotation={rot_deg}°  |  MaxIter={max_iter}  |  MaxDist={max_dist}  |  Trans={trans_val:.1f}",
                             title_font_size=12, title_font_color=SUB)
        fig_c.update_xaxes(gridcolor=BORD, zeroline=False)
        fig_c.update_yaxes(gridcolor=BORD, zeroline=False)
        if fit_h: fig_c.update_yaxes(range=[0,1.05], row=2, col=1)
        if inl_h: fig_c.update_yaxes(range=[0,105],  row=1, col=2)
 
        # ── 3D scatter (real cat points) ──────────────────────────────────────
        step = max(1, len(src) // 1000)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter3d(
            x=src[::step,0], y=src[::step,1], z=src[::step,2],
            mode='markers', name='Source — Original',
            marker=dict(size=1.8, color=BLUE, opacity=0.6)))
        fig3.add_trace(go.Scatter3d(
            x=dst[::step,0], y=dst[::step,1], z=dst[::step,2],
            mode='markers', name='Target — Displaced',
            marker=dict(size=1.8, color=RED, opacity=0.6)))
        fig3.add_trace(go.Scatter3d(
            x=src_aligned[::step,0], y=src_aligned[::step,1], z=src_aligned[::step,2],
            mode='markers', name='ICP Aligned',
            marker=dict(size=1.8, color=GREEN, opacity=0.85)))
        fig3.update_layout(
            paper_bgcolor=CARD, font_color=TEXT,
            scene=dict(
                bgcolor='#181825',
                xaxis=dict(backgroundcolor='#181825', gridcolor=BORD, color=SUB, title='X'),
                yaxis=dict(backgroundcolor='#181825', gridcolor=BORD, color=SUB, title='Y'),
                zaxis=dict(backgroundcolor='#181825', gridcolor=BORD, color=SUB, title='Z'),
            ),
            legend=dict(bgcolor=CARD, bordercolor=BORD, borderwidth=1,
                        font=dict(size=12), x=0.01, y=0.99),
            margin=dict(t=10,b=10,l=10,r=10))
 
        # ── Bar comparison ────────────────────────────────────────────────────
        fig_b = go.Figure()
        fig_b.add_trace(go.Bar(name='Manual ICP',
                                x=['Rotation Error (°)', 'Translation Error'],
                                y=[rot_err_m, trans_err_m],
                                marker_color=RED, opacity=0.85))
        fig_b.add_trace(go.Bar(name='Open3D ICP',
                                x=['Rotation Error (°)', 'Translation Error'],
                                y=[rot_err_o, trans_err_o],
                                marker_color=BLUE, opacity=0.85))
        fig_b.update_layout(barmode='group', paper_bgcolor=CARD, plot_bgcolor='#181825',
                             font_color=TEXT, margin=dict(t=20,b=20,l=50,r=20),
                             legend=dict(bgcolor=CARD),
                             xaxis=dict(gridcolor=BORD),
                             yaxis=dict(gridcolor=BORD, title='Error'))
 
        return (
            fig_c, fig3, fig_b,
            f"{final_fit:.3f}",  cstyle(final_fit,  0.85, 0.5),
            f"{final_rmse:.4f}", cstyle(final_rmse,  0.3, 1.0, invert=True),
            f"{rot_err_m:.2f}°", cstyle(rot_err_m,   5.0, 20., invert=True),
            (f"{conv_at} ✓" if conv_at > 0 else str(n)),
            {'fontSize':28,'fontWeight':600,'color': GREEN if conv_at>0 else ORANGE},
            status
        )
 
    app.run(debug=False, port=8050)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
#  python dynamic.py          → opens dashboard in browser
#  python dynamic.py --main   → runs original matplotlib code
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--main":
        main()
    else:
        run_dashboard()