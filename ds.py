import open3d as o3d
import numpy as np
import copy

# ─── CONFIG (change these live during presentation) ───────────────────────────
ROTATION_ANGLE_DEG = 45        # Ground truth rotation around Z-axis
TRANSLATION = [0.3, 0.1, 0.0]  # Ground truth translation
MAX_ITERATIONS = 20        # ICP max iterations
CONVERGENCE_THRESHOLD = 1e-6   # Stop when change < this
MAX_CORRESPONDENCE_DIST = 5.0  # Max distance to consider a match


def load_mesh_as_pointcloud(path, num_points=10000):
    """Load OBJ mesh, print info, and sample points from it."""
    mesh = o3d.io.read_triangle_mesh(path)
    mesh.compute_vertex_normals()

    # ── Mesh info ──
    print(f"Vertices  : {len(mesh.vertices)}")
    print(f"Triangles : {len(mesh.triangles)}")

    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    return mesh, pcd


def make_ground_truth_transform(angle_deg, translation):
    """Build a 4x4 ground truth transformation matrix."""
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


def run_icp(source_pcd, target_pcd):
    """Run Open3D ICP and return result."""
    result = o3d.pipelines.registration.registration_icp(
        source_pcd, target_pcd,
        max_correspondence_distance=MAX_CORRESPONDENCE_DIST,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=MAX_ITERATIONS,
            relative_fitness=CONVERGENCE_THRESHOLD,
            relative_rmse=CONVERGENCE_THRESHOLD
        )
    )
    return result


def extract_rotation_translation(T):
    """Extract R and t from a 4x4 matrix."""
    return T[:3, :3], T[:3, 3]


def rotation_matrix_to_angle_z(R):
    """Extract Z-rotation angle in degrees from rotation matrix."""
    return np.degrees(np.arctan2(R[1, 0], R[0, 0]))


def compare_results(T_gt, T_est):
    """Print comparison between ground truth and ICP estimate."""
    R_gt,  t_gt  = extract_rotation_translation(T_gt)
    R_est, t_est = extract_rotation_translation(T_est)

    angle_gt  = rotation_matrix_to_angle_z(R_gt)
    angle_est = rotation_matrix_to_angle_z(R_est)

    print("\n" + "="*55)
    print("         GROUND TRUTH vs ICP ESTIMATE")
    print("="*55)
    print(f"  Rotation  (GT):  {angle_gt:.4f}°")
    print(f"  Rotation (EST):  {angle_est:.4f}°")
    print(f"  Rotation Error:  {abs(angle_gt - angle_est):.4f}°")
    print("-"*55)
    print(f"  Translation  (GT):  {t_gt}")
    print(f"  Translation (EST):  {t_est}")
    print(f"  Translation Error:  {np.linalg.norm(t_gt - t_est):.6f}")
    print("="*55 + "\n")


def visualize(mesh_orig, mesh_displaced, mesh_aligned):
    """Show 3 meshes side-by-side with wireframe using Visualizer."""

    # ── Clone to avoid modifying originals ──
    mesh_left   = o3d.geometry.TriangleMesh(mesh_orig)
    mesh_center = o3d.geometry.TriangleMesh(mesh_displaced)
    mesh_right  = o3d.geometry.TriangleMesh(mesh_aligned)

    # ── Paint each mesh a distinct color ──
    mesh_left.paint_uniform_color([0.0, 0.6, 1.0])   # Blue  = original
    mesh_center.paint_uniform_color([1.0, 0.2, 0.2]) # Red   = displaced
    mesh_right.paint_uniform_color([0.1, 0.9, 0.1])  # Green = ICP result

    # ── Spread them apart so they don't overlap ──
    bbox   = mesh_left.get_axis_aligned_bounding_box()
    offset = bbox.get_extent()[0] * 3.0

    mesh_left.translate((-offset, 0, 0))   # LEFT
    # mesh_center stays CENTER
    mesh_right.translate((+offset, 0, 0))  # RIGHT

    print("Visualization:")
    print("  BLUE  (LEFT)   = Original source")
    print("  RED   (CENTER) = Displaced target (ground truth)")
    print("  GREEN (RIGHT)  = ICP aligned result")

    # ── Open3D Visualizer with wireframe ──
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="ICP Cat Demo", width=1400, height=800)

    vis.add_geometry(mesh_left)
    vis.add_geometry(mesh_center)
    vis.add_geometry(mesh_right)

    opt = vis.get_render_option()
    opt.mesh_show_wireframe  = True
    opt.mesh_show_back_face  = True
    opt.line_width           = 1.5

    vis.run()
    vis.destroy_window()


def main():
    print(f"\nLoading cat mesh...")
    mesh, source_pcd = load_mesh_as_pointcloud("cat1_un4.obj")

    print(f"\nApplying ground truth transform: {ROTATION_ANGLE_DEG}° rotation, t={TRANSLATION}")
    T_gt = make_ground_truth_transform(ROTATION_ANGLE_DEG, TRANSLATION)

    # ── Displaced mesh and point cloud (target) ──
    mesh_displaced = copy.deepcopy(mesh)
    mesh_displaced.transform(T_gt)

    target_pcd = copy.deepcopy(source_pcd)
    target_pcd.transform(T_gt)

    print(f"Running ICP (max {MAX_ITERATIONS} iterations)...")
    result  = run_icp(source_pcd, target_pcd)
    T_est   = result.transformation

    print(f"ICP Fitness : {result.fitness:.6f}")
    print(f"ICP RMSE    : {result.inlier_rmse:.6f}")

    compare_results(T_gt, T_est)

    # ── Aligned mesh using ICP estimated transform ──
    mesh_aligned = copy.deepcopy(mesh)
    mesh_aligned.transform(T_est)

    visualize(mesh, mesh_displaced, mesh_aligned)


if __name__ == "__main__":
    main()