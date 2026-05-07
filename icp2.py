import open3d as o3d
import numpy as np
import copy
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

#Configuration

ROTATION_ANGLE_DEG      = 45
TRANSLATION             = [0.3, 0.1, 0.0]
MAX_ITERATIONS          = 50
CONVERGENCE_THRESHOLD   = 1e-6
MAX_CORRESPONDENCE_DIST = 5.0


def load_mesh_as_pointcloud(path, num_points=10000):
    mesh = o3d.io.read_triangle_mesh(path)
    mesh.compute_vertex_normals()
    print(f"Vertices  : {len(mesh.vertices)}")
    print(f"Triangles : {len(mesh.triangles)}")
    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    return mesh, pcd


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
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - centroid_A
    BB = B - centroid_B
    H = AA.T @ BB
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

    """"
    Fitness = fraction of points with a match closer than max_dist
    RMSE    = root mean square of distances of those inlier matches
    """
    neigh = NearestNeighbors(n_neighbors=1)
    neigh.fit(dst_points)
    distances, _ = neigh.kneighbors(src_points, return_distance=True)
    distances = distances.ravel()
    inliers  = distances < max_dist
    fitness  = inliers.sum() / len(distances)
    rmse     = np.sqrt(np.mean(distances[inliers] ** 2)) if inliers.sum() > 0 else float('inf')
    return fitness, rmse


def run_icp_manual(source_pcd, target_pcd):
    """Manual ICP with per-iteration: mean dist, inliers, fitness, RMSE."""
    src = np.asarray(source_pcd.points)
    dst = np.asarray(target_pcd.points)
    src_current          = np.copy(src)
    T_total              = np.eye(4)
    error_history        = []
    inlier_ratio_history = []
    fitness_history      = []
    rmse_history         = []
    prev_error           = float('inf')

    # Print header
    print(f"\n  {'Iter':>4} | {'Mean Dist':>10} | {'Inliers':>8} | {'Fitness':>8} | {'RMSE':>10}")
    print("  " + "-"*55)

    for i in range(MAX_ITERATIONS):
        # ── Find nearest neighbors ──
        neigh = NearestNeighbors(n_neighbors=1)
        neigh.fit(dst)
        distances, indices = neigh.kneighbors(src_current, return_distance=True)
        distances = distances.ravel()
        indices   = indices.ravel()

        # ── Filter inliers ──
        mask         = distances < MAX_CORRESPONDENCE_DIST
        inlier_ratio = mask.sum() / len(mask)

        if mask.sum() < 10:
            print(f"  Too few correspondences at iter {i+1}, stopping.")
            break

        # ── SVD step ──
        T_step      = best_fit_transform(src_current[mask], dst[indices[mask]])
        src_h       = np.hstack([src_current, np.ones((len(src_current), 1))])
        src_current = (T_step @ src_h.T).T[:, :3]
        T_total     = T_step @ T_total

        # ── Compute metrics ──
        mean_error       = np.mean(distances[mask])
        fitness, rmse    = compute_fitness_rmse(src_current, dst, MAX_CORRESPONDENCE_DIST)

        # ── Store history ──
        error_history.append(mean_error)
        inlier_ratio_history.append(inlier_ratio)
        fitness_history.append(fitness)
        rmse_history.append(rmse)

        # ── Print row ──
        print(f"  {i+1:>4} | {mean_error:>10.6f} | {inlier_ratio*100:>7.1f}% | {fitness:>8.6f} | {rmse:>10.6f}")

        # ── Convergence check ──
        if abs(prev_error - mean_error) < CONVERGENCE_THRESHOLD:
            print(f"\n  ✅ Converged at iteration {i+1}")
            break
        prev_error = mean_error

    return T_total, error_history, inlier_ratio_history, fitness_history, rmse_history


def run_icp_open3d(source_pcd, target_pcd):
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


def plot_convergence(error_history, inlier_history, fitness_history, rmse_history):
    iters = range(1, len(error_history) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # Mean distance
    axes[0,0].plot(iters, error_history, marker='o', color='crimson', linewidth=2, markersize=3)
    axes[0,0].set_title("Mean Distance per Iteration")
    axes[0,0].set_xlabel("Iteration")
    axes[0,0].set_ylabel("Mean Distance")
    axes[0,0].grid(True)

    # Inlier ratio
    axes[0,1].plot(iters, [r*100 for r in inlier_history], marker='s', color='steelblue', linewidth=2, markersize=3)
    axes[0,1].set_title("Inlier Ratio per Iteration")
    axes[0,1].set_xlabel("Iteration")
    axes[0,1].set_ylabel("Inliers (%)")
    axes[0,1].set_ylim(0, 105)
    axes[0,1].grid(True)

    # Fitness
    axes[1,0].plot(iters, fitness_history, marker='^', color='seagreen', linewidth=2, markersize=3)
    axes[1,0].set_title("Fitness per Iteration")
    axes[1,0].set_xlabel("Iteration")
    axes[1,0].set_ylabel("Fitness (0→1)")
    axes[1,0].set_ylim(0, 1.05)
    axes[1,0].grid(True)

    # RMSE
    axes[1,1].plot(iters, rmse_history, marker='D', color='darkorange', linewidth=2, markersize=3)
    axes[1,1].set_title("RMSE per Iteration")
    axes[1,1].set_xlabel("Iteration")
    axes[1,1].set_ylabel("RMSE")
    axes[1,1].grid(True)

    plt.suptitle(
        f"Rotation={ROTATION_ANGLE_DEG}°  |  MaxIter={MAX_ITERATIONS}  |  MaxDist={MAX_CORRESPONDENCE_DIST}",
        fontsize=11, color='gray'
    )
    plt.tight_layout()
    plt.show()


def plot_error_bar_comparison(rot_err_manual, trans_err_manual,
                               rot_err_o3d,    trans_err_o3d):
    labels  = ['Rotation Error (°)', 'Translation Error']
    manual  = [rot_err_manual,  trans_err_manual]
    o3d_val = [rot_err_o3d,     trans_err_o3d]
    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width/2, manual,  width, label='Manual ICP',  color='crimson',  alpha=0.8)
    ax.bar(x + width/2, o3d_val, width, label='Open3D ICP', color='steelblue', alpha=0.8)
    ax.set_title('Manual ICP vs Open3D ICP — Error Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Error')
    ax.legend()
    ax.grid(axis='y')
    plt.tight_layout()
    plt.show()


def visualize(mesh_orig, mesh_displaced, mesh_aligned):
    mesh_left   = o3d.geometry.TriangleMesh(mesh_orig)
    mesh_center = o3d.geometry.TriangleMesh(mesh_displaced)
    mesh_right  = o3d.geometry.TriangleMesh(mesh_aligned)

    mesh_left.paint_uniform_color([0.0, 0.6, 1.0])
    mesh_center.paint_uniform_color([1.0, 0.2, 0.2])
    mesh_right.paint_uniform_color([0.1, 0.9, 0.1])

    bbox   = mesh_left.get_axis_aligned_bounding_box()
    offset = bbox.get_extent()[0] * 3.0
    mesh_left.translate((-offset, 0, 0))
    mesh_right.translate((+offset, 0, 0))

    print("  BLUE  (LEFT)   = Original source")
    print("  RED   (CENTER) = Displaced target (ground truth)")
    print("  GREEN (RIGHT)  = ICP aligned result")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="ICP Cat Demo", width=1400, height=800)
    vis.add_geometry(mesh_left)
    vis.add_geometry(mesh_center)
    vis.add_geometry(mesh_right)
    opt = vis.get_render_option()
    opt.mesh_show_wireframe = True
    opt.mesh_show_back_face = True
    opt.line_width = 1.5
    vis.run()
    vis.destroy_window()


def main():
    print(f"\nLoading cat mesh...")
    mesh, source_pcd = load_mesh_as_pointcloud("cat1_un4.obj")

    print(f"\nApplying ground truth transform: {ROTATION_ANGLE_DEG}°, t={TRANSLATION}")
    T_gt = make_ground_truth_transform(ROTATION_ANGLE_DEG, TRANSLATION)

    mesh_displaced = copy.deepcopy(mesh)
    mesh_displaced.transform(T_gt)
    target_pcd = copy.deepcopy(source_pcd)
    target_pcd.transform(T_gt)

    # ── Manual ICP ──
    print(f"\nRunning Manual ICP (max {MAX_ITERATIONS} iterations)...")
    T_manual, error_history, inlier_history, fitness_history, rmse_history = run_icp_manual(source_pcd, target_pcd)
    rot_err_m, trans_err_m = compare_results(T_gt, T_manual, label="MANUAL ICP")

    # ── Open3D ICP ──
    print(f"Running Open3D ICP (max {MAX_ITERATIONS} iterations)...")
    result_o3d = run_icp_open3d(source_pcd, target_pcd)
    print(f"Open3D Fitness : {result_o3d.fitness:.6f}")
    print(f"Open3D RMSE    : {result_o3d.inlier_rmse:.6f}")
    rot_err_o, trans_err_o = compare_results(T_gt, result_o3d.transformation, label="OPEN3D ICP")

    # ── Plots ──
    plot_convergence(error_history, inlier_history, fitness_history, rmse_history)
    plot_error_bar_comparison(rot_err_m, trans_err_m, rot_err_o, trans_err_o)

    # ── 3D Visualization ──
    mesh_aligned = copy.deepcopy(mesh)
    mesh_aligned.transform(result_o3d.transformation)
    visualize(mesh, mesh_displaced, mesh_aligned)


if __name__ == "__main__":
    main()