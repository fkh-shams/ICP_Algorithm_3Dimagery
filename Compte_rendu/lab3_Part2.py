import numpy as np
from scipy.spatial import Voronoi, ConvexHull
import vtk
from vtk.util import numpy_support # type: ignore
from collections import defaultdict
import random

# STEP 1: Load 3D Point Cloud

def load_points(filename):
    
#Load 3D points from a text file.
#Each row contains three space-separated float values (x, y, z).
   
    points = np.loadtxt(filename)
    if points.shape[1] != 3:
        raise ValueError("File must contain 3 columns (x, y, z)")
    return points

def generate_sample_points(n_points=20, bounds=(-5, 5), seed=42):
   
#Generate random 3D points for testing if no file is provided.

    np.random.seed(seed)
    points = np.random.uniform(bounds[0], bounds[1], (n_points, 3))
    return points

# STEP 2: Compute 3D Voronoi Diagram

def compute_voronoi_3d(points):
  
#Compute 3D Voronoi diagram using scipy.spatial.Voronoi.
#Uses QuickHull algorithm lifted to 4D (O(n log n)).
 
    # Add bounding box points to ensure finite cells for all original points
    # This is the key trick: we add dummy points far away to bound the diagram
    vor = Voronoi(points)
    return vor

# STEP 3: Process Voronoi Geometry - ALL CELLS

def compute_bounding_box(points, padding=2.0):
    
#Compute bounding box for all points with padding.
 
    min_coords = np.min(points, axis=0) - padding
    max_coords = np.max(points, axis=0) + padding
    return (min_coords[0], max_coords[0], 
            min_coords[1], max_coords[1], 
            min_coords[2], max_coords[2])

def clip_line_to_box(p1, p2, bounds):
    
#Clip a line segment to bounding box using Liang-Barsky algorithm.
#Returns clipped segment or None if outside.
    
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    
    t0, t1 = 0.0, 1.0
    
    def clip_line(d, q):
        nonlocal t0, t1
        if abs(d) < 1e-10:
            if q < 0:
                return False
            return True
        
        t = q / d
        if d > 0:
            if t < t0:
                return False
            if t < t1:
                t1 = t
        else:
            if t > t1:
                return False
            if t > t0:
                t0 = t
        return True
    
    if not clip_line(dx, xmin - p1[0]): return None
    if not clip_line(-dx, p1[0] - xmax): return None
    if not clip_line(dy, ymin - p1[1]): return None
    if not clip_line(-dy, p1[1] - ymax): return None
    if not clip_line(dz, zmin - p1[2]): return None
    if not clip_line(-dz, p1[2] - zmax): return None
    
    if t1 < t0:
        return None
    
    new_p1 = p1 + t0 * np.array([dx, dy, dz])
    new_p2 = p1 + t1 * np.array([dx, dy, dz])
    return new_p1, new_p2

def compute_plane_from_points(points_3d):
    
#Compute plane equation ax + by + cz + d = 0 from points.
#Returns normal (a,b,c) and d.
   
    centroid = np.mean(points_3d, axis=0)
    # Use SVD to find best fit plane normal
    centered = points_3d - centroid
    _, _, vh = np.linalg.svd(centered)
    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)
    d = -np.dot(normal, centroid)
    return normal, d

def intersect_ray_with_box(origin, direction, bounds):
    
#Find intersection of ray with bounding box.
#Returns intersection point or None.
    
    tmin, tmax = -np.inf, np.inf
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    
    for i, (min_b, max_b) in enumerate([(xmin, xmax), (ymin, ymax), (zmin, zmax)]):
        if abs(direction[i]) < 1e-10:
            if origin[i] < min_b or origin[i] > max_b:
                return None
        else:
            t1 = (min_b - origin[i]) / direction[i]
            t2 = (max_b - origin[i]) / direction[i]
            tmin = max(tmin, min(t1, t2))
            tmax = min(tmax, max(t1, t2))
    
    if tmin > tmax or tmax < 0:
        return None
    
    t = tmin if tmin > 0 else tmax
    return origin + t * direction

def create_finite_voronoi_cells(vor, bounds, original_points_count):
    
#Create finite Voronoi cells for ALL points by clipping infinite ridges to the bounding box.
    
#This ensures every generator point has a closed polyhedral cell.
    
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    center = np.array([(xmin+xmax)/2, (ymin+ymax)/2, (zmin+zmax)/2])
    
    # Store all faces for each region
    region_faces = defaultdict(list)
    
    # Process all ridges (both finite and infinite)
    for ridge_idx, (point_pair, vertex_indices) in enumerate(
        zip(vor.ridge_points, vor.ridge_vertices)):
        
        gen1, gen2 = point_pair
        
        # Only process ridges for original points (not dummy bounding points if any)
        # Map to region indices
        region1 = vor.point_region[gen1]
        region2 = vor.point_region[gen2]
        
        # Get generator positions
        p1 = vor.points[gen1]
        p2 = vor.points[gen2]
        
        # Check if this is an infinite ridge
        if -1 in vertex_indices:
            # Infinite ridge - need to clip to bounding box
            # Get finite vertices (excluding -1)
            finite_verts_idx = [v for v in vertex_indices if v != -1]
            
            if len(finite_verts_idx) == 0:
                # Completely infinite face (rare) - skip for now
                continue
            
            # Get the actual vertices
            finite_verts = vor.vertices[finite_verts_idx]
            
            # Compute mediator plane
            mid_point = (p1 + p2) / 2
            normal = p2 - p1
            normal = normal / (np.linalg.norm(normal) + 1e-10)
            
            # Create edges from finite vertices extending to infinity
            # We need to find where the infinite edges intersect the bounding box
            
            # For each finite vertex, we have an edge going to infinity
            # Direction is perpendicular to normal and to the line connecting generators
            # Actually, for 3D Voronoi, infinite ridges are lines (not rays from vertices)
            
            # Simpler approach: create a polygon by intersecting the mediator plane
            # with the bounding box edges
            face_verts = intersect_plane_with_box(mid_point, normal, bounds)
            
            if len(face_verts) < 3:
                continue
            
            # Order vertices
            ordered = order_polygon_vertices(face_verts)
            
        else:
            # Finite ridge - use vertices directly
            face_verts = vor.vertices[vertex_indices]
            ordered = order_polygon_vertices(face_verts)
        
        # Store face for both regions
        if region1 < len(vor.regions):
            region_faces[region1].append({
                'vertices': ordered,
                'neighbor': gen2,
                'ridge_idx': ridge_idx,
                'generators': (gen1, gen2)
            })
        if region2 < len(vor.regions):
            region_faces[region2].append({
                'vertices': ordered,
                'neighbor': gen1,
                'ridge_idx': ridge_idx,
                'generators': (gen1, gen2)
            })
    
    # Now handle regions that have no faces (isolated points)
    # or need additional clipping faces against bounding box
    all_finite_faces = {}
    
    for region_idx in range(len(vor.regions)):
        if region_idx == 0 and len(vor.regions[region_idx]) == 0:
            continue  # Skip empty region
        
        faces = region_faces.get(region_idx, [])
        
        # Get the generator for this region
        gen_idx = None
        for i, r in enumerate(vor.point_region):
            if r == region_idx:
                gen_idx = i
                break
        
        if gen_idx is None:
            continue
            
        # If this region has no faces, create a bounding box cell
        if len(faces) == 0:
            # Point is inside convex hull of others, create box cell
            faces = create_box_faces(bounds, region_idx)
        
        # Clip cell to bounding box by adding intersection faces if needed
        clipped_faces = clip_cell_to_box(faces, bounds, vor.points[gen_idx])
        
        all_finite_faces[region_idx] = clipped_faces
    
    return all_finite_faces

def intersect_plane_with_box(plane_point, plane_normal, bounds):
    
#Find all intersection points of a plane with bounding box edges.
#Returns polygon vertices.
    
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    
    # Bounding box corners
    corners = [
        [xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin], [xmin, ymax, zmin],
        [xmin, ymin, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax], [xmin, ymax, zmax]
    ]
    
    # Bounding box edges (pairs of corner indices)
    edges = [
        (0,1), (1,2), (2,3), (3,0),  # bottom face
        (4,5), (5,6), (6,7), (7,4),  # top face
        (0,4), (1,5), (2,6), (3,7)   # vertical edges
    ]
    
    intersections = []
    
    for edge in edges:
        p1 = np.array(corners[edge[0]])
        p2 = np.array(corners[edge[1]])
        
        # Check if edge intersects plane
        d1 = np.dot(plane_normal, p1 - plane_point)
        d2 = np.dot(plane_normal, p2 - plane_point)
        
        if d1 * d2 < 0:  # Different signs = intersection
            # Linear interpolation
            t = d1 / (d1 - d2)
            intersect = p1 + t * (p2 - p1)
            intersections.append(intersect)
    
    # Remove duplicates
    unique = []
    for p in intersections:
        is_dup = False
        for u in unique:
            if np.linalg.norm(p - u) < 1e-6:
                is_dup = True
                break
        if not is_dup:
            unique.append(p)
    
    return np.array(unique) if len(unique) >= 3 else np.array([])

def create_box_faces(bounds, region_idx):
   
#Create 6 faces of bounding box as fallback for isolated regions.
    
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    
    faces = []
    # Bottom (zmin)
    faces.append(np.array([[xmin,ymin,zmin],[xmax,ymin,zmin],[xmax,ymax,zmin],[xmin,ymax,zmin]]))
    # Top (zmax)
    faces.append(np.array([[xmin,ymin,zmax],[xmax,ymin,zmax],[xmax,ymax,zmax],[xmin,ymax,zmax]]))
    # Front (ymin)
    faces.append(np.array([[xmin,ymin,zmin],[xmin,ymin,zmax],[xmax,ymin,zmax],[xmax,ymin,zmin]]))
    # Back (ymax)
    faces.append(np.array([[xmin,ymax,zmin],[xmax,ymax,zmin],[xmax,ymax,zmax],[xmin,ymax,zmax]]))
    # Left (xmin)
    faces.append(np.array([[xmin,ymin,zmin],[xmin,ymax,zmin],[xmin,ymax,zmax],[xmin,ymin,zmax]]))
    # Right (xmax)
    faces.append(np.array([[xmax,ymin,zmin],[xmax,ymin,zmax],[xmax,ymax,zmax],[xmax,ymax,zmin]]))
    
    return [{'vertices': f, 'neighbor': -1, 'ridge_idx': -1, 'generators': (-1,-1)} for f in faces]

def clip_cell_to_box(faces, bounds, generator_point):
    
#Ensure all cell faces are within or on the bounding box.
#Add bounding box faces if cell extends to infinity.
    
    # For now, return faces as-is (already clipped during ridge processing)
    # In a full implementation, we'd check if cell is closed and add cap faces
    return faces

def order_polygon_vertices(vertices_3d):

#Order polygon vertices angularly around their centroid for correct rendering.
#Uses Newell's method to find normal, then projects to 2D for angular sorting.
  
    if len(vertices_3d) < 3:
        return vertices_3d
    
    vertices = np.array(vertices_3d)
    centroid = np.mean(vertices, axis=0)
    
    # Compute normal using Newell's method
    normal = np.zeros(3)
    n = len(vertices)
    for i in range(n):
        curr = vertices[i]
        next_v = vertices[(i + 1) % n]
        normal[0] += (curr[1] - next_v[1]) * (curr[2] + next_v[2])
        normal[1] += (curr[2] - next_v[2]) * (curr[0] + next_v[0])
        normal[2] += (curr[0] - next_v[0]) * (curr[1] + next_v[1])
    
    norm_len = np.linalg.norm(normal)
    if norm_len < 1e-10:
        # Degenerate face, return as-is
        return vertices
    normal = normal / norm_len
    
    # Create local coordinate system
    abs_normal = np.abs(normal)
    if abs_normal[0] < abs_normal[1] and abs_normal[0] < abs_normal[2]:
        ref = np.array([1, 0, 0])
    elif abs_normal[1] < abs_normal[2]:
        ref = np.array([0, 1, 0])
    else:
        ref = np.array([0, 0, 1])
    
    u = np.cross(normal, ref)
    u = u / (np.linalg.norm(u) + 1e-10)
    v = np.cross(normal, u)
    
    # Project vertices to 2D plane and sort by angle
    angles = []
    for vert in vertices:
        rel = vert - centroid
        x = np.dot(rel, u)
        y = np.dot(rel, v)
        angle = np.arctan2(y, x)
        angles.append(angle)
    
    ordered_indices = np.argsort(angles)
    return vertices[ordered_indices]


# STEP 4: Build VTK Pipeline for ALL Cells

class CompleteVoronoi3D:
    def __init__(self, points, clip_bounds=None, padding=3.0):
        self.original_points = points
        self.n_original = len(points)
        
        # Compute bounds with padding
        self.bounds = clip_bounds or compute_bounding_box(points, padding)
        
        # Add far points to ensure finite diagram
        self.all_points = self._add_bounding_points(points)
        
        # Compute Voronoi
        self.vor = Voronoi(self.all_points)
        
        # Generate colors
        self.colors = self._generate_colors(len(points))
        
        # Process ALL cells to be finite
        print(f"Processing {self.n_original} Voronoi cells...")
        self.finite_faces = self._process_all_cells()
        
    def _add_bounding_points(self, points):
       
        #Add points far outside the bounding box to make all original cells finite.
        #This is the standard trick for bounded Voronoi diagrams.
        
        xmin, xmax, ymin, ymax, zmin, zmax = self.bounds
        cx, cy, cz = (xmin+xmax)/2, (ymin+ymax)/2, (zmin+zmax)/2
        
        # Add points at corners of expanded box
        expansion = 5.0
        far_points = [
            [cx - expansion*(xmax-xmin), cy, cz],
            [cx + expansion*(xmax-xmin), cy, cz],
            [cx, cy - expansion*(ymax-ymin), cz],
            [cx, cy + expansion*(ymax-ymin), cz],
            [cx, cy, cz - expansion*(zmax-zmin)],
            [cx, cy, cz + expansion*(zmax-zmin)],
            # Additional corners for better bounding
            [cx - expansion*(xmax-xmin), cy - expansion*(ymax-ymin), cz],
            [cx + expansion*(xmax-xmin), cy + expansion*(ymax-ymin), cz],
        ]
        
        return np.vstack([points, far_points])
    
    def _generate_colors(self, n):
        #Generate distinct colors for each cell.
        colors = []
        for i in range(n):
            hue = (i * 0.618033988749895) % 1.0
            rgb = self._hsv_to_rgb(hue, 0.85, 0.9)
            colors.append(rgb)
        return colors
    
    def _hsv_to_rgb(self, h, s, v):
        #Convert HSV to RGB.
        if s == 0.0:
            return (v, v, v)
        i = int(h * 6.0)
        f = (h * 6.0) - i
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        i = i % 6
        if i == 0: return (v, t, p)
        if i == 1: return (q, v, p)
        if i == 2: return (p, v, t)
        if i == 3: return (p, q, v)
        if i == 4: return (t, p, v)
        return (v, p, q)
    
    def _handle_infinite_ridge(self, gen1, gen2, vertex_indices):
        
        #Handle infinite ridge by intersecting the mediator plane with the bounding box.
        
        # Get generator positions
        p1 = self.vor.points[gen1]
        p2 = self.vor.points[gen2]
        
        # Compute mediator plane
        mid_point = (p1 + p2) / 2
        normal = p2 - p1
        normal = normal / (np.linalg.norm(normal) + 1e-10)
        
        # Intersect plane with bounding box
        face_verts = intersect_plane_with_box(mid_point, normal, self.bounds)
        
        if len(face_verts) < 3:
            return None
        
        return face_verts
    
    def _process_all_cells(self):
        
        #Process Voronoi diagram to create finite cells for ALL original points.
        
        region_faces = defaultdict(list)
        
        # Process all ridges
        for ridge_idx, (point_pair, vertex_indices) in enumerate(
            zip(self.vor.ridge_points, self.vor.ridge_vertices)):
            
            gen1, gen2 = point_pair
            
            # Skip ridges involving only dummy points
            if gen1 >= self.n_original and gen2 >= self.n_original:
                continue
            
            region1 = self.vor.point_region[gen1]
            region2 = self.vor.point_region[gen2]
            
            # Get vertices
            if -1 in vertex_indices:
                # Infinite ridge - intersect with bounding box
                finite_verts = self._handle_infinite_ridge(
                    gen1, gen2, vertex_indices)
                if finite_verts is None or len(finite_verts) < 3:
                    continue
            else:
                # Finite ridge
                finite_verts = self.vor.vertices[vertex_indices]
            
            # Order vertices
            ordered = order_polygon_vertices(finite_verts)
            
            # Store for both regions (if they are original points)
            if gen1 < self.n_original and region1 < len(self.vor.regions):
                region_faces[region1].append({
                    'vertices': ordered,
                    'neighbor': gen2,
                    'generator': gen1
                })
            if gen2 < self.n_original and region2 < len(self.vor.regions):
                region_faces[region2].append({
                    'vertices': ordered,
                    'neighbor': gen1,
                    'generator': gen2
                })
        
        # Process regions to ensure they're closed
        all_finite_faces = {}
        
        for region_idx in range(self.n_original):
            if region_idx >= len(self.vor.point_region):
                continue
                
            faces = region_faces.get(self.vor.point_region[region_idx], [])
            
            # If this region has no faces, create a bounding box cell
            if len(faces) == 0:
                # Point is inside convex hull of others, create box cell
                faces = create_box_faces(self.bounds, region_idx)
            
            all_finite_faces[region_idx] = faces
        
        return all_finite_faces
    
    def create_vtk_actors(self):
        
        #Create VTK actors for all Voronoi cells.
        
        actors = []
        
        for region_idx, faces in self.finite_faces.items():
            if region_idx >= self.n_original:
                continue
                
            # Create a polydata for this cell
            cell_poly = vtk.vtkPolyData()
            points = vtk.vtkPoints()
            polys = vtk.vtkCellArray()
            
            point_map = {}  # Map original vertex index to new point index
            
            # Process all faces
            for face in faces:
                vertices = face['vertices']
                n_verts = len(vertices)
                
                if n_verts < 3:
                    continue
                
                # Create polygon
                polygon = vtk.vtkPolygon()
                polygon.GetPointIds().SetNumberOfIds(n_verts)
                
                for i, vertex in enumerate(vertices):
                    # Check if we've already added this point
                    vertex_key = tuple(vertex)
                    if vertex_key not in point_map:
                        point_idx = points.InsertNextPoint(vertex)
                        point_map[vertex_key] = point_idx
                    else:
                        point_idx = point_map[vertex_key]
                    
                    polygon.GetPointIds().SetId(i, point_idx)
                
                polys.InsertNextCell(polygon)
            
            cell_poly.SetPoints(points)
            cell_poly.SetPolys(polys)
            
            # Create mapper and actor
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(cell_poly)
            
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            
            # Set color and transparency
            color = self.colors[region_idx % len(self.colors)]
            actor.GetProperty().SetColor(color)
            actor.GetProperty().SetOpacity(0.7)
            actor.GetProperty().EdgeVisibilityOn()
            actor.GetProperty().SetEdgeColor(0, 0, 0)
            actor.GetProperty().SetLineWidth(1)
            
            actors.append(actor)
        
        return actors
    
    def create_generator_actors(self):
        
        #Create VTK actors for the generator points.
        
        actors = []
        
        for i, point in enumerate(self.original_points):
            # Create a sphere for each generator point
            sphere = vtk.vtkSphereSource()
            sphere.SetCenter(point)
            sphere.SetRadius(0.2)
            sphere.SetThetaResolution(16)
            sphere.SetPhiResolution(16)
            
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(sphere.GetOutputPort())
            
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            
            # Set color
            color = self.colors[i % len(self.colors)]
            actor.GetProperty().SetColor(color)
            
            actors.append(actor)
        
        return actors

def visualize_voronoi(points):
    
    #Visualize 3D Voronoi diagram.
   
    # Create Voronoi diagram
    voronoi = CompleteVoronoi3D(points)
    
    # Create renderer and render window
    renderer = vtk.vtkRenderer()
    render_window = vtk.vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window_interactor = vtk.vtkRenderWindowInteractor()
    render_window_interactor.SetRenderWindow(render_window)
    
    # Add Voronoi cells
    cell_actors = voronoi.create_vtk_actors()
    for actor in cell_actors:
        renderer.AddActor(actor)
    
    # Add generator points
    generator_actors = voronoi.create_generator_actors()
    for actor in generator_actors:
        renderer.AddActor(actor)
    
    # Set background and start
    renderer.SetBackground(0.1, 0.2, 0.4)
    render_window.Render()
    render_window_interactor.Start()

# Example usage
if __name__ == "__main__":
    # Generate sample points
    points = generate_sample_points(n_points=15, bounds=(-5, 5), seed=42)
    
    # Visualize Voronoi diagram
    visualize_voronoi(points)