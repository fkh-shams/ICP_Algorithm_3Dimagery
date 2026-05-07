import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy.spatial import Delaunay, delaunay_plot_2d
import vtk

points = np.loadtxt("voronoi2D.txt")

#Answer to Exercice 3 
# Add the new point (5.0, 5.0)
new_point = np.array([[5.0, 5.0]])
points = np.vstack((points, new_point))

from scipy.spatial import Voronoi, voronoi_plot_2d
import matplotlib.pyplot as plt
vor = Voronoi(points)
voronoi_plot_2d(vor)
plt.scatter(points[:,0], points[:,1], c="red", zorder=5,
label="Sites")
plt.title("2D Voronoi Diagram")
plt.legend()
plt.show()

from scipy.spatial import Delaunay, delaunay_plot_2d
tri = Delaunay(points)
print("Number of triangles:", len(tri.simplices))
delaunay_plot_2d(tri)
plt.title("2D Delaunay Triangulation")
plt.show()


