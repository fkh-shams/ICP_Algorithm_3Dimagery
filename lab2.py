import vtk

sphere= vtk.vtkSphereSource()
output_port = sphere.GetOutputPort()

def create_sphere(radius, resolution, color, position, smooth):
    sphere.SetThetaResolution(resolution)  
    sphere.SetPhiResolution(resolution)
    sphere.SetRadius(radius)
    sphere.Update()
    
    actor = vtk.vtkActor()
    actor.GetProperty().SetColor(color)
    actor.SetPosition(position)

    mapper = vtk.vtkPolyDataMapper()

    if smooth:
        smooth_filter = vtk.vtkSmoothPolyDataFilter()  
        smooth_filter.SetInputConnection(sphere.GetOutputPort()) 
        smooth_filter.SetNumberOfIterations(20)  
        smooth_filter.Update()
        mapper.SetInputConnection(smooth_filter.GetOutputPort())
        actor.GetProperty().SetRepresentationToWireframe()
    else:
        mapper.SetInputConnection(sphere.GetOutputPort())
        actor.GetProperty().SetRepresentationToSurface()
        actor.SetScale(0.8)

    actor.SetMapper(mapper)
    return actor


cube= vtk.vtkCubeSource()

def create_cube(size, color, position):
    cube.SetXLength(size)
    cube.SetYLength(size)
    cube.SetZLength(size)
    cube.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(cube.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(color)
    actor.GetProperty().SetRepresentationToPoints()  # cube en points
    actor.SetPosition(*position)
    return actor


# --- Créer les acteurs ---
left_sphere = create_sphere(radius=1.0, resolution=10, color=(1,0,0), position=(-3,0,0), smooth=False)
center_sphere = create_sphere(radius=1.0, resolution=10, color=(1,0,0), position=(0,0,0), smooth=True)
right_cube = create_cube(size=1.5, color=(1,0,0), position=(3,0,0))

# --- Renderer ---
renderer = vtk.vtkRenderer()
renderer.AddActor(left_sphere)
renderer.AddActor(center_sphere)
renderer.AddActor(right_cube)
renderer.SetBackground(1,1,1)

# --- Render window ---
render_window = vtk.vtkRenderWindow()
render_window.AddRenderer(renderer)
render_window.SetSize(900, 400)

# --- Interactor ---
interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(render_window)

# --- Lancer ---
renderer.ResetCamera()
render_window.Render()
interactor.Start()
