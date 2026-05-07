import vtk


sphere = vtk.vtkSphereSource()
sphere.SetThetaResolution(20)  
sphere.SetPhiResolution(20)
sphere.Update()
smooth = vtk.vtkSmoothPolyDataFilter()  
smooth.SetInputConnection(sphere.GetOutputPort()) 
smooth.SetNumberOfIterations(20)  
smooth.SetRelaxationFactor(0.1) 
smooth.Update()
mapper = vtk.vtkPolyDataMapper()
mapper.SetInputConnection(sphere.GetOutputPort())

transform = vtk.vtkTransform()
transform.RotateY(45)        # Rotation de 45° autour de Y
transform.Translate(1, 0.5, 0)  # Translation
transform.Scale(1.5, 1.5, 1.5)  # Mise à l'échelle

renderer = vtk.vtkRenderer()
def create_colored_sphere(radius, color, position): 
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    sphere.SetRadius(radius)
    sphere.update()
    actor.SetPosition(position)
    actor.GetProperty().SetColor(color)
    renderer.AddActor(actor)

sphere1 = create_colored_sphere(1.0, (1,0,0), (-2,0,0)) 
sphere2 = create_colored_sphere(0.5, (0,1,0), (2,0,0)) 
renderer.SetBackground(0.1, 0.1, 0.1)

renderWindow = vtk.vtkRenderWindow()
renderWindow.AddRenderer(renderer)
renderWindow.SetSize(900, 400)

renderWindowInteractor = vtk.vtkRenderWindowInteractor()
renderWindowInteractor.SetRenderWindow(renderWindow)

renderer.ResetCamera()
renderWindow.Render()
renderWindowInteractor.Start()



