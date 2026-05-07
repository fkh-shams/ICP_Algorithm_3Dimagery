import vtk
import random

def read_obj(file_path):
    points = vtk.vtkPoints()
    polys = vtk.vtkCellArray()

    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            if tokens[0] == "v":
                x, y, z = map(float, tokens[1:4])
                points.InsertNextPoint(x, y, z)
            elif tokens[0] == "f":
                ids = vtk.vtkIdList()
                for v in tokens[1:]:
                    idx = int(v.split("/")[0]) - 1
                    ids.InsertNextId(idx)
                polys.InsertNextCell(ids)

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(polys)
    return polydata

def apply_random_transforms(PD_Orig):
    TX = random.uniform(-5, 50)
    TY = random.uniform(-50, 5)
    TZ = random.uniform(-5, 50)

    RX = random.uniform(0, 360)
    RY = random.uniform(0, 360)
    RZ = random.uniform(0, 360)

    print("Translation:", TX, TY, TZ)
    print("Rotation:", RX, RY, RZ)

    t_rot = vtk.vtkTransform()
    t_rot.RotateX(RX)
    t_rot.RotateY(RY)
    t_rot.RotateZ(RZ)
    rot_filter = vtk.vtkTransformPolyDataFilter()
    rot_filter.SetInputData(PD_Orig)
    rot_filter.SetTransform(t_rot)
    rot_filter.Update()

    t_tr = vtk.vtkTransform()
    t_tr.Translate(TX, TY, TZ)
    tr_filter = vtk.vtkTransformPolyDataFilter()
    tr_filter.SetInputData(PD_Orig)
    tr_filter.SetTransform(t_tr)
    tr_filter.Update()

    return rot_filter.GetOutput(), tr_filter.GetOutput()

def make_actor_from_polydata(polydata, color):
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(polydata)
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()

    smooth = vtk.vtkSmoothPolyDataFilter()
    smooth.SetInputConnection(normals.GetOutputPort())
    smooth.SetNumberOfIterations(20)
    smooth.SetRelaxationFactor(0.1)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(smooth.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(color)
    return actor

# --------- Main ---------
OBJ_PATH = "cat1_un4.obj"  # mets ici le chemin correct

PD_Orig = read_obj(OBJ_PATH)
PD_rot, PD_tr = apply_random_transforms(PD_Orig)

actor_orig = make_actor_from_polydata(PD_Orig, (0.7, 0.7, 0.7))
actor_rot  = make_actor_from_polydata(PD_rot,  (1.0, 0.0, 0.0))
actor_tr   = make_actor_from_polydata(PD_tr,   (0.0, 0.8, 0.0))

VIEWPORT_LEFT  = (0.0, 0.0, 0.5, 1.0)
VIEWPORT_RIGHT = (0.5, 0.0, 1.0, 1.0)

renderer_left = vtk.vtkRenderer()
renderer_left.SetViewport(VIEWPORT_LEFT)
renderer_left.SetBackground(0.2, 0.25, 0.3)
renderer_left.AddActor(actor_orig)
renderer_left.AddActor(actor_tr)
renderer_left.ResetCamera()

renderer_right = vtk.vtkRenderer()
renderer_right.SetViewport(VIEWPORT_RIGHT)
renderer_right.SetBackground(0.3, 0.2, 0.2)
renderer_right.AddActor(actor_orig)
renderer_right.AddActor(actor_rot)
renderer_right.ResetCamera()

window = vtk.vtkRenderWindow()
window.SetSize(1000, 500)
window.SetWindowName("VTK Lab 2 – Two Independent Scenes")
window.AddRenderer(renderer_left)
window.AddRenderer(renderer_right)

interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(window)

window.Render()
interactor.Initialize()
interactor.Start()


class AnimationLoop:
    def __init__(self, actor, window):
        self.actor = actor
        self.window = window
        self.angle = 0.0

    def execute(self, obj, event):
        step = 2.0
        self.actor.RotateY(step)
        self.angle += step

        if self.angle >= 360.0:
            self.angle = 0.0

        self.window.Render()

        