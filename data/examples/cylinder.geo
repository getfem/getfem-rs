// DFG benchmark channel (Schaefer, Turek 1996): 2.2 x 0.41, cylinder of
// diameter 0.1 at (0.2, 0.2); inflow and walls 10, outflow 11, cylinder 20
SetFactory("OpenCASCADE");
Rectangle(1) = {0, 0, 0, 2.2, 0.41};
Disk(2) = {0.2, 0.2, 0, 0.05};
BooleanDifference{ Surface{1}; Delete; }{ Surface{2}; Delete; }
e = 1e-3;
cyl[] = Curve In BoundingBox{0.15 - e, 0.15 - e, -1, 0.25 + e, 0.25 + e, 1};
// sizes: 0.004 on the cylinder, 0.012 in the wake, 0.03 elsewhere
Field[1] = Distance; Field[1].CurvesList = {cyl[]};
Field[2] = Threshold; Field[2].InField = 1;
Field[2].SizeMin = 0.004; Field[2].SizeMax = 0.03; Field[2].DistMin = 0.005; Field[2].DistMax = 0.1;
Field[3] = Box; Field[3].VIn = 0.012; Field[3].VOut = 0.03;
Field[3].XMin = 0.15; Field[3].XMax = 1.4; Field[3].YMin = 0.08; Field[3].YMax = 0.33;
Field[4] = Min; Field[4].FieldsList = {2, 3};
Background Field = 4;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.ElementOrder = 2;
Mesh.MshFileVersion = 2.2;
Physical Surface("fluid", 1) = {1};
walls[] = Curve In BoundingBox{-e, -e, -1, 2.2 + e, e, 1};
walls[] += Curve In BoundingBox{-e, 0.41 - e, -1, 2.2 + e, 0.41 + e, 1};
walls[] += Curve In BoundingBox{-e, -e, -1, e, 0.41 + e, 1};
Physical Curve("inflow and walls", 10) = {walls[]};
Physical Curve("outflow", 11) = Curve In BoundingBox{2.2 - e, -e, -1, 2.2 + e, 0.41 + e, 1};
Physical Curve("cylinder", 20) = {cyl[]};
