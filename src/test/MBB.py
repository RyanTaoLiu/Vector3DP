import pyvista as pv
from scipy.io import loadmat
import os

if __name__ == '__main__':
    MBBPath = r'E:\2025\MultiAxisPrinting\MultiAxisPrinting\src\test\MBB\new1'

    TOResultPath = os.path.join(MBBPath,'TO-0.1.mat')
    SSTOResultPath = os.path.join(MBBPath,'SSTO-0.1.mat')

    TODensityResult = loadmat(TOResultPath)
    SSTODesityResult = loadmat(SSTOResultPath)


    print(TODensityResult.keys())
    print(SSTODesityResult.keys())

    TODensity = TODensityResult['xPhys']
    TOCompliance = TODensityResult['Se']

    SSTODensity = SSTODesityResult['xPhys']
    SSTOCompliance = TODensityResult['Se']


    TOMesh = pv.ImageData(dimensions=TODensity.shape)
    SSTOMesh = pv.ImageData(dimensions=SSTODensity.shape)

    TOMesh.point_data['TODensity'] = TODensity.flatten(order='F')
    print('TO Compliance: ', TOCompliance)
    TOMesh.point_data['TOCompliance'] = TOCompliance.flatten(order='F')
    TOMeshYReverse = TOMesh.scale([1, -1, 1])
    TOMeshYReverse.translate([0, -1, 0], inplace=True)

    SSTOMesh.point_data['SSTODensity'] = SSTODensity.flatten(order='F')
    SSTOMesh.point_data['SSTOCompliance'] = SSTOCompliance.flatten(order='F')
    print('SSTO Compliance: ', SSTOCompliance)

    SSTOMeshYReverse = SSTOMesh.scale([1, -1, 1])
    SSTOMeshYReverse.translate([0, -1, 0], inplace=True)


    TOMesh = TOMesh + TOMeshYReverse
    SSTOMesh = SSTOMesh + SSTOMeshYReverse

    TOMesh.point_data['C'] = TOMesh.point_data['TOCompliance']
    SSTOMesh.point_data['C'] = SSTOMesh.point_data['SSTOCompliance']

    TOMesh.point_data['C_normalized'] = TOMesh.point_data['C'] / TOMesh.point_data['C'].max()
    SSTOMesh.point_data['C_normalized'] = SSTOMesh.point_data['C'] / SSTOMesh.point_data['C'].max()

    TOMesh.point_data['density'] = TOMesh.point_data['TODensity']
    SSTOMesh.point_data['density'] = SSTOMesh.point_data['SSTODensity']

    
    TOMesh.save('TO.vtk')
    SSTOMesh.save('SSTO.vtk')

    toCubes = TOMesh.glyph(geom=pv.Cube(), scale='TODensity')
    sstoCubes = SSTOMesh.glyph(geom=pv.Cube(), scale='SSTODensity')


    plotter = pv.Plotter(shape=(1, 2), border=True)

    plotter.subplot(0, 0)
    plotter.add_mesh(toCubes, scalars='TOCompliance')
    plotter.add_axes()
    plotter.add_text("No-Support-Free", position="upper_edge", font_size=14)

    plotter.subplot(0, 1)
    plotter.add_mesh(sstoCubes, scalars='SSTOCompliance')
    plotter.add_axes()
    plotter.add_text("Support-Free", position="upper_edge", font_size=14)

    plotter.link_views()  
    # plotter.show()
    plotter.export_html("meshes.html")


    #toCubes.plot()
    #sstoCubes.plot()