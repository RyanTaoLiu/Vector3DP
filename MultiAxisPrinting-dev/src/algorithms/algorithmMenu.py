"""Workflow presentation; class identifiers and saved-settings keys stay stable."""
WORKFLOW_GROUPS = (
    (('Pre-processing', 'Placement and orientation'), ('MeshTransformation','PlaceOnZPlane','ZLift')),
    (('Pre-processing', 'Volume meshing'), ('TetrahedronGenerator',)),
    (('Pre-processing', 'Structural analysis'), ('DefineFEABoundaryConditions','SimplePrincipalStressField')),
    (('Slicing','Field generation','Model','Neural'), ('ThreeAxisNeuralField','FiveAxisStressField','JointLayerPathBeta')),
    (('Slicing','Field generation','Model','Mesh-based'), ('threeAxisReinforceSlicer','HeatMethodSlicer')),
    (('Slicing','Field generation','Model','Analytic'), ('GenerateTestScalarField','InterpolationField')),
    (('Slicing','Field generation','Support','Neural'), ('OptimizeNeuralSupportField',)),
    (('Slicing','Field generation','Support','Grid-based'), ('OptimizeConservativeSupportField',)),
    (('Slicing','Field generation','Support','Mesh-based'), ('ExtendSupportField',)),
    (('Slicing','Support geometry','Field-guided trees'), ('CreateCurvedSupportTree',)),
    (('Slicing','Support geometry','Earlier methods'), ('SupportGeneration','SupportGenerationRegular','SupportGenerationTree')),
    (('Slicing','Layer extraction','Model'), ('PlanarSlicer','DirectGuideSlicer','InterpolationSlicer','Slicer')),
    (('Slicing','Layer extraction','Model + support'), ('GenerateCurvedSupportLayers',)),
    (('Slicing','Layer extraction','Cleanup'), ('TrimBottomSupportLayers',)),
    (('Slicing','Toolpath planning'), ('ProjectedToolpaths','ProjectedModelSupportToolpaths')),
    (('Inspection','Geometry'), ('geometryMeasure',)),
    (('Inspection','Performance'), ('WorkerCalibration',)),
    (('Inspection','Field analysis'), ('CalculateGradient',)),
    (('Inspection','Field visualization'), ('generateVectorField','generateGlyph')),
    (('Inspection','Support geometry'), ('PreviewCurvedSupportTree',)),
    (('Inspection','Collision checks','Fixed-axis'), ('CollectionDetectLayers',)),
    (('Post-processing','Field orientation'), ('SupportGenerationOrientation',)),
    (('Post-processing','Printer export','Bambu A1'), ('BambuA1Export',)),
    (('Post-processing','Printer export','Bambu A1 mini'), ('BambuA1MiniExport',)),
    (('Post-processing','Printer export','General Cartesian'), ('GeneralGCodeExport',)),
    (('Post-processing','Toolpath exchange'), ('ToolpathPointExport',)),
    (('Data','Import'), ('ImportFields','ImportLayers')),
    (('Data','Export'), ('SaveMesh',)),
    (('Jobs','Open saved result'), ('LoadThreeAxisFieldJob','LoadFiveAxisFieldJob','LoadJointLayerPathBeta','LoadConservativeSupportField','LoadNeuralSupportField','LoadPairedSupportLayers')),
    (('Jobs','Run saved configuration'), ('RunCurvedSupportJob','RunProjectedConfig')),
)

DISPLAY_LABELS = {
    'WorkerCalibration':'Calibrate worker settings',
    'MeshTransformation':'Transform model', 'PlaceOnZPlane':'Place on platform (Z=0)',
    'ZLift':'Offset along platform Z', 'SupportGenerationOrientation':'Estimate support-oriented pose',
    'TetrahedronGenerator':'Generate tetrahedral mesh (TetGen)',
    'SimplePrincipalStressField':'Solve FEA and extract principal stresses',
    'ThreeAxisNeuralField':'3-Axis Neural Scalar Field', 'FiveAxisStressField':'5-Axis Neural Scalar Field',
    'JointLayerPathBeta':'Joint layers + paths (beta)',
    'LoadJointLayerPathBeta':'Open joint layer/path beta result',
    'threeAxisReinforceSlicer':'3-axis stress-aligned reinforcement field',
    'GenerateTestScalarField':'Generate coordinate / planar scalar field',
    'InterpolationField':'Generate interpolated scalar field (two guides)',
    'PlanarSlicer':'Extract planar layers (exact spacing)',
    'DirectGuideSlicer':'Interpolate top/bottom surfaces (no TetGen)',
    'InterpolationSlicer':'Extract interpolation-field layers',
    'Slicer':'Extract model layers from scalar field',
    'GenerateCurvedSupportLayers':'Generate compatible model + support layers',
    'ProjectedToolpaths':'Generate model toolpaths',
    'ProjectedModelSupportToolpaths':'Generate model + support toolpaths',
    'geometryMeasure':'Measure geometry', 'generateVectorField':'Show vector arrows',
    'generateGlyph':'Show field-scaled cube glyphs',
    'CollectionDetectLayers':'Check layer / nozzle collisions (fixed-axis)',
    'BambuA1Export':'Export Bambu A1 G-code 3MF',
    'BambuA1MiniExport':'Export Bambu A1 mini G-code 3MF',
    'LoadThreeAxisFieldJob':'Open 3-axis field job / regenerate layers',
    'LoadFiveAxisFieldJob':'Open 5-axis field job / regenerate layers',
}

DESCRIPTIONS = {
    'SupportGenerationOrientation':'Post-process a generated model scalar field to estimate a support-oriented pose. Select the field model and slicer_value; regenerate downstream supports and layers after changing pose. This is not a full tool-collision placement optimizer.',
    'generateVectorField':'Visualize an existing vector field as arrows; does not compute a new vector field.',
    'generateGlyph':'Visualize an existing field using scaled cube glyphs; does not compute physical density.',
    'ProjectedToolpaths':'Generate model paths using Projected or experimental Surface-field planning. Optional layer-normal height diagnostics; experimental batches cannot be machine-exported.',
    'ProjectedModelSupportToolpaths':'Generate paired model/support paths from compatible layers: Projected or experimental Surface-field with layer-normal diagnostics.',
    'CollectionDetectLayers':'Sample layers and check the selected nozzle against previously printed layers using a fixed Z tool axis. Not a general five-axis motion audit.',
    'BambuA1Export':'Assemble fixed-axis Bambu A1 G-code into a printer 3MF from generated paths and heights.',
    'BambuA1MiniExport':'Export fixed-axis Bambu A1 mini paths with its own startup reference and 180 mm build limits.',
}

def algorithm_description(cls):
    return DESCRIPTIONS.get(cls.__name__, cls.introduction())

FOLDER_DEFAULTS = {
    'fea':('Pre-processing','Structural analysis'),
    'neuralSlicing':('Slicing','Field generation','Model','Neural'),
    'curvedSupport':('Slicing','Support geometry','Other methods'),
    'supportGeneration':('Slicing','Support geometry','Earlier methods'),
    'slicer':('Slicing','Layer extraction','Other methods'),
    'toolpathGeneration':('Slicing','Toolpath planning'),
    'toolpathExport':('Post-processing','Printer export'),
    'collisionDetect':('Inspection','Collision checks','Other methods'),
    'utils':('Inspection','Other utilities'), 'tools':('Inspection','Other utilities'),
    'IO':('Data','Other operations'),
}

def _discovered(branch,path=()):
    for key,value in branch.items():
        if key=='_classes':
            for algorithm in value:yield path,algorithm
        elif isinstance(value,dict):yield from _discovered(value,path+(key,))

def workflow_menu(catalog):
    records=list(_discovered(catalog));result={};placed=set()
    def add(path,algorithm):
        if algorithm in placed:return
        branch=result
        for label in path:branch=branch.setdefault(label,{})
        branch.setdefault('_classes',[]).append(algorithm);placed.add(algorithm)
    for path,identifiers in WORKFLOW_GROUPS:
        for identifier in identifiers:
            for _,algorithm in records:
                if algorithm.__name__==identifier:add(path,algorithm)
    for path,algorithm in sorted(records,key=lambda row:(row[0],row[1].name())):
        add(FOLDER_DEFAULTS.get(path[0] if path else '',('Slicing','Other algorithms')),algorithm)
    return result
