"""Human-readable scene labels, separate from persistent mesh names/identifiers."""
from functools import lru_cache
import re

# Result nouns: the menu describes an action; a scene row describes its output.
RESULT_LABELS = {
    'MeshTransformation': 'Transformed model', 'PlaceOnZPlane': 'Model on platform',
    'ZLift': 'Offset model', 'TetrahedronGenerator': 'Volume mesh',
    'SimplePrincipalStressField': 'FEA stresses',
    'ThreeAxisNeuralField': '3-axis field', 'FiveAxisStressField': '5-axis field',
    'LoadThreeAxisFieldJob': '3-axis field', 'LoadFiveAxisFieldJob': '5-axis field',
    'threeAxisReinforceSlicer': '3-axis stress field',
    'GenerateTestScalarField': 'Planar field', 'InterpolationField': 'Interpolated field',
    'Slicer': 'Model layers', 'PlanarSlicer': 'Planar layers',
    'InterpolationSlicer': 'Interpolated layers',
    'OptimizeConservativeSupportField': 'Support field',
    'LoadConservativeSupportField': 'Support field',
    'CreateCurvedSupportTree': 'Support tree', 'PreviewCurvedSupportTree': 'Support tree',
    'ExtendSupportField': 'Support envelope', 'GenerateCurvedSupportLayers': 'Support layers',
    'RunCurvedSupportJob': 'Supports', 'LoadPairedSupportLayers': 'Model + support layers',
    'ProjectedToolpaths': 'Model toolpaths', 'ProjectedModelSupportToolpaths': 'Model + support toolpaths',
    'RunProjectedConfig': 'Toolpaths', 'SupportGenerationOrientation': 'Oriented model',
    'CalculateGradient': 'Gradient field', 'generateVectorField': 'Vector arrows',
    'generateGlyph': 'Field glyphs',
}

# Also recognize earlier saved projects before the menu catalogue is registered.
ALIASES = {
    'Mesh Transformation': 'MeshTransformation',
    '3-Axis Collision Scalar Field': 'ThreeAxisNeuralField',
    '3-Axis Scalar Field': 'ThreeAxisNeuralField',
    '5-Axis Stress Aligned Scalar Field': 'FiveAxisStressField',
    'Optimize Conservative Support Field': 'OptimizeConservativeSupportField',
    'Load Conservative Support Field': 'LoadConservativeSupportField',
    'Create Curved Support Tree': 'CreateCurvedSupportTree',
    'Preview Curved Support Tree': 'PreviewCurvedSupportTree',
    'Extend Scalar Into Support Envelope': 'ExtendSupportField',
    'Generate Curved Support Layers': 'GenerateCurvedSupportLayers',
    'Load Model + Support Layers': 'LoadPairedSupportLayers',
    'Projected Toolpaths': 'ProjectedToolpaths',
    'Projected Model + Support Toolpaths': 'ProjectedModelSupportToolpaths',
    'Run Projected Config': 'RunProjectedConfig',
}
_OPERATIONS = {name: label for name, label in RESULT_LABELS.items()}
_OPERATIONS.update({alias: RESULT_LABELS[identifier] for alias, identifier in ALIASES.items()})
_REVISION = 0
_RESULT_PARTS = {
    'model layers': 'Model layers', 'support layers': 'Support layers',
    'support solid': 'Support solid', 'support tree': 'Support tree',
    'support field (potential volume)': 'Support field',
    'matching model field': 'Model field', 'model field': 'Model field',
    'model toolpaths': 'Model toolpaths', 'support toolpaths': 'Support toolpaths',
    'toolpaths': 'Toolpaths', 'layers': 'Model layers',
    'saved skeleton': 'Support tree',
    'envelope field (diagnostic)': 'Support envelope (diagnostic)',
    'sdf validation': 'SDF validation',
}


def register_algorithm(identifier, name, display_name):
    """Use the already-discovered menu catalogue; do not import solver modules here."""
    global _REVISION
    label = RESULT_LABELS.get(identifier)
    if label is None:
        label = re.sub(r'^(?:Generate|Create|Load|Open|Run|Extract|Show|Build|Calculate|Solve|Optimize|Export|Import)\s+',
                       '', str(display_name), flags=re.IGNORECASE)
        label = label[:1].upper() + label[1:]
    changed = False
    for alias in (identifier, name):
        if alias and _OPERATIONS.get(str(alias)) != label:
            _OPERATIONS[str(alias)] = label
            changed = True
    if changed:
        _REVISION += 1
        _matcher.cache_clear()
        mesh_label.cache_clear()


def label_revision():
    return _REVISION


def register_catalog(catalog):
    for algorithm in catalog.get('_classes', ()):
        register_algorithm(algorithm.__name__, algorithm.name(), algorithm.displayName())
    for value in catalog.values():
        if isinstance(value, dict):
            register_catalog(value)


@lru_cache(maxsize=1)
def _matcher():
    tokens = '|'.join(re.escape(name) for name in sorted(_OPERATIONS, key=len, reverse=True))
    return re.compile(r'(?:^|-)(?P<operation>' + tokens + r')(?=$|[-_])')


def _source_label(source):
    source = re.sub(r'\.(?:obj|stl|ply|vtu|vtp|vtm|vtk|mesh)$', '', source, flags=re.IGNORECASE)
    source = re.sub(r'[_ -]model[_ -]only$', '', source, flags=re.IGNORECASE)
    return ' '.join(source.replace('_', ' ').split())


@lru_cache(maxsize=2048)
def mesh_label(name):
    """Format a recognized output chain; preserve unknown/imported names verbatim."""
    if not isinstance(name, str):
        return str(name)
    matches = list(_matcher().finditer(name))
    if not matches:
        return name
    first, last = matches[0], matches[-1]
    source = _source_label(name[:first.start()])
    stage = _OPERATIONS[last.group('operation')]
    tail = name[last.end():].lstrip('-')
    duplicate = re.search(r'_(\d+)$', tail)
    counter = ''
    if duplicate:
        counter = f' ({int(duplicate.group(1)) + 2})'
        tail = tail[:duplicate.start()]
    if tail:
        part = _RESULT_PARTS.get(tail.casefold())
        if part:
            stage = part
        elif tail.casefold() not in ('model', 'field', 'field model'):
            stage += ' / ' + ' '.join(tail.replace('_', ' ').split())
    return stage + counter + (' · ' + source if source else '')
