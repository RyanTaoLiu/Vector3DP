from enum import IntEnum

class meshType(IntEnum):
    # basic mesh type, only support those types
    # pv.UnstructuredGrid cell_types
    EMPTY_CELL = 0
    VERTEX = 1
    LINE = 3
    POLY_LINE =4
    POLYGON = 7
    TETRA = 10

    # self defined start from 100
    POLY = 100 # pv.PolyData
    MULTIBLOCK = 101 # pv.MultiBlock
    MIXED = 102 #  pv.UnstructuredGrid


    # FOLDER = 200
    FOLDER = 200 # FOLDER

    # result mesh type from 500
    SUPPORT_SKELETON = 500 # pv.PolyData
    SLICED_LAYERS = 501 # pv.MultiBlock
    TOOL_PATH = 502 # pv.PolyData

    # abstract mesh type from 1000
    MESH = 1000 # all the mesh types <200
    ALL = 1001 # all the mesh types <1000


def coerce_mesh_type(value) -> meshType:
    if isinstance(value, meshType):
        return value

    if hasattr(value, "tolist"):
        value = value.tolist()

    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]

    if isinstance(value, bytes):
        value = value.decode()

    if isinstance(value, str):
        normalized = value.strip()
        if normalized in meshType.__members__:
            return meshType[normalized]

        upper_name = normalized.upper()
        if upper_name in meshType.__members__:
            return meshType[upper_name]

        if normalized.isdigit():
            return meshType(int(normalized))

    return meshType(value)


def mesh_type_name(value) -> str:
    return coerce_mesh_type(value).name

from pydantic_core import core_schema

class MESH_INPUT:
    @classmethod
    def __get_pydantic_core_schema__(cls, _source, _handler):
        return core_schema.no_info_before_validator_function(
            cls._validate,
            core_schema.str_schema()
        )

    @classmethod
    def _validate(cls, v):
        if isinstance(v, str):
            return v
        raise TypeError(f"Expected str for MESH_INPUT, got {type(v)}")
